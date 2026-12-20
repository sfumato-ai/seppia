#include "l0_common.h"

#include "core/arena.h"
#include "core/cuda_check.h"
#include "core/heap.h"
#include "core/perf.h"
#include "core/vmm.h"
#include "kernels/moe/cache.h"
#include "models/common/elastic_vmm.h"
#include "models/inkling2/internal.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;

constexpr std::size_t k_mib = std::size_t{1} << 20;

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
    std::vector<model::KvVmmPlane> kv_planes;
    kv_planes.reserve(k_kv_planes);
    for (int i = 0; i < k_kv_planes; ++i) {
        kv_heaps[static_cast<std::size_t>(i)].reserve(static_cast<std::size_t>(k_max_pages) *
                                                      k_page_stride);
        const std::size_t gran =
            std::max<std::size_t>(kv_heaps[static_cast<std::size_t>(i)].granularity_bytes(),
                                  2 * k_mib);
        kv_heaps[static_cast<std::size_t>(i)].grow(
            static_cast<std::size_t>(k_init_pages) * k_page_stride, gran);
        kv_planes.push_back(model::KvVmmPlane{
            .heap = &kv_heaps[static_cast<std::size_t>(i)],
            .base = kv_heaps[static_cast<std::size_t>(i)].base(),
            .page_stride_bytes = k_page_stride,
            .chunk_bytes = gran,
        });
    }

    const std::size_t table_bytes = kernels::moe::cache::bytes(k_moe_experts, k_moe_max_slots, 0);
    std::vector<cuda::Arena> table_arenas;
    std::vector<kernels::moe::cache::Table> tables(k_moe_layers);
    model::MoeCacheBank bank{};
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
        for (int p = 0; p < 2; ++p) {
            model::MoeCachePlane mp{};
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

    model::ElasticVmmContext gctx{
        .kv_planes = kv_planes,
        .reservoir = &reservoir,
        .moe_bank = &bank,
        .spill_moe = nullptr,
        .stream = ctx.stream.get(),
        .aux_sync_stream = nullptr,
        .vram_floor_bytes = tight_floor,
        .grow_headroom_bytes = 64 * k_mib,
        .init_mapped_pages = k_init_pages,
        .max_pages = k_max_pages,
        .current_mapped_pages = k_init_pages,
        .is_initial_map = false,
        .log_prefix = "l0_vmm",
    };

    const model::ElasticVmmResult gres = model::ElasticVmmController::grow(gctx, k_grow_pages);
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
    const model::ElasticVmmResult sres = model::ElasticVmmController::shrink(gctx, k_init_pages);
    SEPPIA_TEST_EQ(sres.mapped_pages, k_init_pages);
    SEPPIA_TEST_EQ(bank.live_slots, k_moe_max_slots);
    SEPPIA_TEST_EQ(reservoir.cached_bytes(), std::size_t{0});

    std::size_t free_after_shrink = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_after_shrink, &total_vram));
    const std::size_t leak_delta =
        free_baseline > free_after_shrink ? (free_baseline - free_after_shrink) : 0;
    SEPPIA_TEST_CHECK(leak_delta <= 4 * k_mib);

    // Re-grow after shrink (simulating L1 flush -> large prompt) and verify page 127 is accessible
    gctx.current_mapped_pages = k_init_pages;
    const model::ElasticVmmResult gres2 = model::ElasticVmmController::grow(gctx, k_grow_pages);
    SEPPIA_TEST_EQ(gres2.mapped_pages, k_grow_pages);
    CUDA_CHECK(cudaMemcpyAsync(hi_ptr, sentinel_hi.data(), sentinel_words * sizeof(uint32_t),
                               cudaMemcpyHostToDevice, ctx.stream.get()));
    ctx.sync();

    gctx.current_mapped_pages = gres2.mapped_pages;
    const model::ElasticVmmResult sres2 = model::ElasticVmmController::shrink(gctx, k_init_pages);
    SEPPIA_TEST_EQ(sres2.mapped_pages, k_init_pages);
    SEPPIA_TEST_EQ(bank.live_slots, k_moe_max_slots);

    if (!skip_oom_inject) {
        cuda::Heap oom_heap;
        const std::size_t huge_va = std::max<std::size_t>(total_vram * 2u, std::size_t{64} << 30);
        oom_heap.reserve(huge_va);
        const std::size_t oom_stride = std::size_t{1} << 30;
        const int oom_target_pages = static_cast<int>(huge_va / oom_stride);
        std::vector<model::KvVmmPlane> oom_planes = kv_planes;
        oom_planes.push_back(model::KvVmmPlane{
            .heap = &oom_heap,
            .base = oom_heap.base(),
            .page_stride_bytes = oom_stride,
            .chunk_bytes = std::max<std::size_t>(oom_heap.granularity_bytes(), 2 * k_mib),
        });

        perf::EnginePerf ep;
        {
            perf::RequestScope scope(&ep);
            scope.forward_notes_to_engine = true;
            model::ElasticVmmContext octx = gctx;
            octx.kv_planes = oom_planes;
            octx.max_pages = oom_target_pages;
            octx.current_mapped_pages = k_init_pages;
            const model::ElasticVmmResult ores =
                model::ElasticVmmController::grow(octx, oom_target_pages);
            SEPPIA_TEST_CHECK(ores.oom_clamped);
            SEPPIA_TEST_EQ(ores.mapped_pages, k_init_pages);
            SEPPIA_TEST_EQ(bank.live_slots, k_moe_max_slots);
            SEPPIA_TEST_EQ(reservoir.cached_bytes(), std::size_t{0});
            for (int i = 0; i < k_kv_planes; ++i) {
                SEPPIA_TEST_EQ(kv_heaps[static_cast<std::size_t>(i)].mapped_bytes(),
                               math::align_up(static_cast<std::size_t>(k_init_pages) * k_page_stride,
                                              kv_planes[static_cast<std::size_t>(i)].chunk_bytes));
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

    std::vector<model::KvVmmPlane> planes{{&fb, fb.base(), k_page_stride, 0}};
    const model::ElasticVmmContext ectx{
        .kv_planes = planes,
        .reservoir = nullptr,
        .moe_bank = nullptr,
        .spill_moe = nullptr,
        .stream = ctx.stream.get(),
        .aux_sync_stream = nullptr,
        .vram_floor_bytes = 0,
        .grow_headroom_bytes = 0,
        .init_mapped_pages = k_init_pages,
        .max_pages = k_max_pages,
        .current_mapped_pages = 0,
        .is_initial_map = true,
        .log_prefix = "fallback_test",
    };
    const model::ElasticVmmResult res = model::ElasticVmmController::grow(ectx, k_init_pages);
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
    const std::size_t freed = cuda::vmm_shrink_elastic(donor, gran, ctx.stream.get(), &reservoir);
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
        cuda::vmm_grow_elastic(target, huge_va, &reservoir, gran);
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
    SEPPIA_TEST_EQ(st->max_ctx_tokens, 2048);
    const std::size_t mapped_init = st->k_heaps[0].mapped_bytes();
    SEPPIA_TEST_CHECK(mapped_init > 0);
    SEPPIA_TEST_EQ(st->k_heaps[0].used_bytes(), std::size_t{0});

    st->map_ctx(65536, ctx.stream.get());
    SEPPIA_TEST_EQ(st->max_ctx_tokens, 65536);
    const std::size_t mapped_grown = st->k_heaps[0].mapped_bytes();
    SEPPIA_TEST_CHECK(mapped_grown > mapped_init);

    st->shrink_ctx(2048, ctx.stream.get());
    SEPPIA_TEST_EQ(st->max_ctx_tokens, 2048);
    SEPPIA_TEST_EQ(st->k_heaps[0].mapped_bytes(), mapped_init);

    if (!skip_oom_inject) {
        std::size_t free_vram = 0;
        std::size_t total_vram = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
        const std::size_t bytes_per_tok =
            (kv::k_bytes(kv::Format::int8, 16) + kv::v_bytes(kv::Format::int8, 16)) *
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
            prev_k[idx] = oom_st->k_heaps[idx].mapped_bytes();
            prev_v[idx] = oom_st->v_heaps[idx].mapped_bytes();
        }
        bool threw = false;
        try {
            oom_st->map_ctx(huge_ctx, ctx.stream.get());
        } catch (...) {
            (void)cudaGetLastError();
            threw = true;
        }
        SEPPIA_TEST_CHECK(threw);
        SEPPIA_TEST_EQ(oom_st->max_ctx_tokens, 2048);
        for (int i = 0; i < models::inkling2::k_full_visits; ++i) {
            const auto idx = static_cast<std::size_t>(i);
            SEPPIA_TEST_EQ(oom_st->k_heaps[idx].mapped_bytes(), prev_k[idx]);
            SEPPIA_TEST_EQ(oom_st->v_heaps[idx].mapped_bytes(), prev_v[idx]);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool fast_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--fast") == 0) fast_mode = true;
    }
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("vmm_elastic_roundtrip", [fast_mode] {
        GpuContext ctx;
        test_elastic_vmm_roundtrip_and_oom_rollback(ctx, fast_mode);
        test_fallback_heap_grow_and_zero(ctx);
        test_vmm_grow_elastic_partial_attach_oom_rollback(ctx, fast_mode);
        test_inkling2_state_vmm_grow_and_shrink(ctx, fast_mode);
        ctx.sync();
    });
}
