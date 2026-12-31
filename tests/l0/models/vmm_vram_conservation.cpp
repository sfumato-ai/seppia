#include "cuda/arena.h"
#include "cuda/check.h"
#include "cuda/heap.h"
#include "cuda/probe.h"
#include "cuda/vmm.h"
#include "kernels/moe/cache.h"
#include "l0_harness.h"
#include "mem/admission.h"
#include "models/common/elastic.h"
#include "models/common/model.h"
#include "models/common/reclaim.h"
#include "test_support.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;

std::size_t query_physical_free_vram() {
    std::size_t free_b = 0;
    std::size_t total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    return free_b;
}

void test_m5_m6_physical_vram_conservation(const GpuContext& ctx) {
    if (!cuda::vmm_supported()) return;
    const std::size_t gran = cuda::vmm_granularity_bytes();
    if (gran == 0) return;

    VramScope vram;
    const std::size_t pinned_before = cuda::PinnedHost::total_pinned_bytes();

    {
        constexpr int k_init_pages = 8;
        constexpr int k_peak_pages = 48;
        constexpr int k_max_pages = 64;
        const std::size_t page_stride = gran / 4u;
        SEPPIA_TEST_CHECK(page_stride > 0);

        cuda::Heap kv_heap;
        kv_heap.reserve(static_cast<std::size_t>(k_max_pages) * page_stride + 2u * gran);
        cuda::VmmReservoir reservoir(16u * gran);
        const std::array<models::KvVmmPlane, 1> planes{{
            {.heap = &kv_heap, .base = kv_heap.base(), .page_stride_bytes = page_stride},
        }};

        const models::ElasticVmmContext init_ctx{
            .kv_planes = planes,
            .reservoir = &reservoir,
            .stream = ctx.stream.get(),
            .init_mapped_pages = k_init_pages,
            .max_pages = k_max_pages,
            .current_mapped_pages = 0,
            .is_initial_map = true,
            .log_prefix = "m5_m6",
        };
        const models::ElasticVmmOutcome r_init = models::elastic_vmm_grow(init_ctx, k_init_pages);
        SEPPIA_TEST_EQ(r_init.mapped_pages, k_init_pages);
        ctx.sync();

        const std::size_t mapped_at_init = kv_heap.mapped_bytes();
        const std::size_t free_at_init = query_physical_free_vram();

        models::ElasticVmmContext step_ctx = init_ctx;
        step_ctx.is_initial_map = false;
        step_ctx.current_mapped_pages = r_init.mapped_pages;
        step_ctx.is_wddm = ctx.facts.is_wddm;

        const models::ElasticVmmOutcome r_grow = models::elastic_vmm_grow(step_ctx, k_peak_pages);
        SEPPIA_TEST_EQ(r_grow.mapped_pages, k_peak_pages);
        const std::size_t mapped_at_peak = kv_heap.mapped_bytes();
        SEPPIA_TEST_CHECK(mapped_at_peak > mapped_at_init);
        ctx.sync();
        const std::size_t free_at_peak = query_physical_free_vram();
        const std::size_t expected_delta = mapped_at_peak - mapped_at_init;
        SEPPIA_TEST_CHECK(free_at_init >= free_at_peak);
        SEPPIA_TEST_CHECK((free_at_init - free_at_peak) + gran >= expected_delta);

        step_ctx.current_mapped_pages = r_grow.mapped_pages;
        step_ctx.release_to_driver = false;
        const models::ElasticVmmOutcome r_mid_shrink = models::elastic_vmm_shrink(step_ctx, 24);
        SEPPIA_TEST_EQ(r_mid_shrink.mapped_pages, 24);
        SEPPIA_TEST_CHECK(kv_heap.mapped_bytes() < mapped_at_peak);

        step_ctx.current_mapped_pages = r_mid_shrink.mapped_pages;
        step_ctx.release_to_driver = true;
        const models::ElasticVmmOutcome r_full_shrink =
            models::elastic_vmm_shrink(step_ctx, k_init_pages);
        SEPPIA_TEST_EQ(r_full_shrink.mapped_pages, k_init_pages);
        SEPPIA_TEST_EQ(kv_heap.mapped_bytes(), mapped_at_init);
        SEPPIA_TEST_EQ(reservoir.cached_bytes(), std::size_t{0});
        cuda::trim_device_mem_pools(ctx.stream.get());
        ctx.sync();

        const std::size_t free_after_release = query_physical_free_vram();
        const std::size_t drift = free_at_init > free_after_release
                                      ? (free_at_init - free_after_release)
                                      : (free_after_release - free_at_init);
        SEPPIA_TEST_CHECK(drift <= gran);

        step_ctx.current_mapped_pages = r_full_shrink.mapped_pages;
        step_ctx.release_to_driver = false;
        const models::ElasticVmmOutcome r_regrow = models::elastic_vmm_grow(step_ctx, k_peak_pages);
        SEPPIA_TEST_EQ(r_regrow.mapped_pages, k_peak_pages);
        SEPPIA_TEST_EQ(kv_heap.mapped_bytes(), mapped_at_peak);

        cuda::Arena scratch(2u * gran);
        const std::size_t free_before_reclaim = cuda::available_vram_above_floor(-1, 0);
        models::ReclaimTargets rtargets{};
        rtargets.stream = ctx.stream.get();
        rtargets.vram_floor_bytes = free_before_reclaim;
        rtargets.reservoir = &reservoir;
        rtargets.scratch_arenas = {&scratch, nullptr, nullptr, nullptr};
        const models::VramLoan loan = models::reclaim_vram(rtargets, gran);
        SEPPIA_TEST_CHECK(loan.did_reclaim());
        SEPPIA_TEST_EQ(scratch.capacity_bytes(), std::size_t{0});

        reservoir.clear();
        kv_heap.release();
        ctx.sync();
    }

    SEPPIA_TEST_EQ(cuda::PinnedHost::total_pinned_bytes(), pinned_before);
    cuda::memory_ledger().verify();
    vram.check_clean("vmm_m5_m6_physical_conservation");
}

void test_kv_only_shrink_bisect_releases_leftover_donated_chunks(const GpuContext& ctx) {
    if (!cuda::vmm_supported()) return;
    const std::size_t gran = cuda::vmm_granularity_bytes();
    if (gran == 0) return;

    VramScope vram;
    auto& ledger = cuda::memory_ledger();
    const mem::Resource dev_res{mem::ResourceKind::device, 0};

    {
        namespace cache = kernels::moe::cache;
        constexpr int k_init_pages = 4;
        constexpr int k_peak_pages = 48;
        constexpr int k_max_pages = 48;
        constexpr int k_experts = 8;
        const std::size_t page_stride = gran / 4u;

        cuda::Heap kv_heap;
        kv_heap.reserve(static_cast<std::size_t>(k_max_pages) * page_stride);
        kv_heap.grow(static_cast<std::size_t>(k_peak_pages) * page_stride, gran);
        SEPPIA_TEST_EQ(kv_heap.mapped_bytes(), 12u * gran);

        cuda::Arena table_arena(cache::bytes(k_experts, k_experts, 0));
        auto table = cache::bind(table_arena.data(), k_experts, k_experts, 0, 1);
        cache::seed(table, ctx.stream.get());
        ctx.sync();

        moe::Cache moe_bank;
        moe_bank.layers.push_back({0, 1, k_experts, 1});
        moe_bank.tables.push_back(&table);
        moe_bank.layer_live_slots.push_back(1);
        moe_bank.layer_max_slots.push_back(k_experts);
        for (int p = 0; p < 2; ++p) {
            auto& plane = moe_bank.planes.emplace_back();
            plane.layer_index = 0;
            plane.max_slots = k_experts;
            plane.stride_bytes = gran;
            plane.chunk_bytes = gran;
            plane.heap.reserve(static_cast<std::size_t>(k_experts) * gran);
            plane.heap.grow(gran, gran);
        }
        moe_bank.floor_slots = 1;
        moe_bank.live_slots = 1;
        moe_bank.max_slots = k_experts;

        cuda::VmmReservoir reservoir;
        SEPPIA_TEST_EQ(reservoir.cached_bytes(), std::size_t{0});

        ledger.refresh(cuda::observe_memory);
        const std::size_t owned_before = ledger.probe(dev_res)->account.owned_bytes;
        std::optional<mem::CeilingScope> tight_budget;
        tight_budget.emplace(ledger,
                             std::vector<mem::Ceiling>{{dev_res, 0, owned_before}});

        const std::array<models::KvVmmPlane, 1> planes{{
            {.heap = &kv_heap, .base = kv_heap.base(), .page_stride_bytes = page_stride},
        }};
        models::ElasticVmmContext step_ctx{};
        step_ctx.kv_planes = planes;
        step_ctx.reservoir = &reservoir;
        step_ctx.moe_cache = &moe_bank;
        step_ctx.stream = ctx.stream.get();
        step_ctx.init_mapped_pages = k_init_pages;
        step_ctx.max_pages = k_max_pages;
        step_ctx.current_mapped_pages = k_peak_pages;
        step_ctx.release_to_driver = false;
        step_ctx.log_prefix = "m5_bisect";

        const models::ElasticVmmOutcome shrunk = models::elastic_vmm_shrink(step_ctx, k_init_pages);
        SEPPIA_TEST_EQ(shrunk.mapped_pages, k_init_pages);
        SEPPIA_TEST_CHECK(shrunk.next_moe_slots > 1);
        SEPPIA_TEST_CHECK(shrunk.next_moe_slots < k_experts);
        SEPPIA_TEST_EQ(reservoir.cached_bytes(), std::size_t{0});

        tight_budget.reset();
        reservoir.clear();
        kv_heap.release();
        for (auto& plane : moe_bank.planes) plane.heap.release();
        ctx.sync();
    }

    ledger.verify();
    vram.check_clean("vmm_kv_only_shrink_bisect_releases_donated");
}

void test_grow_excess_moe_donated_chunk_releases_to_driver(const GpuContext& ctx) {
    if (!cuda::vmm_supported()) return;
    const std::size_t gran = cuda::vmm_granularity_bytes();
    if (gran == 0) return;

    auto& ledger = cuda::memory_ledger();
    const mem::Resource dev_res{mem::ResourceKind::device, 0};

    for (std::size_t pre_pool_chunks : {std::size_t{0}, std::size_t{1}}) {
        VramScope vram;
        {
            namespace cache = kernels::moe::cache;
            constexpr int k_init_pages = 8;
            constexpr int k_target_pages = 16;
            constexpr int k_max_pages = 32;
            constexpr int k_experts = 4;
            const std::size_t page_stride = gran / 4u;

            cuda::Heap kv_heap;
            kv_heap.reserve(static_cast<std::size_t>(k_max_pages) * page_stride);
            kv_heap.grow(static_cast<std::size_t>(k_init_pages) * page_stride, gran);
            SEPPIA_TEST_EQ(kv_heap.mapped_bytes(), 2u * gran);

            cuda::Arena table_arena(cache::bytes(k_experts, k_experts, 0));
            auto table = cache::bind(table_arena.data(), k_experts, k_experts, 0, 2);
            cache::seed(table, ctx.stream.get());
            ctx.sync();

            moe::Cache moe_bank;
            moe_bank.layers.push_back({0, 1, k_experts, 2});
            moe_bank.tables.push_back(&table);
            moe_bank.layer_live_slots.push_back(2);
            moe_bank.layer_max_slots.push_back(k_experts);
            for (int p = 0; p < 3; ++p) {
                auto& plane = moe_bank.planes.emplace_back();
                plane.layer_index = 0;
                plane.max_slots = k_experts;
                plane.stride_bytes = gran;
                plane.chunk_bytes = gran;
                plane.heap.reserve(static_cast<std::size_t>(k_experts) * gran);
                plane.heap.grow(2u * gran, gran);
            }
            moe_bank.floor_slots = 1;
            moe_bank.live_slots = 2;
            moe_bank.max_slots = k_experts;

            cuda::VmmReservoir reservoir;
            if (pre_pool_chunks > 0) {
                std::vector<cuda::VmmChunk> seed;
                for (std::size_t c = 0; c < pre_pool_chunks; ++c) {
                    seed.emplace_back(gran, 0);
                }
                reservoir.deposit(std::move(seed));
            }
            SEPPIA_TEST_EQ(reservoir.cached_bytes(), pre_pool_chunks * gran);

            ledger.refresh(cuda::observe_memory);
            const std::size_t owned_before = ledger.probe(dev_res)->account.owned_bytes;
            std::optional<mem::CeilingScope> tight_budget;
            tight_budget.emplace(ledger,
                                 std::vector<mem::Ceiling>{{dev_res, 0, owned_before}});

            const std::array<models::KvVmmPlane, 1> planes{{
                {.heap = &kv_heap, .base = kv_heap.base(), .page_stride_bytes = page_stride},
            }};
            models::ElasticVmmContext step_ctx{};
            step_ctx.kv_planes = planes;
            step_ctx.reservoir = &reservoir;
            step_ctx.moe_cache = &moe_bank;
            step_ctx.stream = ctx.stream.get();
            step_ctx.init_mapped_pages = k_init_pages;
            step_ctx.max_pages = k_max_pages;
            step_ctx.current_mapped_pages = k_init_pages;
            step_ctx.release_to_driver = false;
            step_ctx.log_prefix = "m6_excess_donate";

            const models::ElasticVmmOutcome grown =
                models::elastic_vmm_grow(step_ctx, k_target_pages);
            SEPPIA_TEST_EQ(grown.mapped_pages, k_target_pages);
            SEPPIA_TEST_EQ(grown.next_moe_slots, 1);
            SEPPIA_TEST_EQ(kv_heap.mapped_bytes(), 4u * gran);
            SEPPIA_TEST_EQ(reservoir.cached_bytes(), pre_pool_chunks * gran);

            tight_budget.reset();
            reservoir.clear();
            kv_heap.release();
            for (auto& plane : moe_bank.planes) plane.heap.release();
            ctx.sync();
        }

        ledger.verify();
        vram.check_clean(pre_pool_chunks == 0 ? "vmm_grow_excess_donated_pre0"
                                              : "vmm_grow_excess_donated_pre1");
    }
}

}  // namespace

int main() {
    if (!require_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("vmm_m5_m6_conservation", [] {
        GpuContext ctx;
        test_m5_m6_physical_vram_conservation(ctx);
        test_kv_only_shrink_bisect_releases_leftover_donated_chunks(ctx);
        test_grow_excess_moe_donated_chunk_releases_to_driver(ctx);
    });
}
