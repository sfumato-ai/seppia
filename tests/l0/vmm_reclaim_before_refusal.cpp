#include "mem/admission.h"
#include "cuda/arena.h"
#include "cuda/probe.h"
#include "cuda/heap.h"
#include "cuda/buffer.h"
#include "cuda/vmm.h"
#include "l0_harness.h"
#include "models/common/elastic.h"
#include "models/common/reclaim.h"
#include "vision/encode.h"
#include "test_support.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;

void test_elastic_partial_grow_and_reclaim_under_ledger_budget(const GpuContext& ctx) {
    if (!cuda::vmm_supported()) return;
    const std::size_t pinned_before = cuda::PinnedHost::total_pinned_bytes();
    {
        VramScope vram_guard;
        constexpr std::size_t k_mib = std::size_t{1} << 20;
        constexpr std::size_t k_page_stride = std::size_t{256} << 10;
        constexpr int k_max_pages = 64;

        cuda::Heap kv_heap;
        kv_heap.reserve(static_cast<std::size_t>(k_max_pages) * k_page_stride + 4 * k_mib);
        cuda::VmmReservoir reservoir(16 * k_mib);
        const std::array<models::KvVmmPlane, 1> planes{{
            {.heap = &kv_heap, .base = kv_heap.base(), .page_stride_bytes = k_page_stride},
        }};

        const models::ElasticVmmContext init_ctx{
            .kv_planes = planes,
            .reservoir = &reservoir,
            .stream = ctx.stream.get(),
            .init_mapped_pages = 8,
            .max_pages = k_max_pages,
            .current_mapped_pages = 0,
            .is_initial_map = true,
            .log_prefix = "reclaim_test",
        };
        const models::ElasticVmmOutcome r0 = models::elastic_vmm_grow(init_ctx, 8);
        SEPPIA_TEST_EQ(r0.mapped_pages, 8);

        auto& ledger = cuda::memory_ledger();
        ledger.refresh(cuda::observe_memory);
        const auto dev_now = ledger.inspect({admission::ResourceKind::device, 0});
        SEPPIA_TEST_CHECK(dev_now.has_value() && dev_now->is_resolved);
        const std::size_t cur_used =
            std::max(dev_now->account.owned_bytes, dev_now->account.observed_used_bytes);
        const std::size_t tight_cap = cur_used + 4 * k_mib;

        {
            admission::Ledger::Budget cap_budget(
                ledger, std::vector<admission::Ledger::Ceiling>{
                            {{admission::ResourceKind::device, 0}, std::size_t{0}, tight_cap}});
            std::uint32_t remap_calls = 0;
            const models::ElasticVmmContext grow_ctx{
                .kv_planes = planes,
                .reservoir = &reservoir,
                .kv_generation = &remap_calls,
                .stream = ctx.stream.get(),
                .vram_floor_bytes = 0,
                .init_mapped_pages = 8,
                .max_pages = k_max_pages,
                .current_mapped_pages = r0.mapped_pages,
                .min_target_pages = 16,
                .is_initial_map = false,
                .is_wddm = ctx.facts.is_wddm,
                .invalidate_before_remap = true,
                .log_prefix = "reclaim_test",
            };
            const models::ElasticVmmOutcome partial =
                models::elastic_vmm_grow(grow_ctx, k_max_pages);
            SEPPIA_TEST_CHECK(partial.mapped_pages >= 16);
            SEPPIA_TEST_CHECK(partial.mapped_pages < k_max_pages);
            SEPPIA_TEST_CHECK(partial.oom_clamped);
            SEPPIA_TEST_EQ(remap_calls, 1u);

            const models::ElasticVmmContext shrink_ctx{
                .kv_planes = planes,
                .reservoir = &reservoir,
                .stream = ctx.stream.get(),
                .init_mapped_pages = 8,
                .max_pages = k_max_pages,
                .current_mapped_pages = partial.mapped_pages,
                .release_to_driver = true,
                .log_prefix = "reclaim_test",
            };
            const models::ElasticVmmOutcome shrunk = models::elastic_vmm_shrink(shrink_ctx, 8);
            SEPPIA_TEST_EQ(shrunk.mapped_pages, 8);
            SEPPIA_TEST_EQ(reservoir.cached_bytes(), std::size_t{0});
        }

        if (!ctx.facts.is_wddm) {
            cuda::DeviceBuffer external_hog(4 * k_mib);
            SEPPIA_TEST_CHECK(external_hog.bytes() == 4 * k_mib);
        }

        reservoir.clear();
        kv_heap.release();
        ctx.sync();
    }
    SEPPIA_TEST_EQ(cuda::PinnedHost::total_pinned_bytes(), pinned_before);
    cuda::memory_ledger().verify();
}

void test_vision_scratch_guard_and_arena_resize_oom_unwind(const GpuContext& ctx) {
    const std::size_t pinned_before = cuda::PinnedHost::total_pinned_bytes();
    {
        VramScope vram_guard;
        struct FakeEncoder {
            std::vector<int>* order = nullptr;
            void release_scratch() noexcept {
                if (order) order->push_back(1);
            }
        };

        std::vector<int> unwind_order;
        FakeEncoder enc{&unwind_order};
        bool caught = false;
        try {
            struct OrderedLoan {
                std::vector<int>* order = nullptr;
                ~OrderedLoan() noexcept {
                    if (order) order->push_back(2);
                }
            } loan{&unwind_order};
            vision::ScratchScope<FakeEncoder> guard(&enc, ctx.stream.get());
            throw std::runtime_error("injected encode throw");
        } catch (const std::runtime_error&) {
            caught = true;
        }
        SEPPIA_TEST_CHECK(caught);
        SEPPIA_TEST_EQ(unwind_order.size(), std::size_t{2});
        SEPPIA_TEST_EQ(unwind_order[0], 1);
        SEPPIA_TEST_EQ(unwind_order[1], 2);

        cuda::Arena arena(std::size_t{4} << 20);
        auto& ledger = cuda::memory_ledger();
        ledger.refresh(cuda::observe_memory);
        const auto dev_now = ledger.inspect({admission::ResourceKind::device, 0});
        SEPPIA_TEST_CHECK(dev_now.has_value() && dev_now->is_resolved);
        const std::size_t cur_used =
            std::max(dev_now->account.owned_bytes, dev_now->account.observed_used_bytes);
        {
            admission::Ledger::Budget tight(
                ledger, std::vector<admission::Ledger::Ceiling>{
                            {{admission::ResourceKind::device, 0}, std::size_t{0},
                             cur_used + (std::size_t{2} << 20)}});
            SEPPIA_TEST_THROWS(arena.resize(std::size_t{32} << 20, ctx.stream.get()),
                               admission::Exhausted);
            SEPPIA_TEST_EQ(arena.capacity_bytes(), std::size_t{0});
        }
        {
            constexpr std::size_t k_mib = std::size_t{1} << 20;
            cuda::Arena target_arena(4u * k_mib);
            cuda::Arena sibling_scratch(8u * k_mib);
            const std::size_t free_now = cuda::available_vram_above_floor(-1, 0);
            models::ReclaimTargets targets{};
            targets.stream = ctx.stream.get();
            targets.vram_floor_bytes =
                free_now > 2u * k_mib ? (free_now - 2u * k_mib) : std::size_t{0};
            targets.scratch_arenas = {&target_arena, &sibling_scratch, nullptr, nullptr};

            const models::VramLoan loan = models::grow_arena(target_arena, 8u * k_mib, targets);
            SEPPIA_TEST_CHECK(loan.did_reclaim());
            SEPPIA_TEST_EQ(sibling_scratch.capacity_bytes(), std::size_t{0});
            SEPPIA_TEST_CHECK(target_arena.capacity_bytes() >= 8u * k_mib);
        }
        ctx.sync();
    }
    SEPPIA_TEST_EQ(cuda::PinnedHost::total_pinned_bytes(), pinned_before);
    cuda::memory_ledger().verify();
}

}  // namespace

int main() {
    if (!require_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("vmm_reclaim_before_refusal", [] {
        GpuContext ctx;
        test_elastic_partial_grow_and_reclaim_under_ledger_budget(ctx);
        test_vision_scratch_guard_and_arena_resize_oom_unwind(ctx);
    });
}
