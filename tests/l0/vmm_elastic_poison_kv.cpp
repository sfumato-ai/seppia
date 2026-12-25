#include "core/capacity.h"
#include "core/heap.h"
#include "core/memory.h"
#include "core/os.h"
#include "core/vmm.h"
#include "l0_common.h"
#include "models/common/elastic_vmm.h"
#include "test_support.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;

void test_poison_kv_fills_newly_mapped_pages_with_0xff(const GpuContext& ctx) {
    if (!cuda::vmm_supported()) return;
    const std::size_t pinned_before = cuda::PinnedHost::total_pinned_bytes();
    {
        VramScope vram_guard;
        constexpr std::size_t k_mib = std::size_t{1} << 20;
        constexpr int k_max_pages = 32;
        constexpr std::size_t k_page_stride = std::size_t{256} << 10;

        cuda::Heap kv_heap;
        kv_heap.reserve(static_cast<std::size_t>(k_max_pages) * k_page_stride + 2 * k_mib);
        cuda::VmmReservoir reservoir(8 * k_mib);
        const std::array<model::KvVmmPlane, 1> planes{{
            {.heap = &kv_heap, .base = kv_heap.base(), .page_stride_bytes = k_page_stride},
        }};

        const model::ElasticVmmContext init_ctx{
            .kv_planes = planes,
            .reservoir = &reservoir,
            .stream = ctx.stream.get(),
            .init_mapped_pages = 4,
            .max_pages = k_max_pages,
            .current_mapped_pages = 0,
            .is_initial_map = true,
            .log_prefix = "poison_kv_test",
        };
        const model::ElasticVmmResult r0 = model::ElasticVmmController::grow(init_ctx, 4);
        SEPPIA_TEST_EQ(r0.mapped_pages, 4);

        const std::size_t initial_bytes = static_cast<std::size_t>(r0.mapped_pages) * k_page_stride;
        CUDA_CHECK(cudaMemsetAsync(kv_heap.base(), 0, initial_bytes, ctx.stream.get()));
        ctx.sync();

        const model::ElasticVmmContext grow_ctx{
            .kv_planes = planes,
            .reservoir = &reservoir,
            .stream = ctx.stream.get(),
            .init_mapped_pages = 4,
            .max_pages = k_max_pages,
            .current_mapped_pages = r0.mapped_pages,
            .is_initial_map = false,
            .log_prefix = "poison_kv_test",
        };
        const model::ElasticVmmResult r1 = model::ElasticVmmController::grow(grow_ctx, 16);
        SEPPIA_TEST_EQ(r1.mapped_pages, 16);
        ctx.sync();

        const std::size_t old_bytes = static_cast<std::size_t>(r0.mapped_pages) * k_page_stride;
        const std::size_t new_bytes =
            static_cast<std::size_t>(r1.mapped_pages - r0.mapped_pages) * k_page_stride;
        std::vector<uint8_t> host_old(old_bytes, 0xAAu);
        std::vector<uint8_t> host_new(new_bytes, 0x00u);
        CUDA_CHECK(cudaMemcpy(host_old.data(), kv_heap.base(), old_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(host_new.data(),
                              static_cast<const std::byte*>(kv_heap.base()) + old_bytes, new_bytes,
                              cudaMemcpyDeviceToHost));

        for (uint8_t b : host_old) SEPPIA_TEST_EQ(b, uint8_t{0x00u});
        for (uint8_t b : host_new) SEPPIA_TEST_EQ(b, uint8_t{0xFFu});

        reservoir.clear();
        kv_heap.release();
        ctx.sync();
    }
    SEPPIA_TEST_EQ(cuda::PinnedHost::total_pinned_bytes(), pinned_before);
    cuda::memory_ledger().verify();
}

}  // namespace

int main() {
    seppia::os::set_env("SEPPIA_DEBUG_POISON_KV", "1");
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("vmm_elastic_poison_kv", [] {
        GpuContext ctx;
        test_poison_kv_fills_newly_mapped_pages_with_0xff(ctx);
    });
}
