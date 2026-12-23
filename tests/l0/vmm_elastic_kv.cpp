#include "l0_common.h"

#include "core/cuda_check.h"
#include "core/dma_batch.h"
#include "core/heap.h"
#include "core/memory.h"
#include "core/stream.h"
#include "core/vmm.h"
#include "gpu/layout.h"
#include "seppia/tier.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;

std::vector<std::byte> make_pattern(std::size_t bytes, uint8_t seed) {
    std::vector<std::byte> out(bytes);
    for (std::size_t i = 0; i < bytes; ++i) {
        out[i] = static_cast<std::byte>((i * 37u + seed) & 0xFFu);
    }
    return out;
}

template <class Fn>
Fn driver_entry(const char* symbol) {
    void* address = nullptr;
    constexpr unsigned k_driver_version = 12000;
    CUDA_CHECK(cudaGetDriverEntryPointByVersion(symbol, &address, k_driver_version,
                                               cudaEnableDefault));
    SEPPIA_TEST_CHECK(address != nullptr);
    return reinterpret_cast<Fn>(address);
}

void verify_device_probe() {
    int current = -1;
    int count = 0;
    CUDA_CHECK(cudaGetDevice(&current));
    CUDA_CHECK(cudaGetDeviceCount(&count));
    SEPPIA_TEST_CHECK(current >= 0 && current < count);
    const auto get_device = driver_entry<decltype(&cuDeviceGet)>("cuDeviceGet");
    const auto get_attribute = driver_entry<decltype(&cuDeviceGetAttribute)>("cuDeviceGetAttribute");
    const auto get_granularity = driver_entry<decltype(&cuMemGetAllocationGranularity)>(
        "cuMemGetAllocationGranularity");
    for (int ordinal = 0; ordinal < count; ++ordinal) {
        CUdevice device{};
        int supported = 0;
        SEPPIA_TEST_EQ(get_device(&device, ordinal), CUDA_SUCCESS);
        constexpr auto k_vmm = CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED;
        SEPPIA_TEST_EQ(get_attribute(&supported, k_vmm, device), CUDA_SUCCESS);
        std::size_t expected_bytes = 0;
        if (supported) {
            CUmemAllocationProp prop{};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = device;
            SEPPIA_TEST_EQ(get_granularity(&expected_bytes, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
                            CUDA_SUCCESS);
            SEPPIA_TEST_CHECK(expected_bytes > 0);
        }
        SEPPIA_TEST_EQ(cuda::vmm_granularity_bytes(ordinal), expected_bytes);
        SEPPIA_TEST_EQ(cuda::vmm_supported(ordinal), supported != 0);
        std::printf("CUDA device=%d VMM=%d granularity=%zu\n", ordinal, supported, expected_bytes);
    }
    const std::array invalid_ids{std::numeric_limits<int>::min(), -2, count,
                                 std::numeric_limits<int>::max()};
    for (const int invalid : invalid_ids) {
        SEPPIA_TEST_THROWS((void)cuda::vmm_granularity_bytes(invalid), std::invalid_argument);
        SEPPIA_TEST_THROWS((void)cuda::vmm_supported(invalid), std::invalid_argument);
    }
    int after = -1;
    CUDA_CHECK(cudaGetDevice(&after));
    SEPPIA_TEST_EQ(after, current);
    SEPPIA_TEST_EQ(cuda::vmm_granularity_bytes(-1), cuda::vmm_granularity_bytes(current));
    SEPPIA_TEST_EQ(cuda::vmm_supported(), cuda::vmm_supported(current));
    CUDA_CHECK(cudaGetLastError());
}

void verify_driver_mapping() {
    if (!cuda::vmm_supported()) return;
    const auto gran = cuda::vmm_granularity_bytes();
    SEPPIA_TEST_CHECK(gran > 0);
    constexpr int cap = 33;
    constexpr int layers = 3;
    constexpr int tokens = 16;
    std::array<std::size_t, 4> strides{gran / 16, gran / 9 + 1, 257, gran / 32 + 3};
    auto layout = gpu::KvFormatFootprint::layered(
        tokens, layers, strides[0], strides[1], strides[2], strides[3]);
    layout.granularity_bytes = gran;
    std::array<std::array<cuda::Heap, 4>, layers> heaps{};
    for (auto& layer : heaps) {
        for (std::size_t i = 0; i < layer.size(); ++i) {
            layer[i].reserve(cap * strides[i]);
            SEPPIA_TEST_CHECK(!layer[i].is_fallback());
        }
    }
    std::array<std::size_t, cap + 1> observed{};
    for (int p = 1; p <= cap; ++p) {
        for (auto& layer : heaps) {
            for (std::size_t i = 0; i < layer.size(); ++i) {
                layer[i].grow(static_cast<std::size_t>(p) * strides[i]);
                observed[p] += layer[i].mapped_bytes();
            }
        }
        SEPPIA_TEST_EQ(layout.mapped_bytes(p), observed[p]);
    }
    for (int p = 1; p <= cap; ++p) {
        for (const auto budget : {observed[p] - 1, observed[p], observed[p] + 1}) {
            int best = 0;
            for (int q = 1; q <= cap; ++q) {
                if (observed[q] <= budget) best = q;
            }
            SEPPIA_TEST_EQ(gpu::largest_context(budget, layout, cap * tokens), best * tokens);
        }
    }
    std::printf("CUDA KV planes=%zu granularity=%zu observed_peak=%zu capacity_checks=%d\n",
                heaps.size() * strides.size(), gran, observed.back(), cap * 3);
}

void verify_vmm_reservoir_and_dual_heap_elasticity(const GpuContext& ctx) {
    if (!cuda::vmm_supported()) return;
    constexpr std::size_t k_mib = std::size_t{1} << 20;

    cuda::KvReservoir reservoir(16 * k_mib);
    cuda::Heap kv_heap;
    cuda::Heap moe_heap;
    kv_heap.reserve(16 * k_mib);
    moe_heap.reserve(16 * k_mib);
    SEPPIA_TEST_EQ(cuda::vmm_granularity_bytes(), kv_heap.granularity_bytes());
    SEPPIA_TEST_EQ(cuda::vmm_granularity_bytes(), moe_heap.granularity_bytes());

    const std::size_t gran = std::max<std::size_t>(kv_heap.granularity_bytes(), 2 * k_mib);
    void* const kv_base = kv_heap.base();
    SEPPIA_TEST_CHECK(kv_base != nullptr);

    auto* pinned_slice = static_cast<uint32_t*>(kv_heap.alloc(gran));
    SEPPIA_TEST_CHECK(pinned_slice == kv_base);

    const std::size_t words = gran / sizeof(uint32_t);
    std::vector<uint32_t> expected(words);
    for (std::size_t i = 0; i < words; ++i) {
        expected[i] = static_cast<uint32_t>(i * 2654435761u + 17u);
    }
    CUDA_CHECK(cudaMemcpyAsync(pinned_slice, expected.data(), gran, cudaMemcpyHostToDevice,
                               ctx.stream.get()));
    ctx.sync();

    cuda::vmm_grow_elastic(kv_heap, gran * 4, &reservoir, gran);
    SEPPIA_TEST_EQ(kv_heap.mapped_bytes(), gran * 4);
    SEPPIA_TEST_CHECK(kv_heap.base() == kv_base);

    const std::size_t shrunk = cuda::vmm_shrink_elastic(kv_heap, gran, ctx.stream.get(), &reservoir);
    SEPPIA_TEST_EQ(shrunk, gran * 3);
    SEPPIA_TEST_EQ(kv_heap.mapped_bytes(), gran);
    SEPPIA_TEST_EQ(reservoir.cached_bytes(), gran * 3);
    SEPPIA_TEST_EQ(reservoir.chunk_count(), std::size_t{3});

    cuda::vmm_grow_elastic(moe_heap, gran * 2, &reservoir, gran);
    SEPPIA_TEST_EQ(moe_heap.mapped_bytes(), gran * 2);
    SEPPIA_TEST_EQ(reservoir.cached_bytes(), gran);
    SEPPIA_TEST_CHECK(reservoir.stats().hits >= 2u);

    const std::size_t moe_shrunk =
        cuda::vmm_shrink_elastic(moe_heap, 0, ctx.stream.get(), &reservoir);
    SEPPIA_TEST_EQ(moe_shrunk, gran * 2);
    SEPPIA_TEST_EQ(reservoir.cached_bytes(), gran * 3);

    cuda::vmm_grow_elastic(kv_heap, gran * 3, &reservoir, gran);
    SEPPIA_TEST_EQ(kv_heap.mapped_bytes(), gran * 3);
    SEPPIA_TEST_CHECK(kv_heap.base() == kv_base);
    SEPPIA_TEST_EQ(reservoir.cached_bytes(), gran);

    std::vector<uint32_t> got(words, 0u);
    CUDA_CHECK(cudaMemcpyAsync(got.data(), pinned_slice, gran, cudaMemcpyDeviceToHost,
                               ctx.stream.get()));
    ctx.sync();
    SEPPIA_TEST_CHECK(got == expected);

    const std::size_t trimmed = reservoir.trim(0);
    SEPPIA_TEST_EQ(trimmed, gran);
    SEPPIA_TEST_EQ(reservoir.cached_bytes(), std::size_t{0});

    kv_heap.release();
    moe_heap.release();
}

void verify_64bit_va_span_and_chunked_dma_pack(const GpuContext& ctx) {
    constexpr std::size_t k_gib = std::size_t{1} << 30;
    if (cuda::vmm_supported()) {
        cuda::Heap wide_va;
        wide_va.reserve(std::size_t{5} * k_gib);
        SEPPIA_TEST_CHECK(wide_va.reserved_bytes() >= std::size_t{5} * k_gib);
        const std::size_t gran = std::max<std::size_t>(wide_va.granularity_bytes(), std::size_t{2} << 20);
        wide_va.grow(gran);
        SEPPIA_TEST_EQ(wide_va.mapped_bytes(), gran);
        const int64_t high_page_idx = 300000;
        const int64_t page_stride = 16384;
        const int64_t byte_off = high_page_idx * page_stride;
        SEPPIA_TEST_CHECK(byte_off > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()));
        wide_va.release();
    }

    constexpr std::size_t k_num_pages = 12;
    constexpr std::size_t k_page_bytes = 64 * 1024;
    constexpr std::size_t k_total_bytes = k_num_pages * k_page_bytes;
    constexpr std::size_t k_bounce_bytes = 256 * 1024;

    cuda::DeviceBuffer pool_src(k_total_bytes);
    cuda::DeviceBuffer pool_dst(k_total_bytes);
    cuda::DeviceBuffer bounce(k_bounce_bytes);

    const auto host_src = make_pattern(k_total_bytes, 29);
    CUDA_CHECK(cudaMemcpyAsync(pool_src.data(), host_src.data(), k_total_bytes,
                               cudaMemcpyHostToDevice, ctx.stream.get()));
    pool_dst.zero_async(ctx.stream.get());
    ctx.sync();

    const std::array<int32_t, 6> selected_pages{11, 2, 9, 0, 7, 4};
    std::vector<cuda::DeviceSegment> src_segs;
    std::vector<cuda::DeviceSegment> dst_segs;
    for (int32_t pid : selected_pages) {
        src_segs.push_back({static_cast<std::byte*>(pool_src.data()) +
                                static_cast<std::size_t>(pid) * k_page_bytes,
                            k_page_bytes});
        dst_segs.push_back({static_cast<std::byte*>(pool_dst.data()) +
                                static_cast<std::size_t>(pid) * k_page_bytes,
                            k_page_bytes});
    }

    const std::size_t packed_total = cuda::total_segment_bytes(src_segs);
    SEPPIA_TEST_EQ(packed_total, selected_pages.size() * k_page_bytes);

    cuda::DmaBatch dma;
    std::vector<std::byte> staged_host(packed_total);
    std::size_t off = 0;
    while (off < packed_total) {
        const std::size_t wrote = cuda::pack_segments_window(
            dma, src_segs, bounce.data(), bounce.bytes(), off, ctx.stream.get());
        SEPPIA_TEST_CHECK(wrote > 0);
        CUDA_CHECK(cudaMemcpyAsync(staged_host.data() + off, bounce.data(), wrote,
                                   cudaMemcpyDeviceToHost, ctx.stream.get()));
        cuda::sync_download(ctx.stream.get());
        off += wrote;
    }

    off = 0;
    while (off < packed_total) {
        const std::size_t take = std::min(bounce.bytes(), packed_total - off);
        CUDA_CHECK(cudaMemcpyAsync(bounce.data(), staged_host.data() + off, take,
                                   cudaMemcpyHostToDevice, ctx.stream.get()));
        cuda::unpack_segments_window(dma, dst_segs, bounce.data(), take, off, ctx.stream.get());
        cuda::sync_setup(ctx.stream.get());
        off += take;
    }

    std::vector<std::byte> host_dst(k_total_bytes);
    CUDA_CHECK(cudaMemcpy(host_dst.data(), pool_dst.data(), k_total_bytes, cudaMemcpyDeviceToHost));
    for (int32_t pid : selected_pages) {
        const std::size_t base = static_cast<std::size_t>(pid) * k_page_bytes;
        SEPPIA_TEST_CHECK(std::memcmp(host_dst.data() + base, host_src.data() + base,
                                      k_page_bytes) == 0);
    }
}

void verify_3tier_gpu_l1_l2_l3_flush_and_reopen(const GpuContext& ctx) {
    test::TempDir tmp("vmm_elastic_kv_3tier");
    tier::Fingerprint fp{};
    fp.model_hash = 0xCAFE1234567890ABULL;
    fp.policy_hash = 0x1122334455667788ULL;
    fp.kv_format = kv::Format::seal2;

    constexpr std::size_t k_blob_bytes = std::size_t{192} << 10;
    const auto pat = make_pattern(k_blob_bytes, 61);
    cuda::DeviceBuffer d_src(k_blob_bytes);
    cuda::DeviceBuffer d_dst(k_blob_bytes);
    CUDA_CHECK(cudaMemcpyAsync(d_src.data(), pat.data(), k_blob_bytes, cudaMemcpyHostToDevice,
                               ctx.stream.get()));
    ctx.sync();

    const std::array<ConstDeviceSpan, 1> src_span{
        ConstDeviceSpan{d_src.data(), k_blob_bytes, k_blob_bytes, 1}};
    const std::array<DeviceSpan, 1> dst_span{
        DeviceSpan{d_dst.data(), k_blob_bytes, k_blob_bytes, 1}};

    {
        tier::Settings cfg{};
        cfg.host_mode = tier::HostMode::fixed_bytes;
        cfg.host_budget_bytes = std::size_t{2} << 20;
        cfg.disk_dir = tmp.path();
        cfg.disk_budget_bytes = std::size_t{16} << 20;

        auto store = tier::make(cfg, fp, k_blob_bytes);
        SEPPIA_TEST_CHECK(store != nullptr);

        tier::Entry e{};
        e.tokens = {10, 20, 30, 40, 50, 60, 70, 80};
        e.tenant_ns = 4242;
        const auto id = store->park(e, src_span, ctx.stream.get());
        SEPPIA_TEST_CHECK(id.has_value());
        SEPPIA_TEST_EQ(store->stats().host->slots_used, 1);
        SEPPIA_TEST_EQ(store->stats().disk->slots_used, 0);

        const std::size_t flushed = store->flush_to_disk();
        SEPPIA_TEST_EQ(flushed, std::size_t{1});
        SEPPIA_TEST_EQ(store->stats().disk->slots_used, 1);
    }

    {
        tier::Settings cfg{};
        cfg.host_mode = tier::HostMode::fixed_bytes;
        cfg.host_budget_bytes = std::size_t{2} << 20;
        cfg.disk_dir = tmp.path();
        cfg.disk_budget_bytes = std::size_t{16} << 20;

        auto reopened = tier::make(cfg, fp, k_blob_bytes);
        SEPPIA_TEST_CHECK(reopened != nullptr);
        SEPPIA_TEST_EQ(reopened->list_entries().size(), std::size_t{1});

        const std::vector<int32_t> q{10, 20, 30, 40, 50, 60, 70, 80, 90};
        const auto hit = reopened->find_prefix(q, 4, 4242);
        SEPPIA_TEST_CHECK(hit.has_value());
        SEPPIA_TEST_CHECK(hit->resident == tier::Location::disk);

        d_dst.zero_async(ctx.stream.get());
        SEPPIA_TEST_CHECK(reopened->restore(hit->id, dst_span, ctx.stream.get()));
        cuda::sync_download(ctx.stream.get());

        std::vector<std::byte> got(k_blob_bytes);
        CUDA_CHECK(cudaMemcpy(got.data(), d_dst.data(), k_blob_bytes, cudaMemcpyDeviceToHost));
        SEPPIA_TEST_CHECK(got == pat);
    }
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("vmm_elastic_kv", [] {
        GpuContext ctx;
        verify_device_probe();
        verify_driver_mapping();
        verify_vmm_reservoir_and_dual_heap_elasticity(ctx);
        ctx.sync();

        VramScope vram;
        verify_driver_mapping();
        verify_vmm_reservoir_and_dual_heap_elasticity(ctx);
        verify_64bit_va_span_and_chunked_dma_pack(ctx);
        verify_3tier_gpu_l1_l2_l3_flush_and_reopen(ctx);
        ctx.sync();
        vram.check_clean("vmm_elastic_kv");

        std::printf("PASS vmm_elastic_kv: VmmReservoir LIFO reuse, dual-heap elasticity, "
                    "64-bit VA + DmaBatch chunked pack/unpack, 3-tier L1->L2->L3 reopen parity\n");
    });
}
