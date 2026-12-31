#include "core/os.h"
#include "cuda/buffer.h"
#include "cuda/check.h"
#include "cuda/heap.h"
#include "cuda/probe.h"
#include "l0_harness.h"
#include "mem/admission.h"
#include "moe/cache.h"
#include "moe/spill.h"
#include "test_support.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <span>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;

void test_heap_shrink_and_release_wddm_sync() {
    const std::size_t gran = cuda::vmm_granularity_bytes(0);
    SEPPIA_TEST_CHECK(gran > 0u);

    cuda::Heap heap;
    heap.reserve(4u * gran);

    const uint64_t s0 = cuda::detail::wddm_sync_count();
    heap.grow(3u * gran, gran, true, true);
    SEPPIA_TEST_EQ(cuda::detail::wddm_sync_count() - s0, uint64_t{1});
    SEPPIA_TEST_EQ(heap.mapped_bytes(), 3u * gran);

    const uint64_t s1 = cuda::detail::wddm_sync_count();
    heap.shrink(3u * gran);
    SEPPIA_TEST_EQ(cuda::detail::wddm_sync_count() - s1, uint64_t{0});

    const uint64_t s2 = cuda::detail::wddm_sync_count();
    heap.shrink(gran);
    SEPPIA_TEST_EQ(cuda::detail::wddm_sync_count() - s2, uint64_t{1});
    SEPPIA_TEST_EQ(heap.mapped_bytes(), gran);

    const uint64_t s3 = cuda::detail::wddm_sync_count();
    heap.shrink(0u, false);
    SEPPIA_TEST_EQ(cuda::detail::wddm_sync_count() - s3, uint64_t{0});
    SEPPIA_TEST_EQ(heap.mapped_bytes(), std::size_t{0});

    heap.grow(2u * gran, gran, true, true);
    const uint64_t s4 = cuda::detail::wddm_sync_count();
    static_assert(noexcept(heap.release()));
    heap.release();
    SEPPIA_TEST_EQ(cuda::detail::wddm_sync_count() - s4, uint64_t{0});
    std::printf("  [wddm-sync] Heap shrink/noop/release PASS\n");
}

void test_spill_create_and_fill_wddm_batching(GpuContext& ctx) {
    const std::size_t gran = cuda::vmm_granularity_bytes(0);
    SEPPIA_TEST_CHECK(gran > 0u);
    const Stream stream = ctx.stream.get();

    constexpr int k_layers = 2;
    constexpr int k_experts = 8;
    constexpr int k_vram_slots = 4;
    constexpr int k_initial_slots = 2;
    constexpr int k_top_k = 2;
    constexpr int k_hidden = 1024;
    constexpr int k_inter = 1024;
    const std::size_t w13_stride = static_cast<std::size_t>(2 * k_inter) * k_hidden * 2u;
    const std::size_t w2_stride = static_cast<std::size_t>(k_hidden) * k_inter * 2u;
    SEPPIA_TEST_CHECK(w13_stride >= gran && w2_stride >= gran);

    std::array<std::vector<std::byte>, k_layers> host_w13;
    std::array<std::vector<std::byte>, k_layers> host_w2;
    moe::SpillConfig scfg{};
    scfg.device_id = 0;
    scfg.max_decode_rows = 4;
    scfg.use_vmm = true;

    for (int l = 0; l < k_layers; ++l) {
        host_w13[static_cast<std::size_t>(l)].resize(w13_stride * k_experts);
        host_w2[static_cast<std::size_t>(l)].resize(w2_stride * k_experts);
        for (int e = 0; e < k_experts; ++e) {
            const uint8_t tag13 = static_cast<uint8_t>(0x30 + l * 16 + e);
            const uint8_t tag2 = static_cast<uint8_t>(0xA0 + l * 16 + e);
            std::memset(host_w13[static_cast<std::size_t>(l)].data() + e * w13_stride, tag13,
                        w13_stride);
            std::memset(host_w2[static_cast<std::size_t>(l)].data() + e * w2_stride, tag2,
                        w2_stride);
        }
        weights::Expert host_ex{};
        host_ex.w13 = host_w13[static_cast<std::size_t>(l)].data();
        host_ex.w2 = host_w2[static_cast<std::size_t>(l)].data();
        host_ex.w13_format = weights::QuantFormat::bf16;
        host_ex.w2_format = weights::QuantFormat::bf16;
        host_ex.gate_up = weights::GateUpLayout::interleaved;

        std::array<std::size_t, moe::k_spill_planes> strides{};
        strides[0] = w13_stride;
        strides[3] = w2_stride;
        scfg.layers.push_back(moe::SpillLayerSpec{
            .layer = l,
            .vram_slots = k_vram_slots,
            .plane_strides = strides,
            .host_experts = host_ex,
            .shape = weights::MoeShape{.hidden = k_hidden,
                                       .inter = k_inter,
                                       .experts = k_experts,
                                       .top_k = k_top_k},
            .initial_slots = k_initial_slots,
        });
    }

    const uint64_t before_create = cuda::detail::wddm_sync_count();
    auto spill = moe::Spill::create(scfg, ctx.facts, stream);
    const uint64_t create_syncs = cuda::detail::wddm_sync_count() - before_create;
    SEPPIA_TEST_CHECK(!spill->is_fallback_vmm());
    SEPPIA_TEST_EQ(create_syncs, uint64_t{1});
    cuda::sync_setup(stream);

    std::vector<std::byte> readback_w13(w13_stride * k_initial_slots);
    std::vector<std::byte> readback_w2(w2_stride * k_initial_slots);
    for (int l = 0; l < k_layers; ++l) {
        const weights::Expert view = spill->layer_gpu_view(l);
        CUDA_CHECK(cudaMemcpy(readback_w13.data(), view.w13, readback_w13.size(),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(readback_w2.data(), view.w2, readback_w2.size(),
                              cudaMemcpyDeviceToHost));
        SEPPIA_TEST_EQ(std::memcmp(readback_w13.data(),
                                   host_w13[static_cast<std::size_t>(l)].data(),
                                   readback_w13.size()),
                       0);
        SEPPIA_TEST_EQ(std::memcmp(readback_w2.data(),
                                   host_w2[static_cast<std::size_t>(l)].data(),
                                   readback_w2.size()),
                       0);
    }

    const uint64_t before_fill = cuda::detail::wddm_sync_count();
    spill->fill(stream);
    const uint64_t fill_syncs = cuda::detail::wddm_sync_count() - before_fill;
    SEPPIA_TEST_EQ(fill_syncs, uint64_t{1});
    SEPPIA_TEST_CHECK(spill->live_slots(0) > k_initial_slots);
    SEPPIA_TEST_CHECK(spill->live_slots(1) > k_initial_slots);

    const uint64_t before_noop_fill = cuda::detail::wddm_sync_count();
    spill->fill(stream);
    SEPPIA_TEST_EQ(cuda::detail::wddm_sync_count() - before_noop_fill, uint64_t{0});

    std::printf("  [wddm-sync] Spill create (1 sync + readback) & fill (1 sync + noop=0) PASS\n");
}

void test_cache_fill_and_rollback_wddm_batching(GpuContext& ctx) {
    const std::size_t gran = cuda::vmm_granularity_bytes(0);
    SEPPIA_TEST_CHECK(gran > 0u);
    const Stream stream = ctx.stream.get();

    constexpr int k_layers = 2;
    constexpr int k_experts = 8;
    constexpr int k_slots = 8;
    constexpr int k_fetch = 0;
    constexpr int k_floor = 2;
    const std::size_t stride_bytes = std::max<std::size_t>(gran, std::size_t{2} << 20);
    const std::size_t plane_host_bytes = stride_bytes * k_experts;

    std::vector<cuda::PinnedHost> pinned;
    pinned.reserve(static_cast<std::size_t>(k_layers * 2));
    for (int i = 0; i < k_layers * 2; ++i) {
        pinned.emplace_back(plane_host_bytes);
        std::memset(pinned.back().data(), static_cast<int>(0x41 + i), plane_host_bytes);
    }

    cuda::Heap meta_storage;
    moe::Cache cache{};
    std::array<weights::Expert, k_layers> ex{};
    std::array<kernels::moe::cache::Table, k_layers> tables{};

    for (int l = 0; l < k_layers; ++l) {
        ex[static_cast<std::size_t>(l)].w13 = pinned[static_cast<std::size_t>(l * 2)].device_ptr();
        ex[static_cast<std::size_t>(l)].w2 =
            pinned[static_cast<std::size_t>(l * 2 + 1)].device_ptr();
        ex[static_cast<std::size_t>(l)].w13_format = weights::QuantFormat::bf16;
        ex[static_cast<std::size_t>(l)].w2_format = weights::QuantFormat::bf16;
        const uint64_t s_add = cuda::detail::wddm_sync_count();
        const std::size_t added = cache.add_layer(l, k_experts, k_slots, k_fetch, k_floor, true,
                                                  ex[static_cast<std::size_t>(l)],
                                                  tables[static_cast<std::size_t>(l)], pinned,
                                                  meta_storage, stream);
        SEPPIA_TEST_CHECK(added > 0u);
        SEPPIA_TEST_EQ(cuda::detail::wddm_sync_count() - s_add, uint64_t{1});
    }
    SEPPIA_TEST_EQ(cache.planes.size(), std::size_t{4});
    cuda::sync_setup(stream);

    int bind_calls = 0;
    uint64_t syncs_before_pass1 = cuda::detail::wddm_sync_count();
    uint64_t syncs_before_rollback = 0;
    uint64_t pass1_grow_syncs = 0;
    uint64_t rollback_shrink_syncs = 0;
    bool rolled_back = false;

    auto on_bind = [&](bool direct, bool rollback) {
        ++bind_calls;
        if (direct && !rollback && !rolled_back) {
            pass1_grow_syncs = cuda::detail::wddm_sync_count() - syncs_before_pass1;
            rolled_back = true;
            syncs_before_rollback = cuda::detail::wddm_sync_count();
            throw mem::Exhausted({mem::ResourceKind::device, 0}, "injected direct rollback");
        }
        if (!direct && rollback) {
            rollback_shrink_syncs = cuda::detail::wddm_sync_count() - syncs_before_rollback;
        }
    };
    cache.fill(0, stream, on_bind, true);

    SEPPIA_TEST_CHECK(rolled_back);
    SEPPIA_TEST_CHECK(bind_calls >= 2);
    SEPPIA_TEST_EQ(pass1_grow_syncs, uint64_t{1});
    SEPPIA_TEST_EQ(rollback_shrink_syncs, uint64_t{1});

    const uint64_t before_noop = cuda::detail::wddm_sync_count();
    cache.fill(0, stream, {}, false);
    SEPPIA_TEST_EQ(cuda::detail::wddm_sync_count() - before_noop, uint64_t{0});

    std::printf(
        "  [wddm-sync] Cache fill grow (1 sync), rollback_direct (1 sync), noop (0 sync) PASS\n");
}

}  // namespace

int main() {
    seppia::os::set_env("SEPPIA_SIMULATE_WSL2", "1");
    if (!seppia::test::require_gpu()) return 77;
    return seppia::test::run("cuda_wddm_vmm_sync_contract", [] {
        SEPPIA_TEST_CHECK(seppia::os::is_wsl());
        SEPPIA_TEST_CHECK(seppia::cuda::detail::is_wddm_device(0));
        GpuContext ctx{};
        test_heap_shrink_and_release_wddm_sync();
        test_spill_create_and_fill_wddm_batching(ctx);
        test_cache_fill_and_rollback_wddm_batching(ctx);
    });
}
