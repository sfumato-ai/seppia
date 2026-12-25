#include "engine/plan.h"
#include "pool_case.h"
#include "plan_fixtures.h"
#include "gpu/layout.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <numeric>

namespace {

using namespace seppia;

constexpr int k_pages = 65;
using Sizes = std::array<std::size_t, k_pages + 1>;

Sizes map_separate_buffers(std::size_t layers, std::size_t granularity,
                           const std::array<std::size_t, 4>& strides, std::size_t fixed) {
    Sizes result{};
    result.fill(fixed);
    const auto unit = std::max(std::size_t{1}, granularity);
    for (std::size_t layer = 0; layer < layers; ++layer) {
        for (const auto stride : strides) {
            std::size_t used = 0;
            std::size_t committed = 0;
            for (int p = 1; p <= k_pages; ++p) {
                used += stride;
                if (committed < used) {
                    const auto missing = used - committed;
                    const auto blocks = (missing + unit - 1) / unit;
                    committed += blocks * unit;
                }
                result[p] += committed;
            }
        }
    }
    return result;
}

void test_physical_page_boundaries() {
    std::size_t trials = 0;
    std::size_t plateaus = 0;
    std::size_t alignment_gaps = 0;
    for (const std::size_t gran : {0u, 1u, 7u, 64u, 255u, 256u, 65536u, 2097152u, 16777216u}) {
        for (const std::size_t layers : {1u, 2u, 7u, 40u}) {
            for (const std::size_t stride : {1u, 31u, 256u, 257u, 3072u, 65535u, 2097152u}) {
                for (const auto mask : {1u, 3u, 7u, 11u, 15u}) {
                    const std::array<std::size_t, 4> strides{
                        stride, mask & 2 ? stride + 1 : 0, mask & 4 ? stride / 3 + 1 : 0,
                        mask & 8 ? stride + 19 : 0};
                    const auto fixed = 13 * layers + mask;
                    const auto sizes = map_separate_buffers(layers, gran, strides, fixed);
                    for (int page_tokens : {1, 3, 16, 64}) {
                        auto layout = gpu::KvFormatFootprint::layered(
                            page_tokens, layers, strides[0], strides[1], strides[2], strides[3]);
                        layout.fixed_bytes = fixed;
                        layout.granularity_bytes = gran;
                        const auto logical = layers *
                            std::accumulate(strides.begin(), strides.end(), std::size_t{0});
                        SEPPIA_TEST_EQ(layout.bytes_per_page(), logical);
                        for (int pages = 0; pages <= k_pages; ++pages) {
                            const auto bytes = sizes[pages];
                            SEPPIA_TEST_EQ(layout.mapped_bytes(pages), bytes);
                            if (pages && bytes == sizes[pages - 1]) ++plateaus;
                            if (bytes > fixed + static_cast<std::size_t>(pages) * logical) {
                                ++alignment_gaps;
                            }
                            for (const auto budget : {bytes - 1, bytes, bytes + 1}) {
                                int feasible = 0;
                                for (int p = 1; p <= k_pages; ++p) {
                                    if (sizes[p] <= budget) feasible = p;
                                }
                                const int cap = k_pages * page_tokens - page_tokens / 2;
                                const int cap_pages = 1 + (cap - 1) / page_tokens;
                                const int fitted_pages = layout.fitting_pages(budget, cap_pages);
                                const int fitted_tokens =
                                    fitted_pages == cap_pages ? cap : fitted_pages * page_tokens;
                                SEPPIA_TEST_EQ(layout.fitting_pages(budget, k_pages), feasible);
                                SEPPIA_TEST_EQ(fitted_tokens,
                                               std::min(cap, feasible * page_tokens));
                                ++trials;
                            }
                        }
                    }
                }
            }
        }
    }
    SEPPIA_TEST_EQ(trials, 997920u);
    SEPPIA_TEST_CHECK(plateaus > 0 && alignment_gaps > 0);
    std::printf("KV mapping trials=%zu plateaus=%zu alignment_gaps=%zu\n", trials, plateaus,
                alignment_gaps);
}

void test_growth_and_pool_boundaries() {
    using namespace test_fixtures;
    const auto host = make_host(64, 48, false);
    auto dev = make_device(0, 96, 95000, 12, 0, 188, 1792);
    gpu::ModelFootprint fp{};
    constexpr std::size_t weights = k_gib + 503;
    constexpr std::size_t reserve = 149;
    constexpr std::size_t checkpt = 911;
    fp.static_dense_bytes = weights;
    gpu::PlanRequest req{};
    req.is_kv_format_explicit = true;
    req.kv_host_mode = tier::HostMode::disabled;
    req.vram_reserve_bytes = 0;
    req.kv_pool_floor_tokens = 1;
    auto& layout = fp.kv_by_format[static_cast<std::size_t>(req.kv_format)];
    std::size_t admitted = 0;
    std::size_t declined = 0;
    std::size_t pools = 0;
    for (const auto gran : {0u, 256u, 65536u, 2097152u, 16777216u}) {
        dev.vmm_granularity_bytes = gran;
        for (const std::size_t layers : {1u, 3u, 40u}) {
            for (const auto& strides : {std::array<std::size_t, 4>{127, 17, 0, 0},
                                        std::array<std::size_t, 4>{65535, 32768, 128, 4097},
                                        std::array<std::size_t, 4>{196609, 131071, 4095, 0}}) {
                layout = gpu::KvFormatFootprint::layered(
                    16, layers, strides[0], strides[1], strides[2], strides[3]);
                const auto logical = layers *
                    std::accumulate(strides.begin(), strides.end(), std::size_t{0});
                for (auto backing : {gpu::KvBacking::vmm, gpu::KvBacking::vmm_when_growing}) {
                    fp.kv_backing = backing;
                    for (bool grow : {false, true}) {
                        req.kv_grow = grow;
                        const auto physical = grow || backing == gpu::KvBacking::vmm ? gran : 0u;
                        const auto sizes = map_separate_buffers(layers, physical, strides, 0);
                        for (const int p : {1, 2, 3, 5, 8, 15, 16, 17, 32, 63, 64, 65}) {
                            for (const auto budget : {sizes[p] - 1, sizes[p], sizes[p] + 1}) {
                                dev.cuda_free_bytes = weights + budget;
                                for (const auto mode : {gpu::CtxMode::fixed, gpu::CtxMode::auto_fit}) {
                                    req.ctx = {mode, mode == gpu::CtxMode::fixed ? p * 16 : k_pages * 16};
                                    int expected = mode == gpu::CtxMode::fixed ? p : k_pages;
                                    if (mode == gpu::CtxMode::auto_fit) {
                                        while (expected && sizes[expected] > budget) --expected;
                                    }
                                    const auto mp = gpu::plan_memory(std::span(&dev, 1), host, fp, req);
                                    const bool fits = expected && sizes[expected] <= budget;
                                    if (mp.is_feasible != fits) {
                                        std::fprintf(stderr,
                                            "g=%u n=%zu stride=%zu grow=%d p=%d budget=%zu want=%d fits=%d reason=%s\n",
                                            gran, layers, logical, grow, p, budget, expected, fits,
                                            mp.reject_reason.c_str());
                                    }
                                    SEPPIA_TEST_EQ(mp.is_feasible, fits);
                                    if (!fits) {
                                        SEPPIA_TEST_CHECK(!mp.reject_reason.empty());
                                        ++declined;
                                        continue;
                                    }
                                    ++admitted;
                                    SEPPIA_TEST_EQ(mp.fitted_ctx_tokens, expected * 16);
                                    SEPPIA_TEST_EQ(mp.kv_reserved_pages, expected);
                                    SEPPIA_TEST_EQ(mp.kv_layout.granularity_bytes, physical);
                                    SEPPIA_TEST_EQ(mp.cards[0].kv_reserved_bytes, sizes[expected]);
                                    const int init = mp.kv_initial_mapped_pages;
                                    SEPPIA_TEST_CHECK(init > 0 && init <= expected);
                                    SEPPIA_TEST_EQ(mp.cards[0].kv_initial_mapped_bytes, sizes[init]);
                                    testing::PoolCase in{};
                                    in.spec.page_tokens = 16;
                                    in.spec.max_slots = 1;
                                    in.spec.max_kv_pages = expected;
                                    in.spec.kv_page_bytes = logical;
                                    in.spec.checkpoint_slots = 1;
                                    in.spec.checkpoint_bytes = checkpt;
                                    in.target_ctx_tokens = expected * 16;
                                    in.vram_reserve_bytes = reserve;
                                    in.requested_max_batch_slots = 1;
                                    in.kv_grow = grow;
                                    in.kv_initial_mapped_pages = init;
                                    in.kv_layout = mp.kv_layout;
                                    const auto increase = sizes[expected] - sizes[init];
                                    for (const auto lend : {std::size_t{0}, increase / 2, increase}) {
                                        in.returned_at_growth = lend;
                                        const auto exact = reserve + sizes[expected] - lend + checkpt;
                                        for (const auto avail : {exact - 1, exact, exact + 1}) {
                                            in.free_vram_bytes = avail;
                                            const auto pool = testing::resolve(in);
                                            SEPPIA_TEST_EQ(pool.initial_kv_pages, init);
                                            SEPPIA_TEST_EQ(pool.reserved_kv_pages, expected);
                                            SEPPIA_TEST_EQ(pool.checkpoint_slots, avail < exact ? 0 : 1);
                                            ++pools;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    SEPPIA_TEST_EQ(admitted + declined, 12960u);
    SEPPIA_TEST_EQ(pools, admitted * 9);
    SEPPIA_TEST_CHECK(admitted && declined);
    std::printf("KV admission=%zu rejection=%zu pool boundaries=%zu\n", admitted, declined, pools);
}

void test_address_space_limits() {
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    constexpr auto max_pages = std::numeric_limits<int>::max();
    gpu::KvFormatFootprint single{1, max};
    SEPPIA_TEST_EQ(single.fitting_pages(max, max_pages), 1);
    SEPPIA_TEST_EQ(single.fitting_pages(max - 1, max_pages), 0);
    SEPPIA_TEST_CHECK(!single.extent(2, 1));
    SEPPIA_TEST_CHECK(!single.extent(-1, 1));
    for (const auto gran : {2u, 64u, 65536u, 2097152u}) {
        single.granularity_bytes = gran;
        SEPPIA_TEST_EQ(single.fitting_pages(max, max_pages), 0);
        SEPPIA_TEST_CHECK(!single.extent(1, gran));
    }
    auto double_plane = gpu::KvFormatFootprint::layered(16, 2, max / 2, 0);
    SEPPIA_TEST_EQ(double_plane.mapped_bytes(1), max - 1);
    double_plane.fixed_bytes = 1;
    SEPPIA_TEST_EQ(double_plane.fitting_pages(max, max_pages), 1);
    SEPPIA_TEST_CHECK(!double_plane.extent(1, 2));
    double_plane.values.stride_bytes = 1;
    SEPPIA_TEST_EQ(double_plane.fitting_pages(max, max_pages), 0);
    double_plane.keys.copies = 0;
    SEPPIA_TEST_CHECK(!double_plane.extent(1, 1));
    const gpu::KvFormatFootprint tiny{1, 1};
    SEPPIA_TEST_EQ(tiny.fitting_pages(max, max_pages), max_pages);
    SEPPIA_TEST_EQ(tiny.fitting_pages(max, -1), 0);
    const gpu::KvFormatFootprint wide{max_pages, 1};
    SEPPIA_TEST_EQ(wide.fitting_pages(1, 1), 1);
    SEPPIA_TEST_EQ(wide.fitting_pages(0, 1), 0);
}

}  // namespace

int main() {
    return seppia::test::run("gpu_kv_mapping", [] {
        test_physical_page_boundaries();
        test_growth_and_pool_boundaries();
        test_address_space_limits();
    });
}
