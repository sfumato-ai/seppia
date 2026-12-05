#include "l0_common.h"

#include "kernels/moe/cache.h"

#include <cstddef>
#include <cstdint>
#include <set>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace cache = seppia::kernels::moe::cache;
namespace moe = seppia::kernels::moe;

namespace {

constexpr int k_experts = 16;
constexpr int k_slots = 4;
constexpr std::size_t k_stride = 4096 + 48;
constexpr std::size_t k_factor_stride = sizeof(float);

uint8_t pattern(int expert, std::size_t b) noexcept {
    return static_cast<uint8_t>((expert * 37 + static_cast<int>(b % 251)) & 0xff);
}

struct Fixture {
    GpuContext ctx;
    cuda::MappedHost host_w;
    cuda::MappedHost host_f;
    cuda::DeviceBuffer pool_w;
    cuda::DeviceBuffer pool_f;
    cuda::DeviceBuffer table_mem;
    cache::Table t{};

    Fixture() {
        auto w = cuda::try_map(k_experts * k_stride);
        auto f = cuda::try_map(k_experts * k_factor_stride);
        SEPPIA_TEST_CHECK(w.has_value() && f.has_value());
        host_w = std::move(*w);
        host_f = std::move(*f);
        auto* hw = static_cast<uint8_t*>(host_w.data());
        auto* hf = static_cast<float*>(host_f.data());
        for (int e = 0; e < k_experts; ++e) {
            for (std::size_t b = 0; b < k_stride; ++b) hw[e * k_stride + b] = pattern(e, b);
            hf[e] = static_cast<float>(e) + 0.5f;
        }
        pool_w = cuda::DeviceBuffer(k_slots * k_stride);
        pool_f = cuda::DeviceBuffer(k_slots * 16);
        table_mem = cuda::DeviceBuffer(cache::bytes(k_experts, k_slots));
        t = cache::bind(table_mem.data(), k_experts, k_slots);
        t.planes[0] = cache::Plane{static_cast<const std::byte*>(host_w.device_ptr()),
                                   static_cast<std::byte*>(pool_w.data()), k_stride};
        t.planes[1] = cache::Plane{static_cast<const std::byte*>(host_f.device_ptr()),
                                   static_cast<std::byte*>(pool_f.data()), k_factor_stride};
        t.plane_count = 2;
        cache::seed(t, ctx.stream.get());
        ctx.sync();
    }

    std::vector<int32_t> remap(const std::vector<int32_t>& idx) {
        DeviceArray<int32_t> d_idx(idx);
        DeviceArray<int32_t> d_out(idx.size());
        cache::remap(t, d_idx.get(), static_cast<int>(idx.size()), d_out.get(), ctx.stream.get());
        cache::fill(t, ctx.facts.sms, ctx.stream.get());
        ctx.sync();
        return d_out.download();
    }

    std::vector<int32_t> expert_slot() const {
        std::vector<int32_t> out(k_experts);
        CUDA_CHECK(cudaMemcpy(out.data(), t.expert_slot, out.size() * sizeof(int32_t),
                              cudaMemcpyDeviceToHost));
        return out;
    }

    cache::Stats stats() const {
        cache::Stats s{};
        CUDA_CHECK(cudaMemcpy(&s, t.stats, sizeof(s), cudaMemcpyDeviceToHost));
        return s;
    }

    void expect_slot_holds(int slot, int expert) const {
        std::vector<uint8_t> w(k_stride);
        CUDA_CHECK(cudaMemcpy(w.data(), static_cast<const uint8_t*>(pool_w.data()) + slot * k_stride,
                              k_stride, cudaMemcpyDeviceToHost));
        for (std::size_t b = 0; b < k_stride; ++b) SEPPIA_TEST_CHECK(w[b] == pattern(expert, b));
        float f = 0.0f;
        CUDA_CHECK(cudaMemcpy(&f, static_cast<const std::byte*>(pool_f.data()) + slot * k_factor_stride,
                              sizeof(f), cudaMemcpyDeviceToHost));
        SEPPIA_TEST_EQ(f, static_cast<float>(expert) + 0.5f);
    }
};

void test_seed_and_hits(Fixture& fx) {
    for (int s = 0; s < k_slots; ++s) fx.expect_slot_holds(s, s);
    const std::vector<int32_t> out = fx.remap({3, 0, 1, 3});
    SEPPIA_TEST_CHECK(out == (std::vector<int32_t>{3, 0, 1, 3}));
    const cache::Stats s = fx.stats();
    SEPPIA_TEST_EQ(s.hits, 3ULL);
    SEPPIA_TEST_EQ(s.misses, 0ULL);
}

void test_lru_eviction(Fixture& fx) {
    (void)fx.remap({1, 2, 3});
    const std::vector<int32_t> out = fx.remap({5});
    SEPPIA_TEST_EQ(out[0], 0);
    fx.expect_slot_holds(0, 5);
    const std::vector<int32_t> es = fx.expert_slot();
    SEPPIA_TEST_EQ(es[0], -1);
    SEPPIA_TEST_EQ(es[5], 0);
    const cache::Stats s = fx.stats();
    SEPPIA_TEST_EQ(s.hits, 6ULL);
    SEPPIA_TEST_EQ(s.misses, 1ULL);
}

void test_active_set_pinning(Fixture& fx) {
    const std::vector<int32_t> out = fx.remap({7, 1, 9, 1});
    SEPPIA_TEST_EQ(out[1], 1);
    SEPPIA_TEST_EQ(out[3], 1);
    SEPPIA_TEST_EQ(out[0], 2);
    SEPPIA_TEST_EQ(out[2], 3);
    fx.expect_slot_holds(1, 1);
    fx.expect_slot_holds(2, 7);
    fx.expect_slot_holds(3, 9);
    fx.expect_slot_holds(0, 5);
    const std::vector<int32_t> es = fx.expert_slot();
    SEPPIA_TEST_EQ(es[2], -1);
    SEPPIA_TEST_EQ(es[3], -1);
}

void test_multipass_tiles(Fixture& fx) {
    const std::vector<int> experts{1, 8, 9, 10, 11, 12};
    std::vector<moe::TileDesc> tiles;
    for (std::size_t i = 0; i < experts.size(); ++i) {
        const int e = experts[i];
        tiles.push_back(moe::TileDesc{e, static_cast<int32_t>(i) * 64, 32, 0});
        tiles.push_back(moe::TileDesc{e, static_cast<int32_t>(i) * 64 + 32, 32, 0});
    }
    const int n_tiles = static_cast<int>(tiles.size());
    DeviceArray<moe::TileDesc> d_tiles(tiles);
    DeviceArray<int32_t> d_n(std::vector<int32_t>{n_tiles});
    DeviceArray<moe::TileDesc> d_out(tiles.size());
    DeviceArray<int32_t> d_out_n(1);
    moe::RouteWork work{};
    work.tiles = d_tiles.get();
    work.tiles_n = d_n.get();

    const cache::Stats before = fx.stats();
    std::set<int32_t> seen;
    const int passes = 2;
    for (int pass = 0; pass < passes; ++pass) {
        cache::admit(fx.t, work, pass, d_out.get(), d_out_n.get(), fx.ctx.stream.get());
        cache::fill(fx.t, fx.ctx.facts.sms, fx.ctx.stream.get());
        fx.ctx.sync();
        const int got = d_out_n.download()[0];
        SEPPIA_TEST_EQ(got, pass == 0 ? 2 * k_slots : n_tiles - 2 * k_slots);
        const std::vector<moe::TileDesc> out = d_out.download();
        for (int i = 0; i < got; i += 2) {
            const int slot = out[static_cast<std::size_t>(i)].expert;
            SEPPIA_TEST_EQ(out[static_cast<std::size_t>(i + 1)].expert, slot);
            const int src = out[static_cast<std::size_t>(i)].pair_begin / 64;
            const int e = experts[static_cast<std::size_t>(src)];
            SEPPIA_TEST_CHECK(seen.insert(e).second);
            fx.expect_slot_holds(slot, e);
        }
    }
    SEPPIA_TEST_EQ(seen.size(), experts.size());
    const cache::Stats after = fx.stats();
    SEPPIA_TEST_EQ(after.hits - before.hits, 2ULL);
    SEPPIA_TEST_EQ(after.misses - before.misses, 4ULL);
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_moe_cache", [] {
        Fixture fx;
        test_seed_and_hits(fx);
        test_lru_eviction(fx);
        test_active_set_pinning(fx);
        test_multipass_tiles(fx);
    });
}
