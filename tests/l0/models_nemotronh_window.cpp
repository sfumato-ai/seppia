#include "l0_common.h"
#include "models/nemotronh/window.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
using namespace seppia::models::nemotronh;
namespace cache = kernels::moe::cache;

constexpr int k_slots = 24;
using Strides = std::array<std::size_t, cache::k_max_planes>;
constexpr Strides k_small{1088, 32, 64, 576, 64, 32};
constexpr Strides k_large{4096 + 48, 48, 80, 2048, 80, 48};

constexpr std::size_t slab_bytes(const Strides& strides) {
    return std::accumulate(strides.begin(), strides.end(), std::size_t{0});
}

struct Layer {
    std::vector<std::byte> records;
    DeviceArray<std::byte> pool, staged;
    DeviceArray<int32_t> ids{k_slots}, routes{k_slots};
    DeviceArray<uint8_t> metadata{cache::bytes(k_experts, k_slots)};
    cache::Table table = cache::bind(metadata.get(), k_experts, k_slots);
    ExpertWindow window;
    std::array<int32_t, k_slots> requested{};

    Layer(const Strides& strides, int tag, cuda::PinnedHost& pinned, std::atomic_bool& failed)
        : records(k_experts * (slab_bytes(strides) + 16 * cache::k_max_planes)),
          pool(k_slots * slab_bytes(strides)), staged(k_experts * slab_bytes(strides)) {
        const auto* alias = static_cast<const std::byte*>(pinned.device_ptr());
        SEPPIA_TEST_CHECK(alias);
        std::size_t base = 0;
        for (int p = 0; p < cache::k_max_planes; ++p) {
            const auto stride = strides[p];
            table.planes[p] = {alias + k_window_header_bytes + base * k_experts,
                               pool.get() + base * k_slots, stride};
            for (int e = 0; e < k_experts; ++e) {
                const auto off = (base + 16 * p) * k_experts +
                                 (stride + 16) * (k_experts - 1 - e) + (e + p) % 16;
                auto* src = records.data() + off;
                for (std::size_t i = 0; i < stride; ++i) {
                    src[i] = static_cast<std::byte>((tag + 37 * e + 13 * p + i) & 255);
                }
                window.sources[p][e] = src;
            }
            base += stride;
        }
        table.plane_count = cache::k_max_planes;
        const auto size = k_window_header_bytes + staged.bytes();
        SEPPIA_TEST_THROWS(window.init(table, pinned.data(), size - 1, failed), std::runtime_error);
        auto invalid = table;
        invalid.planes[4].src += 16;
        SEPPIA_TEST_THROWS(window.init(invalid, pinned.data(), size, failed), std::runtime_error);
        const auto* saved = window.sources[5][127];
        window.sources[5][127] = nullptr;
        SEPPIA_TEST_THROWS(window.init(table, pinned.data(), size, failed), std::runtime_error);
        window.sources[5][127] = saved;
        window.init(table, pinned.data(), pinned.bytes(), failed);
    }

    void seed(Stream stream) {
        window.stage_all(stream);
        cache::seed(table, stream);
    }

    void prefill(Stream stream) {
        window.stage_all(stream);
        CUDA_CHECK(cudaMemcpyAsync(staged.get(), table.planes[0].src, staged.bytes(),
                                   cudaMemcpyDefault, stream));
    }

    void decode(Stream stream, int sms) {
        cache::remap(table, ids.get(), k_slots, routes.get(), stream);
        window.stage_misses(stream);
        cache::fill(table, sms, stream);
    }

    void request(int start, int unique) {
        for (int i = 0; i < k_slots; ++i) requested[i] = start + i % unique;
        ids.upload(requested);
    }

    void check_planes(const DeviceArray<std::byte>& data, std::span<const int32_t> experts) const {
        const auto bytes = data.download();
        std::size_t offset = 0;
        for (int p = 0; p < table.plane_count; ++p) {
            const auto stride = table.planes[p].stride_bytes;
            for (const int e : experts) {
                SEPPIA_TEST_CHECK(e >= 0 && e < k_experts);
                SEPPIA_TEST_CHECK(std::memcmp(bytes.data() + offset, window.sources[p][e], stride) == 0);
                offset += stride;
            }
        }
        SEPPIA_TEST_EQ(bytes.size(), offset);
    }

    void check_decoded(uint32_t jobs) const {
        std::array<int32_t, k_slots> owners{};
        CUDA_CHECK(cudaMemcpy(owners.data(), table.slot_expert, sizeof(owners), cudaMemcpyDeviceToHost));
        uint32_t actual = 0;
        CUDA_CHECK(cudaMemcpy(&actual, table.job_count(), sizeof(actual), cudaMemcpyDeviceToHost));
        SEPPIA_TEST_EQ(actual, jobs);
        const auto mapped = routes.download();
        for (int i = 0; i < k_slots; ++i) {
            SEPPIA_TEST_CHECK(mapped[i] >= 0 && mapped[i] < k_slots);
            SEPPIA_TEST_EQ(owners[mapped[i]], requested[i]);
        }
        check_planes(pool, owners);
    }
};

void check_bad_jobs(Layer& layer, const GpuContext& ctx, std::atomic_bool& failed) {
    const auto& t = layer.table;
    const auto before = layer.pool.download();
    const auto reject = [&](uint32_t count, int32_t expert) {
        failed.store(false);
        CUDA_CHECK(cudaMemcpy(t.job_count(), &count, sizeof(count), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(t.job_expert, &expert, sizeof(expert), cudaMemcpyHostToDevice));
        layer.window.stage_misses(ctx.stream.get());
        cache::fill(t, ctx.facts.sms, ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_CHECK(failed.load());
        CUDA_CHECK(cudaMemcpy(&count, t.job_count(), sizeof(count), cudaMemcpyDeviceToHost));
        SEPPIA_TEST_EQ(count, 0u);
        SEPPIA_TEST_CHECK(layer.pool.download() == before);
    };
    reject(k_slots + 1, 0);
    reject(1, -1);
    reject(1, k_experts);
}

void run_window(const GpuContext& ctx) {
    auto pinned = cuda::try_pin(k_window_header_bytes + k_experts * slab_bytes(k_large));
    SEPPIA_TEST_CHECK(pinned.has_value());
    std::atomic_bool failed{false};
    Layer a(k_small, 7, *pinned, failed);
    Layer b(k_large, 149, *pinned, failed);
    const auto stream = ctx.stream.get();
    a.seed(stream);
    b.seed(stream);
    ctx.sync();

    cuda::Graph decode;
    decode.capture(stream, [&] {
        a.decode(stream, ctx.facts.sms);
        b.decode(stream, ctx.facts.sms);
    });
    decode.instantiate(stream);
    const auto replay = [&](int first, int second, int unique, uint32_t misses) {
        a.request(first, unique);
        b.request(second, unique);
        decode.launch(stream);
        ctx.sync();
        SEPPIA_TEST_CHECK(!failed.load());
        a.check_decoded(misses);
        b.check_decoded(misses);
    };
    replay(0, 0, 24, 0);
    replay(24, 48, 24, 24);
    replay(46, 70, 4, 2);
    std::memset(pinned->data() + k_window_header_bytes, 0xcc, b.staged.bytes());
    replay(46, 70, 4, 0);
    const auto* data = pinned->data() + k_window_header_bytes;
    SEPPIA_TEST_CHECK(std::all_of(data, data + b.staged.bytes(),
                                 [](std::byte x) { return x == std::byte{0xcc}; }));
    replay(104, 96, 24, 24);

    cuda::Graph prefill;
    prefill.capture(stream, [&] {
        a.prefill(stream);
        b.prefill(stream);
    });
    prefill.instantiate(stream);
    prefill.launch(stream);
    ctx.sync();
    std::array<int32_t, k_experts> all{};
    std::iota(all.begin(), all.end(), 0);
    a.check_planes(a.staged, all);
    b.check_planes(b.staged, all);
    replay(104, 96, 24, 0);
    check_bad_jobs(a, ctx, failed);
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("models_nemotronh_window", [] {
        GpuContext ctx;
        run_window(ctx);
        VramScope vram;
        run_window(ctx);
        vram.check_clean("models_nemotronh_window");
    });
}
