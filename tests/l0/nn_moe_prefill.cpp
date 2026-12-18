#include "kernels/common/quant_blocks.cuh"
#include "l0_common.h"
#include "nn/moe.h"
#include "weights/repack_moe.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace moe = kernels::moe;
namespace cache = kernels::moe::cache;

void compare_prefill(GpuContext& gpu, bool packed, bool fast) {
    constexpr int tokens = 512;
    const int hidden = fast ? 256 : (packed ? 2048 : 512);
    const int inter = packed && !fast ? 512 : 256;
    const int experts = packed ? 256 : 128;
    const int slots = packed ? 64 : 24;
    const int blocks = hidden * inter / 256;
    const auto stream = gpu.stream.get();
    auto aux = cuda::OwnedStream::create(false);
    auto consumed = cuda::Event::create();
    auto ready = cuda::Event::create();
    const nn::MoE::Transfer pipeline{aux.get(), consumed, ready};

    Rng rng{171};
    std::vector<kernels::BlockIQ4_XS> up(experts * 2 * blocks);
    std::vector<kernels::BlockQ4_K> down(experts * blocks);
    for (auto& b : up) {
        b.d = f32_to_f16(0.00002f);
        b.scales_h = static_cast<uint16_t>(rng.next());
        for (auto& s : b.scales_l) s = static_cast<uint8_t>(rng.next());
        for (auto& q : b.qs) q = static_cast<uint8_t>(rng.next());
    }
    for (auto& b : down) {
        b.d = f32_to_f16(0.00008f);
        b.dmin = f32_to_f16(0.0005f);
        for (auto& s : b.scales) s = static_cast<uint8_t>(rng.next());
        for (auto& q : b.qs) q = static_cast<uint8_t>(rng.next());
    }
    if (packed) {
        weights::repack_moe_s8tc_host_inplace(up.data(), experts, 2 * inter, hidden,
                                               weights::ExpertFormat::iq4_xs);
        weights::repack_moe_s8tc_host_inplace(down.data(), experts, hidden, inter,
                                               weights::ExpertFormat::q4_k);
    }
    const int fetch = packed ? 8 : 0;
    DeviceArray<kernels::BlockIQ4_XS> all_up(up), cached_up((slots + fetch) * 2 * blocks);
    DeviceArray<kernels::BlockQ4_K> all_down(down), cached_down((slots + fetch) * blocks);
    auto host_up = cuda::try_map(all_up.bytes());
    auto host_down = cuda::try_map(all_down.bytes());
    SEPPIA_TEST_CHECK(host_up && host_down);
    std::memcpy(host_up->data(), up.data(), all_up.bytes());
    std::memcpy(host_down->data(), down.data(), all_down.bytes());
    cuda::DeviceBuffer table(cache::bytes(experts, slots, fetch));
    auto t = cache::bind(table.data(), experts, slots, fetch);
    t.planes[0] = {static_cast<const std::byte*>(host_up->device_ptr()),
                   reinterpret_cast<std::byte*>(cached_up.get()), all_up.bytes() / experts};
    t.planes[1] = {static_cast<const std::byte*>(host_down->device_ptr()),
                   reinterpret_cast<std::byte*>(cached_down.get()), all_down.bytes() / experts};
    t.plane_count = 2;
    cache::seed(t, stream);

    nn::MoE mod{};
    mod.facts = &gpu.facts;
    mod.paths = &gpu.paths;
    mod.shape = {hidden, inter, experts, 8, false};
    mod.experts.w13 = cached_up.get();
    mod.experts.w2 = cached_down.get();
    mod.experts.w13_format = weights::ExpertFormat::iq4_xs;
    mod.experts.w2_format = weights::ExpertFormat::q4_k;
    mod.experts.gate_up = weights::GateUpLayout::split;
    if (packed) {
        mod.experts.w13_layout = weights::ExpertLayout::s8tc_16x256;
        mod.experts.w2_layout = weights::ExpertLayout::s8tc_16x256;
    }

    std::vector<uint16_t> x(tokens * hidden);
    for (auto& v : x) v = f32_to_bf16(static_cast<float>(rng.uniform(-0.5, 0.5)));
    DeviceArray<uint16_t> in(x), out(x.size());
    DeviceArray<float> router(tokens * experts);
    const nn::Tensor<const __nv_bfloat16> input{reinterpret_cast<const __nv_bfloat16*>(in.get()),
                                              tokens, hidden};
    const nn::Tensor<__nv_bfloat16> output{reinterpret_cast<__nv_bfloat16*>(out.get()), tokens,
                                         hidden};
    auto run = [&](nn::Ctx& c, const nn::MoE::Transfer* pipe) {
        mod.prefill(c, input, router.get(), output, {}, &t, RouterScore::softmax, nullptr, pipe);
    };
    auto routed = [&](nn::Ctx& c) {
        auto scope = c.scope();
        auto wts = c.alloc<float>(tokens, mod.shape.top_k);
        auto down_buf = c.alloc<__nv_bfloat16>(tokens * mod.shape.top_k, hidden);
        mod.prefill_routed(c, input, router.get(), down_buf, wts, {}, &t, RouterScore::softmax,
                           nullptr, &pipeline);
        if (!c.is_measuring()) {
            moe::combine(reinterpret_cast<const uint16_t*>(down_buf.data), wts.data, tokens,
                         out.get(), c.stream, mod.shape);
        }
    };
    auto serial = nn::Ctx::measure();
    auto parallel = nn::Ctx::measure();
    run(serial, nullptr);
    run(parallel, &pipeline);
    SEPPIA_TEST_CHECK(parallel.peak_bytes > serial.peak_bytes);
    auto split = nn::Ctx::measure();
    routed(split);
    SEPPIA_TEST_EQ(split.peak_bytes, parallel.peak_bytes);
    auto small = [&](const nn::MoE::Transfer* pipe) {
        auto measure = nn::Ctx::measure();
        mod.prefill(measure, {input.data, tokens - 1, hidden}, router.get(),
                    {output.data, tokens - 1, hidden}, {}, &t, RouterScore::softmax, nullptr, pipe);
        return measure.peak_bytes;
    };
    SEPPIA_TEST_EQ(small(&pipeline), small(nullptr));
    cuda::DeviceBuffer arena(parallel.peak_bytes);
    auto resident = mod;
    resident.experts.w13 = all_up.get();
    resident.experts.w2 = all_down.get();
    auto compute = [&](const nn::MoE::Transfer* pipe) {
        const auto bytes = pipe ? parallel.peak_bytes : serial.peak_bytes;
        auto c = nn::Ctx::over(arena.data(), bytes, stream);
        for (int i = 0; i < (fast ? 1 : 3); ++i) {
            CUDA_CHECK(cudaMemsetAsync(arena.data(), 0xff, bytes, stream));
            out.poison_nan(stream);
            run(c, pipe);
        }
        gpu.sync();
        return out.download();
    };
    for (int active :
         {slots, slots + 1, slots + 31, slots + 32, slots + 33, slots + 65, experts, -1}) {
        if (fast && active != slots + 65) continue;
        const int start = active < 0 ? slots : 0;
        const int span = active < 0 ? experts - slots : active;
        std::vector<float> scores(tokens * experts, -20.0f);
        for (int i = 0; i < tokens; ++i) {
            for (int j = 0; j < 8; ++j) {
                const int expert = start + (i + j) % span;
                scores[i * experts + expert] = 0.1f * static_cast<float>(j);
            }
        }
        router.upload(scores);
        auto c = nn::Ctx::over(arena.data(), arena.bytes(), stream);
        out.poison_nan(stream);
        resident.prefill(c, input, router.get(), output, {}, nullptr, RouterScore::softmax);
        gpu.sync();
        const auto ref = out.download();
        SEPPIA_TEST_CHECK(std::all_of(ref.begin(), ref.end(), [](uint16_t v) {
            return std::isfinite(bf16_to_f32(v));
        }));
        SEPPIA_TEST_CHECK(std::any_of(ref.begin(), ref.end(), [](uint16_t v) { return v != 0; }));
        SEPPIA_TEST_CHECK(ref == compute(nullptr));
        SEPPIA_TEST_CHECK(ref == compute(&pipeline));
        out.poison_nan(stream);
        routed(c);
        gpu.sync();
        SEPPIA_TEST_CHECK(ref == out.download());
        if (packed && active == experts) {
            cuda::Graph graph;
            for (int live : {slots, slots - 33, slots}) {
                cache::resize(t, live, stream);
                auto captured = nn::Ctx::over(arena.data(), arena.bytes(), stream);
                if (!graph.is_ready() || live < slots) {
                    graph.reset();
                    graph.capture(stream, [&] { run(captured, &pipeline); });
                    graph.instantiate(stream);
                }
                out.poison_nan(stream);
                graph.launch(stream);
                gpu.sync();
                SEPPIA_TEST_CHECK(ref == out.download());
            }
        }
    }
}

}

int main(int argc, char** argv) {
    bool fast = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") fast = true;
    }
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("nn_moe_prefill", [fast] {
        GpuContext gpu;
        compare_prefill(gpu, false, fast);
        compare_prefill(gpu, true, fast);
    });
}
