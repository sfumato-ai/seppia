#include "l0_harness.h"

#include "kernels/moe/cache.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>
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

void test_split_fill_graph_replay(const GpuContext& ctx) {
    constexpr moe::Shape sh{512, 512, 24, 4, false};
    constexpr int m = 2;
    constexpr int pairs = m * sh.top_k;
    constexpr int capacity = 2 * pairs;
    const auto stream = ctx.stream.get();
    const auto aux = cuda::OwnedStream::create();
    auto up_ready = cuda::Event::create();
    auto down_ready = cuda::Event::create();
    Rng rng(74);
    const auto packed = [&](weights::QuantFormat fmt, int rows) {
        const auto spec = weights::format_spec(fmt);
        const std::size_t stride = sz(sh.hidden / spec.qk) * spec.block_bytes;
        const int count = rows * sh.experts;
        std::vector<uint8_t> data(sz(count) * stride);
        for (int row = 0; row < count; ++row) {
            fill_gguf_row(rng, gguf_storage_of(fmt), data.data() + sz(row) * stride,
                          sh.hidden, 0.03, GgufProfile::moe);
        }
        DeviceArray<uint8_t> device(data);
        moe::repack_s8tc_inplace(device.get(), sh.experts, rows, sh.hidden, fmt, stream);
        auto host = cuda::try_map(data.size());
        SEPPIA_TEST_CHECK(host.has_value());
        CUDA_CHECK(cudaMemcpyAsync(host->data(), device.get(), data.size(), cudaMemcpyDeviceToHost,
                                   stream));
        ctx.sync();
        return std::move(*host);
    };
    weights::Expert ex{};
    ex.w13_format = weights::QuantFormat::iq4_xs;
    ex.w2_format = weights::QuantFormat::q4_k;
    ex.w13_layout = ex.w2_layout = weights::ExpertLayout::s8tc_16x256;
    ex.gate_up = weights::GateUpLayout::split;
    auto up = packed(ex.w13_format, 2 * sh.inter);
    auto down = packed(ex.w2_format, sh.hidden);
    const auto up_stride = up.bytes() / sh.experts;
    const auto down_stride = down.bytes() / sh.experts;
    DeviceArray<uint16_t> x(to_bf16(randn_bf16(rng, sz(m, sh.hidden), 0.5)));
    DeviceArray<float> wts(std::vector<float>(pairs, 0.25f));
    DeviceArray<int32_t> ids(std::vector<int32_t>{8, 9, 10, 11, 12, 13, 14, 15});
    const moe::LaunchConfig policy{.cc = ctx.facts.cc(),
                                   .sms = ctx.facts.sms,
                                   .smem_block_optin_bytes = ctx.facts.smem_block_optin_bytes};
    struct Replay {
        DeviceArray<uint8_t> meta;
        DeviceArray<uint8_t> pool;
        DeviceArray<uint8_t> scratch;
        DeviceArray<int32_t> routes;
        cache::Table table;
        const float* out = nullptr;
        cuda::Graph graph;
    };
    Replay paths[2];
    for (auto& p : paths) {
        const bool split = &p == &paths[1];
        p.meta = DeviceArray<uint8_t>::zeroed(cache::bytes(sh.experts, pairs, pairs));
        p.pool = DeviceArray<uint8_t>::zeroed(capacity * (up_stride + down_stride));
        p.scratch = DeviceArray<uint8_t>(moe::s8tc_decode_scratch_bytes(m, sh));
        p.routes = DeviceArray<int32_t>(pairs);
        p.table = cache::bind(p.meta.get(), sh.experts, pairs, pairs);
        auto* dst = reinterpret_cast<std::byte*>(p.pool.get());
        p.table.planes[0] = {static_cast<const std::byte*>(up.device_ptr()), dst, up_stride};
        p.table.planes[1] = {static_cast<const std::byte*>(down.device_ptr()),
                             dst + capacity * up_stride, down_stride};
        p.table.plane_count = 2;
        cache::seed(p.table, stream);
        ex.w13 = p.table.planes[0].dst;
        ex.w2 = p.table.planes[1].dst;
        const moe::Workspace ws{p.scratch.get(), p.scratch.bytes(), nullptr, 0};
        const auto run = [&] {
            cache::remap(p.table, ids.get(), pairs, p.routes.get(), stream);
            if (split) {
                cache::fill_split(p.table, ctx.facts.sms, stream, aux.get(), up_ready.get(),
                                  down_ready.get());
            } else {
                cache::fill(p.table, ctx.facts.sms, stream);
            }
            p.out = moe::up_down_s8tc_slots(x.get(), m, p.routes.get(), wts.get(), ex, ws, policy,
                                             stream, sh, nullptr, nullptr, nullptr, nullptr,
                                             split ? down_ready.get() : nullptr);
        };
        run();
        ctx.sync();
        p.graph.capture(stream, run);
        p.graph.instantiate(stream);
    }
    const auto& a = paths[0];
    const auto& b = paths[1];
    SEPPIA_TEST_THROWS(
        cache::fill_split(b.table, ctx.facts.sms, stream, nullptr, up_ready.get(), down_ready.get()),
        std::runtime_error);
    SEPPIA_TEST_THROWS(
        cache::fill_split(b.table, ctx.facts.sms, stream, stream, up_ready.get(), down_ready.get()),
        std::runtime_error);
    SEPPIA_TEST_THROWS(
        cache::fill_split(b.table, ctx.facts.sms, stream, aux.get(), nullptr, down_ready.get()),
        std::runtime_error);
    SEPPIA_TEST_THROWS(
        cache::fill_split(b.table, ctx.facts.sms, stream, aux.get(), up_ready.get(), nullptr),
        std::runtime_error);
    SEPPIA_TEST_THROWS(
        cache::fill_split(b.table, ctx.facts.sms, stream, aux.get(), up_ready.get(), up_ready.get()),
        std::runtime_error);
    {
        cache::Table one_plane = b.table;
        one_plane.plane_count = 1;
        SEPPIA_TEST_THROWS(cache::fill_split(one_plane, ctx.facts.sms, stream, aux.get(),
                                             up_ready.get(), down_ready.get()),
                           std::runtime_error);
        cache::Table three_planes = b.table;
        three_planes.plane_count = 3;
        three_planes.planes[2] = b.table.planes[1];
        SEPPIA_TEST_THROWS(cache::fill_split(three_planes, ctx.facts.sms, stream, aux.get(),
                                             up_ready.get(), down_ready.get()),
                           std::runtime_error);
    }
    const auto check = [&] {
        ctx.sync();
        SEPPIA_TEST_CHECK(a.meta.download() == b.meta.download());
        SEPPIA_TEST_CHECK(a.pool.download() == b.pool.download());
        SEPPIA_TEST_CHECK(a.routes.download() == b.routes.download());
        const auto ref = download_vec<float>(a.out, sz(pairs, sh.hidden));
        const auto got = download_vec<float>(b.out, ref.size());
        SEPPIA_TEST_CHECK(std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0);
        SEPPIA_TEST_CHECK(std::all_of(got.begin(), got.end(), [](float v) { return std::isfinite(v); }));
        SEPPIA_TEST_CHECK(std::any_of(got.begin(), got.end(), [](float v) { return v != 0; }));
    };
    check();
    const auto replay = [&](int live, const std::vector<int32_t>& experts) {
        ids.upload(experts);
        for (auto& p : paths) {
            if (p.table.live_slots != live) cache::resize(p.table, live, stream);
            p.graph.launch(stream);
        }
        check();
    };
    replay(8, {8, 9, 10, 11, 12, 13, 14, 15});
    replay(8, {7, 1, 9, 1, 12, 3, 0, 14});
    replay(4, {16, 17, 18, 19, 20, 21, 22, 23});
    replay(0, {10, 11, 12, 13, 14, 15, 0, 1});
    replay(8, {8, 7, 6, 5, 4, 3, 2, 1});
}

void test_split_fill_event_reuse(const GpuContext& ctx) {
    constexpr moe::Shape sh{512, 512, 24, 4, false};
    constexpr int m = 2;
    constexpr int pairs = m * sh.top_k;
    constexpr int capacity = 2 * pairs;
    constexpr int layers = 2;
    constexpr int marker_elems = 1024;
    const auto stream = ctx.stream.get();
    const auto aux = cuda::OwnedStream::create();
    auto fork_event = cuda::Event::create();
    auto join_event = cuda::Event::create();
    Rng rng(131);
    const auto packed = [&](weights::QuantFormat fmt, int rows) {
        const auto spec = weights::format_spec(fmt);
        const std::size_t stride = sz(sh.hidden / spec.qk) * spec.block_bytes;
        const int count = rows * sh.experts;
        std::vector<uint8_t> data(sz(count) * stride);
        for (int row = 0; row < count; ++row) {
            fill_gguf_row(rng, gguf_storage_of(fmt), data.data() + sz(row) * stride, sh.hidden,
                          0.03, GgufProfile::moe);
        }
        DeviceArray<uint8_t> device(data);
        moe::repack_s8tc_inplace(device.get(), sh.experts, rows, sh.hidden, fmt, stream);
        auto host = cuda::try_map(data.size());
        SEPPIA_TEST_CHECK(host.has_value());
        CUDA_CHECK(cudaMemcpyAsync(host->data(), device.get(), data.size(), cudaMemcpyDeviceToHost,
                                   stream));
        ctx.sync();
        return std::move(*host);
    };
    weights::Expert base_ex{};
    base_ex.w13_format = weights::QuantFormat::iq4_xs;
    base_ex.w2_format = weights::QuantFormat::q4_k;
    base_ex.w13_layout = base_ex.w2_layout = weights::ExpertLayout::s8tc_16x256;
    base_ex.gate_up = weights::GateUpLayout::split;
    auto up = packed(base_ex.w13_format, 2 * sh.inter);
    auto down = packed(base_ex.w2_format, sh.hidden);
    const auto up_stride = up.bytes() / sh.experts;
    const auto down_stride = down.bytes() / sh.experts;
    DeviceArray<uint16_t> x(to_bf16(randn_bf16(rng, sz(m, sh.hidden), 0.5)));
    DeviceArray<float> wts(std::vector<float>(pairs, 0.25f));
    DeviceArray<int32_t> ids[layers]{
        DeviceArray<int32_t>(std::vector<int32_t>{8, 9, 10, 11, 12, 13, 14, 15}),
        DeviceArray<int32_t>(std::vector<int32_t>{16, 17, 18, 19, 20, 21, 22, 23}),
    };
    DeviceArray<uint32_t> marker_src[layers]{
        DeviceArray<uint32_t>(marker_elems),
        DeviceArray<uint32_t>(marker_elems),
    };
    const moe::LaunchConfig policy{.cc = ctx.facts.cc(),
                                   .sms = ctx.facts.sms,
                                   .smem_block_optin_bytes = ctx.facts.smem_block_optin_bytes};

    struct LayerState {
        DeviceArray<uint8_t> meta;
        DeviceArray<uint8_t> pool;
        DeviceArray<uint8_t> scratch;
        DeviceArray<int32_t> routes;
        DeviceArray<float> reduced_out;
        DeviceArray<uint32_t> aux_buf;
        DeviceArray<uint32_t> seen_buf;
        cache::Table table{};
        weights::Expert ex{};
        const float* slots_out = nullptr;
    };
    struct Path {
        LayerState layer[layers];
        cuda::Graph graph;
    };
    Path paths[2];
    for (int pi = 0; pi < 2; ++pi) {
        for (int li = 0; li < layers; ++li) {
            auto& ls = paths[pi].layer[li];
            ls.meta = DeviceArray<uint8_t>::zeroed(cache::bytes(sh.experts, pairs, pairs));
            ls.pool = DeviceArray<uint8_t>::zeroed(capacity * (up_stride + down_stride));
            ls.scratch = DeviceArray<uint8_t>(moe::s8tc_decode_scratch_bytes(m, sh));
            ls.routes = DeviceArray<int32_t>(pairs);
            ls.reduced_out = DeviceArray<float>(sz(m, sh.hidden));
            ls.aux_buf = DeviceArray<uint32_t>(marker_elems);
            ls.seen_buf = DeviceArray<uint32_t>(marker_elems);
            ls.table = cache::bind(ls.meta.get(), sh.experts, pairs, pairs);
            auto* dst = reinterpret_cast<std::byte*>(ls.pool.get());
            ls.table.planes[0] = {static_cast<const std::byte*>(up.device_ptr()), dst, up_stride};
            ls.table.planes[1] = {static_cast<const std::byte*>(down.device_ptr()),
                                  dst + capacity * up_stride, down_stride};
            ls.table.plane_count = 2;
            cache::seed(ls.table, stream);
            ls.ex = base_ex;
            ls.ex.w13 = ls.table.planes[0].dst;
            ls.ex.w2 = ls.table.planes[1].dst;
        }
    }

    auto emit_step = [&](Path& path, bool split, const DeviceArray<int32_t>* step_ids,
                         const DeviceArray<uint32_t>* step_markers) {
        for (int li = 0; li < layers; ++li) {
            auto& ls = path.layer[li];
            const moe::Workspace ws{ls.scratch.get(), ls.scratch.bytes(), nullptr, 0};
            if (split) {
                fork_event.record(stream);
                fork_event.wait(aux.get());
                CUDA_CHECK(cudaMemcpyAsync(ls.aux_buf.get(), step_markers[li].get(),
                                           step_markers[li].bytes(), cudaMemcpyDeviceToDevice,
                                           aux.get()));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(ls.aux_buf.get(), step_markers[li].get(),
                                           step_markers[li].bytes(), cudaMemcpyDeviceToDevice,
                                           stream));
            }
            cache::remap(ls.table, step_ids[li].get(), pairs, ls.routes.get(), stream);
            cudaEvent_t down_ev = nullptr;
            if (split) {
                cache::fill_split(ls.table, ctx.facts.sms, stream, aux.get(), fork_event.get(),
                                  join_event.get());
                down_ev = join_event.get();
            } else {
                cache::fill(ls.table, ctx.facts.sms, stream);
            }
            if (li == 0) {
                ls.slots_out = moe::up_down_s8tc_slots(x.get(), m, ls.routes.get(), wts.get(),
                                                       ls.ex, ws, policy, stream, sh, nullptr,
                                                       nullptr, nullptr, nullptr, down_ev);
            } else {
                moe::up_down_s8tc(x.get(), m, ls.routes.get(), wts.get(), ls.ex, nullptr, nullptr,
                                  ls.reduced_out.get(), nullptr, nullptr, ws, policy, stream, sh,
                                  nullptr, nullptr, nullptr, down_ev);
            }
            CUDA_CHECK(cudaMemcpyAsync(ls.seen_buf.get(), ls.aux_buf.get(), ls.aux_buf.bytes(),
                                       cudaMemcpyDeviceToDevice, stream));
        }
    };

    auto make_marker_vals = [&](uint32_t tag, int li) {
        std::vector<uint32_t> vals(marker_elems);
        for (int i = 0; i < marker_elems; ++i) {
            vals[static_cast<std::size_t>(i)] =
                tag * 10007u + static_cast<uint32_t>(li) * 997u + static_cast<uint32_t>(i);
        }
        return vals;
    };

    auto upload_step = [&](uint32_t tag, const std::vector<int32_t>& e0,
                           const std::vector<int32_t>& e1) {
        ids[0].upload(e0);
        ids[1].upload(e1);
        for (int li = 0; li < layers; ++li) {
            marker_src[li].upload(make_marker_vals(tag, li));
        }
    };

    auto verify = [&] {
        ctx.sync();
        for (int li = 0; li < layers; ++li) {
            const auto& ref = paths[0].layer[li];
            const auto& got = paths[1].layer[li];
            SEPPIA_TEST_CHECK(ref.meta.download() == got.meta.download());
            SEPPIA_TEST_CHECK(ref.pool.download() == got.pool.download());
            SEPPIA_TEST_CHECK(ref.routes.download() == got.routes.download());
            SEPPIA_TEST_CHECK(ref.seen_buf.download() == got.seen_buf.download());
            if (li == 0) {
                const auto a_out = download_vec<float>(ref.slots_out, sz(pairs, sh.hidden));
                const auto b_out = download_vec<float>(got.slots_out, a_out.size());
                SEPPIA_TEST_CHECK(
                    std::memcmp(a_out.data(), b_out.data(), a_out.size() * sizeof(float)) == 0);
            } else {
                const auto a_out = ref.reduced_out.download();
                const auto b_out = got.reduced_out.download();
                SEPPIA_TEST_CHECK(
                    std::memcmp(a_out.data(), b_out.data(), a_out.size() * sizeof(float)) == 0);
                SEPPIA_TEST_CHECK(
                    std::any_of(b_out.begin(), b_out.end(), [](float v) { return v != 0.0f; }));
            }
        }
    };

    const std::vector<std::pair<std::vector<int32_t>, std::vector<int32_t>>> eager_steps = {
        {{8, 9, 10, 11, 12, 13, 14, 15}, {16, 17, 18, 19, 20, 21, 22, 23}},
        {{2, 19, 5, 19, 11, 0, 22, 7}, {14, 3, 21, 8, 21, 1, 17, 9}},
        {{23, 22, 21, 20, 19, 18, 17, 16}, {7, 6, 5, 4, 3, 2, 1, 0}},
    };
    std::vector<std::array<DeviceArray<int32_t>, layers>> eager_ids;
    std::vector<std::array<DeviceArray<uint32_t>, layers>> eager_markers;
    eager_ids.reserve(eager_steps.size());
    eager_markers.reserve(eager_steps.size());
    for (std::size_t si = 0; si < eager_steps.size(); ++si) {
        eager_ids.push_back({DeviceArray<int32_t>(eager_steps[si].first),
                             DeviceArray<int32_t>(eager_steps[si].second)});
        eager_markers.push_back(
            {DeviceArray<uint32_t>(make_marker_vals(static_cast<uint32_t>(si + 1), 0)),
             DeviceArray<uint32_t>(make_marker_vals(static_cast<uint32_t>(si + 1), 1))});
    }
    ctx.sync();
    for (std::size_t si = 0; si < eager_steps.size(); ++si) {
        emit_step(paths[0], false, eager_ids[si].data(), eager_markers[si].data());
        emit_step(paths[1], true, eager_ids[si].data(), eager_markers[si].data());
    }
    verify();

    for (int pi = 0; pi < 2; ++pi) {
        paths[pi].graph.capture(stream, [&] { emit_step(paths[pi], pi == 1, ids, marker_src); });
        paths[pi].graph.instantiate(stream);
    }

    auto replay_step = [&](uint32_t tag, int live, const std::vector<int32_t>& e0,
                           const std::vector<int32_t>& e1) {
        upload_step(tag, e0, e1);
        for (int pi = 0; pi < 2; ++pi) {
            for (int li = 0; li < layers; ++li) {
                if (paths[pi].layer[li].table.live_slots != live) {
                    cache::resize(paths[pi].layer[li].table, live, stream);
                }
            }
            paths[pi].graph.launch(stream);
        }
        verify();
    };
    replay_step(10, 8, {8, 9, 10, 11, 12, 13, 14, 15}, {16, 17, 18, 19, 20, 21, 22, 23});
    replay_step(11, 4, {12, 13, 14, 15, 16, 17, 18, 19}, {4, 5, 6, 7, 20, 21, 22, 23});
    replay_step(12, 0, {1, 3, 5, 7, 9, 11, 13, 15}, {0, 2, 4, 6, 8, 10, 12, 14});
    replay_step(13, 8, {23, 0, 22, 1, 21, 2, 20, 3}, {15, 14, 13, 12, 11, 10, 9, 8});
}

void test_seed_and_hits(Fixture& fx) {
    auto initial = cache::bind(fx.table_mem.data(), k_experts, k_slots, 0, 2);
    initial.plane_count = fx.t.plane_count;
    std::copy_n(fx.t.planes, initial.plane_count, initial.planes);
    CUDA_CHECK(cudaMemsetAsync(fx.pool_w.data(), 0x7d, k_slots * k_stride, fx.ctx.stream.get()));
    cache::seed(initial, fx.ctx.stream.get());
    fx.ctx.sync();
    for (int s = 0; s < 2; ++s) fx.expect_slot_holds(s, s);
    std::vector<uint8_t> untouched(2 * k_stride);
    CUDA_CHECK(cudaMemcpy(untouched.data(), initial.planes[0].dst + 2 * k_stride, untouched.size(),
                          cudaMemcpyDeviceToHost));
    SEPPIA_TEST_CHECK(std::all_of(untouched.begin(), untouched.end(),
                                 [](uint8_t v) { return v == 0x7d; }));
    int32_t state[k_experts]{};
    CUDA_CHECK(cudaMemcpy(state, initial.expert_slot, sizeof(state), cudaMemcpyDeviceToHost));
    for (int i = 0; i < k_experts; ++i) SEPPIA_TEST_EQ(state[i], i < 2 ? i : -1);
    cache::seed(fx.t, fx.ctx.stream.get());
    fx.ctx.sync();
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

void test_split_tiles_preserves_cache(Fixture& fx) {
    const std::vector<int32_t> es_before = fx.expert_slot();
    const std::vector<int> experts{1, 8, 9, 10, 11, 12};
    std::vector<moe::TileArgs> tiles;
    for (std::size_t i = 0; i < experts.size(); ++i) {
        const int e = experts[i];
        tiles.push_back(moe::TileArgs{e, static_cast<int32_t>(i) * 64, 32, 0});
        tiles.push_back(moe::TileArgs{e, static_cast<int32_t>(i) * 64 + 32, 32, 0});
    }
    const int n_tiles = static_cast<int>(tiles.size());
    DeviceArray<moe::TileArgs> d_tiles(tiles);
    DeviceArray<int32_t> d_n(std::vector<int32_t>{n_tiles});
    DeviceArray<moe::TileArgs> d_hit(tiles.size());
    DeviceArray<int32_t> d_hit_n(1);
    DeviceArray<moe::TileArgs> d_miss(tiles.size());
    DeviceArray<int32_t> d_miss_n(1);
    d_hit.zero(fx.ctx.stream.get());
    d_miss.zero(fx.ctx.stream.get());
    moe::RouteWork work{};
    work.tiles = d_tiles.get();
    work.tiles_n = d_n.get();

    DeviceArray<int32_t> d_miss_exp(k_experts);
    DeviceArray<int32_t> d_miss_exp_n(1);
    const cache::Stats before = fx.stats();
    cache::split_tiles(fx.t, work, d_hit.get(), d_hit_n.get(), d_miss.get(), d_miss_n.get(),
                       d_miss_exp.get(), d_miss_exp_n.get(), fx.ctx.stream.get());
    fx.ctx.sync();
    SEPPIA_TEST_EQ(d_miss_exp_n.download()[0], 4);

    const int got_hit = d_hit_n.download()[0];
    const int got_miss = d_miss_n.download()[0];
    SEPPIA_TEST_EQ(got_hit, 4);
    SEPPIA_TEST_EQ(got_miss, 8);
    SEPPIA_TEST_CHECK(fx.expert_slot() == es_before);

    const std::vector<moe::TileArgs> hit_out = d_hit.download();
    const std::vector<moe::TileArgs> miss_out = d_miss.download();
    std::set<int32_t> hit_experts;
    for (int i = 0; i < got_hit; i += 2) {
        const int slot = hit_out[static_cast<std::size_t>(i)].expert;
        SEPPIA_TEST_EQ(hit_out[static_cast<std::size_t>(i + 1)].expert, slot);
        const int src = hit_out[static_cast<std::size_t>(i)].pair_begin / 64;
        const int e = experts[static_cast<std::size_t>(src)];
        SEPPIA_TEST_EQ(slot, es_before[static_cast<std::size_t>(e)]);
        fx.expect_slot_holds(slot, e);
        hit_experts.insert(e);
    }
    SEPPIA_TEST_CHECK(hit_experts == (std::set<int32_t>{1, 9}));

    std::set<int32_t> miss_experts;
    for (int i = 0; i < got_miss; i += 2) {
        const int e = miss_out[static_cast<std::size_t>(i)].expert;
        SEPPIA_TEST_EQ(miss_out[static_cast<std::size_t>(i + 1)].expert, e);
        SEPPIA_TEST_EQ(es_before[static_cast<std::size_t>(e)], -1);
        miss_experts.insert(e);
    }
    SEPPIA_TEST_CHECK(miss_experts == (std::set<int32_t>{8, 10, 11, 12}));

    const cache::Stats after = fx.stats();
    SEPPIA_TEST_EQ(after.hits - before.hits, 2ULL);
    SEPPIA_TEST_EQ(after.misses - before.misses, 4ULL);

    constexpr int k_stage_cap = 2;
    cuda::DeviceBuffer stage_w(k_stage_cap * k_stride);
    cuda::DeviceBuffer stage_f(k_stage_cap * 16);
    cache::StagePlanes sp{};
    sp.planes[0] = cache::Plane{static_cast<const std::byte*>(fx.host_w.device_ptr()),
                                static_cast<std::byte*>(stage_w.data()), k_stride};
    sp.planes[1] = cache::Plane{static_cast<const std::byte*>(fx.host_f.device_ptr()),
                                static_cast<std::byte*>(stage_f.data()), k_factor_stride};
    sp.plane_count = 2;
    DeviceArray<moe::TileArgs> d_batch(tiles.size());
    d_batch.zero(fx.ctx.stream.get());
    DeviceArray<int32_t> d_batch_n(1);
    DeviceArray<int32_t> d_batch_cnt(1);
    std::set<int32_t> staged_seen;
    for (int start = 0; start < 4; start += k_stage_cap) {
        cache::stage_batch(k_experts, d_miss.get(), d_miss_n.get(), d_miss_exp.get(),
                           d_miss_exp_n.get(), start, k_stage_cap, d_batch.get(), d_batch_n.get(),
                           d_batch_cnt.get(), sp, fx.ctx.facts.sms, fx.ctx.stream.get());
        fx.ctx.sync();
        SEPPIA_TEST_EQ(d_batch_cnt.download()[0], 2);
        const int bn = d_batch_n.download()[0];
        SEPPIA_TEST_EQ(bn, 4);
        const std::vector<moe::TileArgs> bout = d_batch.download();
        for (int i = 0; i < bn; i += 2) {
            const int s = bout[static_cast<std::size_t>(i)].expert;
            SEPPIA_TEST_CHECK(s >= 0 && s < k_stage_cap);
            SEPPIA_TEST_EQ(bout[static_cast<std::size_t>(i + 1)].expert, s);
            const int src = bout[static_cast<std::size_t>(i)].pair_begin / 64;
            const int e = experts[static_cast<std::size_t>(src)];
            staged_seen.insert(e);
            std::vector<uint8_t> w(k_stride);
            CUDA_CHECK(cudaMemcpy(w.data(), static_cast<const uint8_t*>(stage_w.data()) + s * k_stride,
                                  k_stride, cudaMemcpyDeviceToHost));
            for (std::size_t b = 0; b < k_stride; ++b) SEPPIA_TEST_CHECK(w[b] == pattern(e, b));
        }
    }
    SEPPIA_TEST_CHECK(staged_seen == miss_experts);
    SEPPIA_TEST_CHECK(fx.expert_slot() == es_before);
}

void test_resize_shrink_and_regrow(Fixture& fx) {
    cache::resize(fx.t, 2, fx.ctx.stream.get());
    fx.ctx.sync();
    SEPPIA_TEST_EQ(fx.t.live_slots, 2);

    const std::vector<int32_t> es_shrunk = fx.expert_slot();
    SEPPIA_TEST_EQ(es_shrunk[5], 0);
    SEPPIA_TEST_EQ(es_shrunk[1], 1);
    SEPPIA_TEST_EQ(es_shrunk[7], -1);
    SEPPIA_TEST_EQ(es_shrunk[9], -1);

    const std::vector<int32_t> out_small = fx.remap({13, 14});
    SEPPIA_TEST_CHECK(out_small[0] >= 0 && out_small[0] < 2);
    SEPPIA_TEST_CHECK(out_small[1] >= 0 && out_small[1] < 2);
    SEPPIA_TEST_CHECK(out_small[0] != out_small[1]);
    fx.expect_slot_holds(out_small[0], 13);
    fx.expect_slot_holds(out_small[1], 14);

    cache::resize(fx.t, k_slots, fx.ctx.stream.get());
    fx.ctx.sync();
    SEPPIA_TEST_EQ(fx.t.live_slots, k_slots);
    SEPPIA_TEST_EQ(fx.t.min_occupied_slots, 2);

    const std::vector<int32_t> out_regrow = fx.remap({4, 6});
    SEPPIA_TEST_EQ(out_regrow[0], 2);
    SEPPIA_TEST_EQ(out_regrow[1], 3);
    fx.expect_slot_holds(2, 4);
    fx.expect_slot_holds(3, 6);
    const std::vector<int32_t> es_regrow = fx.expert_slot();
    SEPPIA_TEST_EQ(es_regrow[13], out_small[0]);
    SEPPIA_TEST_EQ(es_regrow[14], out_small[1]);
    SEPPIA_TEST_EQ(es_regrow[4], 2);
    SEPPIA_TEST_EQ(es_regrow[6], 3);
}

void test_wide_fast_hit_and_miss() {
    constexpr int k_e = 128;
    constexpr int k_s = 64;
    GpuContext ctx;
    auto hw = cuda::try_map(k_e * k_stride);
    SEPPIA_TEST_CHECK(hw.has_value());
    auto* hp = static_cast<uint8_t*>(hw->data());
    for (int e = 0; e < k_e; ++e) {
        for (std::size_t b = 0; b < k_stride; ++b) hp[e * k_stride + b] = pattern(e, b);
    }
    cuda::DeviceBuffer pool(k_s * k_stride);
    cuda::DeviceBuffer tbl(cache::bytes(k_e, k_s));
    cache::Table t = cache::bind(tbl.data(), k_e, k_s);
    t.planes[0] = cache::Plane{static_cast<const std::byte*>(hw->device_ptr()),
                               static_cast<std::byte*>(pool.data()), k_stride};
    t.plane_count = 1;
    cache::seed(t, ctx.stream.get());
    ctx.sync();

    std::vector<int32_t> hit_in(64);
    for (int i = 0; i < 64; ++i) hit_in[static_cast<std::size_t>(i)] = i % 24;
    DeviceArray<int32_t> d_in(hit_in);
    DeviceArray<int32_t> d_out(64);
    cache::remap(t, d_in.get(), 64, d_out.get(), ctx.stream.get());
    cache::fill(t, ctx.facts.sms, ctx.stream.get());
    ctx.sync();

    const std::vector<int32_t> out = d_out.download();
    for (int i = 0; i < 64; ++i) SEPPIA_TEST_EQ(out[static_cast<std::size_t>(i)], i % 24);
    cache::Stats st{};
    CUDA_CHECK(cudaMemcpy(&st, t.stats, sizeof(st), cudaMemcpyDeviceToHost));
    SEPPIA_TEST_EQ(st.hits, 24ULL);
    SEPPIA_TEST_EQ(st.misses, 0ULL);

    std::vector<int32_t> miss_in = hit_in;
    miss_in[63] = 100;
    d_in.upload(miss_in);
    cache::remap(t, d_in.get(), 64, d_out.get(), ctx.stream.get());
    cache::fill(t, ctx.facts.sms, ctx.stream.get());
    ctx.sync();
    const std::vector<int32_t> out2 = d_out.download();
    const int slot100 = out2[63];
    SEPPIA_TEST_CHECK(slot100 >= 0 && slot100 < k_s);
    std::vector<uint8_t> got(k_stride);
    CUDA_CHECK(cudaMemcpy(got.data(), static_cast<const uint8_t*>(pool.data()) + slot100 * k_stride,
                          k_stride, cudaMemcpyDeviceToHost));
    for (std::size_t b = 0; b < k_stride; ++b) SEPPIA_TEST_CHECK(got[b] == pattern(100, b));
    CUDA_CHECK(cudaMemcpy(&st, t.stats, sizeof(st), cudaMemcpyDeviceToHost));
    SEPPIA_TEST_EQ(st.misses, 1ULL);
}

void test_fetch_scratch_zero_lru_and_overflow(bool fast) {
    GpuContext ctx;
    constexpr int k_e = 24;
    constexpr int k_fetch = 8;
    const std::size_t odd_stride = fast ? 1029u : 4099u;

    std::array<cuda::MappedHost, cache::k_max_planes> host_planes;
    std::array<cuda::DeviceBuffer, cache::k_max_planes> dev_planes;
    for (int p = 0; p < cache::k_max_planes; ++p) {
        auto m = cuda::try_map(k_e * odd_stride);
        SEPPIA_TEST_CHECK(m.has_value());
        host_planes[static_cast<std::size_t>(p)] = std::move(*m);
        auto* hp = static_cast<uint8_t*>(host_planes[static_cast<std::size_t>(p)].data());
        for (int e = 0; e < k_e; ++e) {
            for (std::size_t b = 0; b < odd_stride; ++b) {
                hp[static_cast<std::size_t>(e) * odd_stride + b] =
                    static_cast<uint8_t>((pattern(e, b) + p * 19) & 0xFF);
            }
        }
        dev_planes[static_cast<std::size_t>(p)] = cuda::DeviceBuffer(k_fetch * odd_stride);
    }

    cuda::DeviceBuffer tbl_mem(cache::bytes(k_e, 0, k_fetch));
    cache::Table t = cache::bind(tbl_mem.data(), k_e, 0, k_fetch);
    for (int p = 0; p < cache::k_max_planes; ++p) {
        t.planes[p] = cache::Plane{
            static_cast<const std::byte*>(host_planes[static_cast<std::size_t>(p)].device_ptr()),
            static_cast<std::byte*>(dev_planes[static_cast<std::size_t>(p)].data()),
            odd_stride,
        };
    }
    t.plane_count = cache::k_max_planes;
    cache::seed(t, ctx.stream.get());
    ctx.sync();

    {
        const std::vector<int32_t> dup_in{5, 5, 5, 12, 12};
        DeviceArray<int32_t> d_in(dup_in);
        DeviceArray<int32_t> d_out(dup_in.size());
        cache::remap(t, d_in.get(), static_cast<int>(dup_in.size()), d_out.get(), ctx.stream.get());
        cache::fill(t, ctx.facts.sms, ctx.stream.get());
        ctx.sync();

        uint32_t ctl[3]{};
        CUDA_CHECK(cudaMemcpy(ctl, t.ctl, sizeof(ctl), cudaMemcpyDeviceToHost));
        SEPPIA_TEST_EQ(ctl[2], 2u);
        const auto out = d_out.download();
        SEPPIA_TEST_EQ(out[0], out[1]);
        SEPPIA_TEST_EQ(out[1], out[2]);
        SEPPIA_TEST_EQ(out[3], out[4]);
        SEPPIA_TEST_CHECK(out[0] != out[3]);

        for (int p = 0; p < cache::k_max_planes; ++p) {
            std::vector<uint8_t> got(odd_stride, 0);
            CUDA_CHECK(cudaMemcpy(
                got.data(),
                static_cast<const uint8_t*>(dev_planes[static_cast<std::size_t>(p)].data()) +
                    static_cast<std::size_t>(out[0]) * odd_stride,
                odd_stride, cudaMemcpyDeviceToHost));
            const auto* ref =
                static_cast<const uint8_t*>(host_planes[static_cast<std::size_t>(p)].data()) +
                5 * odd_stride;
            SEPPIA_TEST_CHECK(std::memcmp(got.data(), ref, odd_stride) == 0);
        }

        DeviceArray<int32_t> d_too_many(k_fetch + 1);
        DeviceArray<int32_t> d_too_out(k_fetch + 1);
        SEPPIA_TEST_THROWS(
            cache::remap(t, d_too_many.get(), k_fetch + 1, d_too_out.get(), ctx.stream.get()),
            std::runtime_error);
    }

    {
        constexpr int k_lru = 2;
        constexpr int k_total_phys = k_fetch + k_lru;
        cuda::DeviceBuffer pool(k_total_phys * odd_stride);
        cuda::DeviceBuffer tmem(cache::bytes(k_e, k_lru, k_fetch));
        cache::Table mt = cache::bind(tmem.data(), k_e, k_lru, k_fetch);
        mt.planes[0] = cache::Plane{static_cast<const std::byte*>(host_planes[0].device_ptr()),
                                    static_cast<std::byte*>(pool.data()), odd_stride};
        mt.plane_count = 1;
        cache::seed(mt, ctx.stream.get());
        ctx.sync();

        const std::vector<int32_t> over_in{10, 11, 12, 13, 14, 15};
        DeviceArray<int32_t> d_in(over_in);
        DeviceArray<int32_t> d_out(over_in.size());
        cache::remap(mt, d_in.get(), static_cast<int>(over_in.size()), d_out.get(), ctx.stream.get());
        cache::fill(mt, ctx.facts.sms, ctx.stream.get());
        ctx.sync();
        const auto out = d_out.download();
        for (std::size_t i = 0; i < over_in.size(); ++i) {
            SEPPIA_TEST_CHECK(out[i] >= 0 && out[i] < k_total_phys);
            std::vector<uint8_t> got(odd_stride, 0);
            CUDA_CHECK(cudaMemcpy(
                got.data(),
                static_cast<const uint8_t*>(pool.data()) + static_cast<std::size_t>(out[i]) * odd_stride,
                odd_stride, cudaMemcpyDeviceToHost));
            const auto* ref = static_cast<const uint8_t*>(host_planes[0].data()) +
                              static_cast<std::size_t>(over_in[i]) * odd_stride;
            SEPPIA_TEST_CHECK(std::memcmp(got.data(), ref, odd_stride) == 0);
        }

        cache::resize(mt, 0, ctx.stream.get());
        cache::remap(mt, d_in.get(), static_cast<int>(over_in.size()), d_out.get(), ctx.stream.get());
        cache::fill(mt, ctx.facts.sms, ctx.stream.get());
        ctx.sync();
        for (int32_t s : d_out.download()) {
            SEPPIA_TEST_CHECK(s >= 0 && s < k_fetch);
        }
        cache::resize(mt, k_lru, ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_EQ(mt.live_slots, k_lru);
    }

    {
        constexpr int k_e2 = 160;
        constexpr int k_s2 = 128;
        const std::size_t s2_stride = fast ? 1024u : 4096u;
        auto hw = cuda::try_map(k_e2 * s2_stride);
        SEPPIA_TEST_CHECK(hw.has_value());
        auto* hp = static_cast<uint8_t*>(hw->data());
        for (int e = 0; e < k_e2; ++e) {
            for (std::size_t b = 0; b < s2_stride; ++b) {
                hp[static_cast<std::size_t>(e) * s2_stride + b] = pattern(e, b);
            }
        }
        for (bool use_pdl : {false, true}) {
            if (use_pdl && !ctx.facts.has_pdl) continue;
            cuda::DeviceBuffer pool(k_s2 * s2_stride);
            cuda::DeviceBuffer tmem(cache::bytes(k_e2, k_s2));
            cache::Table pt = cache::bind(tmem.data(), k_e2, k_s2);
            pt.planes[0] = cache::Plane{static_cast<const std::byte*>(hw->device_ptr()),
                                        static_cast<std::byte*>(pool.data()), s2_stride};
            pt.plane_count = 1;
            cache::seed(pt, ctx.stream.get());
            ctx.sync();

            for (int n : {8, 32, 33, 64, 65, 128}) {
                std::vector<int32_t> miss_wave(static_cast<std::size_t>(n));
                for (int i = 0; i < n; ++i) miss_wave[static_cast<std::size_t>(i)] = (i == 0) ? 140 : (i % 16);
                DeviceArray<int32_t> d_in(miss_wave);
                DeviceArray<int32_t> d_out(static_cast<std::size_t>(n));
                cache::remap(pt, d_in.get(), n, d_out.get(), ctx.stream.get(), use_pdl);
                cache::fill(pt, ctx.facts.sms, ctx.stream.get(), use_pdl);
                std::vector<int32_t> hit_wave(static_cast<std::size_t>(n), 140);
                DeviceArray<int32_t> d_hit_in(hit_wave);
                DeviceArray<int32_t> d_hit_out(static_cast<std::size_t>(n));
                cache::remap(pt, d_hit_in.get(), n, d_hit_out.get(), ctx.stream.get(), use_pdl);
                cache::fill(pt, ctx.facts.sms, ctx.stream.get(), use_pdl);
                ctx.sync();
                uint32_t ctl[3]{};
                CUDA_CHECK(cudaMemcpy(ctl, pt.ctl, sizeof(ctl), cudaMemcpyDeviceToHost));
                SEPPIA_TEST_EQ(ctl[2], 0u);
            }
        }
    }
}

void test_seed_rejects_unmapped_host_ptr(const GpuContext& ctx) {
    constexpr int k_num_experts = 8;
    constexpr int k_num_slots = 4;
    constexpr std::size_t k_stride_bytes = 1024;
    const std::size_t bytes = static_cast<std::size_t>(k_num_experts) * k_stride_bytes;
    cuda::DeviceBuffer pool(static_cast<std::size_t>(k_num_slots) * k_stride_bytes);
    cuda::DeviceBuffer tmem(cache::bytes(k_num_experts, k_num_slots));

    {
        auto raw = cuda::PinnedHost::unpinned(bytes);
        cache::Table t = cache::bind(tmem.data(), k_num_experts, k_num_slots);
        t.planes[0] = cache::Plane{static_cast<const std::byte*>(raw.data()),
                                   static_cast<std::byte*>(pool.data()), k_stride_bytes};
        t.plane_count = 1;
        SEPPIA_TEST_THROWS(cache::seed(t, ctx.stream.get()), std::runtime_error);
        SEPPIA_TEST_EQ(cudaGetLastError(), cudaSuccess);
        ctx.sync();
    }

    {
        constexpr std::size_t k_offset_bytes = 4096;
        auto pin = cuda::try_pin(k_offset_bytes + bytes);
        SEPPIA_TEST_CHECK(pin.has_value());
        auto* hp = reinterpret_cast<uint8_t*>(pin->data()) + k_offset_bytes;
        for (int e = 0; e < k_num_experts; ++e) {
            for (std::size_t b = 0; b < k_stride_bytes; ++b) {
                hp[static_cast<std::size_t>(e) * k_stride_bytes + b] = pattern(e, b);
            }
        }
        const void* dev_base = pin->device_ptr();
        SEPPIA_TEST_CHECK(dev_base != nullptr);
        cache::Table t = cache::bind(tmem.data(), k_num_experts, k_num_slots);
        t.planes[0] = cache::Plane{static_cast<const std::byte*>(dev_base) + k_offset_bytes,
                                   static_cast<std::byte*>(pool.data()), k_stride_bytes};
        t.plane_count = 1;
        cache::seed(t, ctx.stream.get());
        const std::vector<int32_t> req{5, 6, 7};
        DeviceArray<int32_t> d_req(req);
        DeviceArray<int32_t> d_out(req.size());
        cache::remap(t, d_req.get(), static_cast<int>(req.size()), d_out.get(), ctx.stream.get());
        cache::fill(t, ctx.facts.sms, ctx.stream.get());
        ctx.sync();
        const auto slots = d_out.download();
        for (std::size_t i = 0; i < req.size(); ++i) {
            std::vector<uint8_t> got(k_stride_bytes);
            CUDA_CHECK(cudaMemcpy(
                got.data(),
                static_cast<const uint8_t*>(pool.data()) +
                    static_cast<std::size_t>(slots[i]) * k_stride_bytes,
                k_stride_bytes, cudaMemcpyDeviceToHost));
            for (std::size_t b = 0; b < k_stride_bytes; ++b) {
                SEPPIA_TEST_EQ(got[b], pattern(req[i], b));
            }
        }
    }

    {
        cuda::DeviceBuffer dev_src(bytes);
        dev_src.zero_async(ctx.stream.get());
        cache::Table t = cache::bind(tmem.data(), k_num_experts, k_num_slots);
        t.planes[0] = cache::Plane{static_cast<const std::byte*>(dev_src.data()),
                                   static_cast<std::byte*>(pool.data()), k_stride_bytes};
        t.plane_count = 1;
        cache::seed(t, ctx.stream.get());
        ctx.sync();
    }
}

void test_remap_two_warp_simultaneous_miss() {
    constexpr int k_e = 128;
    constexpr int k_s = 64;
    constexpr int k_n = 48;
    GpuContext ctx;
    auto hw = cuda::try_map(k_e * k_stride);
    SEPPIA_TEST_CHECK(hw.has_value());
    auto* hp = static_cast<uint8_t*>(hw->data());
    for (int e = 0; e < k_e; ++e) {
        for (std::size_t b = 0; b < k_stride; ++b) hp[e * k_stride + b] = pattern(e, b);
    }
    cuda::DeviceBuffer pool(k_s * k_stride);
    cuda::DeviceBuffer tbl(cache::bytes(k_e, k_s));
    cache::Table t = cache::bind(tbl.data(), k_e, k_s);
    t.planes[0] = cache::Plane{static_cast<const std::byte*>(hw->device_ptr()),
                               static_cast<std::byte*>(pool.data()), k_stride};
    t.plane_count = 1;
    cache::seed(t, ctx.stream.get());
    ctx.sync();

    std::vector<int32_t> miss_in(k_n);
    for (int i = 0; i < k_n; ++i) miss_in[static_cast<std::size_t>(i)] = i % 16;
    miss_in[5] = 70;
    miss_in[19] = 71;
    miss_in[35] = 72;
    miss_in[47] = 73;
    DeviceArray<int32_t> d_in(miss_in);
    DeviceArray<int32_t> d_out(k_n);
    cache::remap(t, d_in.get(), k_n, d_out.get(), ctx.stream.get());
    cache::fill(t, ctx.facts.sms, ctx.stream.get());
    ctx.sync();

    const auto out = d_out.download();
    for (int pos : {5, 19, 35, 47}) {
        const int slot = out[static_cast<std::size_t>(pos)];
        const int exp_id = miss_in[static_cast<std::size_t>(pos)];
        SEPPIA_TEST_CHECK(slot >= 0 && slot < k_s);
        std::vector<uint8_t> got(k_stride);
        CUDA_CHECK(cudaMemcpy(got.data(),
                              static_cast<const uint8_t*>(pool.data()) +
                                  static_cast<std::size_t>(slot) * k_stride,
                              k_stride, cudaMemcpyDeviceToHost));
        for (std::size_t b = 0; b < k_stride; ++b) SEPPIA_TEST_CHECK(got[b] == pattern(exp_id, b));
    }
    cache::Stats st{};
    CUDA_CHECK(cudaMemcpy(&st, t.stats, sizeof(st), cudaMemcpyDeviceToHost));
    SEPPIA_TEST_EQ(st.misses, 4ULL);
}

}  // namespace

int main(int argc, char** argv) {
    bool fast = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") fast = true;
    }
    if (!require_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_moe_cache", [fast] {
        Fixture fx;
        test_seed_and_hits(fx);
        test_seed_rejects_unmapped_host_ptr(fx.ctx);
        test_split_fill_graph_replay(fx.ctx);
        test_split_fill_event_reuse(fx.ctx);
        test_lru_eviction(fx);
        test_active_set_pinning(fx);
        test_split_tiles_preserves_cache(fx);
        test_resize_shrink_and_regrow(fx);
        test_wide_fast_hit_and_miss();
        test_remap_two_warp_simultaneous_miss();
        test_fetch_scratch_zero_lru_and_overflow(fast);
    });
}
