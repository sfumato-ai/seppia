#include "l0_harness.h"
#include "../kernels/l0_q8.h"

#include "cuda/arena.h"
#include "cuda/probe.h"
#include "cuda/check.h"
#include "cuda/heap.h"
#include "cuda/buffer.h"
#include "cuda/stream.h"
#include "core/perf.h"
#include "kernels/dense/dense.h"
#include "cuda/graph_cache.h"
#include "nn/batch.h"
#include "nn/ctx.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/norm.h"
#include "seppia/tier.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <variant>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;

struct GraphKey {
    int rows = 0;
    int tag = 0;
    bool operator==(const GraphKey&) const noexcept = default;
};

void verify_graph_admission(const GpuContext& ctx) {
    using mem::CeilingScope;
    using mem::Ceiling;
    using mem::Exhausted;
    using mem::Ledger;
    using mem::ResourceKind;
    using cuda::GraphReplay;
    const auto stream = ctx.stream.get();
    int device = -1;
    std::size_t free_bytes = 0, total_bytes = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const mem::Resource gpu{ResourceKind::device, device};
    const std::vector<Ceiling> blocked{{gpu, checked::add(total_bytes, 1), {}}};
    auto& ledger = cuda::memory_ledger();
    auto account = [&] {
        const auto balance = ledger.snapshot();
        SEPPIA_TEST_CHECK(balance.healthy);
        const auto it = std::ranges::find(balance.limits, gpu, &mem::Limit::resource);
        SEPPIA_TEST_CHECK(it != balance.limits.end());
        return it->account;
    };
    DeviceArray<uint8_t> marker(1);
    auto emit = [&](uint8_t value) { marker.poison(value, stream); };
    auto check_marker = [&](uint8_t value) {
        ctx.sync();
        SEPPIA_TEST_EQ(marker.download().front(), value);
    };
    emit(0);
    const auto owned = account().owned_bytes;
    cuda::Graph graph;
    int captures = 0;
    auto record = [&] {
        ++captures;
        emit(11);
    };
    {
        const CeilingScope pressure(ledger, blocked);
        SEPPIA_TEST_THROWS(graph.capture(stream, record), Exhausted);
        SEPPIA_TEST_EQ(captures, 0);
    }
    graph.capture(stream, record);
    cuda::Graph enclosing;
    SEPPIA_TEST_THROWS(enclosing.capture(stream, [&] { graph.instantiate(stream); }),
                       std::logic_error);
    SEPPIA_TEST_CHECK(!graph.is_ready());
    {
        const CeilingScope pressure(ledger, blocked);
        SEPPIA_TEST_THROWS(graph.instantiate(stream), Exhausted);
        SEPPIA_TEST_CHECK(!graph.is_ready());
    }
    graph.instantiate(stream);
    SEPPIA_TEST_THROWS(enclosing.capture(stream, [&] { graph.launch(stream); }),
                       std::logic_error);
    SEPPIA_TEST_THROWS(enclosing.capture(stream, [&] { graph.release(); }), std::logic_error);
    SEPPIA_TEST_CHECK(graph.is_ready() && !graph.has_replayed());
    SEPPIA_TEST_EQ(account().owned_bytes, owned);
    {
        const CeilingScope pressure(ledger, blocked);
        SEPPIA_TEST_THROWS(graph.launch(stream), Exhausted);
        check_marker(0);
    }
    graph.launch(stream);
    check_marker(11);
    emit(0);
    SEPPIA_TEST_THROWS(graph.capture(stream, [&] {
        emit(12);
        throw std::logic_error("capture callback failed");
    }), std::logic_error);
    check_marker(0);
    graph.launch(stream);
    check_marker(11);
    graph.release();
    SEPPIA_TEST_EQ(account().owned_bytes, owned);

    cuda::GraphCache<int, int> cache(2);
    cuda::GraphCacheEntry<int, int>* first = nullptr;
    const auto unexpected = [] { throw std::logic_error("unexpected recapture"); };
    auto result = cuda::prepare_graph(cache, 1, stream, [&] { emit(21); }, [] { return 73; }, &first);
    SEPPIA_TEST_EQ(result.status, GraphReplay::captured);
    SEPPIA_TEST_CHECK(first && first->is_required);
    check_marker(21);
    result = cuda::capture_or_replay(cache, 2, stream, [&] { emit(22); });
    SEPPIA_TEST_EQ(result.status, GraphReplay::captured);
    check_marker(22);
    {
        std::optional<CeilingScope> pressure;
        SEPPIA_TEST_THROWS(cuda::prepare_graph(cache, 3, stream, [&] {
            emit(23);
            pressure.emplace(ledger, blocked);
        }), Exhausted);
        SEPPIA_TEST_CHECK(pressure.has_value());
        SEPPIA_TEST_CHECK(cache.contains(1) && cache.contains(2) && !cache.contains(3));
        check_marker(22);
    }
    SEPPIA_TEST_THROWS(cuda::capture_or_replay(cache, 3, stream, [&] {
        emit(23);
        throw std::logic_error("capture callback failed");
    }), std::logic_error);
    SEPPIA_TEST_EQ(cuda::capture_or_replay(cache, 2, stream, unexpected).status, GraphReplay::hit);
    result = cuda::prepare_graph(cache, 3, stream, [&] { emit(23); });
    SEPPIA_TEST_EQ(result.status, GraphReplay::captured);
    SEPPIA_TEST_CHECK(cache.contains(1) && !cache.contains(2) && cache.contains(3));
    check_marker(23);
    try {
        (void)cuda::prepare_graph(cache, 4, stream, unexpected);
        SEPPIA_TEST_CHECK(false);
    } catch (const Exhausted& error) {
        SEPPIA_TEST_EQ(error.resource.kind, ResourceKind::graph_keys);
    }
    const auto full = cuda::capture_or_replay(cache, 4, stream, unexpected);
    SEPPIA_TEST_EQ(full.status, GraphReplay::fallback);
    SEPPIA_TEST_CHECK(full.error != nullptr &&
                      std::string_view(full.error) == "graph_cache_full");
    SEPPIA_TEST_EQ(cache.entries.size(), 2u);
    {
        cuda::DeviceBuffer retained(256);
        const auto before = account();
        SEPPIA_TEST_CHECK(before.charged_bytes >= 256u);
        cuda::GraphCacheEntry<int, int>* hit = nullptr;
        result = cuda::capture_or_replay(cache, 1, stream, unexpected, [] { return 0; }, &hit);
        SEPPIA_TEST_EQ(result.status, GraphReplay::hit);
        SEPPIA_TEST_CHECK(hit == first);
        SEPPIA_TEST_EQ(hit->payload, 73);
        check_marker(21);
        SEPPIA_TEST_EQ(account().charged_bytes, before.charged_bytes);
    }
    {
        const CeilingScope pressure(ledger, blocked);
        cache.clear(stream);
    }
    ledger.verify();
    SEPPIA_TEST_EQ(account().owned_bytes, owned);
    SEPPIA_TEST_CHECK(cache.entries.empty());
    auto& uploaded = cache.entries.emplace_back();
    uploaded.key = 4;
    uploaded.graph.capture(stream, [&] { emit(24); });
    uploaded.graph.instantiate(stream);
    SEPPIA_TEST_CHECK(cache.contains(4) && !cache.prepared(4));
    check_marker(21);
    result = cuda::prepare_graph(cache, 4, stream, unexpected);
    SEPPIA_TEST_EQ(result.status, GraphReplay::hit);
    SEPPIA_TEST_CHECK(cache.prepared(4));
    check_marker(24);
    emit(25);
    result = cuda::prepare_graph(cache, 4, stream, unexpected);
    SEPPIA_TEST_EQ(result.status, GraphReplay::hit);
    check_marker(25);
    perf::state().reset();
    cuda::GraphCache<nn::StepKey> step_cache(2);
    const nn::StepKey k4{.bucket_rows = 4, .direct_experts = false};
    const nn::StepKey k4_direct{.bucket_rows = 4, .direct_experts = true};
    result = cuda::prepare_graph(step_cache, k4, stream, [&] { emit(24); });
    SEPPIA_TEST_EQ(result.status, GraphReplay::captured);
    SEPPIA_TEST_CHECK(!step_cache.contains(k4_direct));
    SEPPIA_TEST_EQ(step_cache.size(), 1u);
    result = cuda::prepare_graph(step_cache, k4_direct, stream, [&] { emit(26); });
    SEPPIA_TEST_EQ(result.status, GraphReplay::captured);
    SEPPIA_TEST_EQ(perf::state().live_graph_instantiations.load(std::memory_order_relaxed),
                   uint64_t{0});
    check_marker(26);
    SEPPIA_TEST_EQ(step_cache.size(), 2u);
    SEPPIA_TEST_CHECK(step_cache.contains(k4));
    result = cuda::capture_or_replay(step_cache, k4, stream, unexpected);
    SEPPIA_TEST_EQ(result.status, GraphReplay::hit);
    SEPPIA_TEST_EQ(perf::state().live_graph_instantiations.load(std::memory_order_relaxed),
                   uint64_t{0});
    check_marker(24);
    step_cache.trim_where([](const auto& e) { return !e.key.direct_experts; }, stream);
    SEPPIA_TEST_EQ(step_cache.size(), 1u);
    SEPPIA_TEST_CHECK(step_cache.contains(k4_direct));
    result = cuda::capture_or_replay(step_cache, k4_direct, stream, unexpected);
    SEPPIA_TEST_EQ(result.status, GraphReplay::hit);
    check_marker(26);
    step_cache.trim_where([](const auto& e) { return e.key.direct_experts; }, stream);
    SEPPIA_TEST_EQ(step_cache.size(), 0u);
    result = cuda::capture_or_replay(step_cache, k4, stream, [&] { emit(24); });
    SEPPIA_TEST_EQ(result.status, GraphReplay::captured);
    SEPPIA_TEST_EQ(perf::state().live_graph_instantiations.load(std::memory_order_relaxed),
                   uint64_t{1});
    check_marker(24);
    step_cache.clear(stream);
    cache.clear(stream);
    (void)cuda::capture_or_replay(cache, 1, stream, [&] { emit(31); });
    SEPPIA_TEST_CHECK(!cache.find(1)->is_required);
    cache.prepare(0, [&] {
        (void)cuda::capture_or_replay(cache, 1, stream, unexpected);
        (void)cuda::capture_or_replay(cache, 2, stream, [&] { emit(32); });
        SEPPIA_TEST_THROWS(cache.prepare(0, unexpected), std::logic_error);
    });
    check_marker(32);
    SEPPIA_TEST_CHECK(cache.find(1)->is_required && cache.find(2)->is_required);
    SEPPIA_TEST_CHECK(cache.find(1)->graph.has_replayed() && cache.find(2)->graph.has_replayed());
    SEPPIA_TEST_THROWS(cache.prepare(checked::add(total_bytes, 1), [&] {
        (void)cuda::capture_or_replay(cache, 1, stream, unexpected);
    }), Exhausted);
    check_marker(32);
    SEPPIA_TEST_THROWS(cache.prepare(0, [&] {
        (void)cuda::capture_or_replay(cache, 3, stream, unexpected);
    }), Exhausted);
    cache.clear(stream);
    SEPPIA_TEST_THROWS(cache.prepare(checked::add(total_bytes, 1), [&] {
        (void)cuda::capture_or_replay(cache, 3, stream, unexpected);
    }), Exhausted);
    SEPPIA_TEST_CHECK(cache.entries.empty());
    (void)cuda::capture_or_replay(cache, 3, stream, [&] { emit(33); });
    SEPPIA_TEST_CHECK(!cache.find(3)->is_required);
    check_marker(33);
}

void verify_vmm_heap_residency(const GpuContext& ctx) {
    constexpr std::size_t k_mib = std::size_t{1} << 20;
    cuda::Heap heap;
    heap.reserve(16 * k_mib);
    const std::size_t gran = std::max<std::size_t>(heap.granularity_bytes(), 2 * k_mib);
    const std::size_t slice_a = gran;
    const std::size_t slice_b = gran;

    auto* ptr_a = static_cast<uint32_t*>(heap.alloc(slice_a));
    SEPPIA_TEST_CHECK(ptr_a != nullptr);

    const std::size_t words_a = slice_a / sizeof(uint32_t);
    std::vector<uint32_t> pat_a(words_a);
    for (std::size_t i = 0; i < words_a; ++i) {
        pat_a[i] = static_cast<uint32_t>(i * 747796405u + 2891336453u);
    }
    CUDA_CHECK(cudaMemcpyAsync(ptr_a, pat_a.data(), slice_a, cudaMemcpyHostToDevice, ctx.stream.get()));
    ctx.sync();

    if (!heap.is_fallback()) {
        const std::size_t mapped_before = heap.mapped_bytes();
        heap.grow(mapped_before + slice_b);
        SEPPIA_TEST_CHECK(heap.mapped_bytes() >= mapped_before + slice_b);
        heap.shrink(mapped_before);
        SEPPIA_TEST_EQ(heap.mapped_bytes(), mapped_before);
        heap.grow(mapped_before + slice_b);
        SEPPIA_TEST_CHECK(heap.mapped_bytes() >= mapped_before + slice_b);
        heap.trim();
        SEPPIA_TEST_EQ(heap.mapped_bytes(), mapped_before);
    }

    std::vector<uint32_t> got_a(words_a, 0u);
    CUDA_CHECK(cudaMemcpyAsync(got_a.data(), ptr_a, slice_a, cudaMemcpyDeviceToHost, ctx.stream.get()));
    ctx.sync();
    SEPPIA_TEST_CHECK(got_a == pat_a);

    heap.release();
    SEPPIA_TEST_EQ(heap.mapped_bytes(), std::size_t{0});

    if (cuda::vmm_supported()) {
        cuda::Heap heap_a;
        cuda::Heap heap_b;
        heap_a.reserve(16 * k_mib);
        heap_b.reserve(16 * k_mib);
        const std::size_t g = std::max<std::size_t>(heap_a.granularity_bytes(), 2 * k_mib);
        heap_a.grow(g * 3);
        heap_b.grow(g);
        SEPPIA_TEST_EQ(heap_a.mapped_bytes(), g * 3);
        SEPPIA_TEST_EQ(heap_b.mapped_bytes(), g);

        auto moved = heap_a.detach_tail_chunks(g, g * 2);
        SEPPIA_TEST_EQ(heap_a.mapped_bytes(), g);
        SEPPIA_TEST_CHECK(!moved.empty());
        heap_b.attach_tail_chunks(std::move(moved));
        SEPPIA_TEST_EQ(heap_b.mapped_bytes(), g * 3);

        auto back = heap_b.detach_tail_chunks(g, g * 2);
        SEPPIA_TEST_EQ(heap_b.mapped_bytes(), g);
        heap_a.attach_tail_chunks(std::move(back));
        SEPPIA_TEST_EQ(heap_a.mapped_bytes(), g * 3);

        {
            auto dropped = heap_a.detach_tail_chunks(g, g);
            SEPPIA_TEST_EQ(heap_a.mapped_bytes(), g * 2);
        }

        std::vector<cuda::VmmChunk> bad_chunks;
        bad_chunks.emplace_back();
        SEPPIA_TEST_THROWS(heap_b.attach_tail_chunks(std::move(bad_chunks)), std::invalid_argument);
        SEPPIA_TEST_EQ(heap_b.mapped_bytes(), g);

        heap_a.release();
        heap_b.release();
    }
}

void verify_graph_and_park_restore_parity(const GpuContext& ctx, weights::Q8WorkspaceView q8_ws) {
    constexpr int k_hidden = 512;
    constexpr int k_inter = 1024;
    constexpr int k_max_m = 4;

    Rng rng(20261215);
    const std::vector<float> nw_f = randn(rng, k_hidden, 0.25, 1.0);
    const std::vector<float> fc1_f = randn(rng, static_cast<std::size_t>(2 * k_inter) * k_hidden, 0.04);
    const std::vector<float> fc2_f = randn(rng, static_cast<std::size_t>(k_hidden) * k_inter, 0.04);
    const std::vector<float> x_f = randn_bf16(rng, static_cast<std::size_t>(k_max_m) * k_hidden, 0.5);

    DeviceArray<uint16_t> d_nw_bf16(to_bf16(nw_f));
    DeviceArray<uint16_t> d_fc1_bf16(to_bf16(fc1_f));
    DeviceArray<uint16_t> d_fc2_bf16(to_bf16(fc2_f));

    DeviceArray<uint8_t> d_fc1_i8(static_cast<std::size_t>(2 * k_inter) * k_hidden);
    DeviceArray<float> d_fc1_sc(2 * k_inter);
    kernels::dense::quantize_int8_rows(d_fc1_bf16.get(), 2 * k_inter, k_hidden, d_fc1_i8.get(),
                                       d_fc1_sc.get(), ctx.stream.get());

    DeviceArray<uint8_t> d_fc2_i8(static_cast<std::size_t>(k_hidden) * k_inter);
    DeviceArray<float> d_fc2_sc(k_hidden);
    kernels::dense::quantize_int8_rows(d_fc2_bf16.get(), k_hidden, k_inter, d_fc2_i8.get(),
                                       d_fc2_sc.get(), ctx.stream.get());
    ctx.sync();

    weights::Dense w_fc1{};
    w_fc1.data = d_fc1_i8.get();
    w_fc1.scales = d_fc1_sc.get();
    w_fc1.rows = 2 * k_inter;
    w_fc1.cols = k_hidden;
    w_fc1.format = weights::QuantFormat::int8;

    weights::Dense w_fc2{};
    w_fc2.data = d_fc2_i8.get();
    w_fc2.scales = d_fc2_sc.get();
    w_fc2.rows = k_hidden;
    w_fc2.cols = k_inter;
    w_fc2.format = weights::QuantFormat::int8;

    const nn::RmsNorm<Bf16> norm{reinterpret_cast<const Bf16*>(d_nw_bf16.get()), 1e-6f};
    const nn::Mlp mlp{
        .fc1 = nn::Linear{w_fc1, nullptr, &ctx.facts, &ctx.paths},
        .up = {},
        .fc2 = nn::Linear{w_fc2, nullptr, &ctx.facts, &ctx.paths},
        .act = Activation::swiglu,
    };

    DeviceArray<uint16_t> d_x(to_bf16(x_f));
    DeviceArray<uint16_t> d_y(static_cast<std::size_t>(k_max_m) * k_hidden);

    nn::Ctx meas = nn::Ctx::measure();
    {
        auto sc = meas.scope();
        const nn::Tensor<const __nv_bfloat16> tx{nullptr, k_max_m, k_hidden};
        const nn::Tensor<__nv_bfloat16> ty{nullptr, k_max_m, k_hidden};
        mlp.forward(meas, norm, tx, ty);
    }
    const std::size_t scratch_bytes = std::max<std::size_t>(meas.total_bytes(), 4096u);
    cuda::Arena scratch(scratch_bytes);

    auto run_forward = [&](int m, std::size_t* out_peak = nullptr) {
        nn::Ctx c = nn::Ctx::over(scratch.data(), scratch.capacity_bytes(), ctx.stream.get(), {},
                                  q8_ws);
        auto sc = c.scope();
        const nn::Tensor<const __nv_bfloat16> tx{
            reinterpret_cast<const __nv_bfloat16*>(d_x.get()), m, k_hidden};
        const nn::Tensor<__nv_bfloat16> ty{
            reinterpret_cast<__nv_bfloat16*>(d_y.get()), m, k_hidden};
        mlp.forward(c, norm, tx, ty);
        if (out_peak != nullptr) *out_peak = c.total_bytes();
    };
    auto poison_all = [&] {
        d_y.poison_nan(ctx.stream.get());
        CUDA_CHECK(cudaMemsetAsync(scratch.data(), 0xFF, scratch.capacity_bytes(), ctx.stream.get()));
    };
    auto download_prefix_f64 = [&](int m) {
        const auto h = bf16_download(d_y);
        std::vector<double> out(static_cast<std::size_t>(m) * k_hidden);
        for (std::size_t i = 0; i < out.size(); ++i) {
            SEPPIA_TEST_CHECK(std::isfinite(h[i]));
            out[i] = static_cast<double>(h[i]);
        }
        return out;
    };

    poison_all();
    run_forward(1);
    ctx.sync();
    const std::vector<double> eager_m1 = download_prefix_f64(1);

    poison_all();
    std::size_t exec_peak_m4 = 0;
    run_forward(4, &exec_peak_m4);
    ctx.sync();
    SEPPIA_TEST_EQ(exec_peak_m4, meas.total_bytes());
    const std::vector<double> eager_m4 = download_prefix_f64(4);

    perf::GraphStats gstats;
    cuda::GraphCache<GraphKey, std::monostate> cache(2);

    for (int rep = 0; rep < 3; ++rep) {
        for (int m : {1, 4}) {
            poison_all();
            const GraphKey key{m, 0};
            const auto res =
                cuda::capture_or_replay(cache, key, ctx.stream.get(), [&] { run_forward(m); });
            cuda::record_graph_outcome(gstats, res, "residency_graph_fallback");
            ctx.sync();

            SEPPIA_TEST_CHECK(res.status != cuda::GraphReplay::fallback);
            if (rep == 0) {
                SEPPIA_TEST_CHECK(res.status == cuda::GraphReplay::captured);
            } else {
                SEPPIA_TEST_CHECK(res.status == cuda::GraphReplay::hit);
            }

            const auto got_all = bf16_download(d_y);
            const std::vector<float> got(got_all.begin(),
                                         got_all.begin() + static_cast<std::ptrdiff_t>(m * k_hidden));
            const auto& ref = (m == 1) ? eager_m1 : eager_m4;
            SEPPIA_TEST_EQ(rel_l2(got, ref), 0.0);
            SEPPIA_TEST_NEAR(rms_ratio(got, ref), 1.0, 1e-12);
        }
    }

    SEPPIA_TEST_CHECK(gstats.seen.load(std::memory_order_acquire));
    SEPPIA_TEST_CHECK(!gstats.off.load(std::memory_order_acquire));
    SEPPIA_TEST_EQ(gstats.captures.load(std::memory_order_acquire), 2);
    SEPPIA_TEST_EQ(gstats.replays.load(std::memory_order_acquire), 6);

    poison_all();
    const auto evict_res = cuda::capture_or_replay(cache, GraphKey{2, 1}, ctx.stream.get(),
                                                    [&] { run_forward(2); });
    ctx.sync();
    SEPPIA_TEST_CHECK(evict_res.status == cuda::GraphReplay::captured);
    SEPPIA_TEST_EQ(cache.entries.size(), std::size_t{2});
    SEPPIA_TEST_CHECK(!cache.contains(GraphKey{1, 0}));
    SEPPIA_TEST_CHECK(cache.contains(GraphKey{4, 0}));
    SEPPIA_TEST_CHECK(cache.contains(GraphKey{2, 1}));

    const std::size_t snap_bytes = d_x.bytes() + d_fc1_i8.bytes() + d_fc2_i8.bytes();
    tier::Settings tset{};
    tset.host_mode = tier::HostMode::fixed_bytes;
    tset.host_budget_bytes = snap_bytes * 2u;
    tset.min_park_tokens = 4;
    tier::Fingerprint fp{};
    fp.model_hash = 0x5E991A0000000001ULL;
    auto store = tier::make(tset, fp, snap_bytes);
    SEPPIA_TEST_CHECK(store != nullptr);

    const std::array<ConstDeviceSpan, 3> src_spans = {
        ConstDeviceSpan{d_x.get(), d_x.bytes()},
        ConstDeviceSpan{d_fc1_i8.get(), d_fc1_i8.bytes()},
        ConstDeviceSpan{d_fc2_i8.get(), d_fc2_i8.bytes()},
    };
    tier::Entry entry{};
    entry.tokens = {10, 20, 30, 40, 50, 60};
    const auto parked_id = store->park(std::move(entry), src_spans, ctx.stream.get());
    SEPPIA_TEST_CHECK(parked_id.has_value());

    d_x.poison(0xAA, ctx.stream.get());
    d_fc1_i8.poison(0x55, ctx.stream.get());
    d_fc2_i8.poison(0x33, ctx.stream.get());
    ctx.sync();

    const std::array<DeviceSpan, 3> dst_spans = {
        DeviceSpan{d_x.get(), d_x.bytes()},
        DeviceSpan{d_fc1_i8.get(), d_fc1_i8.bytes()},
        DeviceSpan{d_fc2_i8.get(), d_fc2_i8.bytes()},
    };
    SEPPIA_TEST_CHECK(store->restore(*parked_id, dst_spans, ctx.stream.get()));

    poison_all();
    const auto post_res =
        cuda::capture_or_replay(cache, GraphKey{4, 0}, ctx.stream.get(), [&] { run_forward(4); });
    ctx.sync();
    SEPPIA_TEST_CHECK(post_res.status == cuda::GraphReplay::hit);

    const auto post_y = bf16_download(d_y);
    SEPPIA_TEST_EQ(rel_l2(post_y, eager_m4), 0.0);
    SEPPIA_TEST_NEAR(rms_ratio(post_y, eager_m4), 1.0, 1e-12);

    store->clear();
    cache.clear(ctx.stream.get());

    static_assert(!std::is_copy_constructible_v<cuda::StreamFork>);
    static_assert(!std::is_copy_assignable_v<cuda::StreamFork>);
    static_assert(std::is_move_constructible_v<cuda::StreamFork>);
    static_assert(std::is_move_assignable_v<cuda::StreamFork>);
    {
        cuda::OwnedStream side = cuda::OwnedStream::create(false);
        cuda::Event ev_start = cuda::Event::create();
        cuda::Event ev_done = cuda::Event::create();
        cuda::Event empty_ev;
        SEPPIA_TEST_THROWS(
            (void)cuda::StreamFork(ctx.stream.get(), ctx.stream.get(), ev_start, ev_done),
            std::invalid_argument);
        SEPPIA_TEST_THROWS((void)cuda::StreamFork(ctx.stream.get(), side.get(), ev_start, empty_ev),
                           std::invalid_argument);
        DeviceArray<uint8_t> mark_a(1);
        DeviceArray<uint8_t> mark_b(1);
        mark_a.poison(0, ctx.stream.get());
        mark_b.poison(0, ctx.stream.get());
        cuda::Graph fork_graph;
        fork_graph.capture(ctx.stream.get(), [&] {
            cuda::StreamFork fork(ctx.stream.get(), side.get(), ev_start, ev_done);
            cuda::StreamFork moved = std::move(fork);
            SEPPIA_TEST_CHECK(!fork.is_active());
            SEPPIA_TEST_CHECK(moved.is_active());
            mark_a.poison(42, moved.stream());
            moved.mark_done();
            mark_b.poison(77, ctx.stream.get());
            moved.join();
            SEPPIA_TEST_CHECK(!moved.is_active());
        });
        fork_graph.instantiate(ctx.stream.get());
        fork_graph.launch(ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_EQ(mark_a.download().front(), uint8_t{42});
        SEPPIA_TEST_EQ(mark_b.download().front(), uint8_t{77});
        fork_graph.release();
    }
}

}  // namespace

int main() {
    if (!require_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("residency_and_graph_parity", [] {
        GpuContext ctx;
        TestQ8Workspace q8_ws(ctx.stream.get());
        // Warm CUDA context + cuBLASLt singleton handles before capturing steady-state VramScope baseline.
        verify_graph_and_park_restore_parity(ctx, q8_ws.view());
        ctx.sync();

        VramScope vram;
        verify_graph_admission(ctx);
        verify_vmm_heap_residency(ctx);
        verify_graph_and_park_restore_parity(ctx, q8_ws.view());
        ctx.sync();
        vram.check_clean("residency_and_graph_parity");

        std::printf("PASS residency_and_graph_parity: eager==graph (3x rel_l2=0), VMM grow/shrink/trim, "
                    "tier park->poison->restore parity, VramScope clean\n");
    });
}
