#include "l0_harness.h"

#include "cuda/probe.h"
#include "cuda/check.h"
#include "cuda/graph.h"
#include "cuda/buffer.h"
#include "core/perf.h"
#include "cuda/stream.h"
#include "cuda/graph_cache.h"
#include "nn/batch.h"
#include "nn/logprob.h"
#include "nn/sampler.h"
#include "vision/encode.h"
#include "seppia/gpu.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;

void test_graph_destroyed_stream_and_multistream() {
    cuda::DeviceBuffer buf(4096);
    cuda::Graph graph;
    {
        auto s_a = cuda::OwnedStream::create();
        auto s_b = cuda::OwnedStream::create();
        graph.capture(s_a.get(), [&] {
            CUDA_CHECK(cudaMemsetAsync(buf.data(), 0x5A, buf.bytes(), s_a.get()));
        });
        graph.instantiate(s_a.get());
        graph.launch(s_a.get());
        graph.launch(s_b.get());
    }
    graph.reset();
    SEPPIA_TEST_CHECK(cuda::memory_ledger().snapshot().healthy);
    SEPPIA_TEST_EQ(cudaPeekAtLastError(), cudaSuccess);

    std::vector<uint8_t> host(buf.bytes(), 0);
    CUDA_CHECK(cudaMemcpy(host.data(), buf.data(), buf.bytes(), cudaMemcpyDeviceToHost));
    for (uint8_t v : host) SEPPIA_TEST_EQ(v, static_cast<uint8_t>(0x5A));
}

void test_graph_capture_exception_and_cache_bind(const GpuContext& ctx) {
    cuda::DeviceBuffer buf(256);
    cuda::Graph graph;
    bool caught_original = false;
    try {
        graph.capture(ctx.stream.get(), [&] {
            CUDA_CHECK(cudaMemsetAsync(buf.data(), 0x11, buf.bytes(), ctx.stream.get()));
            throw std::runtime_error("sentinel_capture_abort");
        });
    } catch (const std::runtime_error& err) {
        caught_original = (std::string(err.what()) == "sentinel_capture_abort");
    }
    SEPPIA_TEST_CHECK(caught_original);

    cudaStreamCaptureStatus status = cudaStreamCaptureStatusActive;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream.get(), &status));
    SEPPIA_TEST_EQ(status, cudaStreamCaptureStatusNone);
    SEPPIA_TEST_CHECK(cuda::memory_ledger().snapshot().healthy);

    perf::state().reset();
    cuda::GraphCache<nn::StepKey> cache;
    const nn::StepKey k1{.bucket_rows = 1, .direct_experts = false};
    const nn::StepKey k1_direct{.bucket_rows = 1, .direct_experts = true};
    const auto res = cuda::capture_or_replay(cache, k1, ctx.stream.get(), [&] {
        CUDA_CHECK(cudaMemsetAsync(buf.data(), 0x22, buf.bytes(), ctx.stream.get()));
    });
    SEPPIA_TEST_CHECK(res.status == cuda::GraphReplay::captured);
    SEPPIA_TEST_EQ(perf::state().live_graph_instantiations.load(std::memory_order_relaxed),
                   uint64_t{1});
    SEPPIA_TEST_EQ(cache.size(), std::size_t{1});
    SEPPIA_TEST_CHECK(!cache.contains(k1_direct));
    const auto res_direct = cuda::capture_or_replay(cache, k1_direct, ctx.stream.get(), [&] {
        CUDA_CHECK(cudaMemsetAsync(buf.data(), 0x33, buf.bytes(), ctx.stream.get()));
    });
    SEPPIA_TEST_CHECK(res_direct.status == cuda::GraphReplay::captured);
    SEPPIA_TEST_EQ(cache.size(), std::size_t{2});
    SEPPIA_TEST_EQ(perf::state().live_graph_instantiations.load(std::memory_order_relaxed),
                   uint64_t{2});
    const auto res_hit = cuda::capture_or_replay(cache, k1, ctx.stream.get(), [] {
        throw std::logic_error("unexpected recapture");
    });
    SEPPIA_TEST_EQ(res_hit.status, cuda::GraphReplay::hit);
    SEPPIA_TEST_EQ(perf::state().live_graph_instantiations.load(std::memory_order_relaxed),
                   uint64_t{2});
    cache.trim_where([](const auto& e) { return !e.key.direct_experts; }, ctx.stream.get());
    SEPPIA_TEST_EQ(cache.size(), std::size_t{1});
    SEPPIA_TEST_CHECK(cache.contains(k1_direct));
    cache.trim_where([](const auto& e) { return e.key.direct_experts; }, ctx.stream.get());
    SEPPIA_TEST_EQ(cache.size(), std::size_t{0});
    ctx.sync();
}

void test_logprob_capture_abort_and_reinit(const GpuContext& ctx) {
    constexpr int k_vocab = 256;
    cuda::DeviceBuffer logits(static_cast<std::size_t>(k_vocab) * sizeof(float));
    logits.zero_async(ctx.stream.get());
    {
        nn::LogprobCapture cap;
        std::string err;
        SEPPIA_TEST_CHECK(cap.init(k_vocab, 4, 2, k_vocab, &err));
        cap.capture(static_cast<const float*>(logits.data()), ctx.stream.get());
        SEPPIA_TEST_CHECK(cap.init(k_vocab, 4, 2, k_vocab, &err));
        cap.capture(static_cast<const float*>(logits.data()), ctx.stream.get());
    }
    SEPPIA_TEST_EQ(cudaPeekAtLastError(), cudaSuccess);
    ctx.sync();
}

void test_sampler_stage_fence_and_unwind(const GpuContext& ctx) {
    {
        nn::SlotSampler sampler;
        sampler.init(256, 2, 4, ctx.stream.get());
        sampler.stage_prefill_slot(0, 10, 1, ctx.stream.get());
        sampler.stage_prefill_slot(1, 20, 2, ctx.stream.get());
        ctx.sync();

        nn::SlotInput got{};
        CUDA_CHECK(cudaMemcpy(&got, sampler.slot_inputs_dev(), sizeof(got), cudaMemcpyDeviceToHost));
        SEPPIA_TEST_EQ(got.slot_id, 1);
        SEPPIA_TEST_EQ(got.seq_tokens, 20);
        SEPPIA_TEST_EQ(got.draft_tokens, 1);

        sampler.stage_prefill_slot(0, 30, 1, ctx.stream.get());
    }
    SEPPIA_TEST_EQ(cudaPeekAtLastError(), cudaSuccess);
    ctx.sync();
}

void test_layer_streamer_unwind(const GpuContext& ctx) {
    namespace vh = vision;
    constexpr std::size_t k_slot_bytes = 64u << 10;
    vh::LayerStreamer streamer;
    {
        vh::WeightStorage st{};
        st.total_bytes = 3u * k_slot_bytes;
        auto pin = cuda::try_pin(st.total_bytes);
        if (pin.has_value()) {
            st.host_pinned = std::move(*pin);
            std::memset(st.host_pinned.data(), 0x3C, st.total_bytes);
        } else {
            st.host_fallback.resize(st.total_bytes);
            std::memset(st.host_fallback.data(), 0x3C, st.total_bytes);
        }

        cuda::DeviceBuffer stage_dev(2u * k_slot_bytes);
        vh::StageBuffer stage{};
        stage.base = static_cast<std::byte*>(stage_dev.data());
        stage.total_bytes = stage_dev.bytes();
        stage.slot_stride_bytes = k_slot_bytes;

        bool caught = false;
        try {
            auto lease = streamer.start_prologue_and_layer0(st, stage, 0, k_slot_bytes, k_slot_bytes,
                                                            k_slot_bytes, 2, ctx.stream.get());
            SEPPIA_TEST_CHECK(static_cast<bool>(lease));
            throw std::runtime_error("streamer_unwind");
        } catch (const std::runtime_error&) {
            caught = true;
        }
        SEPPIA_TEST_CHECK(caught);
    }
    SEPPIA_TEST_EQ(cudaPeekAtLastError(), cudaSuccess);
    ctx.sync();
}

void test_gpu_read_preserves_device() {
    int before = -1;
    CUDA_CHECK(cudaGetDevice(&before));
    const gpu::Facts facts = gpu::read(0);
    int after = -1;
    CUDA_CHECK(cudaGetDevice(&after));
    SEPPIA_TEST_CHECK(facts.sms > 0);
    SEPPIA_TEST_EQ(after, before);
}

}  // namespace

int main() {
    if (!require_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("core_stream_graph_lifecycle", [] {
        GpuContext ctx;
        VramScope vram;
        test_gpu_read_preserves_device();
        test_graph_destroyed_stream_and_multistream();
        test_graph_capture_exception_and_cache_bind(ctx);
        test_logprob_capture_abort_and_reinit(ctx);
        test_sampler_stage_fence_and_unwind(ctx);
        test_layer_streamer_unwind(ctx);
        ctx.sync();
        vram.check_clean("core_stream_graph_lifecycle");
    });
}
