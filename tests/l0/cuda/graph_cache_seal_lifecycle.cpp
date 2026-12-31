#include "l0_harness.h"

#include "core/perf.h"
#include "cuda/buffer.h"
#include "cuda/check.h"
#include "cuda/graph_cache.h"
#include "cuda/probe.h"
#include "kernels/common/tree_spec.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "mem/admission.h"
#include "models/common/model.h"
#include "moe/cache.h"
#include "nn/batch.h"
#include "nn/dispatch.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;

void test_graph_cache_partition_seal_and_adl_note(const GpuContext& ctx) {
    perf::state().reset();
    cuda::DeviceBuffer buf(1024);
    cuda::GraphCache<nn::StepKey> cache{8};

    const nn::StepKey k_ind{
        .bucket_rows = 4,
        .bucket_slots = 1,
        .head_kind = static_cast<std::uint8_t>(nn::HeadSamplePath::pruned_argmax),
        .step_kind = static_cast<std::uint8_t>(nn::StepKind::solo_verify_only),
        .kv_format = static_cast<std::uint8_t>(kv::Format::seal4),
        .flags = 0x3u,
        .kv_generation = 2u,
        .family_bits = 0x11ull,
        .direct_experts = false,
    };
    nn::StepKey k_dir = k_ind;
    k_dir.direct_experts = true;
    nn::StepKey k_miss_ind = k_ind;
    k_miss_ind.bucket_rows = 8;
    nn::StepKey k_miss_dir = k_miss_ind;
    k_miss_dir.direct_experts = true;

    const auto r1 = cuda::prepare_graph(cache, k_ind, ctx.stream.get(), [&] {
        CUDA_CHECK(cudaMemsetAsync(buf.data(), 0x11, buf.bytes(), ctx.stream.get()));
    });
    const auto r2 = cuda::prepare_graph(cache, k_dir, ctx.stream.get(), [&] {
        CUDA_CHECK(cudaMemsetAsync(buf.data(), 0x22, buf.bytes(), ctx.stream.get()));
    });
    SEPPIA_TEST_EQ(r1.status, cuda::GraphReplay::captured);
    SEPPIA_TEST_EQ(r2.status, cuda::GraphReplay::captured);
    SEPPIA_TEST_CHECK(cache.any_of([](const auto& e) { return !e.key.direct_experts; }));
    SEPPIA_TEST_CHECK(cache.any_of([](const auto& e) { return e.key.direct_experts; }));

    cache.set_max_entries(16);
    SEPPIA_TEST_EQ(cache.max_entries(), std::size_t{16});

    cache.seal();
    SEPPIA_TEST_CHECK(cache.is_sealed());
    SEPPIA_TEST_CHECK(cache.is_sealed(k_ind));
    SEPPIA_TEST_CHECK(cache.is_sealed(k_dir));
    SEPPIA_TEST_CHECK(cache.is_sealed(k_miss_ind));
    SEPPIA_TEST_CHECK(cache.is_sealed(k_miss_dir));

    bool fallback_emitted = false;
    perf::GraphStats metric{};
    const auto miss = cuda::replay_or_emit(
        cache, k_miss_ind, ctx.stream.get(), metric, "sentinel_fallback_tag", "sealed", [&] {
            fallback_emitted = true;
            CUDA_CHECK(cudaMemsetAsync(buf.data(), 0x33, buf.bytes(), ctx.stream.get()));
        });
    SEPPIA_TEST_CHECK(fallback_emitted);
    SEPPIA_TEST_EQ(miss.status, cuda::GraphReplay::fallback);
    SEPPIA_TEST_CHECK(miss.error != nullptr &&
                      std::string_view(miss.error) == "graph_cache_sealed");

    const auto notes = perf::state().snapshot_notes();
    bool saw_blocked = false;
    bool saw_dup_fallback = false;
    for (const auto& [tag, count] : notes) {
        if (tag == "graph_live_capture_blocked" && count >= 1u) saw_blocked = true;
        if (tag == "sentinel_fallback_tag" && count >= 1u) saw_dup_fallback = true;
    }
    SEPPIA_TEST_CHECK(saw_blocked);
    SEPPIA_TEST_CHECK(!saw_dup_fallback);
    const std::string warnings = perf::state().format_warnings();
    SEPPIA_TEST_CHECK(warnings.find("rows=8") != std::string::npos);
    SEPPIA_TEST_CHECK(warnings.find("direct=0") != std::string::npos);

    cache.unseal_partition(0);
    SEPPIA_TEST_CHECK(!cache.is_sealed(k_miss_ind));
    SEPPIA_TEST_CHECK(cache.is_sealed(k_miss_dir));

    const auto r3 = cuda::capture_or_replay(cache, k_miss_ind, ctx.stream.get(), [&] {
        CUDA_CHECK(cudaMemsetAsync(buf.data(), 0x44, buf.bytes(), ctx.stream.get()));
    });
    SEPPIA_TEST_EQ(r3.status, cuda::GraphReplay::captured);

    const auto still_sealed = cuda::capture_or_replay(cache, k_miss_dir, ctx.stream.get(), [&] {
        CUDA_CHECK(cudaMemsetAsync(buf.data(), 0x55, buf.bytes(), ctx.stream.get()));
    });
    SEPPIA_TEST_EQ(still_sealed.status, cuda::GraphReplay::fallback);
    SEPPIA_TEST_CHECK(still_sealed.error != nullptr &&
                      std::string_view(still_sealed.error) == "graph_cache_sealed");

    cache.seal();
    SEPPIA_TEST_CHECK(cache.is_sealed(k_miss_ind));

    cache.clear(ctx.stream.get());
    SEPPIA_TEST_CHECK(!cache.is_sealed());
    SEPPIA_TEST_EQ(cache.size(), std::size_t{0});
    ctx.sync();
}

void test_moe_tier_dispatch_flip_unseal_and_exhausted_unwind(const GpuContext& ctx) {
    perf::state().reset();
    cuda::DeviceBuffer buf(512);
    cuda::GraphCache<nn::StepKey> cache{16};

    const nn::StepKey k_dir{.bucket_rows = 1, .bucket_slots = 1, .direct_experts = true};
    const nn::StepKey k_ind{.bucket_rows = 2, .bucket_slots = 1, .direct_experts = false};
    const auto cap = cuda::prepare_graph(cache, k_dir, ctx.stream.get(), [&] {
        CUDA_CHECK(cudaMemsetAsync(buf.data(), 0xAA, buf.bytes(), ctx.stream.get()));
    });
    SEPPIA_TEST_EQ(cap.status, cuda::GraphReplay::captured);
    cache.seal();

    auto note_count = [](std::string_view tag_want) -> std::uint64_t {
        for (const auto& [tag, count] : perf::state().snapshot_notes()) {
            if (tag == tag_want) return count;
        }
        return 0u;
    };

    models::MoeTier tier{};
    tier.graphs = &cache;
    tier.stream = ctx.stream.get();
    tier.direct_experts = true;

    tier.bind_expert_dispatch(false, false, true);
    SEPPIA_TEST_CHECK(!tier.direct_experts);
    SEPPIA_TEST_CHECK(!tier.has_remapped_experts());
    SEPPIA_TEST_CHECK(cache.is_partition_sealed(0));
    SEPPIA_TEST_CHECK(cache.is_partition_sealed(1));
    SEPPIA_TEST_EQ(note_count("graph_cache_unsealed_dispatch_flip"), std::uint64_t{0});

    moe::Cache moe_cache{};
    tier.cache = &moe_cache;
    tier.refresh_stats();
    SEPPIA_TEST_CHECK(!tier.has_remapped_experts());

    moe_cache.planes.emplace_back();
    tier.bind_expert_dispatch(true, false, false);
    SEPPIA_TEST_CHECK(tier.direct_experts);
    SEPPIA_TEST_CHECK(!tier.has_remapped_experts());
    SEPPIA_TEST_CHECK(cache.is_partition_sealed(0));
    SEPPIA_TEST_CHECK(cache.is_partition_sealed(1));
    SEPPIA_TEST_EQ(note_count("graph_cache_unsealed_dispatch_flip"), std::uint64_t{0});

    tier.bind_expert_dispatch(false, false, false);
    SEPPIA_TEST_CHECK(!tier.direct_experts);
    SEPPIA_TEST_CHECK(tier.has_remapped_experts());
    SEPPIA_TEST_CHECK(!cache.is_partition_sealed(0));
    SEPPIA_TEST_CHECK(cache.is_partition_sealed(1));
    SEPPIA_TEST_EQ(note_count("graph_cache_unsealed_dispatch_flip"), std::uint64_t{1});
    SEPPIA_TEST_CHECK(perf::state().format_warnings().find("remapped") != std::string::npos);

    {
        cuda::DeviceBuffer transient(std::size_t{1} << 20);
        const auto live_pressure = cuda::capture_or_replay(cache, k_ind, ctx.stream.get(), [&]() {
            CUDA_CHECK(cudaMemsetAsync(transient.data(), 0x01, 256, ctx.stream.get()));
            throw mem::Exhausted(mem::Resource{mem::ResourceKind::device},
                                 "simulated_live_vram_exhausted");
        });
        SEPPIA_TEST_EQ(live_pressure.status, cuda::GraphReplay::fallback);
        SEPPIA_TEST_CHECK(live_pressure.error != nullptr &&
                          std::string_view(live_pressure.error) == "vram_pressure");
        SEPPIA_TEST_CHECK(!cache.contains(k_ind));
    }

    cudaStreamCaptureStatus status = cudaStreamCaptureStatusActive;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream.get(), &status));
    SEPPIA_TEST_EQ(status, cudaStreamCaptureStatusNone);

    bool caught_exhausted = false;
    try {
        cuda::DeviceBuffer transient(std::size_t{1} << 20);
        cache.prepare(0, [&]() {
            (void)cuda::capture_or_replay(cache, k_ind, ctx.stream.get(), [&]() {
                CUDA_CHECK(cudaMemsetAsync(transient.data(), 0x01, 256, ctx.stream.get()));
                throw mem::Exhausted(mem::Resource{mem::ResourceKind::device},
                                     "simulated_mid_rewarm_vram_exhausted");
            });
        });
    } catch (const mem::Exhausted&) {
        caught_exhausted = true;
    }
    SEPPIA_TEST_CHECK(caught_exhausted);
    SEPPIA_TEST_CHECK(!cache.is_preparing());
    SEPPIA_TEST_CHECK(!cache.contains(k_ind));

    status = cudaStreamCaptureStatusActive;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream.get(), &status));
    SEPPIA_TEST_EQ(status, cudaStreamCaptureStatusNone);

    const auto cap_ind = cuda::capture_or_replay(cache, k_ind, ctx.stream.get(), [&] {
        CUDA_CHECK(cudaMemsetAsync(buf.data(), 0xBB, buf.bytes(), ctx.stream.get()));
    });
    SEPPIA_TEST_EQ(cap_ind.status, cuda::GraphReplay::captured);
    cache.seal();

    tier.bind_expert_dispatch(true, false, false);
    SEPPIA_TEST_CHECK(tier.direct_experts);
    SEPPIA_TEST_CHECK(!tier.has_remapped_experts());
    SEPPIA_TEST_CHECK(cache.is_partition_sealed(0));
    SEPPIA_TEST_CHECK(cache.is_partition_sealed(1));
    SEPPIA_TEST_EQ(note_count("graph_cache_unsealed_dispatch_flip"), std::uint64_t{1});

    tier.bind_expert_dispatch(false, true, false);
    SEPPIA_TEST_CHECK(!tier.direct_experts);
    SEPPIA_TEST_CHECK(tier.has_remapped_experts());
    SEPPIA_TEST_CHECK(!cache.contains(k_dir));
    SEPPIA_TEST_CHECK(cache.contains(k_ind));
    cache.seal();

    perf::state().reset();
    tier.bind_expert_dispatch(true, false, false);
    SEPPIA_TEST_CHECK(tier.direct_experts);
    SEPPIA_TEST_CHECK(!tier.has_remapped_experts());
    SEPPIA_TEST_CHECK(cache.is_partition_sealed(0));
    SEPPIA_TEST_CHECK(!cache.is_partition_sealed(1));
    SEPPIA_TEST_EQ(note_count("graph_cache_unsealed_dispatch_flip"), std::uint64_t{1});
    SEPPIA_TEST_CHECK(perf::state().format_warnings().find("direct") != std::string::npos);

    const auto cap_dir_again = cuda::capture_or_replay(cache, k_dir, ctx.stream.get(), [&] {
        CUDA_CHECK(cudaMemsetAsync(buf.data(), 0xCC, buf.bytes(), ctx.stream.get()));
    });
    SEPPIA_TEST_EQ(cap_dir_again.status, cuda::GraphReplay::captured);

    nn::StepKey k_ind_miss = k_ind;
    k_ind_miss.bucket_rows = 4;
    const auto blocked_ind = cuda::capture_or_replay(cache, k_ind_miss, ctx.stream.get(), [&] {
        CUDA_CHECK(cudaMemsetAsync(buf.data(), 0xDD, buf.bytes(), ctx.stream.get()));
    });
    SEPPIA_TEST_EQ(blocked_ind.status, cuda::GraphReplay::fallback);
    SEPPIA_TEST_CHECK(blocked_ind.error != nullptr &&
                      std::string_view(blocked_ind.error) == "graph_cache_sealed");

    cache.clear(ctx.stream.get());
    ctx.sync();
}

void test_tree_topk_stride_slice_matches_oracle(const GpuContext& ctx) {
    namespace head = seppia::kernels::head;
    constexpr int k_nodes = 8;
    constexpr int k_full = head::pruned::k_max_top_k;
    constexpr int k_req = 10;

    const kernels::TreeSpec h_ts = kernels::make_linear_tree_spec(k_nodes);
    std::vector<int32_t> h_ids_full(static_cast<std::size_t>(k_nodes) * k_full, 0);
    std::vector<float> h_vals_full(static_cast<std::size_t>(k_nodes) * k_full, -100.0f);
    std::vector<int32_t> h_ids_compact(static_cast<std::size_t>(k_nodes) * k_req, 0);
    std::vector<float> h_vals_compact(static_cast<std::size_t>(k_nodes) * k_req, -100.0f);

    for (int r = 0; r < k_nodes; ++r) {
        for (int c = 0; c < k_full; ++c) {
            const int32_t tok = (c == 0) ? 0 : (100 + r * 100 + c);
            const float val = 10.0f - static_cast<float>(c) * 0.5f;
            h_ids_full[static_cast<std::size_t>(r) * k_full + static_cast<std::size_t>(c)] = tok;
            h_vals_full[static_cast<std::size_t>(r) * k_full + static_cast<std::size_t>(c)] = val;
            if (c < k_req) {
                h_ids_compact[static_cast<std::size_t>(r) * k_req + static_cast<std::size_t>(c)] =
                    tok;
                h_vals_compact[static_cast<std::size_t>(r) * k_req + static_cast<std::size_t>(c)] =
                    val;
            }
        }
    }

    cuda::DeviceBuffer d_ts(sizeof(kernels::TreeSpec));
    cuda::DeviceBuffer d_ids_full(h_ids_full.size() * sizeof(int32_t));
    cuda::DeviceBuffer d_vals_full(h_vals_full.size() * sizeof(float));
    cuda::DeviceBuffer d_ids_sliced(h_ids_compact.size() * sizeof(int32_t));
    cuda::DeviceBuffer d_vals_sliced(h_vals_compact.size() * sizeof(float));
    cuda::DeviceBuffer d_ids_oracle(h_ids_compact.size() * sizeof(int32_t));
    cuda::DeviceBuffer d_vals_oracle(h_vals_compact.size() * sizeof(float));

    struct OutPack {
        head::Acceptance accept{};
        kernels::TreeCommit commit{};
        int32_t emitted[k_nodes]{};
    };
    cuda::DeviceBuffer d_out_sliced(sizeof(OutPack));
    cuda::DeviceBuffer d_out_oracle(sizeof(OutPack));

    const Stream s = ctx.stream.get();
    d_out_sliced.zero_async(s);
    d_out_oracle.zero_async(s);
    d_ts.copy_from_host_async(&h_ts, sizeof(h_ts), s);
    d_ids_full.copy_from_host_async(h_ids_full.data(), d_ids_full.bytes(), s);
    d_vals_full.copy_from_host_async(h_vals_full.data(), d_vals_full.bytes(), s);
    d_ids_oracle.copy_from_host_async(h_ids_compact.data(), d_ids_oracle.bytes(), s);
    d_vals_oracle.copy_from_host_async(h_vals_compact.data(), d_vals_oracle.bytes(), s);

    CUDA_CHECK(cudaMemcpy2DAsync(
        d_ids_sliced.data(), static_cast<std::size_t>(k_req) * sizeof(int32_t), d_ids_full.data(),
        static_cast<std::size_t>(k_full) * sizeof(int32_t),
        static_cast<std::size_t>(k_req) * sizeof(int32_t), k_nodes, cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpy2DAsync(
        d_vals_sliced.data(), static_cast<std::size_t>(k_req) * sizeof(float), d_vals_full.data(),
        static_cast<std::size_t>(k_full) * sizeof(float),
        static_cast<std::size_t>(k_req) * sizeof(float), k_nodes, cudaMemcpyDeviceToDevice, s));

    const head::SamplingParams sp{.temperature = 0.7f, .top_k = k_req, .top_p = 0.95f, .softcap = 0.0f};
    auto* out_s = static_cast<OutPack*>(d_out_sliced.data());
    auto* out_o = static_cast<OutPack*>(d_out_oracle.data());
    head::verify_accept_tree_topk(static_cast<const int32_t*>(d_ids_sliced.data()),
                                  static_cast<const float*>(d_vals_sliced.data()), k_req,
                                  static_cast<const kernels::TreeSpec*>(d_ts.data()), sp, 42ull,
                                  7ull, &out_s->accept, &out_s->commit, out_s->emitted, s);
    head::verify_accept_tree_topk(static_cast<const int32_t*>(d_ids_oracle.data()),
                                  static_cast<const float*>(d_vals_oracle.data()), k_req,
                                  static_cast<const kernels::TreeSpec*>(d_ts.data()), sp, 42ull,
                                  7ull, &out_o->accept, &out_o->commit, out_o->emitted, s);

    OutPack h_s{};
    OutPack h_o{};
    CUDA_CHECK(cudaMemcpyAsync(&h_s, d_out_sliced.data(), sizeof(h_s), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(&h_o, d_out_oracle.data(), sizeof(h_o), cudaMemcpyDeviceToHost, s));
    ctx.sync();

    SEPPIA_TEST_EQ(h_s.accept.accepted, h_o.accept.accepted);
    SEPPIA_TEST_EQ(h_s.commit.count, h_o.commit.count);
    for (int i = 0; i < h_o.commit.count; ++i) {
        SEPPIA_TEST_EQ(h_s.commit.path[i], h_o.commit.path[i]);
    }
    for (int i = 0; i <= h_o.accept.accepted; ++i) {
        SEPPIA_TEST_EQ(h_s.emitted[i], h_o.emitted[i]);
    }
}

}  // namespace

int main() {
    if (!require_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("graph_cache_seal_lifecycle", [] {
        GpuContext ctx;
        VramScope vram;
        test_graph_cache_partition_seal_and_adl_note(ctx);
        test_moe_tier_dispatch_flip_unseal_and_exhausted_unwind(ctx);
        test_tree_topk_stride_slice_matches_oracle(ctx);
        ctx.sync();
        vram.check_clean("graph_cache_seal_lifecycle");
    });
}
