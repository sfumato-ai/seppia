#include "cuda/arena.h"
#include "cuda/buffer.h"
#include "cuda/check.h"
#include "cuda/graph.h"
#include "cuda/heap.h"
#include "cuda/probe.h"
#include "cuda/stream.h"
#include "cuda/vmm.h"
#include "core/math.h"
#include "gpu_support.h"
#include "kernels/moe/cache.h"
#include "kernels/moe/moe.h"
#include "models/common/elastic.h"
#include "moe/cache_plan.h"
#include "moe/spill.h"
#include "models/common/reclaim.h"
#include "nn/ctx.h"
#include "nn/moe.h"
#include "seppia/gpu.h"
#include "test_support.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::models;
using namespace seppia::moe;

struct GpuCtx {
    cuda::OwnedStream stream;
    gpu::Facts facts{};
    gpu::Paths paths{};

    GpuCtx() {
        CUDA_CHECK(cudaSetDevice(0));
        stream = cuda::OwnedStream::create(false);
        facts = gpu::read(0);
        paths = mem::pick(facts, mem::Preset::auto_pick, {}).precision.paths;
    }
};

uint16_t f32_to_bf16_bits(float v) noexcept {
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &b, sizeof(bits));
    return bits;
}

float bf16_bits_to_f32(uint16_t bits) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16);
}

std::vector<uint8_t> make_random_mxfp4_matrix(int experts, int rows, int cols, uint32_t seed) {
    SEPPIA_TEST_CHECK((cols % 32) == 0);
    const std::size_t blocks_per_row = static_cast<std::size_t>(cols / 32);
    const std::size_t row_bytes = blocks_per_row * 17u;
    std::vector<uint8_t> out(static_cast<std::size_t>(experts) * static_cast<std::size_t>(rows) *
                             row_bytes);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> exp_dist(121, 126);
    for (std::size_t r = 0; r < static_cast<std::size_t>(experts) * static_cast<std::size_t>(rows);
         ++r) {
        uint8_t* rp = out.data() + r * row_bytes;
        for (std::size_t b = 0; b < blocks_per_row; ++b) {
            uint8_t* blk = rp + b * 17u;
            blk[0] = static_cast<uint8_t>(exp_dist(rng));
            for (int i = 1; i < 17; ++i) {
                blk[i] = static_cast<uint8_t>(byte_dist(rng));
            }
        }
    }
    return out;
}

std::vector<uint16_t> make_random_bf16_matrix(int rows, int cols, uint32_t seed) {
    std::vector<uint16_t> out(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
    for (uint16_t& v : out) v = f32_to_bf16_bits(dist(rng));
    return out;
}

double rel_l2_err(const std::vector<float>& a, const std::vector<float>& b) {
    SEPPIA_TEST_EQ(a.size(), b.size());
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        SEPPIA_TEST_CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d;
        den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return std::sqrt(num) / std::max(1e-6, std::sqrt(den));
}

struct SyntheticTwoLayerMoe {
    int hidden = 256;
    int inter = 128;
    int experts = 16;
    int top_k = 4;
    int vram_slots = 8;
    std::size_t w13_stride = 0;
    std::size_t w2_stride = 0;
    weights::MoeShape shape{};
    std::array<cuda::PinnedHost, 2> host_w13;
    std::array<cuda::PinnedHost, 2> host_w2;
    std::array<cuda::DeviceBuffer, 2> ref_w13;
    std::array<cuda::DeviceBuffer, 2> ref_w2;
    std::array<weights::Expert, 2> host_views{};
    std::array<weights::Expert, 2> ref_views{};

    explicit SyntheticTwoLayerMoe(Stream stream, int h = 256, int i_sz = 128, int e = 16,
                                  int k = 4, int slots = 8)
        : hidden(h), inter(i_sz), experts(e), top_k(k), vram_slots(slots) {
        shape.hidden = hidden;
        shape.inter = inter;
        shape.experts = experts;
        shape.top_k = top_k;
        shape.softcap_act = false;
        shape.act = Activation::swiglu;

        w13_stride = static_cast<std::size_t>(2 * inter) * static_cast<std::size_t>(hidden / 32) * 17u;
        w2_stride = static_cast<std::size_t>(hidden) * static_cast<std::size_t>(inter / 32) * 17u;
        const std::size_t w13_total = static_cast<std::size_t>(experts) * w13_stride;
        const std::size_t w2_total = static_cast<std::size_t>(experts) * w2_stride;

        for (int l = 0; l < 2; ++l) {
            auto w13_vec = make_random_mxfp4_matrix(experts, 2 * inter, hidden,
                                                    1000u + static_cast<uint32_t>(l) * 17u);
            auto w2_vec = make_random_mxfp4_matrix(experts, hidden, inter,
                                                   2000u + static_cast<uint32_t>(l) * 31u);
            auto p13 = cuda::try_pin(w13_total);
            auto p2 = cuda::try_pin(w2_total);
            SEPPIA_TEST_CHECK(p13.has_value() && p2.has_value());
            host_w13[l] = std::move(*p13);
            host_w2[l] = std::move(*p2);
            std::memcpy(host_w13[l].data(), w13_vec.data(), w13_total);
            std::memcpy(host_w2[l].data(), w2_vec.data(), w2_total);

            ref_w13[l] = cuda::DeviceBuffer(w13_total);
            ref_w2[l] = cuda::DeviceBuffer(w2_total);
            CUDA_CHECK(cudaMemcpyAsync(ref_w13[l].data(), host_w13[l].data(), w13_total,
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(ref_w2[l].data(), host_w2[l].data(), w2_total,
                                       cudaMemcpyHostToDevice, stream));

            weights::Expert ex{};
            ex.w13 = host_w13[l].data();
            ex.w2 = host_w2[l].data();
            ex.w13_format = weights::QuantFormat::mxfp4;
            ex.w2_format = weights::QuantFormat::mxfp4;
            ex.gate_up = weights::GateUpLayout::interleaved;
            ex.w13_layout = weights::ExpertLayout::row_major;
            ex.w2_layout = weights::ExpertLayout::row_major;
            host_views[l] = ex;

            weights::Expert rex = ex;
            rex.w13 = ref_w13[l].data();
            rex.w2 = ref_w2[l].data();
            ref_views[l] = rex;
        }
        cuda::sync_setup(stream);
    }

    SpillConfig make_config(bool use_vmm = true) const {
        SpillConfig cfg{};
        cfg.device_id = 0;
        cfg.max_decode_rows = 32;
        cfg.use_l2_prefetch = true;
        cfg.use_vmm = use_vmm;
        for (int l = 0; l < 2; ++l) {
            SpillLayerSpec d{};
            d.layer = l;
            d.vram_slots = vram_slots;
            d.slot_weight = (l == 0) ? 1.5f : 1.0f;
            d.w13_stride_bytes = w13_stride;
            d.w2_stride_bytes = w2_stride;
            d.host_experts = host_views[l];
            d.shape = shape;
            cfg.layers.push_back(d);
        }
        return cfg;
    }
};

void run_gpu_resident_decode(const GpuCtx& ctx, const weights::Expert& ex,
                             const weights::MoeShape& shape, int m, const uint16_t* d_x,
                             const int32_t* d_ids, const float* d_wts, float* d_out,
                             cuda::DeviceBuffer& act_buf, cuda::DeviceBuffer& ws_buf,
                             cuda::DeviceBuffer& cnt_buf) {
    const auto pol = nn::moe_launch_config(ctx.facts, ctx.paths);
    const kernels::moe::Workspace mws{ws_buf.data(), ws_buf.bytes(),
                                      static_cast<uint32_t*>(cnt_buf.data()), cnt_buf.bytes()};
    kernels::moe::up(d_x, m, d_ids, ex, static_cast<uint16_t*>(act_buf.data()), pol,
                     ctx.stream.get(), shape, nullptr, &mws);
    kernels::moe::down(static_cast<const uint16_t*>(act_buf.data()), m, d_ids, d_wts, ex, nullptr,
                       nullptr, d_out, nullptr, mws, pol, ctx.stream.get(), shape);
}

void test_hybrid_vs_resident_parity_and_graph_replay(GpuCtx& ctx, bool fast) {
    SyntheticTwoLayerMoe syn(ctx.stream.get());
    auto spill = Spill::create(syn.make_config(), ctx.facts, ctx.stream.get());
    SEPPIA_TEST_CHECK(spill->crossover_tokens() >= 32);

    const auto pol = nn::moe_launch_config(ctx.facts, ctx.paths);
    const auto wb = kernels::moe::workspace_bytes(pol, 16, 0, syn.shape);
    cuda::DeviceBuffer ws_buf(std::max<std::size_t>(wb.scratch_bytes, 4096));
    cuda::DeviceBuffer cnt_buf(std::max<std::size_t>(wb.counter_bytes, 256));
    CUDA_CHECK(cudaMemsetAsync(cnt_buf.data(), 0, cnt_buf.bytes(), ctx.stream.get()));
    cuda::DeviceBuffer act_buf(static_cast<std::size_t>(16 * syn.top_k * syn.inter) *
                               sizeof(uint16_t));
    cuda::DeviceBuffer d_x(static_cast<std::size_t>(16 * syn.hidden) * sizeof(uint16_t));
    cuda::DeviceBuffer d_ids(static_cast<std::size_t>(16 * syn.top_k) * sizeof(int32_t));
    cuda::DeviceBuffer d_slot_ids(static_cast<std::size_t>(16 * syn.top_k) * sizeof(int32_t));
    cuda::DeviceBuffer d_wts(static_cast<std::size_t>(16 * syn.top_k) * sizeof(float));
    cuda::DeviceBuffer d_out_ref(static_cast<std::size_t>(16 * syn.hidden) * sizeof(float));
    cuda::DeviceBuffer d_out_hyb(static_cast<std::size_t>(16 * syn.hidden) * sizeof(float));
    cuda::DeviceBuffer d_prefetch(4096);

    const std::vector<int> widths = fast ? std::vector<int>{1, 4, 8} : std::vector<int>{1, 2, 4, 8};
    for (int m : widths) {
        auto h_x = make_random_bf16_matrix(m, syn.hidden, 3000u + static_cast<uint32_t>(m));
        std::vector<int32_t> h_ids(static_cast<std::size_t>(m * syn.top_k));
        std::vector<float> h_wts(static_cast<std::size_t>(m * syn.top_k));
        for (int r = 0; r < m; ++r) {
            h_ids[static_cast<std::size_t>(r * syn.top_k + 0)] = (r * 2) % syn.vram_slots;
            h_ids[static_cast<std::size_t>(r * syn.top_k + 1)] = (r * 2 + 1) % syn.vram_slots;
            h_ids[static_cast<std::size_t>(r * syn.top_k + 2)] =
                syn.vram_slots + (r % (syn.experts - syn.vram_slots));
            h_ids[static_cast<std::size_t>(r * syn.top_k + 3)] =
                syn.vram_slots + ((r + 3) % (syn.experts - syn.vram_slots));
            for (int k = 0; k < syn.top_k; ++k) {
                h_wts[static_cast<std::size_t>(r * syn.top_k + k)] = 0.25f;
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x.data(), h_x.size() * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice, ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(d_ids.data(), h_ids.data(), h_ids.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(d_wts.data(), h_wts.data(), h_wts.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, ctx.stream.get()));

        run_gpu_resident_decode(ctx, syn.ref_views[0], syn.shape, m,
                                static_cast<const uint16_t*>(d_x.data()),
                                static_cast<const int32_t*>(d_ids.data()),
                                static_cast<const float*>(d_wts.data()),
                                static_cast<float*>(d_out_ref.data()), act_buf, ws_buf, cnt_buf);

        spill->start_window(ctx.stream.get());
        spill->record_layer_ring(0, m, static_cast<const int32_t*>(d_ids.data()),
                                 static_cast<int32_t*>(d_slot_ids.data()),
                                 static_cast<const uint16_t*>(d_x.data()), ctx.stream.get(), false);
        run_gpu_resident_decode(ctx, spill->layer_gpu_view(0), syn.shape, m,
                                static_cast<const uint16_t*>(d_x.data()),
                                static_cast<const int32_t*>(d_slot_ids.data()),
                                static_cast<const float*>(d_wts.data()),
                                static_cast<float*>(d_out_hyb.data()), act_buf, ws_buf, cnt_buf);
        spill->record_layer_merge(0, m, static_cast<const int32_t*>(d_ids.data()),
                                  static_cast<const float*>(d_wts.data()),
                                  static_cast<float*>(d_out_hyb.data()), false, d_prefetch.data(),
                                  d_prefetch.bytes(), ctx.stream.get(), false);
        spill->after_graph_launch(ctx.stream.get());
        spill->settle_accepted(m);

        std::vector<float> ref_h(static_cast<std::size_t>(m * syn.hidden));
        std::vector<float> hyb_h(static_cast<std::size_t>(m * syn.hidden));
        CUDA_CHECK(cudaMemcpyAsync(ref_h.data(), d_out_ref.data(), ref_h.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(hyb_h.data(), d_out_hyb.data(), hyb_h.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, ctx.stream.get()));
        cuda::sync_download(ctx.stream.get());
        const double err = rel_l2_err(hyb_h, ref_h);
        SEPPIA_TEST_CHECK(err < 1.5e-2);
    }

    const SpillStats st = spill->stats();
    SEPPIA_TEST_CHECK(st.is_active);
    SEPPIA_TEST_EQ(st.mode, SpillMode::hybrid);
    SEPPIA_TEST_CHECK(st.cpu_misses > 0);

    const int gm = 4;
    auto h_gx = make_random_bf16_matrix(gm, syn.hidden, 4040u);
    std::vector<int32_t> h_gids = {0, 1, 9, 10, 2, 3, 11, 12, 4, 5, 13, 14, 6, 7, 15, 8};
    std::vector<float> h_gwts(static_cast<std::size_t>(gm * syn.top_k), 0.25f);
    CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_gx.data(), h_gx.size() * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, ctx.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(d_ids.data(), h_gids.data(), h_gids.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, ctx.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(d_wts.data(), h_gwts.data(), h_gwts.size() * sizeof(float),
                               cudaMemcpyHostToDevice, ctx.stream.get()));
    run_gpu_resident_decode(ctx, syn.ref_views[0], syn.shape, gm,
                            static_cast<const uint16_t*>(d_x.data()),
                            static_cast<const int32_t*>(d_ids.data()),
                            static_cast<const float*>(d_wts.data()),
                            static_cast<float*>(d_out_ref.data()), act_buf, ws_buf, cnt_buf);
    cuda::sync_setup(ctx.stream.get());

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(ctx.stream.get(), cudaStreamCaptureModeRelaxed));
    spill->record_layer_ring(0, gm, static_cast<const int32_t*>(d_ids.data()),
                             static_cast<int32_t*>(d_slot_ids.data()),
                             static_cast<const uint16_t*>(d_x.data()), ctx.stream.get(), false);
    run_gpu_resident_decode(ctx, spill->layer_gpu_view(0), syn.shape, gm,
                            static_cast<const uint16_t*>(d_x.data()),
                            static_cast<const int32_t*>(d_slot_ids.data()),
                            static_cast<const float*>(d_wts.data()),
                            static_cast<float*>(d_out_hyb.data()), act_buf, ws_buf, cnt_buf);
    spill->record_layer_merge(0, gm, static_cast<const int32_t*>(d_ids.data()),
                              static_cast<const float*>(d_wts.data()),
                              static_cast<float*>(d_out_hyb.data()), false, nullptr, 0,
                              ctx.stream.get(), false);
    CUDA_CHECK(cudaStreamEndCapture(ctx.stream.get(), &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));

    std::vector<float> ref_g(static_cast<std::size_t>(gm * syn.hidden));
    CUDA_CHECK(cudaMemcpyAsync(ref_g.data(), d_out_ref.data(), ref_g.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, ctx.stream.get()));
    cuda::sync_download(ctx.stream.get());

    const int reps = fast ? 4 : 16;
    for (int r = 0; r < reps; ++r) {
        spill->start_window(ctx.stream.get());
        CUDA_CHECK(cudaGraphLaunch(exec, ctx.stream.get()));
        spill->after_graph_launch(ctx.stream.get());
        spill->settle_accepted(gm);

        std::vector<float> got(static_cast<std::size_t>(gm * syn.hidden));
        CUDA_CHECK(cudaMemcpyAsync(got.data(), d_out_hyb.data(), got.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, ctx.stream.get()));
        cuda::sync_download(ctx.stream.get());
        SEPPIA_TEST_CHECK(rel_l2_err(got, ref_g) < 1.5e-2);
    }

    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
}

void test_pinned_ring_wraparound_and_2hit_promotion(GpuCtx& ctx) {
    SyntheticTwoLayerMoe syn(ctx.stream.get());
    auto cfg = syn.make_config();
    cfg.policy.admit_uses = 2;
    cfg.policy.admit_margin = 0;
    auto spill = Spill::create(cfg, ctx.facts, ctx.stream.get());

    const auto pol = nn::moe_launch_config(ctx.facts, ctx.paths);
    const auto wb = kernels::moe::workspace_bytes(pol, 4, 0, syn.shape);
    cuda::DeviceBuffer ws_buf(std::max<std::size_t>(wb.scratch_bytes, 4096));
    cuda::DeviceBuffer cnt_buf(std::max<std::size_t>(wb.counter_bytes, 256));
    CUDA_CHECK(cudaMemsetAsync(cnt_buf.data(), 0, cnt_buf.bytes(), ctx.stream.get()));
    cuda::DeviceBuffer act_buf(static_cast<std::size_t>(4 * syn.top_k * syn.inter) * sizeof(uint16_t));
    cuda::DeviceBuffer d_x(static_cast<std::size_t>(4 * syn.hidden) * sizeof(uint16_t));
    cuda::DeviceBuffer d_ids(static_cast<std::size_t>(4 * syn.top_k) * sizeof(int32_t));
    cuda::DeviceBuffer d_slot_ids(static_cast<std::size_t>(4 * syn.top_k) * sizeof(int32_t));
    cuda::DeviceBuffer d_wts(static_cast<std::size_t>(4 * syn.top_k) * sizeof(float));
    cuda::DeviceBuffer d_out(static_cast<std::size_t>(4 * syn.hidden) * sizeof(float));

    auto h_x = make_random_bf16_matrix(4, syn.hidden, 5050u);
    std::vector<float> h_wts(static_cast<std::size_t>(4 * syn.top_k), 0.25f);
    CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x.data(), h_x.size() * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, ctx.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(d_wts.data(), h_wts.data(), h_wts.size() * sizeof(float),
                               cudaMemcpyHostToDevice, ctx.stream.get()));

    {
        std::vector<int32_t> one_miss = {0, 1, 2, 11, 0, 1, 2, 15, 0, 1, 2, 15, 0, 1, 2, 15};
        CUDA_CHECK(cudaMemcpyAsync(d_ids.data(), one_miss.data(), one_miss.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, ctx.stream.get()));
        spill->start_window(ctx.stream.get());
        spill->record_layer_ring(0, 4, static_cast<const int32_t*>(d_ids.data()),
                                 static_cast<int32_t*>(d_slot_ids.data()),
                                 static_cast<const uint16_t*>(d_x.data()), ctx.stream.get(), false);
        run_gpu_resident_decode(ctx, spill->layer_gpu_view(0), syn.shape, 4,
                                static_cast<const uint16_t*>(d_x.data()),
                                static_cast<const int32_t*>(d_slot_ids.data()),
                                static_cast<const float*>(d_wts.data()),
                                static_cast<float*>(d_out.data()), act_buf, ws_buf, cnt_buf);
        spill->record_layer_merge(0, 4, static_cast<const int32_t*>(d_ids.data()),
                                  static_cast<const float*>(d_wts.data()),
                                  static_cast<float*>(d_out.data()), false, nullptr, 0,
                                  ctx.stream.get(), false);
        spill->after_graph_launch(ctx.stream.get());
        spill->settle_accepted(1);
        cuda::sync_setup(ctx.stream.get());
        spill->start_window(ctx.stream.get());
        spill->settle_accepted(0);
        SEPPIA_TEST_EQ(spill->stats().promotions, uint64_t{0});
    }

    for (int w = 0; w < 12; ++w) {
        const int cold = 12 + (w / 3) % 4;
        std::vector<int32_t> h_ids = {0, 1, 2, cold, 0, 1, 2, 15, 0, 1, 2, 15, 0, 1, 2, 15};
        CUDA_CHECK(cudaMemcpyAsync(d_ids.data(), h_ids.data(), h_ids.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, ctx.stream.get()));
        spill->start_window(ctx.stream.get());
        spill->record_layer_ring(0, 4, static_cast<const int32_t*>(d_ids.data()),
                                 static_cast<int32_t*>(d_slot_ids.data()),
                                 static_cast<const uint16_t*>(d_x.data()), ctx.stream.get(), false);
        run_gpu_resident_decode(ctx, spill->layer_gpu_view(0), syn.shape, 4,
                                static_cast<const uint16_t*>(d_x.data()),
                                static_cast<const int32_t*>(d_slot_ids.data()),
                                static_cast<const float*>(d_wts.data()),
                                static_cast<float*>(d_out.data()), act_buf, ws_buf, cnt_buf);
        spill->record_layer_merge(0, 4, static_cast<const int32_t*>(d_ids.data()),
                                  static_cast<const float*>(d_wts.data()),
                                  static_cast<float*>(d_out.data()), false, nullptr, 0,
                                  ctx.stream.get(), false);
        spill->after_graph_launch(ctx.stream.get());
        spill->settle_accepted(1);
    }
    cuda::sync_setup(ctx.stream.get());
    spill->start_window(ctx.stream.get());
    spill->settle_accepted(0);

    const SpillStats st = spill->stats();
    SEPPIA_TEST_CHECK(st.promotions >= 1);
}

void test_prefill_crossover_staged_parity_and_pe128(GpuCtx& ctx) {
    SyntheticTwoLayerMoe syn(ctx.stream.get());
    auto spill = Spill::create(syn.make_config(), ctx.facts, ctx.stream.get());

    {
        auto inert = spill->start_prefill(16, 0, ctx.stream.get());
        SEPPIA_TEST_CHECK(!inert.is_staged());
    }

    const int tokens = 32;
    auto h_x = make_random_bf16_matrix(tokens, syn.hidden, 6060u);
    std::vector<float> h_logits(static_cast<std::size_t>(tokens * syn.experts));
    std::mt19937 rng(7070u);
    std::uniform_real_distribution<float> ldist(-1.0f, 1.0f);
    for (int t = 0; t < tokens; ++t) {
        for (int e = 0; e < syn.experts; ++e) {
            const float bias = (t >= tokens - 8 && e >= 12) ? 4.0f : 0.0f;
            h_logits[static_cast<std::size_t>(t * syn.experts + e)] = ldist(rng) + bias;
        }
    }

    cuda::DeviceBuffer d_x(h_x.size() * sizeof(uint16_t));
    cuda::DeviceBuffer d_logits(h_logits.size() * sizeof(float));
    cuda::DeviceBuffer d_out_ref(static_cast<std::size_t>(tokens * syn.hidden) * sizeof(uint16_t));
    cuda::DeviceBuffer d_out_staged(static_cast<std::size_t>(tokens * syn.hidden) * sizeof(uint16_t));
    cuda::DeviceBuffer d_top_idx(static_cast<std::size_t>(tokens * syn.top_k) * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x.data(), h_x.size() * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, ctx.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(d_logits.data(), h_logits.data(), h_logits.size() * sizeof(float),
                               cudaMemcpyHostToDevice, ctx.stream.get()));

    const nn::MoE moe_ref{syn.ref_views[0], nullptr, nullptr, &ctx.facts, &ctx.paths, syn.shape};
    const nn::MoE moe_sp0{spill->layer_gpu_view(0), nullptr, nullptr, &ctx.facts, &ctx.paths,
                          syn.shape};
    const nn::MoE moe_sp1{spill->layer_gpu_view(1), nullptr, nullptr, &ctx.facts, &ctx.paths,
                          syn.shape};

    weights::PrefillMissStage dummy_stage{};
    nn::Ctx m_staged = nn::Ctx::measure();
    moe_sp0.prefill(m_staged, nn::MoePrefillArgs{
                                  .x = {nullptr, tokens, syn.hidden},
                                  .router_logits = {nullptr, tokens, syn.experts},
                                  .out = {nullptr, tokens, syn.hidden},
                                  .score = RouterScore::softmax,
                                  .prefill_miss_stage = &dummy_stage,
                                  .top_idx_out = {nullptr, tokens, syn.top_k},
                              });

    const std::size_t scratch_bytes =
        math::align_up(m_staged.peak_bytes + (std::size_t{2} << 20), std::size_t{4096});
    cuda::Arena scratch(scratch_bytes);

    {
        nn::Ctx c = nn::Ctx::over(scratch.data(), scratch.capacity_bytes(), ctx.stream.get());
        moe_ref.prefill(c, nn::MoePrefillArgs{
                               .x = {reinterpret_cast<const __nv_bfloat16*>(d_x.data()), tokens,
                                     syn.hidden},
                               .router_logits = {static_cast<const float*>(d_logits.data()), tokens,
                                                 syn.experts},
                               .out = {reinterpret_cast<__nv_bfloat16*>(d_out_ref.data()), tokens,
                                       syn.hidden},
                               .score = RouterScore::softmax,
                           });
    }

    {
        auto guard = spill->start_prefill(spill->crossover_tokens() + 64, 0, ctx.stream.get());
        SEPPIA_TEST_CHECK(guard.is_staged());

        const auto st0 = guard.stage_layer(0, ctx.stream.get());
        {
            nn::Ctx c = nn::Ctx::over(scratch.data(), scratch.capacity_bytes(), ctx.stream.get());
            moe_sp0.prefill(c, nn::MoePrefillArgs{
                                   .x = {reinterpret_cast<const __nv_bfloat16*>(d_x.data()), tokens,
                                         syn.hidden},
                                   .router_logits = {static_cast<const float*>(d_logits.data()),
                                                     tokens, syn.experts},
                                   .out = {reinterpret_cast<__nv_bfloat16*>(d_out_staged.data()),
                                           tokens, syn.hidden},
                                   .score = RouterScore::softmax,
                                   .prefill_miss_stage = &st0,
                                   .top_idx_out = {static_cast<int32_t*>(d_top_idx.data()), tokens,
                                                   syn.top_k},
                               });
        }
        guard.record_pe128(0, tokens, static_cast<const int32_t*>(d_top_idx.data()),
                           ctx.stream.get());

        const auto st1 = guard.stage_layer(1, ctx.stream.get());
        nn::Ctx c1 = nn::Ctx::over(scratch.data(), scratch.capacity_bytes(), ctx.stream.get());
        moe_sp1.prefill(c1, nn::MoePrefillArgs{
                                .x = {reinterpret_cast<const __nv_bfloat16*>(d_x.data()), tokens,
                                      syn.hidden},
                                .router_logits = {static_cast<const float*>(d_logits.data()),
                                                  tokens, syn.experts},
                                .out = {reinterpret_cast<__nv_bfloat16*>(d_out_staged.data()),
                                        tokens, syn.hidden},
                                .score = RouterScore::softmax,
                                .prefill_miss_stage = &st1,
                                .top_idx_out = {static_cast<int32_t*>(d_top_idx.data()), tokens,
                                                syn.top_k},
                            });
        guard.record_pe128(1, tokens, static_cast<const int32_t*>(d_top_idx.data()),
                           ctx.stream.get());

        const auto st0_chk = guard.stage_layer(0, ctx.stream.get());
        nn::Ctx c0 = nn::Ctx::over(scratch.data(), scratch.capacity_bytes(), ctx.stream.get());
        moe_sp0.prefill(c0, nn::MoePrefillArgs{
                                .x = {reinterpret_cast<const __nv_bfloat16*>(d_x.data()), tokens,
                                      syn.hidden},
                                .router_logits = {static_cast<const float*>(d_logits.data()),
                                                  tokens, syn.experts},
                                .out = {reinterpret_cast<__nv_bfloat16*>(d_out_staged.data()),
                                        tokens, syn.hidden},
                                .score = RouterScore::softmax,
                                .prefill_miss_stage = &st0_chk,
                                .top_idx_out = {static_cast<int32_t*>(d_top_idx.data()), tokens,
                                                syn.top_k},
                            });
    }

    std::vector<uint16_t> h_ref_u16(static_cast<std::size_t>(tokens * syn.hidden));
    std::vector<uint16_t> h_stg_u16(static_cast<std::size_t>(tokens * syn.hidden));
    CUDA_CHECK(cudaMemcpyAsync(h_ref_u16.data(), d_out_ref.data(),
                               h_ref_u16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost,
                               ctx.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(h_stg_u16.data(), d_out_staged.data(),
                               h_stg_u16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost,
                               ctx.stream.get()));
    cuda::sync_download(ctx.stream.get());

    std::vector<float> ref_f(h_ref_u16.size()), stg_f(h_stg_u16.size());
    for (std::size_t i = 0; i < h_ref_u16.size(); ++i) {
        ref_f[i] = bf16_bits_to_f32(h_ref_u16[i]);
        stg_f[i] = bf16_bits_to_f32(h_stg_u16[i]);
    }
    SEPPIA_TEST_CHECK(rel_l2_err(stg_f, ref_f) < 1e-2);

    {
        const auto pol = nn::moe_launch_config(ctx.facts, ctx.paths);
        const auto wb = kernels::moe::workspace_bytes(pol, 1, 0, syn.shape);
        cuda::DeviceBuffer ws_b(std::max<std::size_t>(wb.scratch_bytes, 4096));
        cuda::DeviceBuffer cnt_b(std::max<std::size_t>(wb.counter_bytes, 256));
        CUDA_CHECK(cudaMemsetAsync(cnt_b.data(), 0, cnt_b.bytes(), ctx.stream.get()));
        cuda::DeviceBuffer act_b(static_cast<std::size_t>(syn.top_k * syn.inter) * sizeof(uint16_t));
        cuda::DeviceBuffer d_ids_warm(static_cast<std::size_t>(syn.top_k) * sizeof(int32_t));
        cuda::DeviceBuffer d_slot_warm(static_cast<std::size_t>(syn.top_k) * sizeof(int32_t));
        cuda::DeviceBuffer d_wts_warm(static_cast<std::size_t>(syn.top_k) * sizeof(float));
        cuda::DeviceBuffer d_out_warm(static_cast<std::size_t>(syn.hidden) * sizeof(float));
        const std::array<int32_t, 4> warm_ids{12, 13, 14, 15};
        const std::array<float, 4> warm_wts{0.25f, 0.25f, 0.25f, 0.25f};
        CUDA_CHECK(cudaMemcpyAsync(d_ids_warm.data(), warm_ids.data(), sizeof(warm_ids),
                                   cudaMemcpyHostToDevice, ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(d_wts_warm.data(), warm_wts.data(), sizeof(warm_wts),
                                   cudaMemcpyHostToDevice, ctx.stream.get()));
        const uint64_t misses_before = spill->stats().cpu_misses;
        spill->start_window(ctx.stream.get());
        spill->record_layer_ring(0, 1, static_cast<const int32_t*>(d_ids_warm.data()),
                                 static_cast<int32_t*>(d_slot_warm.data()),
                                 static_cast<const uint16_t*>(d_x.data()), ctx.stream.get(), false);
        run_gpu_resident_decode(ctx, spill->layer_gpu_view(0), syn.shape, 1,
                                static_cast<const uint16_t*>(d_x.data()),
                                static_cast<const int32_t*>(d_slot_warm.data()),
                                static_cast<const float*>(d_wts_warm.data()),
                                static_cast<float*>(d_out_warm.data()), act_b, ws_b, cnt_b);
        spill->record_layer_merge(0, 1, static_cast<const int32_t*>(d_ids_warm.data()),
                                  static_cast<const float*>(d_wts_warm.data()),
                                  static_cast<float*>(d_out_warm.data()), false, nullptr, 0,
                                  ctx.stream.get(), false);
        spill->after_graph_launch(ctx.stream.get());
        spill->settle_accepted(1);
        SEPPIA_TEST_EQ(spill->stats().cpu_misses, misses_before);
    }
    {
        std::vector<cuda::PinnedHost> h4_w13(4);
        std::vector<cuda::PinnedHost> h4_w2(4);
        std::vector<cuda::DeviceBuffer> r4_w13(4);
        std::vector<cuda::DeviceBuffer> r4_w2(4);
        std::vector<weights::Expert> ref4(4);
        SpillConfig cfg4{};
        cfg4.device_id = 0;
        cfg4.max_decode_rows = 32;
        const std::size_t w13_tot = static_cast<std::size_t>(syn.experts) * syn.w13_stride;
        const std::size_t w2_tot = static_cast<std::size_t>(syn.experts) * syn.w2_stride;
        for (int l = 0; l < 4; ++l) {
            auto v13 = make_random_mxfp4_matrix(syn.experts, 2 * syn.inter, syn.hidden,
                                                9000u + static_cast<uint32_t>(l) * 19u);
            auto v2 = make_random_mxfp4_matrix(syn.experts, syn.hidden, syn.inter,
                                               9500u + static_cast<uint32_t>(l) * 23u);
            auto p13 = cuda::try_pin(w13_tot);
            auto p2 = cuda::try_pin(w2_tot);
            SEPPIA_TEST_CHECK(p13.has_value() && p2.has_value());
            h4_w13[l] = std::move(*p13);
            h4_w2[l] = std::move(*p2);
            std::memcpy(h4_w13[l].data(), v13.data(), w13_tot);
            std::memcpy(h4_w2[l].data(), v2.data(), w2_tot);
            r4_w13[l] = cuda::DeviceBuffer(w13_tot);
            r4_w2[l] = cuda::DeviceBuffer(w2_tot);
            CUDA_CHECK(cudaMemcpyAsync(r4_w13[l].data(), h4_w13[l].data(), w13_tot,
                                       cudaMemcpyHostToDevice, ctx.stream.get()));
            CUDA_CHECK(cudaMemcpyAsync(r4_w2[l].data(), h4_w2[l].data(), w2_tot,
                                       cudaMemcpyHostToDevice, ctx.stream.get()));
            weights::Expert ex{};
            ex.w13 = h4_w13[l].data();
            ex.w2 = h4_w2[l].data();
            ex.w13_format = weights::QuantFormat::mxfp4;
            ex.w2_format = weights::QuantFormat::mxfp4;
            ex.gate_up = weights::GateUpLayout::interleaved;
            ex.w13_layout = weights::ExpertLayout::row_major;
            ex.w2_layout = weights::ExpertLayout::row_major;
            SpillLayerSpec ld{};
            ld.layer = l;
            ld.vram_slots = 4 + (l % 4);
            ld.w13_stride_bytes = syn.w13_stride;
            ld.w2_stride_bytes = syn.w2_stride;
            ld.host_experts = ex;
            ld.shape = syn.shape;
            cfg4.layers.push_back(ld);
            ex.w13 = r4_w13[l].data();
            ex.w2 = r4_w2[l].data();
            ref4[l] = ex;
        }
        cuda::sync_setup(ctx.stream.get());
        auto spill4 = Spill::create(cfg4, ctx.facts, ctx.stream.get());
        std::vector<cuda::DeviceBuffer> d_out4(4);
        for (int l = 0; l < 4; ++l) {
            d_out4[l] = cuda::DeviceBuffer(static_cast<std::size_t>(tokens * syn.hidden) *
                                           sizeof(uint16_t));
        }
        {
            auto g4 = spill4->start_prefill(spill4->crossover_tokens() + 64, 0, ctx.stream.get());
            SEPPIA_TEST_CHECK(g4.is_staged());
            for (int l = 0; l < 4; ++l) {
                const auto st = g4.stage_layer(l, ctx.stream.get());
                const nn::MoE moe_l{spill4->layer_gpu_view(l), nullptr, nullptr, &ctx.facts,
                                    &ctx.paths, syn.shape};
                nn::Ctx cl =
                    nn::Ctx::over(scratch.data(), scratch.capacity_bytes(), ctx.stream.get());
                moe_l.prefill(cl, nn::MoePrefillArgs{
                                      .x = {reinterpret_cast<const __nv_bfloat16*>(d_x.data()),
                                            tokens, syn.hidden},
                                      .router_logits = {static_cast<const float*>(d_logits.data()),
                                                        tokens, syn.experts},
                                      .out = {reinterpret_cast<__nv_bfloat16*>(d_out4[l].data()),
                                              tokens, syn.hidden},
                                      .score = RouterScore::softmax,
                                      .prefill_miss_stage = &st,
                                      .top_idx_out = {static_cast<int32_t*>(d_top_idx.data()),
                                                      tokens, syn.top_k},
                                  });
            }
        }
        for (int l = 0; l < 4; ++l) {
            const nn::MoE moe_r{ref4[l], nullptr, nullptr, &ctx.facts, &ctx.paths, syn.shape};
            nn::Ctx cr = nn::Ctx::over(scratch.data(), scratch.capacity_bytes(), ctx.stream.get());
            moe_r.prefill(cr, nn::MoePrefillArgs{
                                  .x = {reinterpret_cast<const __nv_bfloat16*>(d_x.data()), tokens,
                                        syn.hidden},
                                  .router_logits = {static_cast<const float*>(d_logits.data()),
                                                    tokens, syn.experts},
                                  .out = {reinterpret_cast<__nv_bfloat16*>(d_out_ref.data()),
                                          tokens, syn.hidden},
                                  .score = RouterScore::softmax,
                              });
            CUDA_CHECK(cudaMemcpyAsync(h_ref_u16.data(), d_out_ref.data(),
                                       h_ref_u16.size() * sizeof(uint16_t),
                                       cudaMemcpyDeviceToHost, ctx.stream.get()));
            CUDA_CHECK(cudaMemcpyAsync(h_stg_u16.data(), d_out4[l].data(),
                                       h_stg_u16.size() * sizeof(uint16_t),
                                       cudaMemcpyDeviceToHost, ctx.stream.get()));
            cuda::sync_download(ctx.stream.get());
            for (std::size_t i = 0; i < h_ref_u16.size(); ++i) {
                ref_f[i] = bf16_bits_to_f32(h_ref_u16[i]);
                stg_f[i] = bf16_bits_to_f32(h_stg_u16[i]);
            }
            SEPPIA_TEST_CHECK(rel_l2_err(stg_f, ref_f) < 1e-2);
        }
    }
}

void test_protected_spill_fill(GpuCtx& ctx) {
    SyntheticTwoLayerMoe syn(ctx.stream.get(), 1024, 512, 16, 4, 12);
    auto cfg = syn.make_config();
    cfg.layers[0].layer = 7;
    cfg.layers[0].initial_slots = syn.top_k;
    cfg.layers[1].initial_slots = syn.top_k + 1;
    cfg.layers[1].vram_slots = syn.vram_slots - 1;
    cfg.layers[1].is_host_unpinned = true;
    auto spill = Spill::create(cfg, ctx.facts, ctx.stream.get());
    moe::Cache bank;
    bank.bind_spill(*spill);
    std::array<mem::LayerExpertPlan, 2> placement{{{.layer = 1}, {.layer = 7}}};
    bank.report(placement);
    const auto expected_slots = [&](int i) {
        const auto& d = cfg.layers[i];
        return moe::spill_vmm_cap_slots(d.vram_slots, d.shape.experts, !spill->is_fallback_vmm());
    };
    for (int i = 0; i < 2; ++i) {
        const auto& d = cfg.layers[i];
        const int backed = spill->is_fallback_vmm() ? d.vram_slots : d.initial_slots;
        SEPPIA_TEST_EQ(spill->live_slots(i), backed);
        SEPPIA_TEST_EQ(spill->restore_target_slots(i), backed);
        SEPPIA_TEST_EQ(spill->max_slots(i), expected_slots(i));
        SEPPIA_TEST_EQ(placement[1 - i].primary_vram_slots, backed);
    }
    SEPPIA_TEST_CHECK(!spill->is_degraded());
    bank.fill(0, ctx.stream.get(), {});
    bank.report(placement);
    for (int i = 0; i < 2; ++i) {
        const auto& d = cfg.layers[i];
        const int cap = expected_slots(i);
        SEPPIA_TEST_EQ(spill->live_slots(i), cap);
        SEPPIA_TEST_EQ(spill->restore_target_slots(i), cap);
        SEPPIA_TEST_EQ(spill->max_slots(i), cap);
        SEPPIA_TEST_EQ(placement[1 - i].primary_vram_slots, cap);
        const auto check = [&](const void* host, const void* device, std::size_t stride) {
            std::vector<std::byte> bytes(stride * static_cast<std::size_t>(cap));
            CUDA_CHECK(cudaMemcpy(bytes.data(), device, bytes.size(), cudaMemcpyDeviceToHost));
            SEPPIA_TEST_EQ(std::memcmp(host, bytes.data(), bytes.size()), 0);
        };
        const auto view = spill->layer_gpu_view(i);
        check(d.host_experts.w13, view.w13, d.w13_stride_bytes);
        check(d.host_experts.w2, view.w2, d.w2_stride_bytes);
    }
    auto& ledger = cuda::memory_ledger();
    const mem::Resource device{mem::ResourceKind::device, 0};
    ledger.refresh(cuda::observe_memory);
    const auto acc = ledger.probe(device).value().account;
    const auto owned = acc.owned_bytes;
    const auto base_used = std::max(acc.owned_bytes, acc.observed_used_bytes);
    mem::CeilingScope cap(ledger, {{device, 0, base_used}});
    const int tokens = spill->crossover_tokens() + 64;
    const auto gran = cuda::vmm_granularity_bytes();
    std::array<const void*, 2> banks{};
    for (auto need : {std::size_t{0}, gran, std::size_t{0}}) {
        {
            auto guard = spill->start_prefill(tokens, need, ctx.stream.get());
            SEPPIA_TEST_CHECK(guard.is_staged());
            SEPPIA_TEST_CHECK(spill->lent_bytes() >= need);
            cuda::DeviceBuffer scratch(need);
            for (int i = 0; i < 2; ++i) {
                const auto stage = guard.stage_layer(i, ctx.stream.get());
                if (!banks[i]) banks[i] = stage.staged_experts.w13;
                SEPPIA_TEST_EQ(stage.staged_experts.w13, banks[i]);
                SEPPIA_TEST_CHECK(spill->live_slots(i) >= cfg.layers[i].initial_slots);
            }
            SEPPIA_TEST_CHECK(banks[0] != banks[1]);
            SEPPIA_TEST_CHECK(ledger.probe(device).value().account.owned_bytes <= owned);
        }
        SEPPIA_TEST_EQ(ledger.probe(device).value().account.owned_bytes, owned);
        SEPPIA_TEST_EQ(spill->lent_bytes(), std::size_t{0});
        for (int i = 0; i < 2; ++i) SEPPIA_TEST_EQ(spill->live_slots(i), expected_slots(i));
    }
    SEPPIA_TEST_THROWS(spill->start_prefill(tokens, 0, ctx.stream.get(), 1,
                                           std::numeric_limits<std::size_t>::max()),
                       std::overflow_error);
    SEPPIA_TEST_EQ(ledger.probe(device).value().account.owned_bytes, owned);
}

void test_vmm_lend_reclaim_zero_leak_and_two_plane_oom(GpuCtx& ctx) {
    SyntheticTwoLayerMoe syn(ctx.stream.get(), 1024, 512, 16, 4, 12);
    cuda::VmmReservoir reservoir(std::size_t{64} << 20);
    auto spill = Spill::create(syn.make_config(/*use_vmm=*/true), ctx.facts, ctx.stream.get(),
                                  &reservoir);

    if (!spill->is_fallback_vmm()) {
        test::VramScope vram(std::size_t{2} << 20);

        auto& ledger = cuda::memory_ledger();
        const mem::Resource dev_res{mem::ResourceKind::device, 0};
        const std::size_t owned0 = ledger.probe(dev_res).value().account.owned_bytes;
        for (int cycle = 0; cycle < 3; ++cycle) {
            ledger.refresh(cuda::observe_memory, false, {&dev_res, 1});
            const std::size_t owned_before = ledger.probe(dev_res).value().account.owned_bytes;
            const std::size_t lent =
                spill->set_kv_lend_bytes(std::size_t{8} << 20, ctx.stream.get());
            SEPPIA_TEST_CHECK(lent > 0);
            SEPPIA_TEST_EQ(reservoir.cached_bytes(), std::size_t{0});
            const std::size_t owned_after_lend = ledger.probe(dev_res).value().account.owned_bytes;
            SEPPIA_TEST_CHECK(owned_after_lend + lent <= owned_before);
            SEPPIA_TEST_CHECK(spill->live_slots(0) >= syn.top_k);
            SEPPIA_TEST_CHECK(spill->live_slots(1) >= syn.top_k);

            {
                auto guard =
                    spill->start_prefill(spill->crossover_tokens() + 32, 0, ctx.stream.get());
                SEPPIA_TEST_CHECK(guard.is_staged());
            }

            const std::size_t rem = spill->set_kv_lend_bytes(0, ctx.stream.get());
            SEPPIA_TEST_EQ(rem, std::size_t{0});
            SEPPIA_TEST_EQ(spill->restore_target_slots(0), syn.vram_slots);
            SEPPIA_TEST_EQ(spill->restore_target_slots(1), syn.vram_slots);
            SEPPIA_TEST_EQ(spill->live_slots(0), spill->restore_target_slots(0));
            SEPPIA_TEST_EQ(spill->live_slots(1), spill->restore_target_slots(1));
            SEPPIA_TEST_CHECK(!spill->is_degraded());
        }

        reservoir.clear();
        cuda::sync_setup(ctx.stream.get());
        cuda::trim_device_mem_pools(nullptr);
        SEPPIA_TEST_EQ(ledger.probe(dev_res).value().account.owned_bytes, owned0);
        vram.check_clean("spill_moe vmm lend/reclaim");
    }

    {
        test::VramScope leak_scope(std::size_t{2} << 20);
        cuda::DeviceBuffer held(std::size_t{1} << 20);
        SEPPIA_TEST_THROWS(leak_scope.check_clean("spill_moe negative leak check"), test::Failure);
    }

    auto fb_spill = Spill::create(syn.make_config(/*use_vmm=*/false), ctx.facts,
                                     ctx.stream.get(), nullptr);
    SEPPIA_TEST_CHECK(fb_spill->is_fallback_vmm());
    SEPPIA_TEST_EQ(fb_spill->set_kv_lend_bytes(std::size_t{8} << 20, ctx.stream.get()),
                   std::size_t{0});

    if (cuda::vmm_supported(0)) {
        cuda::VmmReservoir rb_res(std::size_t{32} << 20);
        cuda::Heap w13;
        cuda::Heap w2;
        w13.reserve(std::size_t{8} << 20);
        const std::size_t gran = w13.granularity_bytes();
        w13.grow(gran, gran);
        w2.reserve(gran);
        w2.grow(gran, gran);

        const std::size_t w13_prev = w13.mapped_bytes();
        bool rolled_back = false;
        try {
            w13.grow(gran * 2u, gran);
            w2.grow(gran * 2u, gran);
        } catch (...) {
            if (w13.mapped_bytes() > w13_prev) {
                auto rb = w13.detach_tail_chunks(w13_prev, w13.mapped_bytes() - w13_prev);
                rb_res.deposit(std::move(rb));
                rolled_back = true;
            }
        }
        SEPPIA_TEST_CHECK(rolled_back);
        SEPPIA_TEST_EQ(w13.mapped_bytes(), w13_prev);
        SEPPIA_TEST_EQ(w2.mapped_bytes(), gran);
        SEPPIA_TEST_EQ(rb_res.cached_bytes(), gran);
        rb_res.clear();
    }
}

void test_abort_recover_and_inflight_teardown(GpuCtx& ctx) {
    SyntheticTwoLayerMoe syn(ctx.stream.get());
    auto spill = Spill::create(syn.make_config(), ctx.facts, ctx.stream.get());

    const auto pol = nn::moe_launch_config(ctx.facts, ctx.paths);
    const auto wb = kernels::moe::workspace_bytes(pol, 4, 0, syn.shape);
    cuda::DeviceBuffer ws_buf(std::max<std::size_t>(wb.scratch_bytes, 4096));
    cuda::DeviceBuffer cnt_buf(std::max<std::size_t>(wb.counter_bytes, 256));
    CUDA_CHECK(cudaMemsetAsync(cnt_buf.data(), 0, cnt_buf.bytes(), ctx.stream.get()));
    cuda::DeviceBuffer act_buf(static_cast<std::size_t>(4 * syn.top_k * syn.inter) * sizeof(uint16_t));
    cuda::DeviceBuffer d_x(static_cast<std::size_t>(4 * syn.hidden) * sizeof(uint16_t));
    cuda::DeviceBuffer d_ids(static_cast<std::size_t>(4 * syn.top_k) * sizeof(int32_t));
    cuda::DeviceBuffer d_slot_ids(static_cast<std::size_t>(4 * syn.top_k) * sizeof(int32_t));
    cuda::DeviceBuffer d_wts(static_cast<std::size_t>(4 * syn.top_k) * sizeof(float));
    cuda::DeviceBuffer d_out_ref(static_cast<std::size_t>(4 * syn.hidden) * sizeof(float));
    cuda::DeviceBuffer d_out_hyb(static_cast<std::size_t>(4 * syn.hidden) * sizeof(float));

    auto h_x = make_random_bf16_matrix(2, syn.hidden, 8080u);
    std::vector<int32_t> h_ids = {0, 1, 10, 11, 2, 3, 12, 13};
    std::vector<float> h_wts(8, 0.25f);
    CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x.data(), h_x.size() * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, ctx.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(d_ids.data(), h_ids.data(), h_ids.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, ctx.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(d_wts.data(), h_wts.data(), h_wts.size() * sizeof(float),
                               cudaMemcpyHostToDevice, ctx.stream.get()));

    spill->start_window(ctx.stream.get());
    spill->abort();
    spill->record_layer_ring(0, 2, static_cast<const int32_t*>(d_ids.data()),
                             static_cast<int32_t*>(d_slot_ids.data()),
                             static_cast<const uint16_t*>(d_x.data()), ctx.stream.get(), false);
    spill->record_layer_merge(0, 2, static_cast<const int32_t*>(d_ids.data()),
                              static_cast<const float*>(d_wts.data()),
                              static_cast<float*>(d_out_hyb.data()), false, nullptr, 0,
                              ctx.stream.get(), false);
    spill->recover(ctx.stream.get());

    run_gpu_resident_decode(ctx, syn.ref_views[0], syn.shape, 2,
                            static_cast<const uint16_t*>(d_x.data()),
                            static_cast<const int32_t*>(d_ids.data()),
                            static_cast<const float*>(d_wts.data()),
                            static_cast<float*>(d_out_ref.data()), act_buf, ws_buf, cnt_buf);
    spill->start_window(ctx.stream.get());
    spill->record_layer_ring(0, 2, static_cast<const int32_t*>(d_ids.data()),
                             static_cast<int32_t*>(d_slot_ids.data()),
                             static_cast<const uint16_t*>(d_x.data()), ctx.stream.get(), false);
    run_gpu_resident_decode(ctx, spill->layer_gpu_view(0), syn.shape, 2,
                            static_cast<const uint16_t*>(d_x.data()),
                            static_cast<const int32_t*>(d_slot_ids.data()),
                            static_cast<const float*>(d_wts.data()),
                            static_cast<float*>(d_out_hyb.data()), act_buf, ws_buf, cnt_buf);
    spill->record_layer_merge(0, 2, static_cast<const int32_t*>(d_ids.data()),
                              static_cast<const float*>(d_wts.data()),
                              static_cast<float*>(d_out_hyb.data()), false, nullptr, 0,
                              ctx.stream.get(), false);
    spill->after_graph_launch(ctx.stream.get());
    spill->settle_accepted(2);

    std::vector<float> ref_h(static_cast<std::size_t>(2 * syn.hidden));
    std::vector<float> hyb_h(static_cast<std::size_t>(2 * syn.hidden));
    CUDA_CHECK(cudaMemcpyAsync(ref_h.data(), d_out_ref.data(), ref_h.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, ctx.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(hyb_h.data(), d_out_hyb.data(), hyb_h.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, ctx.stream.get()));
    cuda::sync_download(ctx.stream.get());
    SEPPIA_TEST_CHECK(rel_l2_err(hyb_h, ref_h) < 1.5e-2);

    {
        auto doomed = Spill::create(syn.make_config(), ctx.facts, ctx.stream.get());
        doomed->start_window(ctx.stream.get());
    }
}

void test_multichunk_span_prefill_parity_and_coalescing(GpuCtx& ctx) {
    constexpr int k_layers = 4;
    constexpr int k_hidden = 256;
    constexpr int k_inter = 128;
    constexpr int k_experts = 16;
    constexpr int k_top_k = 4;
    constexpr int k_vram_slots = 6;

    weights::MoeShape shape{};
    shape.hidden = k_hidden;
    shape.inter = k_inter;
    shape.experts = k_experts;
    shape.top_k = k_top_k;
    shape.softcap_act = false;
    shape.act = Activation::swiglu;

    const std::size_t w13_stride =
        static_cast<std::size_t>(2 * k_inter) * static_cast<std::size_t>(k_hidden / 32) * 17u;
    const std::size_t w2_stride =
        static_cast<std::size_t>(k_hidden) * static_cast<std::size_t>(k_inter / 32) * 17u;
    const std::size_t w13_tot = static_cast<std::size_t>(k_experts) * w13_stride;
    const std::size_t w2_tot = static_cast<std::size_t>(k_experts) * w2_stride;

    std::vector<cuda::PinnedHost> h_w13(k_layers);
    std::vector<cuda::PinnedHost> h_w2(k_layers);
    std::vector<cuda::DeviceBuffer> r_w13(k_layers);
    std::vector<cuda::DeviceBuffer> r_w2(k_layers);
    std::vector<weights::Expert> ref_views(k_layers);
    SpillConfig cfg{};
    cfg.device_id = 0;
    cfg.max_decode_rows = 32;
    cfg.policy.admit_uses = 1;
    cfg.policy.admit_margin = 0;
    for (int l = 0; l < k_layers; ++l) {
        auto v13 = make_random_mxfp4_matrix(k_experts, 2 * k_inter, k_hidden,
                                            11000u + static_cast<uint32_t>(l) * 37u);
        auto v2 = make_random_mxfp4_matrix(k_experts, k_hidden, k_inter,
                                           12000u + static_cast<uint32_t>(l) * 41u);
        auto p13 = cuda::try_pin(w13_tot);
        auto p2 = cuda::try_pin(w2_tot);
        SEPPIA_TEST_CHECK(p13.has_value() && p2.has_value());
        h_w13[l] = std::move(*p13);
        h_w2[l] = std::move(*p2);
        std::memcpy(h_w13[l].data(), v13.data(), w13_tot);
        std::memcpy(h_w2[l].data(), v2.data(), w2_tot);
        r_w13[l] = cuda::DeviceBuffer(w13_tot);
        r_w2[l] = cuda::DeviceBuffer(w2_tot);
        CUDA_CHECK(cudaMemcpyAsync(r_w13[l].data(), h_w13[l].data(), w13_tot,
                                   cudaMemcpyHostToDevice, ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(r_w2[l].data(), h_w2[l].data(), w2_tot,
                                   cudaMemcpyHostToDevice, ctx.stream.get()));

        weights::Expert ex{};
        ex.w13 = h_w13[l].data();
        ex.w2 = h_w2[l].data();
        ex.w13_format = weights::QuantFormat::mxfp4;
        ex.w2_format = weights::QuantFormat::mxfp4;
        ex.gate_up = weights::GateUpLayout::interleaved;
        ex.w13_layout = weights::ExpertLayout::row_major;
        ex.w2_layout = weights::ExpertLayout::row_major;

        SpillLayerSpec ld{};
        ld.layer = l;
        ld.vram_slots = k_vram_slots;
        ld.w13_stride_bytes = w13_stride;
        ld.w2_stride_bytes = w2_stride;
        ld.host_experts = ex;
        ld.shape = shape;
        cfg.layers.push_back(ld);

        ex.w13 = r_w13[l].data();
        ex.w2 = r_w2[l].data();
        ref_views[l] = ex;
    }
    cuda::sync_setup(ctx.stream.get());

    auto spill = Spill::create(cfg, ctx.facts, ctx.stream.get());

    constexpr int k_chunk = 24;
    const std::array<std::pair<int, int>, 3> cases{{
        {k_chunk, k_chunk},
        {3 * k_chunk, 3 * k_chunk},
        {2 * k_chunk + 7, 2 * k_chunk + 7},
    }};
    const int max_tokens = 3 * k_chunk;

    weights::PrefillMissStage dummy_stage{};
    const nn::MoE moe_probe{spill->layer_gpu_view(0), nullptr, nullptr, &ctx.facts, &ctx.paths,
                            shape};
    nn::Ctx m_ctx = nn::Ctx::measure();
    moe_probe.prefill(m_ctx, nn::MoePrefillArgs{
                                 .x = {nullptr, k_chunk, k_hidden},
                                 .out = {nullptr, k_chunk, k_hidden},
                                 .score = RouterScore::softmax,
                                 .prefill_miss_stage = &dummy_stage,
                             });
    cuda::Arena scratch(math::align_up(m_ctx.peak_bytes + (std::size_t{2} << 20), 4096u));

    cuda::DeviceBuffer d_x(static_cast<std::size_t>(max_tokens * k_hidden) * sizeof(uint16_t));
    cuda::DeviceBuffer d_logits(static_cast<std::size_t>(max_tokens * k_experts) * sizeof(float));
    cuda::DeviceBuffer d_out_ref(static_cast<std::size_t>(max_tokens * k_hidden) *
                                 sizeof(uint16_t));
    cuda::DeviceBuffer d_top_idx(static_cast<std::size_t>(k_chunk * k_top_k) * sizeof(int32_t));

    for (std::size_t ci_case = 0; ci_case < cases.size(); ++ci_case) {
        const int total_tokens = cases[ci_case].first;
        const int req_span = cases[ci_case].second;
        auto h_x = make_random_bf16_matrix(total_tokens, k_hidden,
                                           13000u + static_cast<uint32_t>(ci_case));
        std::vector<float> h_logits(static_cast<std::size_t>(total_tokens * k_experts));
        std::mt19937 rng(14000u + static_cast<uint32_t>(ci_case));
        std::uniform_real_distribution<float> ldist(-1.0f, 1.0f);
        for (int t = 0; t < total_tokens; ++t) {
            for (int e = 0; e < k_experts; ++e) {
                const bool hot_tail = (t >= total_tokens - 16) && (e == 1 || e == 7 || e == 10 || e == 14);
                h_logits[static_cast<std::size_t>(t * k_experts + e)] =
                    ldist(rng) + (hot_tail ? 5.0f : 0.0f);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x.data(), h_x.size() * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice, ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(d_logits.data(), h_logits.data(), h_logits.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, ctx.stream.get()));

        const int guard_tokens = std::max(total_tokens, spill->crossover_tokens() + 64);
        const std::size_t per_tok_bytes = static_cast<std::size_t>(3 * k_hidden) * sizeof(float);
        auto guard =
            spill->start_prefill(guard_tokens, 0, ctx.stream.get(), k_chunk, per_tok_bytes);
        SEPPIA_TEST_CHECK(guard.is_staged());
        SEPPIA_TEST_CHECK(guard.span_plan().chunks_per_span >= 2);
        SEPPIA_TEST_EQ(guard.span_plan().state_bytes,
                       static_cast<std::size_t>(guard.span_plan().span_tokens) * per_tok_bytes);

        std::vector<cuda::DeviceBuffer> d_layer_out(k_layers);
        for (int l = 0; l < k_layers; ++l) {
            d_layer_out[l] = cuda::DeviceBuffer(
                static_cast<std::size_t>(total_tokens * k_hidden) * sizeof(uint16_t));
        }

        const int pass_span = (ci_case == 1) ? (2 * k_chunk) : req_span;
        int done = 0;
        while (done < total_tokens) {
            if (done > 0) guard.prefetch_pass_start(ctx.stream.get());
            const int pass_toks = std::min(pass_span, total_tokens - done);
            const int num_chunks = math::ceil_div(pass_toks, k_chunk);
            for (int l = 0; l < k_layers; ++l) {
                const nn::MoE moe_sp{spill->layer_gpu_view(l), nullptr, nullptr, &ctx.facts,
                                     &ctx.paths, shape};
                for (int ci = 0; ci < num_chunks; ++ci) {
                    const int off = done + ci * k_chunk;
                    const int cur = std::min(k_chunk, pass_toks - ci * k_chunk);
                    const auto st = guard.stage_layer(l, ctx.stream.get());
                    nn::Ctx c =
                        nn::Ctx::over(scratch.data(), scratch.capacity_bytes(), ctx.stream.get());
                    moe_sp.prefill(
                        c, nn::MoePrefillArgs{
                               .x = {reinterpret_cast<const __nv_bfloat16*>(d_x.data()) +
                                         static_cast<std::size_t>(off) * k_hidden,
                                     cur, k_hidden},
                               .router_logits = {static_cast<const float*>(d_logits.data()) +
                                                     static_cast<std::size_t>(off) * k_experts,
                                                 cur, k_experts},
                               .out = {reinterpret_cast<__nv_bfloat16*>(d_layer_out[l].data()) +
                                           static_cast<std::size_t>(off) * k_hidden,
                                       cur, k_hidden},
                               .score = RouterScore::softmax,
                               .prefill_miss_stage = &st,
                               .top_idx_out = {static_cast<int32_t*>(d_top_idx.data()), cur,
                                               k_top_k},
                           });
                    guard.record_pe128(l, cur, static_cast<const int32_t*>(d_top_idx.data()),
                                       ctx.stream.get());
                }
            }
            done += pass_toks;
        }
        guard = Spill::PrefillScope{};

        std::vector<uint16_t> h_ref_u16(static_cast<std::size_t>(total_tokens * k_hidden));
        std::vector<uint16_t> h_got_u16(static_cast<std::size_t>(total_tokens * k_hidden));
        std::vector<float> ref_f(h_ref_u16.size());
        std::vector<float> got_f(h_got_u16.size());
        for (int l = 0; l < k_layers; ++l) {
            const nn::MoE moe_r{ref_views[l], nullptr, nullptr, &ctx.facts, &ctx.paths, shape};
            for (int off = 0; off < total_tokens; off += k_chunk) {
                const int cur = std::min(k_chunk, total_tokens - off);
                nn::Ctx cr =
                    nn::Ctx::over(scratch.data(), scratch.capacity_bytes(), ctx.stream.get());
                moe_r.prefill(
                    cr, nn::MoePrefillArgs{
                            .x = {reinterpret_cast<const __nv_bfloat16*>(d_x.data()) +
                                      static_cast<std::size_t>(off) * k_hidden,
                                  cur, k_hidden},
                            .router_logits = {static_cast<const float*>(d_logits.data()) +
                                                  static_cast<std::size_t>(off) * k_experts,
                                              cur, k_experts},
                            .out = {reinterpret_cast<__nv_bfloat16*>(d_out_ref.data()) +
                                        static_cast<std::size_t>(off) * k_hidden,
                                    cur, k_hidden},
                            .score = RouterScore::softmax,
                        });
            }
            CUDA_CHECK(cudaMemcpyAsync(h_ref_u16.data(), d_out_ref.data(),
                                       h_ref_u16.size() * sizeof(uint16_t),
                                       cudaMemcpyDeviceToHost, ctx.stream.get()));
            CUDA_CHECK(cudaMemcpyAsync(h_got_u16.data(), d_layer_out[l].data(),
                                       h_got_u16.size() * sizeof(uint16_t),
                                       cudaMemcpyDeviceToHost, ctx.stream.get()));
            cuda::sync_download(ctx.stream.get());
            for (std::size_t i = 0; i < h_ref_u16.size(); ++i) {
                ref_f[i] = bf16_bits_to_f32(h_ref_u16[i]);
                got_f[i] = bf16_bits_to_f32(h_got_u16[i]);
            }
            SEPPIA_TEST_CHECK(rel_l2_err(got_f, ref_f) < 1e-2);
        }
    }

    const auto pol = nn::moe_launch_config(ctx.facts, ctx.paths);
    const auto wb = kernels::moe::workspace_bytes(pol, 1, 0, shape);
    cuda::DeviceBuffer ws_b(std::max<std::size_t>(wb.scratch_bytes, 4096));
    cuda::DeviceBuffer cnt_b(std::max<std::size_t>(wb.counter_bytes, 256));
    CUDA_CHECK(cudaMemsetAsync(cnt_b.data(), 0, cnt_b.bytes(), ctx.stream.get()));
    cuda::DeviceBuffer act_b(static_cast<std::size_t>(k_top_k * k_inter) * sizeof(uint16_t));
    cuda::DeviceBuffer d_ids_w(static_cast<std::size_t>(k_top_k) * sizeof(int32_t));
    cuda::DeviceBuffer d_slot_w(static_cast<std::size_t>(k_top_k) * sizeof(int32_t));
    cuda::DeviceBuffer d_wts_w(static_cast<std::size_t>(k_top_k) * sizeof(float));
    cuda::DeviceBuffer d_out_w(static_cast<std::size_t>(k_hidden) * sizeof(float));
    const std::array<int32_t, 4> hot_ids{1, 7, 10, 14};
    const std::array<float, 4> hot_wts{0.25f, 0.25f, 0.25f, 0.25f};
    CUDA_CHECK(cudaMemcpyAsync(d_ids_w.data(), hot_ids.data(), sizeof(hot_ids),
                               cudaMemcpyHostToDevice, ctx.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(d_wts_w.data(), hot_wts.data(), sizeof(hot_wts),
                               cudaMemcpyHostToDevice, ctx.stream.get()));
    const uint64_t misses_before = spill->stats().cpu_misses;
    spill->start_window(ctx.stream.get());
    spill->record_layer_ring(0, 1, static_cast<const int32_t*>(d_ids_w.data()),
                             static_cast<int32_t*>(d_slot_w.data()),
                             static_cast<const uint16_t*>(d_x.data()), ctx.stream.get(), false);
    run_gpu_resident_decode(ctx, spill->layer_gpu_view(0), shape, 1,
                            static_cast<const uint16_t*>(d_x.data()),
                            static_cast<const int32_t*>(d_slot_w.data()),
                            static_cast<const float*>(d_wts_w.data()),
                            static_cast<float*>(d_out_w.data()), act_b, ws_b, cnt_b);
    spill->record_layer_merge(0, 1, static_cast<const int32_t*>(d_ids_w.data()),
                              static_cast<const float*>(d_wts_w.data()),
                              static_cast<float*>(d_out_w.data()), false, nullptr, 0,
                              ctx.stream.get(), false);
    spill->after_graph_launch(ctx.stream.get());
    spill->settle_accepted(1);
    SEPPIA_TEST_EQ(spill->stats().cpu_misses, misses_before);
}

void test_spill_pcie_probe_4shot(GpuCtx& ctx) {
    SyntheticTwoLayerMoe syn(ctx.stream.get());
    auto spill = Spill::create(syn.make_config(), ctx.facts, ctx.stream.get());
    const SpillStats st = spill->stats();
    SEPPIA_TEST_CHECK(st.is_active);
    SEPPIA_TEST_CHECK(std::isfinite(st.measured_pcie_gbps));
    SEPPIA_TEST_CHECK(st.measured_pcie_gbps > 0.5 && st.measured_pcie_gbps < 1000.0);
    SEPPIA_TEST_EQ(st.measured_pcie_gbps, spill->measured_pcie_gbps());
    SEPPIA_TEST_CHECK(st.crossover_tokens > 0);
}

void test_vision_vram_guard_spill_borrow_and_raii_restore(GpuCtx& ctx) {
    if (!cuda::vmm_supported()) return;
    SyntheticTwoLayerMoe syn(ctx.stream.get(), 1024, 512, 16, 4, 12);
    cuda::VmmReservoir reservoir(std::size_t{64} << 20);
    auto spill = Spill::create(syn.make_config(true), ctx.facts, ctx.stream.get(), &reservoir);
    SEPPIA_TEST_CHECK(spill != nullptr);
    if (spill->is_fallback_vmm()) return;
    const std::size_t initial_lent = spill->lent_bytes();
    const int initial_live = spill->live_slots(0);
    cuda::Arena scratch(std::size_t{4} << 20);
    const std::size_t cur_free = cuda::available_vram_above_floor(-1, 0);
    const std::size_t tight_floor =
        cur_free > (std::size_t{16} << 20) ? (cur_free - (std::size_t{16} << 20)) : std::size_t{0};
    {
        ReclaimTargets vctx{};
        vctx.stream = ctx.stream.get();
        vctx.vram_floor_bytes = tight_floor;
        vctx.reservoir = &reservoir;
        vctx.scratch_arenas = {&scratch, nullptr, nullptr, nullptr};
        vctx.spill_moe = spill.get();
        VramLoan guard = reclaim_vram(vctx, std::size_t{48} << 20);
        SEPPIA_TEST_EQ(scratch.capacity_bytes(), std::size_t{0});
        SEPPIA_TEST_EQ(reservoir.cached_bytes(), std::size_t{0});
        SEPPIA_TEST_CHECK(guard.is_armed());
        SEPPIA_TEST_CHECK(guard.borrowed_bytes() > 0);
        SEPPIA_TEST_CHECK(spill->lent_bytes() > initial_lent);
        SEPPIA_TEST_CHECK(spill->live_slots(0) < initial_live);
    }
    SEPPIA_TEST_EQ(spill->lent_bytes(), initial_lent);
    SEPPIA_TEST_EQ(spill->live_slots(0), initial_live);
    {
        ReclaimTargets vctx{};
        vctx.stream = ctx.stream.get();
        vctx.vram_floor_bytes = cur_free + (std::size_t{1} << 30);
        vctx.mode = ReclaimMode::strict_floor;
        vctx.reservoir = &reservoir;
        vctx.spill_moe = spill.get();
        SEPPIA_TEST_THROWS((void)reclaim_vram(vctx, std::size_t{44} << 20), std::runtime_error);
        SEPPIA_TEST_EQ(spill->lent_bytes(), initial_lent);
        SEPPIA_TEST_EQ(spill->live_slots(0), initial_live);
    }
}

void test_multiwave_prefill_staged_parity(GpuCtx& ctx) {
    SyntheticTwoLayerMoe syn(ctx.stream.get(), 256, 128, 80, 4, 4);
    auto spill = Spill::create(syn.make_config(), ctx.facts, ctx.stream.get());

    const int tokens = 64;
    auto h_x = make_random_bf16_matrix(tokens, syn.hidden, 8181u);
    std::vector<float> h_logits(static_cast<std::size_t>(tokens * syn.experts), -2.0f);
    for (int t = 0; t < tokens; ++t) {
        const int base = (t * 4) % syn.experts;
        for (int k = 0; k < syn.top_k; ++k) {
            const int e = (base + k) % syn.experts;
            h_logits[static_cast<std::size_t>(t * syn.experts + e)] = 4.0f - 0.1f * static_cast<float>(k);
        }
    }

    cuda::DeviceBuffer d_x(h_x.size() * sizeof(uint16_t));
    cuda::DeviceBuffer d_logits(h_logits.size() * sizeof(float));
    cuda::DeviceBuffer d_out_ref(static_cast<std::size_t>(tokens * syn.hidden) * sizeof(uint16_t));
    cuda::DeviceBuffer d_out_staged(static_cast<std::size_t>(tokens * syn.hidden) * sizeof(uint16_t));
    CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x.data(), h_x.size() * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, ctx.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(d_logits.data(), h_logits.data(), h_logits.size() * sizeof(float),
                               cudaMemcpyHostToDevice, ctx.stream.get()));

    const nn::MoE moe_ref{syn.ref_views[0], nullptr, nullptr, &ctx.facts, &ctx.paths, syn.shape};
    const nn::MoE moe_sp0{spill->layer_gpu_view(0), nullptr, nullptr, &ctx.facts, &ctx.paths,
                          syn.shape};
    const nn::MoE moe_sp1{spill->layer_gpu_view(1), nullptr, nullptr, &ctx.facts, &ctx.paths,
                          syn.shape};

    weights::PrefillMissStage dummy_stage{};
    nn::Ctx m_staged = nn::Ctx::measure();
    moe_sp0.prefill(m_staged, nn::MoePrefillArgs{
                                  .x = {nullptr, tokens, syn.hidden},
                                  .router_logits = {nullptr, tokens, syn.experts},
                                  .out = {nullptr, tokens, syn.hidden},
                                  .score = RouterScore::softmax,
                                  .prefill_miss_stage = &dummy_stage,
                              });
    cuda::Arena scratch(math::align_up(m_staged.peak_bytes + (std::size_t{2} << 20), 4096u));

    {
        nn::Ctx c = nn::Ctx::over(scratch.data(), scratch.capacity_bytes(), ctx.stream.get());
        moe_ref.prefill(c, nn::MoePrefillArgs{
                               .x = {reinterpret_cast<const __nv_bfloat16*>(d_x.data()), tokens,
                                     syn.hidden},
                               .router_logits = {static_cast<const float*>(d_logits.data()), tokens,
                                                 syn.experts},
                               .out = {reinterpret_cast<__nv_bfloat16*>(d_out_ref.data()), tokens,
                                       syn.hidden},
                               .score = RouterScore::softmax,
                           });
    }

    {
        auto guard = spill->start_prefill(spill->crossover_tokens() + 64, 0, ctx.stream.get());
        SEPPIA_TEST_CHECK(guard.is_staged());
        const auto st0 = guard.stage_layer(0, ctx.stream.get());
        const int expected_waves =
            math::ceil_div(syn.experts - syn.vram_slots, k_spill_prefill_stage_wave_slots);
        SEPPIA_TEST_EQ(st0.wave_count, expected_waves);
        {
            nn::Ctx c = nn::Ctx::over(scratch.data(), scratch.capacity_bytes(), ctx.stream.get());
            moe_sp0.prefill(c, nn::MoePrefillArgs{
                                   .x = {reinterpret_cast<const __nv_bfloat16*>(d_x.data()), tokens,
                                         syn.hidden},
                                   .router_logits = {static_cast<const float*>(d_logits.data()),
                                                     tokens, syn.experts},
                                   .out = {reinterpret_cast<__nv_bfloat16*>(d_out_staged.data()),
                                           tokens, syn.hidden},
                                   .score = RouterScore::softmax,
                                   .prefill_miss_stage = &st0,
                               });
        }
        const auto st1 = guard.stage_layer(1, ctx.stream.get());
        SEPPIA_TEST_EQ(st1.wave_count, expected_waves);
        {
            nn::Ctx c = nn::Ctx::over(scratch.data(), scratch.capacity_bytes(), ctx.stream.get());
            moe_sp1.prefill(c, nn::MoePrefillArgs{
                                   .x = {reinterpret_cast<const __nv_bfloat16*>(d_x.data()), tokens,
                                         syn.hidden},
                                   .router_logits = {static_cast<const float*>(d_logits.data()),
                                                     tokens, syn.experts},
                                   .out = {reinterpret_cast<__nv_bfloat16*>(d_out_staged.data()),
                                           tokens, syn.hidden},
                                   .score = RouterScore::softmax,
                                   .prefill_miss_stage = &st1,
                               });
        }
        const auto st0_again = guard.stage_layer(0, ctx.stream.get());
        SEPPIA_TEST_EQ(st0_again.wave_count, expected_waves);
        {
            nn::Ctx c = nn::Ctx::over(scratch.data(), scratch.capacity_bytes(), ctx.stream.get());
            moe_sp0.prefill(c, nn::MoePrefillArgs{
                                   .x = {reinterpret_cast<const __nv_bfloat16*>(d_x.data()), tokens,
                                         syn.hidden},
                                   .router_logits = {static_cast<const float*>(d_logits.data()),
                                                     tokens, syn.experts},
                                   .out = {reinterpret_cast<__nv_bfloat16*>(d_out_staged.data()),
                                           tokens, syn.hidden},
                                   .score = RouterScore::softmax,
                                   .prefill_miss_stage = &st0_again,
                               });
        }
    }

    std::vector<uint16_t> h_ref(static_cast<std::size_t>(tokens * syn.hidden));
    std::vector<uint16_t> h_stg(static_cast<std::size_t>(tokens * syn.hidden));
    CUDA_CHECK(cudaMemcpyAsync(h_ref.data(), d_out_ref.data(), h_ref.size() * sizeof(uint16_t),
                               cudaMemcpyDeviceToHost, ctx.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(h_stg.data(), d_out_staged.data(), h_stg.size() * sizeof(uint16_t),
                               cudaMemcpyDeviceToHost, ctx.stream.get()));
    cuda::sync_download(ctx.stream.get());
    std::vector<float> f_ref(h_ref.size());
    std::vector<float> f_stg(h_stg.size());
    for (std::size_t i = 0; i < h_ref.size(); ++i) {
        f_ref[i] = bf16_bits_to_f32(h_ref[i]);
        f_stg[i] = bf16_bits_to_f32(h_stg[i]);
    }
    SEPPIA_TEST_CHECK(rel_l2_err(f_ref, f_stg) < 1e-4);
}

void test_active_prefill_guard_lend_and_restore_parity(GpuCtx& ctx) {
    if (!cuda::vmm_supported(0)) return;
    SyntheticTwoLayerMoe syn(ctx.stream.get(), 2048, 1024, 16, 4, 12);
    auto spill = Spill::create(syn.make_config(/*use_vmm=*/true), ctx.facts, ctx.stream.get());
    if (spill->is_fallback_vmm()) return;
    const int expected_slots = moe::spill_vmm_cap_slots(syn.vram_slots, syn.experts, true);
    spill->fill(ctx.stream.get());
    SEPPIA_TEST_EQ(spill->live_slots(0), expected_slots);
    SEPPIA_TEST_EQ(spill->live_slots(1), expected_slots);

    const int tokens = 32;
    auto h_x = make_random_bf16_matrix(tokens, syn.hidden, 7771u);
    std::vector<float> h_logits(static_cast<std::size_t>(tokens * syn.experts), -10.0f);
    for (int t = 0; t < tokens; ++t) {
        h_logits[static_cast<std::size_t>(t * syn.experts + 8)] = 5.0f;
        h_logits[static_cast<std::size_t>(t * syn.experts + 9)] = 4.5f;
        h_logits[static_cast<std::size_t>(t * syn.experts + 10)] = 4.0f;
        h_logits[static_cast<std::size_t>(t * syn.experts + 11)] = 3.5f;
    }

    cuda::DeviceBuffer d_x(h_x.size() * sizeof(uint16_t));
    cuda::DeviceBuffer d_logits(h_logits.size() * sizeof(float));
    cuda::DeviceBuffer d_out_ref0(static_cast<std::size_t>(tokens * syn.hidden) * sizeof(uint16_t));
    cuda::DeviceBuffer d_out_ref1(static_cast<std::size_t>(tokens * syn.hidden) * sizeof(uint16_t));
    cuda::DeviceBuffer d_out_stg(static_cast<std::size_t>(tokens * syn.hidden) * sizeof(uint16_t));
    CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x.data(), h_x.size() * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, ctx.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(d_logits.data(), h_logits.data(), h_logits.size() * sizeof(float),
                               cudaMemcpyHostToDevice, ctx.stream.get()));

    const nn::MoE moe_ref0{syn.ref_views[0], nullptr, nullptr, &ctx.facts, &ctx.paths, syn.shape};
    const nn::MoE moe_ref1{syn.ref_views[1], nullptr, nullptr, &ctx.facts, &ctx.paths, syn.shape};
    const nn::MoE moe_sp0{spill->layer_gpu_view(0), nullptr, nullptr, &ctx.facts, &ctx.paths,
                          syn.shape};
    const nn::MoE moe_sp1{spill->layer_gpu_view(1), nullptr, nullptr, &ctx.facts, &ctx.paths,
                          syn.shape};
    weights::PrefillMissStage dummy{};
    nn::Ctx m = nn::Ctx::measure();
    moe_sp0.prefill(m, nn::MoePrefillArgs{
                           .x = {nullptr, tokens, syn.hidden},
                           .router_logits = {nullptr, tokens, syn.experts},
                           .out = {nullptr, tokens, syn.hidden},
                           .score = RouterScore::softmax,
                           .prefill_miss_stage = &dummy,
                       });
    cuda::Arena scratch(math::align_up(m.peak_bytes + (std::size_t{2} << 20), 4096u));

    const auto run_ref = [&](const nn::MoE& moe_ref, cuda::DeviceBuffer& out_buf) {
        nn::Ctx c = nn::Ctx::over(scratch.data(), scratch.capacity_bytes(), ctx.stream.get());
        moe_ref.prefill(c, nn::MoePrefillArgs{
                               .x = {reinterpret_cast<const __nv_bfloat16*>(d_x.data()), tokens,
                                     syn.hidden},
                               .router_logits = {static_cast<const float*>(d_logits.data()), tokens,
                                                 syn.experts},
                               .out = {reinterpret_cast<__nv_bfloat16*>(out_buf.data()), tokens,
                                       syn.hidden},
                               .score = RouterScore::softmax,
                           });
    };
    run_ref(moe_ref0, d_out_ref0);
    run_ref(moe_ref1, d_out_ref1);

    std::vector<uint16_t> h_ref0(static_cast<std::size_t>(tokens * syn.hidden));
    std::vector<uint16_t> h_ref1(static_cast<std::size_t>(tokens * syn.hidden));
    CUDA_CHECK(cudaMemcpyAsync(h_ref0.data(), d_out_ref0.data(), h_ref0.size() * sizeof(uint16_t),
                               cudaMemcpyDeviceToHost, ctx.stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(h_ref1.data(), d_out_ref1.data(), h_ref1.size() * sizeof(uint16_t),
                               cudaMemcpyDeviceToHost, ctx.stream.get()));
    cuda::sync_download(ctx.stream.get());
    std::vector<float> f_ref0(h_ref0.size());
    std::vector<float> f_ref1(h_ref1.size());
    for (std::size_t i = 0; i < h_ref0.size(); ++i) {
        f_ref0[i] = bf16_bits_to_f32(h_ref0[i]);
        f_ref1[i] = bf16_bits_to_f32(h_ref1[i]);
    }

    auto& ledger = cuda::memory_ledger();
    const mem::Resource dev_res{mem::ResourceKind::device, 0};
    ledger.refresh(cuda::observe_memory, false, {&dev_res, 1});
    const std::size_t owned_before = ledger.probe(dev_res).value().account.owned_bytes;

    const auto verify_partition_and_parity = [&](Spill::PrefillScope& guard, int layer_idx,
                                                 const nn::MoE& moe_sp,
                                                 const std::vector<float>& f_ref) {
        CUDA_CHECK(cudaMemsetAsync(d_out_stg.data(), 0, d_out_stg.bytes(), ctx.stream.get()));
        CUDA_CHECK(cudaMemsetAsync(scratch.data(), 0, scratch.capacity_bytes(), ctx.stream.get()));
        const auto st = guard.stage_layer(layer_idx, ctx.stream.get());
        std::vector<int32_t> h_slot(static_cast<std::size_t>(syn.experts));
        std::vector<int32_t> h_miss(static_cast<std::size_t>(syn.experts));
        CUDA_CHECK(cudaMemcpyAsync(h_slot.data(), st.slot_table_dev,
                                   h_slot.size() * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                   ctx.stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(h_miss.data(), st.miss_slot_map_dev,
                                   h_miss.size() * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                   ctx.stream.get()));
        cuda::sync_download(ctx.stream.get());
        for (int e = 0; e < syn.experts; ++e) {
            const bool is_res = h_slot[static_cast<std::size_t>(e)] >= 0;
            const bool is_miss = h_miss[static_cast<std::size_t>(e)] >= 0;
            SEPPIA_TEST_CHECK(is_res != is_miss);
        }
        {
            nn::Ctx c = nn::Ctx::over(scratch.data(), scratch.capacity_bytes(), ctx.stream.get());
            moe_sp.prefill(c, nn::MoePrefillArgs{
                                  .x = {reinterpret_cast<const __nv_bfloat16*>(d_x.data()), tokens,
                                        syn.hidden},
                                  .router_logits = {static_cast<const float*>(d_logits.data()),
                                                    tokens, syn.experts},
                                  .out = {reinterpret_cast<__nv_bfloat16*>(d_out_stg.data()),
                                          tokens, syn.hidden},
                                  .score = RouterScore::softmax,
                                  .prefill_miss_stage = &st,
                              });
        }
        std::vector<uint16_t> h_stg(f_ref.size());
        CUDA_CHECK(cudaMemcpyAsync(h_stg.data(), d_out_stg.data(), h_stg.size() * sizeof(uint16_t),
                                   cudaMemcpyDeviceToHost, ctx.stream.get()));
        cuda::sync_download(ctx.stream.get());
        std::vector<float> f_stg(h_stg.size());
        for (std::size_t i = 0; i < h_stg.size(); ++i) f_stg[i] = bf16_bits_to_f32(h_stg[i]);
        SEPPIA_TEST_CHECK(rel_l2_err(f_stg, f_ref) < 1e-2);
    };

    {
        VramLoan scratch_loan;
        auto spill_guard =
            spill->start_prefill(spill->crossover_tokens() + 64, 0, ctx.stream.get());
        SEPPIA_TEST_CHECK(spill_guard.is_staged());

        const std::size_t cur_free = cuda::available_vram_above_floor(-1, 0);
        ReclaimTargets targets{};
        targets.stream = ctx.stream.get();
        targets.vram_floor_bytes = cur_free;
        targets.spill_moe = spill.get();
        scratch_loan = reclaim_vram(targets, std::size_t{36} << 20);
        SEPPIA_TEST_CHECK(scratch_loan.is_armed());
        SEPPIA_TEST_CHECK(spill->lent_bytes() > 0);
        SEPPIA_TEST_CHECK(spill->live_slots(0) < expected_slots);

        verify_partition_and_parity(spill_guard, 0, moe_sp0, f_ref0);

        const std::size_t deeper_lent =
            spill->set_kv_lend_bytes(spill->lent_bytes() + (std::size_t{16} << 20),
                                     ctx.stream.get());
        SEPPIA_TEST_CHECK(deeper_lent >= spill->lent_bytes());
        verify_partition_and_parity(spill_guard, 1, moe_sp1, f_ref1);

        const std::size_t rem_mid = spill->set_kv_lend_bytes(0, ctx.stream.get());
        SEPPIA_TEST_EQ(rem_mid, std::size_t{0});
        SEPPIA_TEST_EQ(spill->live_slots(0), expected_slots);
        verify_partition_and_parity(spill_guard, 0, moe_sp0, f_ref0);

        const std::size_t relend =
            spill->set_kv_lend_bytes(std::size_t{24} << 20, ctx.stream.get());
        SEPPIA_TEST_CHECK(relend > 0);
        verify_partition_and_parity(spill_guard, 1, moe_sp1, f_ref1);
    }

    cuda::sync_setup(ctx.stream.get());
    SEPPIA_TEST_EQ(spill->lent_bytes(), std::size_t{0});
    SEPPIA_TEST_EQ(spill->live_slots(0), spill->max_slots(0));
    SEPPIA_TEST_EQ(spill->live_slots(1), spill->max_slots(1));
    ledger.refresh(cuda::observe_memory, false, {&dev_res, 1});
    const std::size_t owned_after = ledger.probe(dev_res).value().account.owned_bytes;
    SEPPIA_TEST_EQ(owned_after, owned_before);
}

void test_concurrent_stats_readers_and_commit_slots_no_ratchet(GpuCtx& ctx) {
    SyntheticTwoLayerMoe syn(ctx.stream.get(), 1024, 512, 16, 4, 12);
    auto cfg = syn.make_config(/*use_vmm=*/true);
    cfg.layers[0].initial_slots = 6;
    cfg.layers[1].initial_slots = 6;
    auto spill = Spill::create(cfg, ctx.facts, ctx.stream.get());
    moe::Cache bank;
    bank.bind_spill(*spill);
    const int initial_target0 = spill->restore_target_slots(0);
    const int initial_target1 = spill->restore_target_slots(1);

    mem::MemoryPlan dummy_plan{};
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> reads{0};
    std::thread reader([&] {
        while (!stop.load(std::memory_order_acquire)) {
            const SpillStats st = spill->stats();
            const CacheSummary cs = moe::summarize_cache(bank, spill.get());
            const SpillStats merged = moe::summarize_spill_stats(bank, spill.get(), dummy_plan);
            SEPPIA_TEST_CHECK(st.is_active);
            SEPPIA_TEST_CHECK(merged.is_active);
            SEPPIA_TEST_EQ(cs.layer_residency.size(), std::size_t{2});
            reads.fetch_add(1, std::memory_order_relaxed);
        }
    });

    if (!spill->is_fallback_vmm()) {
        const std::array<int, 2> shrunk{4, 4};
        spill->commit_slots(shrunk, ctx.stream.get());
        SEPPIA_TEST_EQ(spill->restore_target_slots(0), initial_target0);
        SEPPIA_TEST_EQ(spill->restore_target_slots(1), initial_target1);

        const std::array<int, 2> restored{initial_target0, initial_target1};
        spill->commit_slots(restored, ctx.stream.get());
        SEPPIA_TEST_EQ(spill->restore_target_slots(0), initial_target0);
        SEPPIA_TEST_EQ(spill->restore_target_slots(1), initial_target1);

        for (int i = 0; i < 4; ++i) {
            (void)spill->set_kv_lend_bytes(std::size_t{4} << 20, ctx.stream.get());
            (void)spill->set_kv_lend_bytes(0, ctx.stream.get());
        }
    }
    stop.store(true, std::memory_order_release);
    reader.join();
    SEPPIA_TEST_CHECK(reads.load(std::memory_order_relaxed) > 0);
}

}  // namespace

int main(int argc, char** argv) {
    bool fast = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") fast = true;
    }
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        (void)cudaGetLastError();
        return 77;
    }
    return seppia::test::run("models_spill_moe", [fast] {
        GpuCtx ctx;
        test_hybrid_vs_resident_parity_and_graph_replay(ctx, fast);
        test_pinned_ring_wraparound_and_2hit_promotion(ctx);
        test_prefill_crossover_staged_parity_and_pe128(ctx);
        test_multichunk_span_prefill_parity_and_coalescing(ctx);
        test_protected_spill_fill(ctx);
        test_vmm_lend_reclaim_zero_leak_and_two_plane_oom(ctx);
        test_abort_recover_and_inflight_teardown(ctx);
        test_spill_pcie_probe_4shot(ctx);
        test_vision_vram_guard_spill_borrow_and_raii_restore(ctx);
        test_multiwave_prefill_staged_parity(ctx);
        test_active_prefill_guard_lend_and_restore_parity(ctx);
        test_concurrent_stats_readers_and_commit_slots_no_ratchet(ctx);
    });
}
