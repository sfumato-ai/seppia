#include "l0_common.h"

#include "core/convert.h"
#include "core/math.h"
#include "core/memory.h"
#include "kernels/blas/blas.h"
#include "models/common/vision.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace vh = seppia::models::vision_host;

void fill_bf16(std::byte* dst, std::size_t elems, uint32_t salt, float scale) {
    auto* out = reinterpret_cast<uint16_t*>(dst);
    for (std::size_t i = 0; i < elems; ++i) {
        const float v = scale * std::sin(static_cast<float>((i * 17u + salt) % 257u) * 0.13f);
        out[i] = f32_to_bf16(v);
    }
}

void test_stage_plan_and_guards(GpuContext& ctx) {
    const vh::StagePlan nvfp4_like = vh::plan_stage(12391680u, 8800000u, 17300000u);
    SEPPIA_TEST_EQ(nvfp4_like.slot_stride_bytes, std::size_t{12391680u});
    SEPPIA_TEST_EQ(nvfp4_like.total_bytes, std::size_t{2u * 12391680u});

    const vh::StagePlan big_epi = vh::plan_stage(4096u, 8192u, 65536u);
    SEPPIA_TEST_EQ(big_epi.slot_stride_bytes, std::size_t{8192u});
    SEPPIA_TEST_EQ(big_epi.total_bytes, std::size_t{65536u});

    vh::WeightStorage storage;
    std::byte* host = storage.alloc_host(32768u, "test_vision_streamer_guards", true);
    SEPPIA_TEST_CHECK(host != nullptr);

    cuda::DeviceBuffer small_buf(8192u);
    const vh::StageBuffer undersized{static_cast<std::byte*>(small_buf.data()), 4096u, 8192u};
    vh::LayerStreamer streamer;

    SEPPIA_TEST_THROWS((void)streamer.begin_prologue_and_layer0(storage, undersized, 0u, 8192u,
                                                                8192u, 4096u, 2, ctx.stream.get()),
                       std::runtime_error);
    SEPPIA_TEST_THROWS(
        (void)streamer.acquire_epilogue(storage, undersized, 0u, 16384u, ctx.stream.get()),
        std::runtime_error);

    SEPPIA_TEST_THROWS(
        (void)streamer.begin_prologue_and_layer0(storage, undersized, 0u, 4096u, 4096u, 4096u, 8,
                                                 ctx.stream.get()), std::runtime_error);
    SEPPIA_TEST_THROWS((void)streamer.acquire_layer(storage, 1, 2, undersized, SIZE_MAX - 1u, 2u,
                                                    ctx.stream.get()), std::runtime_error);
    cuda::DeviceBuffer ok_buf(16384u);
    const vh::StageBuffer ok_stage{static_cast<std::byte*>(ok_buf.data()), 8192u, 16384u};
    {
        auto pro = streamer.begin_prologue_and_layer0(storage, ok_stage, 0u, 4096u, 4096u, 4096u, 2,
                                                      ctx.stream.get());
        SEPPIA_TEST_CHECK(pro && pro.data() == ok_stage.slot(1));
        auto moved_ctor(std::move(pro));
        SEPPIA_TEST_CHECK(!pro && moved_ctor.data() == ok_stage.slot(1));
        vh::LayerStreamer::Lease moved_assign;
        moved_assign = std::move(moved_ctor);
        SEPPIA_TEST_CHECK(!moved_ctor && moved_assign.data() == ok_stage.slot(1));
        SEPPIA_TEST_THROWS((void)streamer.acquire_layer(storage, 0, 2, ok_stage, 4096u, 4096u,
                                                        ctx.stream.get()),
                           std::runtime_error);
        SEPPIA_TEST_THROWS(
            (void)streamer.acquire_epilogue(storage, ok_stage, 12288u, 4096u, ctx.stream.get()),
            std::runtime_error);
    }
    {
        const auto ep =
            streamer.acquire_epilogue(storage, ok_stage, 12288u, 4096u, ctx.stream.get());
        SEPPIA_TEST_CHECK(ep && ep.data() == ok_stage.base);
    }
    ctx.sync();
}

void run_streamer_case(GpuContext& ctx, int num_layers, int pro_k, int lay_k, int epi_k,
                       bool skip_epilogue_first_pass, int repeat_passes) {
    constexpr int k_m = 512;
    constexpr int k_n = 128;

    const std::size_t pro_bytes =
        math::align_up(static_cast<std::size_t>(k_n) * pro_k * sizeof(uint16_t), vh::k_align_bytes);
    const std::size_t lay_bytes =
        math::align_up(static_cast<std::size_t>(k_n) * lay_k * sizeof(uint16_t), vh::k_align_bytes);
    const std::size_t epi_bytes =
        math::align_up(static_cast<std::size_t>(k_n) * epi_k * sizeof(uint16_t), vh::k_align_bytes);

    const std::size_t pro_off = 0u;
    const std::size_t layers_off = pro_bytes;
    const std::size_t epi_off = layers_off + static_cast<std::size_t>(num_layers) * lay_bytes;
    const std::size_t total_bytes = epi_off + epi_bytes;

    vh::WeightStorage res_storage;
    std::byte* res_host = res_storage.alloc_host(total_bytes, "test_streamer_res", true);
    fill_bf16(res_host + pro_off, static_cast<std::size_t>(k_n) * pro_k, 11u, 0.25f);
    for (int l = 0; l < num_layers; ++l) {
        fill_bf16(res_host + layers_off + static_cast<std::size_t>(l) * lay_bytes,
                  static_cast<std::size_t>(k_n) * lay_k, static_cast<uint32_t>(31 + l * 19),
                  (l & 1) ? 3.5f : 0.4f);
    }
    fill_bf16(res_host + epi_off, static_cast<std::size_t>(k_n) * epi_k, 97u, 1.75f);

    vh::WeightStorage stream_storage;
    std::byte* stream_host = stream_storage.alloc_host(total_bytes, "test_streamer_host", true);
    std::memcpy(stream_host, res_host, total_bytes);

    res_storage.promote_resident(ctx.stream.get());
    SEPPIA_TEST_CHECK(res_storage.is_resident());
    SEPPIA_TEST_CHECK(!stream_storage.is_resident());

    const int max_k = std::max({pro_k, lay_k, epi_k});
    std::vector<uint16_t> host_x(static_cast<std::size_t>(k_m) * max_k);
    fill_bf16(reinterpret_cast<std::byte*>(host_x.data()), host_x.size(), 3u, 0.5f);
    DeviceArray<uint16_t> x_dev(host_x);
    cuda::DeviceBuffer blas_ws(vh::k_blas_ws_bytes);

    const vh::StagePlan plan = vh::plan_stage(pro_bytes, lay_bytes, epi_bytes);
    cuda::DeviceBuffer stage_buf(plan.total_bytes);
    const vh::StageBuffer stage{static_cast<std::byte*>(stage_buf.data()), plan.slot_stride_bytes,
                                stage_buf.bytes()};

    const int total_stages = num_layers + 2;
    const std::size_t stage_out_elems = static_cast<std::size_t>(k_m) * k_n;
    cuda::DeviceBuffer ref_out(static_cast<std::size_t>(total_stages) * stage_out_elems *
                               sizeof(uint16_t));
    cuda::DeviceBuffer got_out(static_cast<std::size_t>(total_stages) * stage_out_elems *
                               sizeof(uint16_t));

    gpu::Paths paths{};
    auto run_pass = [&](vh::LayerStreamer& streamer, const vh::WeightStorage& st,
                        uint16_t* out_base, bool run_epilogue) {
        const auto active = st.is_resident() ? vh::StageBuffer{} : stage;
        {
            const auto pro = streamer.begin_prologue_and_layer0(
                st, active, pro_off, pro_bytes, layers_off, lay_bytes, num_layers, ctx.stream.get());
            for (int rep = 0; rep < 3; ++rep) {
                kernels::blas::bf16_gemm(x_dev.get(), pro_k, pro.data(), pro_k, out_base, k_n,
                                         false, k_m, k_n, pro_k, blas_ws.data(), blas_ws.bytes(),
                                         ctx.stream.get(), paths.prefill_gemm, ctx.facts.sms);
            }
        }
        for (int l = 0; l < num_layers; ++l) {
            const auto layer = streamer.acquire_layer(st, l, num_layers, active, layers_off,
                                                      lay_bytes, ctx.stream.get());
            uint16_t* dst = out_base + static_cast<std::size_t>(l + 1) * stage_out_elems;
            for (int rep = 0; rep < 2; ++rep) {
                kernels::blas::bf16_gemm(x_dev.get(), lay_k, layer.data(), lay_k, dst, k_n, false,
                                         k_m, k_n, lay_k, blas_ws.data(), blas_ws.bytes(),
                                         ctx.stream.get(), paths.prefill_gemm, ctx.facts.sms);
            }
        }
        if (run_epilogue) {
            const auto ep =
                streamer.acquire_epilogue(st, active, epi_off, epi_bytes, ctx.stream.get());
            uint16_t* dst = out_base + static_cast<std::size_t>(num_layers + 1) * stage_out_elems;
            for (int rep = 0; rep < 2; ++rep) {
                kernels::blas::bf16_gemm(x_dev.get(), epi_k, ep.data(), epi_k, dst, k_n, false, k_m,
                                         k_n, epi_k, blas_ws.data(), blas_ws.bytes(),
                                         ctx.stream.get(), paths.prefill_gemm, ctx.facts.sms);
            }
        }
    };

    vh::LayerStreamer ref_streamer;
    run_pass(ref_streamer, res_storage, static_cast<uint16_t*>(ref_out.data()), true);
    ctx.sync();

    std::vector<uint16_t> ref_host_out(static_cast<std::size_t>(total_stages) * stage_out_elems);
    CUDA_CHECK(cudaMemcpy(ref_host_out.data(), ref_out.data(), ref_out.bytes(),
                          cudaMemcpyDeviceToHost));

    vh::LayerStreamer stream_streamer;
    if (skip_epilogue_first_pass) {
        run_pass(stream_streamer, stream_storage, static_cast<uint16_t*>(got_out.data()), false);
    }
    for (int pass = 0; pass < repeat_passes; ++pass) {
        run_pass(stream_streamer, stream_storage, static_cast<uint16_t*>(got_out.data()), true);
    }
    ctx.sync();

    std::vector<uint16_t> got_host_out(ref_host_out.size());
    CUDA_CHECK(cudaMemcpy(got_host_out.data(), got_out.data(), got_out.bytes(),
                          cudaMemcpyDeviceToHost));
    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < ref_host_out.size(); ++i) {
        if (got_host_out[i] != ref_host_out[i]) ++mismatches;
    }
    SEPPIA_TEST_EQ(mismatches, std::size_t{0});
}

}  // namespace

int main(int argc, char** argv) {
    bool fast = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") fast = true;
    }
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("models_vision_streamer", [fast] {
        GpuContext ctx;
        run_streamer_case(ctx, 2, 256, 256, 256, false, 1);
        ctx.sync();

        VramScope vram;
        test_stage_plan_and_guards(ctx);
        const int max_layers = fast ? 2 : 4;
        const int repeat_passes = fast ? 2 : 3;
        for (int num_layers = 0; num_layers <= max_layers; ++num_layers) {
            run_streamer_case(ctx, num_layers, 512, 256, 256, false, repeat_passes);
            run_streamer_case(ctx, num_layers, 256, 256, 1536, true, repeat_passes);
        }
        ctx.sync();
        vram.check_clean("models_vision_streamer");
    });
}
