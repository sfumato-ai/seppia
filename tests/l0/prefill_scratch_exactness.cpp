#include "l0_common.h"

#include "core/arena.h"
#include "core/cuda_check.h"
#include "core/memory.h"
#include "nn/ctx.h"
#include "nn/head.h"
#include "nn/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;

void test_prefill_scratch_exactness_gpu(const GpuContext& ctx) {
    constexpr int k_in = 512;
    constexpr int k_out = 1024;
    constexpr int k_vocab = 1024;
    constexpr int k_cap = 2048;

    const gpu::Facts facts = ctx.facts;
    const gpu::Paths paths{};

    cuda::DeviceBuffer x_dev(static_cast<std::size_t>(k_cap) * k_in * sizeof(__nv_bfloat16));
    cuda::DeviceBuffer y_dev(static_cast<std::size_t>(k_cap) * k_out * sizeof(__nv_bfloat16));
    cuda::DeviceBuffer logits_dev(static_cast<std::size_t>(k_cap) * k_vocab * sizeof(float));
    CUDA_CHECK(cudaMemsetAsync(x_dev.data(), 0, x_dev.bytes(), ctx.stream.get()));
    CUDA_CHECK(cudaMemsetAsync(y_dev.data(), 0, y_dev.bytes(), ctx.stream.get()));
    CUDA_CHECK(cudaMemsetAsync(logits_dev.data(), 0, logits_dev.bytes(), ctx.stream.get()));

    // BF16 weights + FP8 weights (if GPU supports FP8)
    cuda::DeviceBuffer w_bf16_dev(static_cast<std::size_t>(k_out) * k_in * sizeof(__nv_bfloat16));
    cuda::DeviceBuffer w_fp8_dev(static_cast<std::size_t>(k_out) * k_in);
    cuda::DeviceBuffer s_fp8_dev(static_cast<std::size_t>(k_out) * sizeof(float));
    cuda::DeviceBuffer w_head_dev(static_cast<std::size_t>(k_vocab) * k_in * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemsetAsync(w_bf16_dev.data(), 0, w_bf16_dev.bytes(), ctx.stream.get()));
    CUDA_CHECK(cudaMemsetAsync(w_fp8_dev.data(), 0, w_fp8_dev.bytes(), ctx.stream.get()));
    std::vector<float> ones(k_out, 1.0f);
    CUDA_CHECK(cudaMemcpyAsync(s_fp8_dev.data(), ones.data(), ones.size() * sizeof(float),
                               cudaMemcpyHostToDevice, ctx.stream.get()));
    CUDA_CHECK(cudaMemsetAsync(w_head_dev.data(), 0, w_head_dev.bytes(), ctx.stream.get()));
    ctx.sync();

    auto run_format = [&](weights::DenseFormat fmt, const void* w_ptr, const void* s_ptr) {
        nn::Linear lin{};
        lin.w.data = w_ptr;
        lin.w.scales = s_ptr;
        lin.w.rows = k_out;
        lin.w.cols = k_in;
        lin.w.format = fmt;
        lin.facts = &facts;
        lin.paths = &paths;
        lin.blas_workspace_bytes = std::size_t{4} << 20;

        nn::LmHead head{};
        head.w.data = w_head_dev.data();
        head.w.rows = k_vocab;
        head.w.cols = k_in;
        head.w.format = weights::DenseFormat::bf16;
        head.facts = &facts;
        head.paths = &paths;

        auto measure_m = [&](int m) -> std::size_t {
            nn::Ctx mc = nn::Ctx::measure();
            {
                auto sc = mc.scope();
                lin.forward(mc, nn::Tensor<const __nv_bfloat16>{nullptr, m, k_in},
                            nn::Tensor<__nv_bfloat16>{nullptr, m, k_out});
            }
            {
                auto sc = mc.scope();
                head.forward(mc, nn::Tensor<const __nv_bfloat16>{nullptr, 1, k_in},
                             nn::Tensor<float>{nullptr, 1, k_vocab});
            }
            return mc.total_bytes();
        };

        std::size_t peak = 4096;
        for (int g : nn::prefill_measure_grid(k_cap)) {
            peak = std::max(peak, measure_m(g));
        }

        cuda::Arena arena(peak);
        const std::array<int, 10> test_ms = {k_cap, k_cap - 1, k_cap - 15, 511, 255,
                                             127,   63,        31,         17,  1};
        for (int m : test_ms) {
            nn::Ctx exec = nn::Ctx::over(arena.data(), arena.capacity_bytes(), ctx.stream.get());
            {
                auto sc = exec.scope();
                lin.forward(
                    exec,
                    nn::Tensor<const __nv_bfloat16>{
                        static_cast<const __nv_bfloat16*>(x_dev.data()), m, k_in},
                    nn::Tensor<__nv_bfloat16>{static_cast<__nv_bfloat16*>(y_dev.data()), m, k_out});
            }
            {
                auto sc = exec.scope();
                head.forward(
                    exec,
                    nn::Tensor<const __nv_bfloat16>{
                        static_cast<const __nv_bfloat16*>(x_dev.data()), 1, k_in},
                    nn::Tensor<float>{static_cast<float*>(logits_dev.data()), 1, k_vocab});
            }
            SEPPIA_TEST_CHECK(exec.total_bytes() <= arena.capacity_bytes());
        }
        ctx.sync();
    };

    run_format(weights::DenseFormat::bf16, w_bf16_dev.data(), nullptr);
    if (facts.has_fp8) {
        run_format(weights::DenseFormat::fp8, w_fp8_dev.data(), s_fp8_dev.data());
    }
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("prefill_scratch_exactness", [] {
        GpuContext ctx;
        test_prefill_scratch_exactness_gpu(ctx);
        ctx.sync();
    });
}
