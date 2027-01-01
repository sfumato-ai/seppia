#include "cuda/arena.h"
#include "core/convert.h"
#include "cuda/buffer.h"
#include "core/perf.h"
#include "kernels/blas/blas.h"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "l0_harness.h"
#include "../kernels/l0_q8.h"
#include "cuda/graph_cache.h"
#include "nn/batch.h"
#include "nn/ctx.h"
#include "nn/embedding.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/moe.h"
#include "nn/norm.h"
#include "nn/pruned_head.h"
#include "nn/tensor.h"
#include "kernels/moe/nvfp4_decode.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;

std::vector<__nv_bfloat16> rand_bf16(Rng& rng, std::size_t n, double scale = 0.5) {
    std::vector<__nv_bfloat16> out(n);
    for (auto& v : out) v = __float2bfloat16_rn(static_cast<float>(scale * rng.normal()));
    return out;
}

std::vector<__nv_bfloat16> rand_exact_fp8_bf16(Rng& rng, std::size_t n) {
    std::vector<__nv_bfloat16> out(n);
    for (auto& v : out) {
        const uint8_t code = static_cast<uint8_t>(
            ((rng.next() & 1u) << 7) | ((4u + (rng.next() % 8u)) << 3) | (rng.next() & 7u));
        v = __float2bfloat16_rn(fp8_e4m3_to_f32(code));
    }
    return out;
}

std::vector<__half> rand_f16(Rng& rng, std::size_t n, double scale = 0.5) {
    std::vector<__half> out(n);
    for (auto& v : out) v = __float2half_rn(static_cast<float>(scale * rng.normal()));
    return out;
}

std::vector<float> rand_f32(Rng& rng, std::size_t n, double scale = 0.5) {
    std::vector<float> out(n);
    for (auto& v : out) v = static_cast<float>(scale * rng.normal());
    return out;
}

template <class X, class W = float>
std::vector<double> cpu_norm_ref(const std::vector<X>& x, int rows, int cols, float eps,
                                 bool center_mean, const std::vector<W>* w = nullptr,
                                 const std::vector<W>* b = nullptr) {
    std::vector<double> ref(std::size_t(rows) * std::size_t(cols));
    for (int r = 0; r < rows; ++r) {
        const std::size_t base = std::size_t(r) * std::size_t(cols);
        double mean = 0.0;
        if (center_mean) {
            for (int c = 0; c < cols; ++c) mean += to_f64(x[base + std::size_t(c)]);
            mean /= static_cast<double>(cols);
        }
        double ss = 0.0;
        for (int c = 0; c < cols; ++c) {
            const double d = to_f64(x[base + std::size_t(c)]) - mean;
            ss += d * d;
        }
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(cols) + static_cast<double>(eps));
        for (int c = 0; c < cols; ++c) {
            const std::size_t idx = base + std::size_t(c);
            double v = (to_f64(x[idx]) - mean) * inv * (w ? to_f64((*w)[std::size_t(c)]) : 1.0);
            if (b) v += to_f64((*b)[std::size_t(c)]);
            ref[idx] = v;
        }
    }
    return ref;
}

std::vector<double> cpu_gemm_ref(const std::vector<__nv_bfloat16>& x,
                                 const std::vector<__nv_bfloat16>& w, int m, int n, int k,
                                 const std::vector<__nv_bfloat16>* bias = nullptr) {
    std::vector<double> out(std::size_t(m) * std::size_t(n), 0.0);
    for (int r = 0; r < m; ++r) {
        for (int c = 0; c < n; ++c) {
            double acc = bias ? to_f64((*bias)[std::size_t(c)]) : 0.0;
            for (int j = 0; j < k; ++j) {
                acc += to_f64(x[std::size_t(r) * k + std::size_t(j)]) *
                       to_f64(w[std::size_t(c) * k + std::size_t(j)]);
            }
            out[std::size_t(r) * n + std::size_t(c)] = acc;
        }
    }
    return out;
}

double ref_gelu_tanh(double x) {
    constexpr double k_sqrt_2_over_pi = 0.7978845608028654;
    return 0.5 * x * (1.0 + std::tanh(k_sqrt_2_over_pi * (x + 0.044715 * x * x * x)));
}

double ref_gelu_exact(double x) {
    constexpr double k_inv_sqrt2 = 0.7071067811865475;
    return 0.5 * x * (1.0 + std::erf(x * k_inv_sqrt2));
}

void test_rms_and_layer_norm(Rng& rng, const GpuContext& gpu, weights::Q8WorkspaceView q8_ws) {
    constexpr int k_rows = 17;
    constexpr int k_cols = 313;
    constexpr float k_eps = 1e-5f;

    const auto x_bf = rand_bf16(rng, std::size_t(k_rows) * k_cols);
    const auto x_f16 = rand_f16(rng, std::size_t(k_rows) * k_cols);
    const auto x_f32 = rand_f32(rng, std::size_t(k_rows) * k_cols);
    const auto w_bf = rand_bf16(rng, k_cols, 1.0);
    const auto b_bf = rand_bf16(rng, k_cols, 0.2);
    const auto w_f16 = rand_f16(rng, k_cols, 1.0);
    const auto b_f16 = rand_f16(rng, k_cols, 0.2);
    const auto w_f32 = rand_f32(rng, k_cols, 1.0);
    const auto b_f32 = rand_f32(rng, k_cols, 0.2);

    DeviceArray<__nv_bfloat16> d_x_bf(x_bf), d_w_bf(w_bf), d_b_bf(b_bf);
    DeviceArray<__half> d_x_f16(x_f16), d_w_f16(w_f16), d_b_f16(b_f16);
    DeviceArray<float> d_x_f32(x_f32), d_w_f32(w_f32), d_b_f32(b_f32);

    cuda::Arena scratch(std::size_t{4} << 20);
    nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);

    auto run_rms = [&](auto norm, auto& d_x, const auto& h_x, const auto* h_w, double tol) {
        auto s = c.scope();
        using ActT = std::remove_pointer_t<decltype(d_x.get())>;
        const auto y = norm(c, nn::Tensor<const ActT>{d_x.get(), k_rows, k_cols});
        gpu.sync();
        std::vector<ActT> got(y.numel());
        CUDA_CHECK(cudaMemcpy(got.data(), y.data, y.bytes(), cudaMemcpyDeviceToHost));
        const auto ref = cpu_norm_ref(h_x, k_rows, k_cols, k_eps, false, h_w);
        SEPPIA_TEST_CHECK(max_abs(got, ref) < tol);
    };

    run_rms(nn::RmsNorm<Bf16, Bf16>{reinterpret_cast<const Bf16*>(d_w_bf.get()), k_eps}, d_x_bf,
            x_bf, &w_bf, 3e-2);
    run_rms(nn::RmsNorm<Bf16, float>{d_w_f32.get(), k_eps}, d_x_bf, x_bf, &w_f32, 3e-2);
    run_rms(nn::RmsNorm<Bf16, Bf16>{nullptr, k_eps}, d_x_bf, x_bf,
            static_cast<const std::vector<__nv_bfloat16>*>(nullptr), 3e-2);
    run_rms(nn::RmsNorm<F16, F16>{reinterpret_cast<const F16*>(d_w_f16.get()), k_eps}, d_x_f16,
            x_f16, &w_f16, 1e-2);
    run_rms(nn::RmsNorm<F16, float>{d_w_f32.get(), k_eps}, d_x_f16, x_f16, &w_f32, 1e-2);

    auto run_ln = [&](auto norm, auto& d_x, const auto& h_x, const auto* h_w, const auto* h_b,
                      double tol) {
        auto s = c.scope();
        using ActT = std::remove_pointer_t<decltype(d_x.get())>;
        const auto y = norm(c, nn::Tensor<const ActT>{d_x.get(), k_rows, k_cols});
        gpu.sync();
        std::vector<ActT> got(y.numel());
        CUDA_CHECK(cudaMemcpy(got.data(), y.data, y.bytes(), cudaMemcpyDeviceToHost));
        const auto ref = cpu_norm_ref(h_x, k_rows, k_cols, k_eps, true, h_w, h_b);
        SEPPIA_TEST_CHECK(max_abs(got, ref) < tol);
    };

    run_ln(nn::LayerNorm<Bf16, Bf16>{reinterpret_cast<const Bf16*>(d_w_bf.get()),
                                     reinterpret_cast<const Bf16*>(d_b_bf.get()), k_eps},
           d_x_bf, x_bf, &w_bf, &b_bf, 4e-2);
    run_ln(nn::LayerNorm<Bf16, float>{d_w_f32.get(), d_b_f32.get(), k_eps}, d_x_bf, x_bf, &w_f32,
           &b_f32, 4e-2);
    run_ln(nn::LayerNorm<F16, F16>{reinterpret_cast<const F16*>(d_w_f16.get()),
                                   reinterpret_cast<const F16*>(d_b_f16.get()), k_eps},
           d_x_f16, x_f16, &w_f16, &b_f16, 1e-2);
    run_ln(nn::LayerNorm<float, Bf16>{reinterpret_cast<const Bf16*>(d_w_bf.get()),
                                      reinterpret_cast<const Bf16*>(d_b_bf.get()), k_eps},
           d_x_f32, x_f32, &w_bf, &b_bf, 2e-5);
    run_ln(nn::LayerNorm<float, float>{d_w_f32.get(), d_b_f32.get(), k_eps}, d_x_f32, x_f32, &w_f32,
           &b_f32, 2e-5);
}

void test_add_inplace_and_activations(Rng& rng, const GpuContext& gpu, weights::Q8WorkspaceView q8_ws) {
    for (const int count : {512, 513}) {
        const auto a = rand_bf16(rng, count);
        const auto b = rand_bf16(rng, count);
        DeviceArray<__nv_bfloat16> d_a(a), d_b(b);
        cuda::Arena scratch(4096);
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);
        nn::add_inplace(c, {d_a.get(), 1, count}, {d_b.get(), 1, count});
        gpu.sync();
        std::vector<double> ref(count);
        for (int i = 0; i < count; ++i) ref[i] = to_f64(a[i]) + to_f64(b[i]);
        SEPPIA_TEST_CHECK(max_abs(d_a.download(), ref) < 3e-2);
    }

    constexpr int k_n = 1029;
    const auto x_f32 = rand_f32(rng, k_n, 2.0);
    const auto x_bf = rand_bf16(rng, k_n, 2.0);

    auto check_act = [&](auto gpu_f32, auto gpu_bf16, auto cpu_fn, double tol_f32, double tol_bf) {
        DeviceArray<float> d_f32(x_f32);
        DeviceArray<__nv_bfloat16> d_bf(x_bf);
        gpu_f32(d_f32.get(), k_n, gpu.stream.get());
        gpu_bf16(d_bf.get(), k_n, gpu.stream.get());
        gpu.sync();
        std::vector<double> ref_f32(k_n), ref_bf(k_n);
        for (int i = 0; i < k_n; ++i) {
            ref_f32[i] = cpu_fn(to_f64(x_f32[i]));
            ref_bf[i] = cpu_fn(to_f64(x_bf[i]));
        }
        SEPPIA_TEST_CHECK(max_abs(d_f32.download(), ref_f32) < tol_f32);
        SEPPIA_TEST_CHECK(max_abs(d_bf.download(), ref_bf) < tol_bf);
    };

    check_act(
        [](float* p, std::size_t n, cudaStream_t s) { kernels::norm::gelu_tanh(p, n, s); },
        [](__nv_bfloat16* p, std::size_t n, cudaStream_t s) { kernels::norm::gelu_tanh(p, n, s); },
        ref_gelu_tanh, 1e-5, 6e-2);
    check_act(
        [](float* p, std::size_t n, cudaStream_t s) { kernels::norm::gelu_exact(p, n, s); },
        [](__nv_bfloat16* p, std::size_t n, cudaStream_t s) { kernels::norm::gelu_exact(p, n, s); },
        ref_gelu_exact, 1e-5, 6e-2);
    check_act(
        [](float* p, std::size_t n, cudaStream_t s) { kernels::norm::silu(p, n, s); },
        [](__nv_bfloat16* p, std::size_t n, cudaStream_t s) { kernels::norm::silu(p, n, s); },
        silu_f64, 1e-5, 6e-2);

    constexpr int k_sw_rows = 11;
    constexpr int k_sw_cols = 137;
    const auto sw_f32 = rand_f32(rng, std::size_t(k_sw_rows) * 2 * k_sw_cols, 2.0);
    const auto sw_bf = rand_bf16(rng, std::size_t(k_sw_rows) * 2 * k_sw_cols, 2.0);
    DeviceArray<float> d_sw_in_f32(sw_f32), d_sw_out_f32(std::size_t(k_sw_rows) * k_sw_cols);
    DeviceArray<__nv_bfloat16> d_sw_in_bf(sw_bf), d_sw_out_bf(std::size_t(k_sw_rows) * k_sw_cols);
    kernels::norm::swiglu(d_sw_in_f32.get(), d_sw_out_f32.get(), k_sw_rows, k_sw_cols,
                          gpu.stream.get());
    kernels::norm::swiglu(d_sw_in_bf.get(), d_sw_out_bf.get(), k_sw_rows, k_sw_cols,
                          gpu.stream.get());
    gpu.sync();

    std::vector<double> ref_sw_f32(std::size_t(k_sw_rows) * k_sw_cols);
    std::vector<double> ref_sw_bf(std::size_t(k_sw_rows) * k_sw_cols);
    for (int r = 0; r < k_sw_rows; ++r) {
        for (int col = 0; col < k_sw_cols; ++col) {
            const std::size_t dst = std::size_t(r) * k_sw_cols + std::size_t(col);
            const std::size_t base = std::size_t(r) * 2 * k_sw_cols + std::size_t(col);
            ref_sw_f32[dst] = silu_f64(to_f64(sw_f32[base])) * to_f64(sw_f32[base + k_sw_cols]);
            ref_sw_bf[dst] = silu_f64(to_f64(sw_bf[base])) * to_f64(sw_bf[base + k_sw_cols]);
        }
    }
    SEPPIA_TEST_CHECK(max_abs(d_sw_out_f32.download(), ref_sw_f32) < 1e-5);
    SEPPIA_TEST_CHECK(max_abs(d_sw_out_bf.download(), ref_sw_bf) < 8e-2);
}

void test_linear(Rng& rng, const GpuContext& gpu, weights::Q8WorkspaceView q8_ws) {
    {
        constexpr int k_m = 19;
        constexpr int k_n = 128;
        constexpr int k_k = 96;
        const auto x = rand_bf16(rng, std::size_t(k_m) * k_k, 0.35);
        const auto w = rand_bf16(rng, std::size_t(k_n) * k_k, 0.25);
        const auto bias = rand_bf16(rng, k_n, 0.15);
        const auto h0 = rand_bf16(rng, std::size_t(k_m) * k_n, 0.3);

        DeviceArray<__nv_bfloat16> d_x(x), d_w(w), d_bias(bias), d_y(std::size_t(k_m) * k_n), d_h(h0);
        nn::Linear lin{};
        lin.w = {.data = d_w.get(), .rows = k_n, .cols = k_k, .format = weights::QuantFormat::bf16};
        lin.bias = reinterpret_cast<const Bf16*>(d_bias.get());
        lin.facts = &gpu.facts;
        lin.paths = &gpu.paths;
        lin.blas_workspace_bytes = std::size_t{4} << 20;

        nn::Ctx mc = nn::Ctx::measure();
        lin.forward(mc, {nullptr, k_m, k_k}, {nullptr, k_m, k_n});
        lin.add_to(mc, {nullptr, k_m, k_k}, {nullptr, k_m, k_n});
        cuda::Arena scratch(mc.total_bytes());
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);

        lin.forward(c, {d_x.get(), k_m, k_k}, {d_y.get(), k_m, k_n});
        lin.add_to(c, {d_x.get(), k_m, k_k}, {d_h.get(), k_m, k_n});
        gpu.sync();

        const auto ref = cpu_gemm_ref(x, w, k_m, k_n, k_k, &bias);
        SEPPIA_TEST_CHECK(rel_l2(d_y.download(), ref) < 1e-2);
        std::vector<double> ref_h(ref.size());
        for (std::size_t i = 0; i < ref.size(); ++i) ref_h[i] = to_f64(h0[i]) + ref[i];
        SEPPIA_TEST_CHECK(rel_l2(d_h.download(), ref_h) < 1e-2);
    }

    {
        constexpr int k_m = 4;
        constexpr int k_n = 64;
        constexpr int k_k = 2304;
        const auto x = rand_bf16(rng, std::size_t(k_m) * k_k, 0.15);
        const auto w = rand_bf16(rng, std::size_t(k_n) * k_k, 0.15);
        const auto h0 = rand_bf16(rng, std::size_t(k_m) * k_n, 0.25);

        DeviceArray<__nv_bfloat16> d_x(x), d_w(w), d_y(std::size_t(k_m) * k_n), d_h(h0);
        nn::Linear lin{};
        lin.w = {.data = d_w.get(), .rows = k_n, .cols = k_k, .format = weights::QuantFormat::bf16};
        lin.facts = &gpu.facts;
        lin.paths = &gpu.paths;

        nn::Ctx mc = nn::Ctx::measure();
        lin.forward(mc, {nullptr, k_m, k_k}, {nullptr, k_m, k_n});
        lin.add_to(mc, {nullptr, k_m, k_k}, {nullptr, k_m, k_n});
        SEPPIA_TEST_EQ(mc.total_bytes(), std::size_t{0});
        cuda::Arena scratch(std::max<std::size_t>(mc.total_bytes(), 256));
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);

        lin.forward(c, {d_x.get(), k_m, k_k}, {d_y.get(), k_m, k_n});
        lin.add_to(c, {d_x.get(), k_m, k_k}, {d_h.get(), k_m, k_n});
        gpu.sync();

        const auto ref = cpu_gemm_ref(x, w, k_m, k_n, k_k);
        SEPPIA_TEST_CHECK(rel_l2(d_y.download(), ref) < 1e-2);
        std::vector<double> ref_h(ref.size());
        for (std::size_t i = 0; i < ref.size(); ++i) ref_h[i] = to_f64(h0[i]) + ref[i];
        SEPPIA_TEST_CHECK(rel_l2(d_h.download(), ref_h) < 1e-2);
    }

    {
        constexpr int k_m = 70;
        constexpr int k_n = 260;
        constexpr int k_k = 256;
        const auto x = rand_bf16(rng, std::size_t(k_m) * k_k, 0.25);
        const auto w = rand_bf16(rng, std::size_t(k_n) * k_k, 0.2);
        const auto h0 = rand_bf16(rng, std::size_t(k_m) * k_n, 0.25);

        DeviceArray<__nv_bfloat16> d_x(x), d_w(w), d_y(std::size_t(k_m) * k_n), d_h(h0);
        nn::Linear lin{};
        lin.w = {.data = d_w.get(), .rows = k_n, .cols = k_k, .format = weights::QuantFormat::bf16};
        lin.facts = &gpu.facts;
        lin.paths = &gpu.paths;
        lin.blas_workspace_bytes = std::size_t{4} << 20;

        nn::Ctx mc = nn::Ctx::measure();
        lin.forward(mc, {nullptr, k_m, k_k}, {nullptr, k_m, k_n});
        lin.add_to(mc, {nullptr, k_m, k_k}, {nullptr, k_m, k_n});
        cuda::Arena scratch(mc.total_bytes());
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);

        lin.forward(c, {d_x.get(), k_m, k_k}, {d_y.get(), k_m, k_n});
        lin.add_to(c, {d_x.get(), k_m, k_k}, {d_h.get(), k_m, k_n});
        gpu.sync();

        const auto ref = cpu_gemm_ref(x, w, k_m, k_n, k_k);
        SEPPIA_TEST_CHECK(rel_l2(d_y.download(), ref) < 1e-2);
        std::vector<double> ref_h(ref.size());
        for (std::size_t i = 0; i < ref.size(); ++i) ref_h[i] = to_f64(h0[i]) + ref[i];
        SEPPIA_TEST_CHECK(rel_l2(d_h.download(), ref_h) < 1e-2);
    }

    if (gpu.facts.has_fp8) {
        constexpr int k_n = 128;
        constexpr int k_k = 256;
        const auto w = rand_bf16(rng, std::size_t(k_n) * k_k, 0.2);
        DeviceArray<__nv_bfloat16> d_w_bf16(w);
        DeviceArray<uint8_t> d_w_fp8(std::size_t(k_n) * k_k);
        DeviceArray<float> d_w_scales(k_n);
        kernels::dense::quantize_fp8_rows(d_w_bf16.get(), k_n, k_k, d_w_fp8.get(), d_w_scales.get(),
                                          gpu.stream.get());
        gpu.sync();

        nn::Linear lin{};
        lin.w = {.data = d_w_fp8.get(),
                 .scales = d_w_scales.get(),
                 .rows = k_n,
                 .cols = k_k,
                 .format = weights::QuantFormat::fp8};
        lin.facts = &gpu.facts;
        lin.paths = &gpu.paths;
        lin.blas_workspace_bytes = std::size_t{4} << 20;

        for (int m : {64, 70}) {
            const auto x = rand_bf16(rng, std::size_t(m) * k_k, 0.25);
            const auto h0 = rand_bf16(rng, std::size_t(m) * k_n, 0.25);
            DeviceArray<__nv_bfloat16> d_x(x), d_y(std::size_t(m) * k_n), d_h(h0);

            nn::Ctx mc = nn::Ctx::measure();
            lin.forward(mc, {nullptr, m, k_k}, {nullptr, m, k_n});
            lin.add_to(mc, {nullptr, m, k_k}, {nullptr, m, k_n});
            cuda::Arena scratch(std::max<std::size_t>(mc.total_bytes(), 256));
            nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);

            lin.forward(c, {d_x.get(), m, k_k}, {d_y.get(), m, k_n});
            lin.add_to(c, {d_x.get(), m, k_k}, {d_h.get(), m, k_n});
            gpu.sync();

            const auto ref = cpu_gemm_ref(x, w, m, k_n, k_k);
            SEPPIA_TEST_CHECK(rel_l2(d_y.download(), ref) < 6e-2);
            std::vector<double> ref_h(ref.size());
            for (std::size_t i = 0; i < ref.size(); ++i) ref_h[i] = to_f64(h0[i]) + ref[i];
            SEPPIA_TEST_CHECK(rel_l2(d_h.download(), ref_h) < 6e-2);
        }

        {
            constexpr int k_pad_n = 260;
            const auto wp = rand_bf16(rng, std::size_t(k_pad_n) * k_k, 0.2);
            DeviceArray<__nv_bfloat16> d_wp_bf16(wp);
            DeviceArray<uint8_t> d_wp_fp8(std::size_t(k_pad_n) * k_k);
            DeviceArray<float> d_wp_scales(k_pad_n);
            kernels::dense::quantize_fp8_rows(d_wp_bf16.get(), k_pad_n, k_k, d_wp_fp8.get(),
                                              d_wp_scales.get(), gpu.stream.get());
            gpu.sync();

            nn::Linear lin_p{};
            lin_p.w = {.data = d_wp_fp8.get(),
                       .scales = d_wp_scales.get(),
                       .rows = k_pad_n,
                       .cols = k_k,
                       .format = weights::QuantFormat::fp8};
            lin_p.facts = &gpu.facts;
            lin_p.paths = &gpu.paths;
            lin_p.blas_workspace_bytes = std::size_t{4} << 20;

            for (const int m : {24, 70}) {
                const auto x = rand_bf16(rng, std::size_t(m) * k_k, 0.25);
                const auto h0 = rand_bf16(rng, std::size_t(m) * k_pad_n, 0.25);
                DeviceArray<__nv_bfloat16> d_x(x), d_y(std::size_t(m) * k_pad_n), d_h(h0);

                nn::Ctx mc = nn::Ctx::measure();
                lin_p.forward(mc, {nullptr, m, k_k}, {nullptr, m, k_pad_n});
                lin_p.add_to(mc, {nullptr, m, k_k}, {nullptr, m, k_pad_n});
                cuda::Arena scratch(std::max<std::size_t>(mc.total_bytes(), 256));
                nn::Ctx c =
                    nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);

                lin_p.forward(c, {d_x.get(), m, k_k}, {d_y.get(), m, k_pad_n});
                lin_p.add_to(c, {d_x.get(), m, k_k}, {d_h.get(), m, k_pad_n});
                gpu.sync();

                const auto ref = cpu_gemm_ref(x, wp, m, k_pad_n, k_k);
                SEPPIA_TEST_CHECK(rel_l2(d_y.download(), ref) < 6e-2);
                std::vector<double> ref_h(ref.size());
                for (std::size_t i = 0; i < ref.size(); ++i) ref_h[i] = to_f64(h0[i]) + ref[i];
                SEPPIA_TEST_CHECK(rel_l2(d_h.download(), ref_h) < 6e-2);
            }
        }

        {
            constexpr int k_bm = 128;
            constexpr int k_bn = 256;
            constexpr int k_bk = 1024;
            const auto x = rand_bf16(rng, std::size_t(k_bm) * k_bk, 0.15);
            const auto wb = rand_bf16(rng, std::size_t(k_bn) * k_bk, 0.15);
            DeviceArray<__nv_bfloat16> d_x(x), d_wb_bf16(wb), d_y(std::size_t(k_bm) * k_bn);
            DeviceArray<uint8_t> d_wb_fp8(std::size_t(k_bn) * k_bk);
            DeviceArray<float> d_wb_scales(k_bn);
            kernels::dense::quantize_fp8_rows(d_wb_bf16.get(), k_bn, k_bk, d_wb_fp8.get(),
                                              d_wb_scales.get(), gpu.stream.get());
            gpu.sync();

            nn::Linear lin_b{};
            lin_b.w = {.data = d_wb_fp8.get(),
                       .scales = d_wb_scales.get(),
                       .rows = k_bn,
                       .cols = k_bk,
                       .format = weights::QuantFormat::fp8};
            lin_b.facts = &gpu.facts;
            lin_b.paths = &gpu.paths;
            lin_b.blas_workspace_bytes = std::size_t{4} << 20;

            nn::Ctx mc = nn::Ctx::measure();
            lin_b.forward(mc, {nullptr, k_bm, k_bk}, {nullptr, k_bm, k_bn});
            cuda::Arena scratch(mc.total_bytes());
            nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);
            lin_b.forward(c, {d_x.get(), k_bm, k_bk}, {d_y.get(), k_bm, k_bn});
            gpu.sync();

            const auto ref = cpu_gemm_ref(x, wb, k_bm, k_bn, k_bk);
            SEPPIA_TEST_CHECK(rel_l2(d_y.download(), ref) < 6e-2);
        }
    }

    if (gpu.facts.cc_major >= 8) {
        constexpr int k_k = 1024;
        for (const int n_out : {512, 524}) {
            const auto w = rand_bf16(rng, std::size_t(n_out) * k_k, 0.2);
            const auto bias = rand_bf16(rng, n_out, 0.15);
            DeviceArray<__nv_bfloat16> d_w_bf16(w), d_bias(bias);
            DeviceArray<uint8_t> d_w_i8(std::size_t(n_out) * k_k);
            DeviceArray<float> d_w_scales(n_out);
            kernels::dense::quantize_int8_rows(d_w_bf16.get(), n_out, k_k, d_w_i8.get(),
                                               d_w_scales.get(), gpu.stream.get());
            gpu.sync();

            nn::Linear lin_i8{};
            lin_i8.w = {.data = d_w_i8.get(),
                        .scales = d_w_scales.get(),
                        .rows = n_out,
                        .cols = k_k,
                        .format = weights::QuantFormat::int8};
            lin_i8.bias = reinterpret_cast<const Bf16*>(d_bias.get());
            lin_i8.facts = &gpu.facts;
            lin_i8.paths = &gpu.paths;

            for (const int m : {128, 137}) {
                const auto x = rand_bf16(rng, std::size_t(m) * k_k, 0.25);
                const auto h0 = rand_bf16(rng, std::size_t(m) * n_out, 0.25);
                DeviceArray<__nv_bfloat16> d_x(x), d_y(std::size_t(m) * n_out), d_h(h0);

                nn::Ctx mc = nn::Ctx::measure();
                lin_i8.forward(mc, {nullptr, m, k_k}, {nullptr, m, n_out});
                lin_i8.add_to(mc, {nullptr, m, k_k}, {nullptr, m, n_out});
                SEPPIA_TEST_CHECK(mc.total_bytes() < (std::size_t{1} << 20));
                cuda::Arena scratch(mc.total_bytes());
                nn::Ctx c =
                    nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);

                lin_i8.forward(c, {d_x.get(), m, k_k}, {d_y.get(), m, n_out});
                lin_i8.add_to(c, {d_x.get(), m, k_k}, {d_h.get(), m, n_out});
                gpu.sync();

                const auto ref = cpu_gemm_ref(x, w, m, n_out, k_k, &bias);
                SEPPIA_TEST_CHECK(rel_l2(d_y.download(), ref) < 2e-2);
                std::vector<double> ref_h(ref.size());
                for (std::size_t i = 0; i < ref.size(); ++i) ref_h[i] = to_f64(h0[i]) + ref[i];
                SEPPIA_TEST_CHECK(rel_l2(d_h.download(), ref_h) < 2e-2);
            }
        }
    }
}

void test_dense_quant_and_scale_prefill_shapes(Rng& rng, const GpuContext& gpu) {
    constexpr int k_rows = 73;
    constexpr int k_stride = 80;
    for (const int cols : {256, 512, 2048, 8192}) {
        const auto x = rand_bf16(rng, std::size_t(k_rows) * cols, 0.75);
        DeviceArray<__nv_bfloat16> d_x(x);
        DeviceArray<int8_t> d_i8(std::size_t(k_stride) * cols);
        DeviceArray<float> d_scales(k_stride);
        kernels::dense::quantize_act_int8(d_x.get(), 1, k_rows, k_stride, cols, d_i8.get(),
                                          d_scales.get(), gpu.stream.get());
        gpu.sync();

        const auto got_q = d_i8.download();
        const auto got_s = d_scales.download();
        double max_err = 0.0;
        for (int r = 0; r < k_stride; ++r) {
            if (r >= k_rows) {
                SEPPIA_TEST_CHECK(got_s[r] == 0.0f);
                for (int c = 0; c < cols; ++c) {
                    SEPPIA_TEST_CHECK(got_q[std::size_t(r) * cols + c] == 0);
                }
                continue;
            }
            double amax = 0.0;
            for (int c = 0; c < cols; ++c) {
                amax = std::max(amax, std::fabs(to_f64(x[std::size_t(r) * cols + c])));
            }
            const double ref_s = amax / 127.0;
            SEPPIA_TEST_CHECK(std::fabs(static_cast<double>(got_s[r]) - ref_s) < 1e-5);
            for (int c = 0; c < cols; ++c) {
                const double deq = static_cast<double>(got_q[std::size_t(r) * cols + c]) * got_s[r];
                max_err = std::max(max_err, std::fabs(deq - to_f64(x[std::size_t(r) * cols + c])));
            }
        }
        SEPPIA_TEST_CHECK(max_err < 4e-2);

        if (gpu.facts.has_fp8) {
            DeviceArray<uint8_t> d_fp8(std::size_t(k_rows) * cols);
            DeviceArray<float> d_fscales(k_rows);
            kernels::dense::quantize_act_fp8(d_x.get(), k_rows, cols, d_fp8.get(),
                                             d_fscales.get(), gpu.stream.get());
            gpu.sync();
            const auto got_fs = d_fscales.download();
            for (int r = 0; r < k_rows; ++r) {
                double amax = 0.0;
                for (int c = 0; c < cols; ++c) {
                    amax = std::max(amax, std::fabs(to_f64(x[std::size_t(r) * cols + c])));
                }
                SEPPIA_TEST_CHECK(std::fabs(static_cast<double>(got_fs[r]) - amax / 448.0) < 1e-5);
            }
        }

        const auto rs = rand_f32(rng, k_rows, 0.5);
        const auto cs = rand_f32(rng, cols, 0.5);
        DeviceArray<__nv_bfloat16> d_y(x);
        DeviceArray<float> d_rs(rs), d_cs(cs);
        kernels::dense::scale_bf16_rows_cols(d_y.get(), cols, d_rs.get(), d_cs.get(), k_rows, cols,
                                             gpu.stream.get());
        gpu.sync();
        const auto got_y = d_y.download();
        std::vector<double> ref_y(std::size_t(k_rows) * cols);
        for (int r = 0; r < k_rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                ref_y[std::size_t(r) * cols + c] =
                    to_f64(x[std::size_t(r) * cols + c]) * rs[r] * cs[c];
            }
        }
        SEPPIA_TEST_CHECK(max_abs(got_y, ref_y) < 3e-2);
    }
}

void test_mlp(Rng& rng, const GpuContext& gpu, weights::Q8WorkspaceView q8_ws) {
    constexpr int k_m = 16;
    constexpr int k_in = 64;
    constexpr int k_hid = 96;
    constexpr int k_out = 64;

    const auto x = rand_bf16(rng, std::size_t(k_m) * k_in, 0.35);
    const auto w_gate = rand_bf16(rng, std::size_t(k_hid) * k_in, 0.25);
    const auto w_up = rand_bf16(rng, std::size_t(k_hid) * k_in, 0.25);
    const auto w_down = rand_bf16(rng, std::size_t(k_out) * k_hid, 0.25);
    std::vector<__nv_bfloat16> w_fc1_fused;
    w_fc1_fused.reserve(w_gate.size() + w_up.size());
    w_fc1_fused.insert(w_fc1_fused.end(), w_gate.begin(), w_gate.end());
    w_fc1_fused.insert(w_fc1_fused.end(), w_up.begin(), w_up.end());

    DeviceArray<__nv_bfloat16> d_x(x), d_w_gate(w_gate), d_w_up(w_up), d_w_fused(w_fc1_fused),
        d_w_down(w_down);

    auto make_lin = [&](const __nv_bfloat16* w_ptr, int out_f, int in_f) {
        nn::Linear l{};
        l.w = {.data = w_ptr, .rows = out_f, .cols = in_f, .format = weights::QuantFormat::bf16};
        l.facts = &gpu.facts;
        l.paths = &gpu.paths;
        l.blas_workspace_bytes = std::size_t{4} << 20;
        return l;
    };

    const nn::Mlp fused_swiglu{
          .fc1 = make_lin(d_w_fused.get(), 2 * k_hid, k_in),
          .fc2 = make_lin(d_w_down.get(), k_out, k_hid),
          .act = Activation::swiglu,
    };
    const nn::Mlp split_swiglu{
          .fc1 = make_lin(d_w_gate.get(), k_hid, k_in),
          .up = make_lin(d_w_up.get(), k_hid, k_in),
          .fc2 = make_lin(d_w_down.get(), k_out, k_hid),
          .act = Activation::swiglu,
    };
    const nn::Mlp gelu_mlp{
          .fc1 = make_lin(d_w_gate.get(), k_hid, k_in),
          .fc2 = make_lin(d_w_down.get(), k_out, k_hid),
          .act = Activation::gelu_tanh,
    };

    nn::Ctx mc = nn::Ctx::measure();
    (void)fused_swiglu(mc, {nullptr, k_m, k_in});
    (void)split_swiglu(mc, {nullptr, k_m, k_in});
    (void)gelu_mlp(mc, {nullptr, k_m, k_in});
    cuda::Arena scratch(mc.total_bytes());

    DeviceArray<__nv_bfloat16> d_y_fused(std::size_t(k_m) * k_out);
    DeviceArray<__nv_bfloat16> d_y_split(std::size_t(k_m) * k_out);
    DeviceArray<__nv_bfloat16> d_y_gelu(std::size_t(k_m) * k_out);
    {
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);
        fused_swiglu.forward(c, {d_x.get(), k_m, k_in}, {d_y_fused.get(), k_m, k_out});
        split_swiglu.forward(c, {d_x.get(), k_m, k_in}, {d_y_split.get(), k_m, k_out});
        gelu_mlp.forward(c, {d_x.get(), k_m, k_in}, {d_y_gelu.get(), k_m, k_out});
    }
    gpu.sync();

    const auto g_ref = cpu_gemm_ref(x, w_gate, k_m, k_hid, k_in);
    const auto u_ref = cpu_gemm_ref(x, w_up, k_m, k_hid, k_in);
    std::vector<__nv_bfloat16> sw_act_bf(std::size_t(k_m) * k_hid);
    std::vector<__nv_bfloat16> ge_act_bf(std::size_t(k_m) * k_hid);
    for (std::size_t i = 0; i < sw_act_bf.size(); ++i) {
        sw_act_bf[i] = __float2bfloat16_rn(static_cast<float>(silu_f64(g_ref[i]) * u_ref[i]));
        ge_act_bf[i] = __float2bfloat16_rn(static_cast<float>(ref_gelu_tanh(g_ref[i])));
    }
    const auto ref_swiglu = cpu_gemm_ref(sw_act_bf, w_down, k_m, k_out, k_hid);
    const auto ref_gelu = cpu_gemm_ref(ge_act_bf, w_down, k_m, k_out, k_hid);

    SEPPIA_TEST_CHECK(rel_l2(d_y_fused.download(), ref_swiglu) < 2e-2);
    SEPPIA_TEST_CHECK(rel_l2(d_y_split.download(), ref_swiglu) < 2e-2);
    SEPPIA_TEST_CHECK(rel_l2(d_y_gelu.download(), ref_gelu) < 2e-2);

    const nn::Mlp nonsplit_swiglu7{
        .fc1 = make_lin(d_w_gate.get(), k_hid, k_in),
        .fc2 = make_lin(d_w_down.get(), k_out, k_hid),
        .act = Activation::swiglu7,
    };
    const nn::Mlp split_swiglu7{
        .fc1 = make_lin(d_w_gate.get(), k_hid, k_in),
        .up = make_lin(d_w_up.get(), k_hid, k_in),
        .fc2 = make_lin(d_w_down.get(), k_out, k_hid),
        .act = Activation::swiglu7,
    };
    {
        nn::Ctx c =
            nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);
        SEPPIA_TEST_THROWS(
            nonsplit_swiglu7.forward(c, {d_x.get(), k_m, k_in}, {d_y_gelu.get(), k_m, k_out}),
            std::invalid_argument);
        SEPPIA_TEST_THROWS(
            nonsplit_swiglu7.add_to(c, {d_x.get(), k_m, k_in}, {d_y_gelu.get(), k_m, k_out}),
            std::invalid_argument);
        SEPPIA_TEST_THROWS(
            split_swiglu7.forward(c, {d_x.get(), k_m, k_in}, {d_y_split.get(), k_m, k_out}),
            std::invalid_argument);
        SEPPIA_TEST_THROWS(
            split_swiglu7.add_to(c, {d_x.get(), k_m, k_in}, {d_y_split.get(), k_m, k_out}),
            std::invalid_argument);
    }
}

void test_nemochonk_squared_relu_tanh_and_nongated_moe(Rng& rng, const GpuContext& gpu, weights::Q8WorkspaceView q8_ws) {
    constexpr int k_m = 8;
    constexpr int k_h = 128;
    constexpr int k_inter = 64;
    constexpr float k_clamp = 16.0f;

    const auto x = rand_bf16(rng, std::size_t(k_m) * k_h, 0.8);
    const auto w_up = rand_bf16(rng, std::size_t(k_inter) * k_h, 0.6);
    const auto w_down = rand_bf16(rng, std::size_t(k_h) * k_inter, 0.25);
    DeviceArray<__nv_bfloat16> d_x(x), d_w_up(w_up), d_w_down(w_down), d_y(std::size_t(k_m) * k_h);

    auto make_lin = [&](const __nv_bfloat16* p, int out_f, int in_f) {
        nn::Linear l{};
        l.w = {.data = p, .rows = out_f, .cols = in_f, .format = weights::QuantFormat::bf16};
        l.facts = &gpu.facts;
        l.paths = &gpu.paths;
        l.blas_workspace_bytes = std::size_t{4} << 20;
        return l;
    };
    const nn::Mlp sq_mlp{
        .fc1 = make_lin(d_w_up.get(), k_inter, k_h),
        .fc2 = make_lin(d_w_down.get(), k_h, k_inter),
        .act = Activation::squared_relu_tanh,
        .act_clamp = k_clamp,
    };

    nn::Ctx mc = nn::Ctx::measure();
    (void)sq_mlp(mc, {nullptr, k_m, k_h});
    cuda::Arena scratch(std::max<std::size_t>(mc.total_bytes(), 256));
    {
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);
        sq_mlp.forward(c, {d_x.get(), k_m, k_h}, {d_y.get(), k_m, k_h});
    }
    gpu.sync();

    auto sq_relu_tanh = [&](double v) {
        const double t = static_cast<double>(k_clamp) * std::tanh(v / static_cast<double>(k_clamp));
        const double r = t > 0.0 ? t : 0.0;
        return r * r;
    };
    const auto u_ref = cpu_gemm_ref(x, w_up, k_m, k_inter, k_h);
    std::vector<__nv_bfloat16> act_bf(u_ref.size());
    for (std::size_t i = 0; i < u_ref.size(); ++i) {
        act_bf[i] = __float2bfloat16_rn(static_cast<float>(sq_relu_tanh(u_ref[i])));
    }
    const auto mlp_ref = cpu_gemm_ref(act_bf, w_down, k_m, k_h, k_inter);
    SEPPIA_TEST_CHECK(rel_l2(d_y.download(), mlp_ref) < 2.5e-2);

    constexpr int k_experts = 8;
    constexpr int k_topk = 2;
    constexpr float k_scale = 3.16f;
    const auto ew13 = rand_bf16(rng, std::size_t(k_experts) * k_inter * k_h, 0.35);
    const auto ew2 = rand_bf16(rng, std::size_t(k_experts) * k_h * k_inter, 0.2);
    const auto rlog = rand_f32(rng, std::size_t(k_m) * k_experts, 0.8);
    const auto rbias = rand_f32(rng, k_experts, 0.3);

    DeviceArray<__nv_bfloat16> d_ew13(ew13), d_ew2(ew2);
    DeviceArray<float> d_rlog(rlog), d_rbias(rbias);

    weights::Expert ex{};
    ex.w13 = d_ew13.get();
    ex.w2 = d_ew2.get();
    ex.w13_format = weights::QuantFormat::bf16;
    ex.w2_format = weights::QuantFormat::bf16;
    ex.gate_up = weights::GateUpLayout::nongated;

    kernels::moe::Shape sh{};
    sh.hidden = k_h;
    sh.inter = k_inter;
    sh.experts = k_experts;
    sh.top_k = k_topk;
    sh.act = Activation::squared_relu_tanh;
    sh.act_clamp = k_clamp;

    for (const RouterScore score_mode :
         {RouterScore::normalized_sigmoid_score_bias, RouterScore::normalized_sigmoid_logit_bias}) {
        nn::MoE moe{ex, nullptr, d_rbias.get(), &gpu.facts, &gpu.paths, sh};
        moe.router_score = score_mode;
        moe.routed_scaling_factor = k_scale;
        const auto wb = moe.workspace_bytes(k_m, k_m);
        const std::size_t ws_bytes = std::max<std::size_t>(wb.scratch_bytes, 256);
        const std::size_t cnt_elems = std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 1u);
        DeviceArray<uint8_t> d_ws(ws_bytes);
        auto d_cnt = DeviceArray<uint32_t>::zeroed(cnt_elems);
        const kernels::moe::Workspace mws{d_ws.get(), ws_bytes, d_cnt.get(),
                                          cnt_elems * sizeof(uint32_t)};
        DeviceArray<__nv_bfloat16> d_out(std::size_t(k_m) * k_h);

        nn::Ctx mcm = nn::Ctx::measure();
        moe.prefill(mcm, nn::MoePrefillArgs{
                             .x = {nullptr, k_m, k_h},
                             .router_logits = {nullptr, k_m, k_experts},
                             .out = {nullptr, k_m, k_h},
                             .ws = mws,
                         });
        cuda::Arena sc_moe(std::max<std::size_t>(mcm.total_bytes(), 256));
        {
            nn::Ctx cm = nn::Ctx::over(sc_moe.at(0), sc_moe.capacity_bytes(), gpu.stream.get(), {}, q8_ws);
            moe.prefill(cm, nn::MoePrefillArgs{
                                .x = {d_x.get(), k_m, k_h},
                                .router_logits = {d_rlog.get(), k_m, k_experts},
                                .out = {d_out.get(), k_m, k_h},
                                .ws = mws,
                            });
        }
        gpu.sync();

        std::vector<double> ref(std::size_t(k_m) * k_h, 0.0);
        for (int t = 0; t < k_m; ++t) {
            std::vector<std::pair<double, int>> cand;
            std::vector<double> sig(k_experts);
            for (int e = 0; e < k_experts; ++e) {
                const double z = static_cast<double>(rlog[std::size_t(t) * k_experts + e]);
                const double b = static_cast<double>(rbias[e]);
                sig[e] = sigmoid_f64(z);
                if (score_mode == RouterScore::normalized_sigmoid_logit_bias) {
                    cand.emplace_back(z + b, e);
                } else {
                    cand.emplace_back(sig[e] + b, e);
                }
            }
            std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            double wsum = 0.0;
            for (int k = 0; k < k_topk; ++k) wsum += sig[cand[k].second];
            for (int k = 0; k < k_topk; ++k) {
                const int e = cand[k].second;
                const double wt = (wsum > 0.0 ? sig[e] / wsum : 0.0) * static_cast<double>(k_scale);
                std::vector<double> hid(k_inter, 0.0);
                for (int j = 0; j < k_inter; ++j) {
                    double acc = 0.0;
                    const std::size_t w_off = (std::size_t(e) * k_inter + j) * k_h;
                    for (int i = 0; i < k_h; ++i) {
                        acc += to_f64(x[std::size_t(t) * k_h + i]) * to_f64(ew13[w_off + i]);
                    }
                    hid[j] = sq_relu_tanh(acc);
                }
                for (int o = 0; o < k_h; ++o) {
                    double acc = 0.0;
                    const std::size_t w_off = (std::size_t(e) * k_h + o) * k_inter;
                    for (int j = 0; j < k_inter; ++j) {
                        acc += hid[j] * to_f64(ew2[w_off + j]);
                    }
                    ref[std::size_t(t) * k_h + o] += wt * acc;
                }
            }
        }
        SEPPIA_TEST_CHECK(rel_l2(d_out.download(), ref) < 3.5e-2);
    }
}

void test_embedding(Rng& rng, const GpuContext& gpu, weights::Q8WorkspaceView q8_ws) {
    constexpr int k_vocab = 64;
    constexpr int k_dim = 128;
    const auto table = rand_bf16(rng, std::size_t(k_vocab) * k_dim, 0.8);
    const auto norm_w = rand_f32(rng, k_dim, 1.0);
    const std::vector<std::int32_t> ids{5, 0, 63, 17, 5};
    const int tokens = static_cast<int>(ids.size());

    DeviceArray<__nv_bfloat16> d_table(table);
    DeviceArray<float> d_norm_w(norm_w);
    DeviceArray<std::int32_t> d_ids(ids);
    DeviceArray<__nv_bfloat16> d_out_dev(std::size_t(tokens) * k_dim);
    DeviceArray<__nv_bfloat16> d_out_host(std::size_t(tokens) * k_dim);

    cuda::Arena scratch(4096);
    nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);

    nn::Embedding emb_dev{};
    emb_dev.table = {.data = d_table.get(), .rows = k_vocab, .cols = k_dim,
                       .format = weights::QuantFormat::bf16};
    emb_dev.forward(c, d_ids.get(), tokens, {d_out_dev.get(), tokens, k_dim});

    nn::Embedding emb_host{};
    emb_host.table = {.data = table.data(), .rows = k_vocab, .cols = k_dim,
                        .format = weights::QuantFormat::bf16};
    emb_host.norm_w = d_norm_w.get();

    {
        test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", "0");
        perf::state().reset();
        DeviceArray<__nv_bfloat16> d_out_fallback(std::size_t(tokens) * k_dim);
        emb_host.forward_host(c, ids, {d_out_fallback.get(), tokens, k_dim});
        gpu.sync();
        SEPPIA_TEST_CHECK(test::perf_note_count("pageable_h2d") >= std::size_t{1});
        std::vector<__nv_bfloat16> gathered_fb(std::size_t(tokens) * k_dim);
        for (int t = 0; t < tokens; ++t) {
            const int id = ids[static_cast<std::size_t>(t)];
            for (int j = 0; j < k_dim; ++j) {
                gathered_fb[std::size_t(t) * k_dim + std::size_t(j)] =
                    table[std::size_t(id) * k_dim + std::size_t(j)];
            }
        }
        const auto ref_fb = cpu_norm_ref(gathered_fb, tokens, k_dim, 1e-6f, false, &norm_w);
        SEPPIA_TEST_CHECK(max_abs(d_out_fallback.download(), ref_fb) < 3e-2);
    }

    perf::state().reset();
    emb_host.forward_host(c, ids, {d_out_host.get(), tokens, k_dim});
    gpu.sync();
    SEPPIA_TEST_EQ(test::perf_note_count("pageable_h2d"), std::size_t{0});

    {
        const std::vector<std::int32_t> empty_ids{};
        emb_host.forward_host(c, empty_ids, {nullptr, 0, k_dim});

        for (const std::int32_t bad_id : {-1, k_vocab}) {
            bool threw = false;
            try {
                const std::vector<std::int32_t> bad_ids{bad_id};
                emb_host.forward_host(c, bad_ids, {d_out_host.get(), 1, k_dim});
            } catch (const std::out_of_range&) {
                threw = true;
            }
            SEPPIA_TEST_CHECK(threw);
        }
    }

    {
        constexpr int k_big_vocab = 32;
        constexpr int k_big_dim = 2048;
        constexpr int k_big_tokens = 768;
        const auto big_table = rand_bf16(rng, std::size_t(k_big_vocab) * k_big_dim);
        std::vector<std::int32_t> big_ids(k_big_tokens);
        for (int t = 0; t < k_big_tokens; ++t) big_ids[static_cast<std::size_t>(t)] = t % k_big_vocab;
        DeviceArray<__nv_bfloat16> d_big_out(std::size_t(k_big_tokens) * k_big_dim);
        nn::Embedding emb_big{};
        emb_big.table = {.data = big_table.data(), .rows = k_big_vocab, .cols = k_big_dim,
                         .format = weights::QuantFormat::bf16};
        perf::state().reset();
        emb_big.forward_host(c, big_ids, {d_big_out.get(), k_big_tokens, k_big_dim});
        gpu.sync();
        SEPPIA_TEST_EQ(test::perf_note_count("pageable_h2d"), std::size_t{0});
        const auto got_big = d_big_out.download();
        for (int t : {0, 1, 511, 512, k_big_tokens - 1}) {
            const int id = big_ids[static_cast<std::size_t>(t)];
            for (int j = 0; j < k_big_dim; ++j) {
                const auto got = got_big[std::size_t(t) * k_big_dim + std::size_t(j)];
                const auto exp = big_table[std::size_t(id) * k_big_dim + std::size_t(j)];
                SEPPIA_TEST_CHECK(std::memcmp(&got, &exp, sizeof(__nv_bfloat16)) == 0);
            }
        }
    }

    std::vector<__nv_bfloat16> gathered(std::size_t(tokens) * k_dim);
    std::vector<double> ref_plain(std::size_t(tokens) * k_dim);
    for (int t = 0; t < tokens; ++t) {
        const int id = ids[static_cast<std::size_t>(t)];
        for (int j = 0; j < k_dim; ++j) {
            const __nv_bfloat16 v = table[std::size_t(id) * k_dim + std::size_t(j)];
            gathered[std::size_t(t) * k_dim + std::size_t(j)] = v;
            ref_plain[std::size_t(t) * k_dim + std::size_t(j)] = to_f64(v);
        }
    }
    SEPPIA_TEST_CHECK(max_abs(d_out_dev.download(), ref_plain) == 0.0);

    const auto ref_norm = cpu_norm_ref(gathered, tokens, k_dim, 1e-6f, false, &norm_w);
    SEPPIA_TEST_CHECK(max_abs(d_out_host.download(), ref_norm) < 3e-2);
}

void test_ctx_and_graph_cache(Rng& rng, const GpuContext& gpu, weights::Q8WorkspaceView q8_ws) {
    constexpr int k_rows = 32;
    constexpr int k_cols = 256;
    constexpr float k_eps = 1e-5f;

    const auto h_init = rand_bf16(rng, std::size_t(k_rows) * k_cols, 0.7);
    const auto w1 = rand_bf16(rng, k_cols, 0.9);
    const auto w2 = rand_bf16(rng, k_cols, 0.9);
    const auto b2 = rand_bf16(rng, k_cols, 0.1);

    DeviceArray<__nv_bfloat16> d_w1(w1), d_w2(w2), d_b2(b2);
    const nn::RmsNorm<Bf16> rms{reinterpret_cast<const Bf16*>(d_w1.get()), k_eps};
    const nn::LayerNorm<Bf16> ln{reinterpret_cast<const Bf16*>(d_w2.get()),
                                 reinterpret_cast<const Bf16*>(d_b2.get()), k_eps};

    auto run_body = [&](nn::Ctx& c, __nv_bfloat16* h_ptr) {
        nn::Tensor<__nv_bfloat16> h{h_ptr, k_rows, k_cols};
        {
            auto s = c.scope();
            const auto y = rms(c, h);
            nn::add_inplace(c, h, y);
        }
        {
            auto s = c.scope();
            const auto y = ln(c, h);
            nn::add_inplace(c, h, y);
        }
    };

    nn::Ctx mc = nn::Ctx::measure();
    run_body(mc, nullptr);
    const std::size_t ws_bytes = mc.total_bytes();
    SEPPIA_TEST_CHECK(ws_bytes >= std::size_t(k_rows) * k_cols * sizeof(__nv_bfloat16));

    cuda::Arena scratch(ws_bytes);
    DeviceArray<__nv_bfloat16> d_eager(h_init), d_graph(h_init);
    {
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);
        run_body(c, d_eager.get());
    }
    gpu.sync();
    const auto eager_out = d_eager.download();

    cuda::GraphCache<int, int> cache(2);
    const auto r1 = cuda::capture_or_replay(
        cache, 1, gpu.stream.get(),
        [&] {
            nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);
            run_body(c, d_graph.get());
        },
        [] { return 42; });
    SEPPIA_TEST_EQ(r1.status, cuda::GraphReplay::captured);
    SEPPIA_TEST_CHECK(cache.contains(1));
    gpu.sync();
    const auto graph_out_1 = d_graph.download();

    for (std::size_t i = 0; i < eager_out.size(); ++i) {
        SEPPIA_TEST_CHECK(__bfloat162float(eager_out[i]) == __bfloat162float(graph_out_1[i]));
    }

    d_graph.upload(h_init);
    const auto r2 = cuda::capture_or_replay(
        cache, 1, gpu.stream.get(), [&] { throw std::logic_error("must hit cache"); },
        [] { return 99; });
    SEPPIA_TEST_EQ(r2.status, cuda::GraphReplay::hit);
    gpu.sync();
    const auto graph_out_2 = d_graph.download();
    for (std::size_t i = 0; i < eager_out.size(); ++i) {
        SEPPIA_TEST_CHECK(__bfloat162float(eager_out[i]) == __bfloat162float(graph_out_2[i]));
    }

    for (const int key : {2, 3}) {
        const auto res = cuda::capture_or_replay(cache, key, gpu.stream.get(), [&] {
            nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);
            run_body(c, d_graph.get());
        });
        SEPPIA_TEST_EQ(res.status, cuda::GraphReplay::captured);
    }
    gpu.sync();
    SEPPIA_TEST_CHECK(!cache.contains(1));
    SEPPIA_TEST_CHECK(cache.contains(2));
    SEPPIA_TEST_CHECK(cache.contains(3));

    cache.clear(gpu.stream.get());
    SEPPIA_TEST_CHECK(cache.entries.empty());
}

void test_linear_dense_epilogue(Rng& rng, const GpuContext& gpu, weights::Q8WorkspaceView q8_ws) {
    constexpr int k_m = 4;
    constexpr int k_rows = 256;
    constexpr int k_cols = 512;
    const auto x = rand_bf16(rng, std::size_t(k_m) * k_cols, 1.5);
    const auto w = rand_bf16(rng, std::size_t(k_rows) * k_cols, 0.25);
    const auto b = rand_bf16(rng, k_rows, 0.3);
    const auto h0 = rand_bf16(rng, std::size_t(k_m) * k_rows, 0.8);

    DeviceArray<__nv_bfloat16> d_x(x), d_w(w), d_b(b);
    nn::Linear lin{};
    lin.w = {.data = d_w.get(), .rows = k_rows, .cols = k_cols, .format = weights::QuantFormat::bf16};
    lin.facts = &gpu.facts;
    lin.paths = &gpu.paths;

    nn::Ctx mc_add = nn::Ctx::measure();
    lin.add_to(mc_add, {nullptr, k_m, k_cols}, {nullptr, k_m, k_rows});
    SEPPIA_TEST_EQ(mc_add.total_bytes(), std::size_t{0});

    DeviceArray<__nv_bfloat16> d_plain(std::size_t(k_m) * k_rows);
    DeviceArray<__nv_bfloat16> d_unfused_sq(std::size_t(k_m) * k_rows);
    DeviceArray<__nv_bfloat16> d_fused_sq(std::size_t(k_m) * k_rows);
    DeviceArray<__nv_bfloat16> d_h_fused(h0), d_h_ref(h0);

    cuda::Arena scratch(std::max<std::size_t>(std::size_t(k_m) * k_rows * 4, 4096));
    {
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);
        lin.forward(c, {d_x.get(), k_m, k_cols}, {d_plain.get(), k_m, k_rows});
        lin.forward(c, {d_x.get(), k_m, k_cols}, {d_unfused_sq.get(), k_m, k_rows});
        kernels::norm::squared_relu_tanh(d_unfused_sq.get(), std::size_t(k_m) * k_rows, 16.0f,
                                         c.stream);
        lin.forward_with_epilogue(
            c, {d_x.get(), k_m, k_cols}, {d_fused_sq.get(), k_m, k_rows},
            kernels::dense::DenseEpilogue{
                .kind = kernels::dense::DenseEpilogueKind::squared_relu_tanh,
                .act_clamp = 16.0f});
        lin.add_to(c, {d_x.get(), k_m, k_cols}, {d_h_fused.get(), k_m, k_rows});
        nn::add_inplace(c, {d_h_ref.get(), k_m, k_rows}, {d_plain.get(), k_m, k_rows});
    }
    gpu.sync();

    const auto u_sq = d_unfused_sq.download();
    const auto f_sq = d_fused_sq.download();
    for (std::size_t i = 0; i < u_sq.size(); ++i) {
        SEPPIA_TEST_CHECK(std::memcmp(&u_sq[i], &f_sq[i], sizeof(__nv_bfloat16)) == 0);
    }
    const auto h_ref = d_h_ref.download();
    const auto h_got = d_h_fused.download();
    std::vector<double> h_ref_d(h_ref.size());
    for (std::size_t i = 0; i < h_ref.size(); ++i) h_ref_d[i] = to_f64(h_ref[i]);
    SEPPIA_TEST_CHECK(rel_l2(h_got, h_ref_d) < 5e-3);

    lin.bias = reinterpret_cast<const Bf16*>(d_b.get());
    DeviceArray<__nv_bfloat16> d_bias_ref(std::size_t(k_m) * k_rows);
    DeviceArray<__nv_bfloat16> d_bias_got(std::size_t(k_m) * k_rows);
    {
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);
        lin.forward(c, {d_x.get(), k_m, k_cols}, {d_bias_ref.get(), k_m, k_rows});
        kernels::norm::squared_relu_tanh(d_bias_ref.get(), std::size_t(k_m) * k_rows, 16.0f,
                                         c.stream);
        lin.forward_with_epilogue(
            c, {d_x.get(), k_m, k_cols}, {d_bias_got.get(), k_m, k_rows},
            kernels::dense::DenseEpilogue{
                .kind = kernels::dense::DenseEpilogueKind::squared_relu_tanh,
                .act_clamp = 16.0f});
    }
    gpu.sync();
    const auto br = d_bias_ref.download();
    const auto bg = d_bias_got.download();
    for (std::size_t i = 0; i < br.size(); ++i) {
        SEPPIA_TEST_CHECK(std::memcmp(&br[i], &bg[i], sizeof(__nv_bfloat16)) == 0);
    }
}

void test_bf16_gemm_odd_m_shapes(Rng& rng, const GpuContext& gpu) {
    constexpr int k_n = 64;
    constexpr int k_k = 4608;
    cuda::DeviceBuffer workspace(kernels::blas::k_default_workspace_bytes);
    const auto w = rand_bf16(rng, std::size_t(k_n) * k_k, 0.15);
    DeviceArray<__nv_bfloat16> d_w(w);

    for (const int m : {23, 63}) {
        const auto x = rand_bf16(rng, std::size_t(m) * k_k, 0.15);
        DeviceArray<__nv_bfloat16> d_x(x);
        DeviceArray<__nv_bfloat16> d_y(std::size_t(m) * k_n);
        d_y.zero(gpu.stream.get());
        const auto ref = cpu_gemm_ref(x, w, m, k_n, k_k);

        for (const bool with_workspace : {true, false}) {
            void* const ws_ptr = with_workspace ? workspace.data() : nullptr;
            const std::size_t ws_bytes = with_workspace ? workspace.bytes() : std::size_t{0};
            kernels::blas::bf16_gemm(d_x.get(), k_k, d_w.get(), k_k, d_y.get(), k_n, false, m, k_n,
                                     k_k, ws_ptr, ws_bytes, gpu.stream.get(),
                                     gpu::PrefillGemmPath::heuristic, gpu.facts.sms);
            gpu.sync();

            const auto got = d_y.download();
            SEPPIA_TEST_CHECK(rel_l2(got, ref) < 5e-3);
            SEPPIA_TEST_CHECK(max_abs(got, ref) < 5e-2);
        }
    }

    if (gpu.facts.cc_major == 8 && (gpu.facts.cc_minor == 6 || gpu.facts.cc_minor == 9)) {
        {
            constexpr int m = 512, n = 5252, k = 3072;
            DeviceArray<__nv_bfloat16> dx(std::size_t(m) * k);
            DeviceArray<__nv_bfloat16> dw(std::size_t(n) * k);
            DeviceArray<__nv_bfloat16> dy(std::size_t(m) * n);
            dx.zero(gpu.stream.get());
            dw.zero(gpu.stream.get());
            dy.zero(gpu.stream.get());
            perf::state().reset();
            kernels::blas::bf16_gemm(dx.get(), k, dw.get(), k, dy.get(), n, false, m, n, k,
                                     workspace.data(), workspace.bytes(), gpu.stream.get(),
                                     gpu::PrefillGemmPath::pinned_algo, gpu.facts.sms);
            gpu.sync();
            SEPPIA_TEST_EQ(perf::state().prefill_gemm_pin().format(), std::string("N/A"));
        }
        {
            constexpr int m = 512, n = 12288, k = 3072;
            DeviceArray<__nv_bfloat16> dx(std::size_t(m) * k);
            DeviceArray<__nv_bfloat16> dw(std::size_t(n) * k);
            DeviceArray<__nv_bfloat16> dy(std::size_t(m) * n);
            dx.zero(gpu.stream.get());
            dw.zero(gpu.stream.get());
            dy.zero(gpu.stream.get());
            perf::state().reset();
            kernels::blas::bf16_gemm(dx.get(), k, dw.get(), k, dy.get(), n, false, m, n, k,
                                     workspace.data(), workspace.bytes(), gpu.stream.get(),
                                     gpu::PrefillGemmPath::pinned_algo, gpu.facts.sms);
            gpu.sync();
            SEPPIA_TEST_EQ(perf::state().prefill_gemm_pin().format(), std::string("ON"));
        }
    }
}

void test_large_int8_linear(Rng& rng, const GpuContext& gpu, weights::Q8WorkspaceView q8_ws) {
    if (gpu.facts.cc_major < 8) return;
    constexpr int k_n = 512;
    constexpr int k_k = 512;
    const auto w = rand_bf16(rng, std::size_t(k_n) * k_k, 0.2);
    DeviceArray<__nv_bfloat16> d_w_bf16(w);
    DeviceArray<uint8_t> d_w_i8(std::size_t(k_n) * k_k);
    DeviceArray<float> d_w_scales(k_n);
    kernels::dense::quantize_int8_rows(d_w_bf16.get(), k_n, k_k, d_w_i8.get(), d_w_scales.get(),
                                       gpu.stream.get());
    gpu.sync();

    nn::Linear lin_i8{};
    lin_i8.w = {.data = d_w_i8.get(),
                .scales = d_w_scales.get(),
                .rows = k_n,
                .cols = k_k,
                .format = weights::QuantFormat::int8};
    lin_i8.facts = &gpu.facts;
    lin_i8.paths = &gpu.paths;

    for (const int m : {256, 1024}) {
        const auto x = rand_bf16(rng, std::size_t(m) * k_k, 0.25);
        DeviceArray<__nv_bfloat16> d_x(x), d_y(std::size_t(m) * k_n);
        nn::Ctx mc = nn::Ctx::measure();
        lin_i8.forward(mc, {nullptr, m, k_k}, {nullptr, m, k_n});
        cuda::Arena scratch(mc.total_bytes());
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);
        lin_i8.forward(c, {d_x.get(), m, k_k}, {d_y.get(), m, k_n});
        gpu.sync();

        const auto ref = cpu_gemm_ref(x, w, m, k_n, k_k);
        SEPPIA_TEST_CHECK(rel_l2(d_y.download(), ref) < 2e-2);
    }
}

void test_linear_and_mlp_mx_paths(Rng& rng, const GpuContext& gpu, weights::Q8WorkspaceView q8_ws) {
    constexpr int k_in = 256;
    constexpr int k_hid = 128;
    constexpr int k_out = 128;
    constexpr uint8_t k_e4m3_vals[8] = {0x38u, 0x3Cu, 0x40u, 0x44u, 0xB8u, 0xBCu, 0xC0u, 0xC4u};
    auto make_mxfp8_dev = [&](int rows, int cols, DeviceArray<uint8_t>& d_q,
                              DeviceArray<uint8_t>& d_sc, std::vector<__nv_bfloat16>& w_bf16_ref) {
        std::vector<uint8_t> q_h(std::size_t(rows) * cols);
        std::vector<uint8_t> sc_h(std::size_t(rows) * (cols / 32));
        w_bf16_ref.resize(std::size_t(rows) * cols);
        for (uint8_t& c : q_h) c = k_e4m3_vals[rng.next() & 7u];
        for (uint8_t& s : sc_h) s = static_cast<uint8_t>(123 + (rng.next() & 3u));
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const float v = fp8_e4m3_to_f32(q_h[std::size_t(r) * cols + c]) *
                                seppia::ue8m0_to_f32(sc_h[std::size_t(r) * (cols / 32) + (c >> 5)]);
                w_bf16_ref[std::size_t(r) * cols + c] = __float2bfloat16_rn(v);
            }
        }
        d_q = DeviceArray<uint8_t>(q_h);
        d_sc = DeviceArray<uint8_t>(sc_h);
    };

    DeviceArray<uint8_t> d_wg_q, d_wg_s, d_wu_q, d_wu_s, d_wd_q, d_wd_s;
    std::vector<__nv_bfloat16> wg_ref, wu_ref, wd_ref;
    make_mxfp8_dev(k_hid, k_in, d_wg_q, d_wg_s, wg_ref);
    make_mxfp8_dev(k_hid, k_in, d_wu_q, d_wu_s, wu_ref);
    make_mxfp8_dev(k_out, k_hid, d_wd_q, d_wd_s, wd_ref);

    auto make_lin = [&](const uint8_t* q, const uint8_t* sc, int r, int c, const gpu::Paths* p) {
        nn::Linear l{};
        l.w = {.data = q, .scales = sc, .rows = r, .cols = c, .format = weights::QuantFormat::mxfp8};
        l.facts = &gpu.facts;
        l.paths = p;
        l.blas_workspace_bytes = std::size_t{4} << 20;
        return l;
    };

    gpu::Paths mx_paths = gpu.paths;
    mx_paths.dense_m1 = gpu::DenseM1Path::auto_pick;
    const nn::Linear lin_mx = make_lin(d_wg_q.get(), d_wg_s.get(), k_hid, k_in, &mx_paths);
    const nn::Mlp mlp_mx{
        .fc1 = lin_mx,
        .up = make_lin(d_wu_q.get(), d_wu_s.get(), k_hid, k_in, &mx_paths),
        .fc2 = make_lin(d_wd_q.get(), d_wd_s.get(), k_out, k_hid, &mx_paths),
        .act = Activation::swiglu,
    };

    for (int m : {1, 4, 8, 32}) {
        const nn::LinearPath path = nn::pick_linear_path({
            .w = lin_mx.w,
            .rows = m,
            .facts = gpu.facts,
            .paths = mx_paths,
            .x_aligned16 = true,
            .prefill_act = nullptr,
            .allow_block_scaled_lt = true,
        });
        const bool quant_act =
            (path == nn::LinearPath::mxfp8_lt || path == nn::LinearPath::block_gemm_120a);
        const auto x = rand_bf16(rng, std::size_t(m) * k_in, 0.35);
        DeviceArray<__nv_bfloat16> d_x(x), d_y(std::size_t(m) * k_hid),
            d_mlp(std::size_t(m) * k_out);
        perf::state().reset_request();
        nn::Ctx mc = nn::Ctx::measure();
        lin_mx.forward(mc, {nullptr, m, k_in}, {nullptr, m, k_hid});
        mlp_mx.forward(mc, {nullptr, m, k_in}, {nullptr, m, k_out});
        SEPPIA_TEST_CHECK(perf::state().format_warnings().empty());

        cuda::Arena scratch(std::max<std::size_t>(mc.total_bytes(), 256));
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);
        lin_mx.forward(c, {d_x.get(), m, k_in}, {d_y.get(), m, k_hid});
        mlp_mx.forward(c, {d_x.get(), m, k_in}, {d_mlp.get(), m, k_out});
        gpu.sync();
        SEPPIA_TEST_CHECK(rel_l2(d_y.download(), cpu_gemm_ref(x, wg_ref, m, k_hid, k_in)) <
                          (quant_act ? 3.5e-2 : 1e-2));
        const auto g_ref = cpu_gemm_ref(x, wg_ref, m, k_hid, k_in);
        const auto u_ref = cpu_gemm_ref(x, wu_ref, m, k_hid, k_in);
        std::vector<__nv_bfloat16> act_ref(std::size_t(m) * k_hid);
        for (std::size_t i = 0; i < act_ref.size(); ++i) {
            act_ref[i] = __float2bfloat16_rn(static_cast<float>(silu_f64(g_ref[i]) * u_ref[i]));
        }
        SEPPIA_TEST_CHECK(
            rel_l2(d_mlp.download(), cpu_gemm_ref(act_ref, wd_ref, m, k_out, k_hid)) <
            (quant_act ? 6.0e-2 : 2e-2));

        if (quant_act) {
            const auto x_exact = rand_exact_fp8_bf16(rng, std::size_t(m) * k_in);
            DeviceArray<__nv_bfloat16> d_xe(x_exact), d_ye(std::size_t(m) * k_hid);
            nn::Ctx ce = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);
            lin_mx.forward(ce, {d_xe.get(), m, k_in}, {d_ye.get(), m, k_hid});
            gpu.sync();
            SEPPIA_TEST_CHECK(rel_l2(d_ye.download(), cpu_gemm_ref(x_exact, wg_ref, m, k_hid, k_in)) <
                              5e-3);
        }
    }

    gpu::Paths fb_paths = gpu.paths;
    fb_paths.dense_m1 = gpu::DenseM1Path::cuda_core;
    const nn::Linear lin_fb = make_lin(d_wg_q.get(), d_wg_s.get(), k_hid, k_in, &fb_paths);
    const auto x1 = rand_bf16(rng, k_in, 0.35);
    DeviceArray<__nv_bfloat16> d_x1(x1), d_y1(k_hid);
    perf::state().reset_request();
    nn::Ctx mc_fb = nn::Ctx::measure();
    lin_fb.forward(mc_fb, {nullptr, 1, k_in}, {nullptr, 1, k_hid});
    SEPPIA_TEST_CHECK(perf::state().format_warnings().empty());
    cuda::Arena scratch_fb(mc_fb.total_bytes());
    nn::Ctx c_fb = nn::Ctx::over(scratch_fb.at(0), scratch_fb.capacity_bytes(), gpu.stream.get(), {}, q8_ws);
    lin_fb.forward(c_fb, {d_x1.get(), 1, k_in}, {d_y1.get(), 1, k_hid});
    gpu.sync();
    SEPPIA_TEST_CHECK(perf::state().format_warnings().find("dense_dequant_fallback") != std::string::npos);
    SEPPIA_TEST_CHECK(rel_l2(d_y1.download(), cpu_gemm_ref(x1, wg_ref, 1, k_hid, k_in)) < 1e-2);

    gpu::Facts sm120_facts = gpu.facts;
    sm120_facts.has_block_scaled_mma = true;
    gpu::Paths non_mx_paths = gpu.paths;
    non_mx_paths.dense_mma = gpu::DenseMmaPath::bf16_dequant;
    DeviceArray<uint8_t> d_w8(std::vector<uint8_t>(std::size_t(k_hid) * k_in, uint8_t{1}));
    DeviceArray<float> d_s8(std::vector<float>(k_hid, 1.0f));
    DeviceArray<__nv_bfloat16> d_x16(rand_bf16(rng, std::size_t(16) * k_in, 0.25)), d_y16(std::size_t(16) * k_hid);
    for (weights::QuantFormat fmt : {weights::QuantFormat::int8, weights::QuantFormat::fp8}) {
        nn::Linear l8{{.data = d_w8.get(), .scales = d_s8.get(), .rows = k_hid, .cols = k_in, .format = fmt},
                      nullptr, &sm120_facts, &non_mx_paths, 4096, std::size_t{4} << 20};
        perf::state().reset_request();
        nn::Ctx mc8 = nn::Ctx::measure();
        l8.forward(mc8, {nullptr, 16, k_in}, {nullptr, 16, k_hid});
        cuda::Arena sc8(std::max<std::size_t>(mc8.total_bytes(), 256));
        nn::Ctx c8 = nn::Ctx::over(sc8.at(0), sc8.capacity_bytes(), gpu.stream.get(), {}, q8_ws);
        l8.forward(c8, {d_x16.get(), 16, k_in}, {d_y16.get(), 16, k_hid});
        gpu.sync();
        SEPPIA_TEST_CHECK(perf::state().format_warnings().find("dense_dequant_fallback") == std::string::npos);
    }
}

void test_lm_head_wide_no_dequant_fallback(Rng& rng, const GpuContext& gpu, weights::Q8WorkspaceView q8_ws) {
    constexpr int k_vocab = 1024;
    constexpr int k_hidden = 2048;

    const auto w_bf = rand_bf16(rng, std::size_t(k_vocab) * k_hidden, 0.25);
    DeviceArray<__nv_bfloat16> d_w_bf(w_bf);
    DeviceArray<uint8_t> d_wi8(std::size_t(k_vocab) * k_hidden);
    DeviceArray<uint8_t> d_wfp8(std::size_t(k_vocab) * k_hidden);
    DeviceArray<float> d_sci8(k_vocab), d_scfp8(k_vocab);
    kernels::dense::quantize_int8_rows(d_w_bf.get(), k_vocab, k_hidden, d_wi8.get(), d_sci8.get(),
                                       gpu.stream.get());
    kernels::dense::quantize_fp8_rows(d_w_bf.get(), k_vocab, k_hidden, d_wfp8.get(), d_scfp8.get(),
                                      gpu.stream.get());
    gpu.sync();

    const std::array<weights::Dense, 2> cases{{
        weights::Dense{d_wi8.get(), d_sci8.get(), nullptr, nullptr, k_vocab, k_hidden, 0,
                       weights::QuantFormat::int8},
        weights::Dense{d_wfp8.get(), d_scfp8.get(), nullptr, nullptr, k_vocab, k_hidden, 0,
                       weights::QuantFormat::fp8},
    }};

    for (const weights::Dense& w_desc : cases) {
        const nn::LmHead head{w_desc, &gpu.facts, &gpu.paths, std::size_t{4} << 20};
        for (int m : {1, 8, 16, 20, 32, 48, 64}) {
            const auto x = rand_bf16(rng, std::size_t(m) * k_hidden, 0.35);
            DeviceArray<__nv_bfloat16> d_x(x);
            DeviceArray<float> d_logits(std::size_t(m) * k_vocab);

            perf::state().reset_request();
            nn::Ctx mc = nn::Ctx::measure();
            head.forward(mc, {nullptr, m, k_hidden}, {nullptr, m, k_vocab});
            SEPPIA_TEST_CHECK(perf::state().format_warnings().empty());
            if (w_desc.format == weights::QuantFormat::fp8 &&
                m <= kernels::dense::k_fp8_a16_max_m) {
                SEPPIA_TEST_EQ(mc.total_bytes(),
                               kernels::dense::fp8_a16_scratch_bytes(k_vocab, k_hidden, m,
                                                                     gpu.facts));
            }
            SEPPIA_TEST_CHECK(mc.total_bytes() < std::size_t(k_vocab) * k_hidden * sizeof(__nv_bfloat16));

            cuda::Arena scratch(std::max<std::size_t>(mc.total_bytes(), 256));
            nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);
            head.forward(c, {d_x.get(), m, k_hidden}, {d_logits.get(), m, k_vocab});
            gpu.sync();

            SEPPIA_TEST_CHECK(perf::state().format_warnings().find("head_dequant_fallback") ==
                              std::string::npos);
            const auto got = d_logits.download();
            const auto ref = cpu_gemm_ref(x, w_bf, m, k_vocab, k_hidden);
            const nn::HeadPath hp = nn::pick_head_path({
                .w = w_desc,
                .rows = m,
                .facts = gpu.facts,
                .paths = gpu.paths,
                .allow_mxfp8_lt = kernels::blas::supports_mxfp8_gemm(),
            });
            const bool quant_act =
                (w_desc.format == weights::QuantFormat::fp8 && hp == nn::HeadPath::block_gemm_120a);
            SEPPIA_TEST_CHECK(rel_l2(got, ref) < (quant_act ? 5e-2 : 3e-2));
            if (quant_act) {
                const auto x_exact = rand_exact_fp8_bf16(rng, std::size_t(m) * k_hidden);
                DeviceArray<__nv_bfloat16> d_xe(x_exact);
                DeviceArray<float> d_le(std::size_t(m) * k_vocab);
                nn::Ctx ce = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);
                head.forward(ce, {d_xe.get(), m, k_hidden}, {d_le.get(), m, k_vocab});
                gpu.sync();
                SEPPIA_TEST_CHECK(rel_l2(d_le.download(), cpu_gemm_ref(x_exact, w_bf, m, k_vocab, k_hidden)) <
                                  3e-2);
            }
        }
    }
}

void test_native_wide_linear(Rng& rng, const GpuContext& gpu, weights::Q8WorkspaceView q8_ws) {
    struct Shape {
        int out;
        int in;
    };
    const std::array<Shape, 3> shapes{{{64, 2048}, {512, 2048}, {2560, 2048}}};

    gpu::Facts no_fp8_facts = gpu.facts;
    no_fp8_facts.has_fp8 = false;
    gpu::Paths no_fp8_paths = gpu.paths;
    no_fp8_paths.dense_mma = gpu::DenseMmaPath::bf16_dequant;

    for (const Shape sh : shapes) {
        const auto w_bf = rand_bf16(rng, std::size_t(sh.out) * sh.in, 0.25);
        const auto bias = rand_bf16(rng, static_cast<std::size_t>(sh.out), 0.15);
        DeviceArray<__nv_bfloat16> d_w_bf(w_bf), d_bias(bias);
        DeviceArray<uint8_t> d_wi8(std::size_t(sh.out) * sh.in);
        DeviceArray<uint8_t> d_wfp8(std::size_t(sh.out) * sh.in);
        DeviceArray<float> d_sci8(sh.out), d_scfp8(sh.out);
        kernels::dense::quantize_int8_rows(d_w_bf.get(), sh.out, sh.in, d_wi8.get(), d_sci8.get(),
                                           gpu.stream.get());
        kernels::dense::quantize_fp8_rows(d_w_bf.get(), sh.out, sh.in, d_wfp8.get(), d_scfp8.get(),
                                          gpu.stream.get());
        gpu.sync();

        struct Case {
            weights::Dense w;
            const gpu::Facts* facts;
            const gpu::Paths* paths;
            double tol;
        };
        const std::array<Case, 2> cases{{
            {weights::Dense{d_wi8.get(), d_sci8.get(), nullptr, nullptr, sh.out, sh.in, 0,
                            weights::QuantFormat::int8},
             &gpu.facts, &gpu.paths, 1.5e-2},
            {weights::Dense{d_wfp8.get(), d_scfp8.get(), nullptr, nullptr, sh.out, sh.in, 0,
                            weights::QuantFormat::fp8},
             &no_fp8_facts, &no_fp8_paths, 3.0e-2},
        }};

        for (const Case& cs : cases) {
            const nn::Linear lin{cs.w, nullptr, cs.facts, cs.paths, 4096, std::size_t{4} << 20};
            const nn::Linear lin_b{cs.w, reinterpret_cast<const Bf16*>(d_bias.get()), cs.facts,
                                   cs.paths, 4096, std::size_t{4} << 20};
            for (int m : {9, 16, 20, 24, 32}) {
                const auto x = rand_bf16(rng, std::size_t(m) * sh.in, 0.35);
                const auto base = rand_bf16(rng, std::size_t(m) * sh.out, 0.25);
                DeviceArray<__nv_bfloat16> d_x(x), d_y(std::size_t(m) * sh.out), d_acc(base);

                perf::state().reset_request();
                nn::Ctx mc = nn::Ctx::measure();
                lin.forward(mc, {nullptr, m, sh.in}, {nullptr, m, sh.out});
                const std::size_t expect_bytes =
                    (cs.w.format == weights::QuantFormat::fp8)
                        ? kernels::dense::fp8_a16_scratch_bytes(sh.out, sh.in, m, *cs.facts)
                        : 0;
                SEPPIA_TEST_EQ(mc.total_bytes(), expect_bytes);
                SEPPIA_TEST_CHECK(perf::state().format_warnings().empty());

                cuda::Arena scratch(std::max<std::size_t>(mc.total_bytes(), 256));
                nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);
                lin.forward(c, {d_x.get(), m, sh.in}, {d_y.get(), m, sh.out});
                gpu.sync();
                SEPPIA_TEST_CHECK(perf::state().format_warnings().find("dense_dequant_fallback") ==
                                  std::string::npos);

                const auto ref = cpu_gemm_ref(x, w_bf, m, sh.out, sh.in);
                SEPPIA_TEST_CHECK(rel_l2(d_y.download(), ref) < cs.tol);

                nn::Ctx cb = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);
                lin_b.forward(cb, {d_x.get(), m, sh.in}, {d_y.get(), m, sh.out});
                gpu.sync();
                auto ref_b = ref;
                for (int r = 0; r < m; ++r) {
                    for (int col = 0; col < sh.out; ++col) {
                        ref_b[std::size_t(r) * sh.out + col] +=
                            __bfloat162float(bias[static_cast<std::size_t>(col)]);
                    }
                }
                SEPPIA_TEST_CHECK(rel_l2(d_y.download(), ref_b) < cs.tol);

                nn::Ctx mca = nn::Ctx::measure();
                lin.add_to(mca, {nullptr, m, sh.in}, {nullptr, m, sh.out});
                cuda::Arena scratch_a(std::max<std::size_t>(mca.total_bytes(), 256));
                nn::Ctx ca = nn::Ctx::over(scratch_a.at(0), scratch_a.capacity_bytes(), gpu.stream.get(), {}, q8_ws);
                lin.add_to(ca, {d_x.get(), m, sh.in}, {d_acc.get(), m, sh.out});
                gpu.sync();
                auto ref_acc = ref;
                for (std::size_t i = 0; i < ref_acc.size(); ++i) {
                    ref_acc[i] += __bfloat162float(base[i]);
                }
                SEPPIA_TEST_CHECK(rel_l2(d_acc.download(), ref_acc) < cs.tol);
            }
        }
    }
}

void test_moe_nvfp4_fp16tc_outlier_and_batch_r32(Rng& rng, const GpuContext& gpu, weights::Q8WorkspaceView q8_ws) {
    const kernels::moe::Shape shape{
        .hidden = 256,
        .inter = 128,
        .experts = 8,
        .top_k = 2,
    };
    const std::size_t w13_bytes = std::size_t(shape.experts) * (2 * shape.inter) * (shape.hidden / 2);
    const std::size_t w13_sc_bytes =
        std::size_t(shape.experts) * (2 * shape.inter) * (shape.hidden / 16);
    const std::size_t w2_bytes = std::size_t(shape.experts) * shape.hidden * (shape.inter / 2);
    const std::size_t w2_sc_bytes = std::size_t(shape.experts) * shape.hidden * (shape.inter / 16);

    std::vector<uint8_t> w13_q(w13_bytes, uint8_t{0x77});
    std::vector<uint8_t> w13_s(w13_sc_bytes, f32_to_fp8_e4m3(1.0f));
    std::vector<float> w13_f(shape.experts, 1.0f);
    std::vector<uint8_t> w2_q(w2_bytes, uint8_t{0x22});
    std::vector<uint8_t> w2_s(w2_sc_bytes, f32_to_fp8_e4m3(0.5f));
    std::vector<float> w2_f(shape.experts, 0.01f);

    std::vector<float> router_logits_host(std::size_t(32) * shape.experts, -10.0f);
    for (int t = 0; t < 32; ++t) {
        router_logits_host[std::size_t(t) * shape.experts + (t % shape.experts)] = 2.0f;
        router_logits_host[std::size_t(t) * shape.experts + ((t + 3) % shape.experts)] = 1.5f;
    }

    DeviceArray<uint8_t> d_w13(w13_q), d_w13s(w13_s), d_w2(w2_q), d_w2s(w2_s);
    DeviceArray<float> d_w13f(w13_f), d_w2f(w2_f), d_rlog(router_logits_host);

    weights::Expert ex{};
    ex.w13 = d_w13.get();
    ex.w13_scale = d_w13s.get();
    ex.w13_factor = d_w13f.get();
    ex.w2 = d_w2.get();
    ex.w2_scale = d_w2s.get();
    ex.w2_factor = d_w2f.get();
    ex.w13_format = weights::QuantFormat::nvfp4;
    ex.w2_format = weights::QuantFormat::nvfp4;
    ex.gate_up = weights::GateUpLayout::interleaved;

    const nn::MoE moe{ex, nullptr, nullptr, &gpu.facts, &gpu.paths, shape};
    const auto wb = moe.workspace_bytes(32, 32);
    SEPPIA_TEST_CHECK(wb.scratch_bytes >= kernels::moe::nvfp4_bf16tc_scratch_bytes(32, shape));
    DeviceArray<uint8_t> d_ws(wb.scratch_bytes);
    auto d_cnt = DeviceArray<uint32_t>::zeroed(
        std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 1u));
    const kernels::moe::Workspace mws{d_ws.get(), wb.scratch_bytes, d_cnt.get(), wb.counter_bytes};

    for (int r : {1, 8, 16, 24, 32}) {
        std::vector<__nv_bfloat16> x(std::size_t(r) * shape.hidden);
        for (int i = 0; i < r * shape.hidden; ++i) {
            x[static_cast<std::size_t>(i)] =
                __float2bfloat16_rn(1.0f + 0.02f * static_cast<float>(rng.normal()));
        }
        DeviceArray<__nv_bfloat16> d_x(x), d_out(std::size_t(r) * shape.hidden);

        nn::Ctx mc = nn::Ctx::measure();
        moe.prefill(mc, nn::MoePrefillArgs{
                            .x = {nullptr, r, shape.hidden},
                            .router_logits = {nullptr, r, shape.experts},
                            .out = {nullptr, r, shape.hidden},
                            .ws = mws,
                            .score = RouterScore::softmax,
                        });
        cuda::Arena scratch(std::max<std::size_t>(mc.total_bytes(), 256));
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);
        moe.prefill(c, nn::MoePrefillArgs{
                           .x = {d_x.get(), r, shape.hidden},
                           .router_logits = {d_rlog.get(), r, shape.experts},
                           .out = {d_out.get(), r, shape.hidden},
                           .ws = mws,
                           .score = RouterScore::softmax,
                       });
        gpu.sync();

        const auto got = d_out.download();
        for (const __nv_bfloat16 v : got) {
            const float f = __bfloat162float(v);
            SEPPIA_TEST_CHECK(std::isfinite(f));
            SEPPIA_TEST_CHECK(f > 0.0f);
        }
    }
}

void test_r6b_moe_prefill_backed_measure_and_lmhead_mxfp8_fallback(const GpuContext& gpu) {
    kernels::moe::Shape shape{};
    shape.hidden = 256;
    shape.inter = 128;
    shape.experts = 8;
    shape.top_k = 2;
    weights::Expert ex{};
    ex.w13_format = weights::QuantFormat::bf16;
    ex.w2_format = weights::QuantFormat::bf16;
    ex.gate_up = weights::GateUpLayout::split;
    const nn::MoE moe{ex, nullptr, nullptr, &gpu.facts, &gpu.paths, shape};

    kernels::moe::cache::Table backed_inactive{};
    backed_inactive.slots = shape.experts;
    backed_inactive.live_slots = shape.experts;
    backed_inactive.fetch_scratch_slots = 0;
    backed_inactive.experts = shape.experts;
    backed_inactive.has_remapped = false;
    SEPPIA_TEST_CHECK(backed_inactive.is_backed() && !backed_inactive.active());

    nn::Ctx mc_none = nn::Ctx::measure();
    moe.prefill(mc_none, nn::MoePrefillArgs{
                             .x = {nullptr, 16, shape.hidden},
                             .out = {nullptr, 16, shape.hidden},
                             .score = RouterScore::softmax,
                         });
    nn::Ctx mc_backed = nn::Ctx::measure();
    moe.prefill(mc_backed, nn::MoePrefillArgs{
                               .x = {nullptr, 16, shape.hidden},
                               .out = {nullptr, 16, shape.hidden},
                               .cache = &backed_inactive,
                               .score = RouterScore::softmax,
                           });
    SEPPIA_TEST_CHECK(mc_backed.total_bytes() > mc_none.total_bytes());

    weights::Dense w_mx{};
    w_mx.rows = 1024;
    w_mx.cols = 256;
    w_mx.format = weights::QuantFormat::mxfp8;
    w_mx.swizzled_scales = reinterpret_cast<const void*>(std::uintptr_t{0x1000});
    weights::Dense w_mx_noswz = w_mx;
    w_mx_noswz.swizzled_scales = nullptr;

    nn::LmHead head_mx{w_mx, &gpu.facts, &gpu.paths};
    nn::LmHead head_fb{w_mx_noswz, &gpu.facts, &gpu.paths};
    nn::Ctx mc_mx = nn::Ctx::measure();
    head_mx.forward(mc_mx, {nullptr, 4, 256}, {nullptr, 4, 1024});
    nn::Ctx mc_fb = nn::Ctx::measure();
    head_fb.forward(mc_fb, {nullptr, 4, 256}, {nullptr, 4, 1024});
    SEPPIA_TEST_CHECK(mc_mx.total_bytes() >= mc_fb.total_bytes());
}

void test_linear_mid_m_no_bf16_dequant_dead_zone(Rng& rng, GpuContext& gpu, weights::Q8WorkspaceView q8_ws) {
    constexpr int k_n = 512;
    constexpr int k_k = 1024;
    const auto w_bf = rand_bf16(rng, std::size_t(k_n) * k_k, 0.15);
    DeviceArray<__nv_bfloat16> d_w_bf(w_bf);
    DeviceArray<uint8_t> d_w_i8(std::size_t(k_n) * k_k);
    DeviceArray<float> d_w_i8_sc(k_n);
    kernels::dense::quantize_int8_rows(d_w_bf.get(), k_n, k_k, d_w_i8.get(), d_w_i8_sc.get(),
                                       gpu.stream.get());
    gpu.sync();

    gpu::Facts sm86_facts = gpu.facts;
    sm86_facts.has_fp8 = false;
    sm86_facts.has_block_scaled_mma = false;

    weights::Dense w_i8{
        .data = d_w_i8.get(),
        .scales = d_w_i8_sc.get(),
        .rows = k_n,
        .cols = k_k,
        .format = weights::QuantFormat::int8,
    };

    for (const int m : {16, 32, 48}) {
        const auto expected = (m <= 32) ? nn::LinearPath::native_wide : nn::LinearPath::w8a8;
        SEPPIA_TEST_EQ(nn::pick_linear_path({.w = w_i8,
                                             .rows = m,
                                             .facts = gpu.facts,
                                             .paths = gpu.paths,
                                             .allow_block_scaled_lt = false}),
                       expected);
        SEPPIA_TEST_EQ(nn::pick_linear_path({.w = w_i8,
                                             .rows = m,
                                             .facts = sm86_facts,
                                             .paths = gpu.paths,
                                             .allow_block_scaled_lt = false}),
                       expected);

        const auto x = rand_bf16(rng, std::size_t(m) * k_k, 0.25);
        const auto h0 = rand_bf16(rng, std::size_t(m) * k_n, 0.25);
        DeviceArray<__nv_bfloat16> d_x(x), d_y(std::size_t(m) * k_n), d_h(h0);
        nn::Linear lin{w_i8, nullptr, &sm86_facts, &gpu.paths};
        lin.blas_workspace_bytes = std::size_t{4} << 20;

        nn::Ctx mc = nn::Ctx::measure();
        lin.forward(mc, {nullptr, m, k_k}, {nullptr, m, k_n});
        lin.add_to(mc, {nullptr, m, k_k}, {nullptr, m, k_n});
        cuda::Arena scratch(std::max<std::size_t>(mc.total_bytes(), 256));
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);
        lin.forward(c, {d_x.get(), m, k_k}, {d_y.get(), m, k_n});
        lin.add_to(c, {d_x.get(), m, k_k}, {d_h.get(), m, k_n});
        gpu.sync();

        const auto ref = cpu_gemm_ref(x, w_bf, m, k_n, k_k);
        SEPPIA_TEST_CHECK(rel_l2(d_y.download(), ref) < 3e-2);
        std::vector<double> ref_h(ref.size());
        for (std::size_t i = 0; i < ref.size(); ++i) ref_h[i] = to_f64(h0[i]) + ref[i];
        SEPPIA_TEST_CHECK(rel_l2(d_h.download(), ref_h) < 3e-2);
    }

    weights::Dense w_exl3_probe{};
    w_exl3_probe.rows = 1024;
    w_exl3_probe.cols = 1024;
    w_exl3_probe.format = weights::QuantFormat::exl3;
    w_exl3_probe.exl3_bits = 4;
    w_exl3_probe.exl3_codebook = static_cast<uint8_t>(weights::Exl3Codebook::mcg);
    w_exl3_probe.exl3_flags = weights::k_exl3_flag_strips;
    for (const int m : {16, 32, 48}) {
        SEPPIA_TEST_EQ(nn::pick_linear_path({.w = w_exl3_probe,
                                             .rows = m,
                                             .facts = gpu.facts,
                                             .paths = gpu.paths,
                                             .allow_block_scaled_lt = false}),
                       nn::LinearPath::gemv);
        SEPPIA_TEST_EQ(nn::pick_linear_path({.w = w_exl3_probe,
                                             .rows = m,
                                             .facts = sm86_facts,
                                             .paths = gpu.paths,
                                             .allow_block_scaled_lt = false}),
                       nn::LinearPath::gemv);
    }
    SEPPIA_TEST_CHECK(nn::pick_linear_path({.w = w_exl3_probe,
                                            .rows = 64,
                                            .facts = gpu.facts,
                                            .paths = gpu.paths,
                                            .allow_block_scaled_lt = false}) !=
                      nn::LinearPath::bf16_dequant);
    SEPPIA_TEST_CHECK(nn::pick_linear_path({.w = w_exl3_probe,
                                            .rows = 64,
                                            .facts = sm86_facts,
                                            .paths = gpu.paths,
                                            .allow_block_scaled_lt = false}) !=
                      nn::LinearPath::bf16_dequant);

    weights::Dense w_q4k_probe{};
    w_q4k_probe.rows = 1024;
    w_q4k_probe.cols = 1024;
    w_q4k_probe.format = weights::QuantFormat::q4_k;
    for (const int m : {16, 32, 48}) {
        SEPPIA_TEST_CHECK(nn::pick_linear_path({.w = w_q4k_probe,
                                                .rows = m,
                                                .facts = gpu.facts,
                                                .paths = gpu.paths,
                                                .allow_block_scaled_lt = false}) !=
                          nn::LinearPath::gemv);
        SEPPIA_TEST_CHECK(nn::pick_linear_path({.w = w_q4k_probe,
                                                .rows = m,
                                                .facts = sm86_facts,
                                                .paths = gpu.paths,
                                                .allow_block_scaled_lt = false}) !=
                          nn::LinearPath::gemv);
    }
}

void test_concurrent_side_stream_q8_workspace_isolation(Rng& rng, const GpuContext& gpu,
                                                        weights::Q8WorkspaceView main_q8_ws) {
    constexpr int k_hidden = 7168;
    constexpr int k_shared_inter = 1536;
    constexpr int k_experts = 256;
    constexpr int k_m = 1;
    constexpr int k_iters = 48;

    const auto x_h = rand_bf16(rng, std::size_t(k_m) * k_hidden, 0.25);
    const auto w_router_h = rand_bf16(rng, std::size_t(k_experts) * k_hidden, 0.15);
    const auto w_gate_h = rand_bf16(rng, std::size_t(k_shared_inter) * k_hidden, 0.15);
    const auto w_up_h = rand_bf16(rng, std::size_t(k_shared_inter) * k_hidden, 0.15);
    const auto w_down_h = rand_bf16(rng, std::size_t(k_hidden) * k_shared_inter, 0.15);

    DeviceArray<__nv_bfloat16> d_x(x_h);
    DeviceArray<__nv_bfloat16> d_w_router(w_router_h);
    DeviceArray<__nv_bfloat16> d_w_gate(w_gate_h);
    DeviceArray<__nv_bfloat16> d_w_up(w_up_h);
    DeviceArray<__nv_bfloat16> d_w_down(w_down_h);
    DeviceArray<__nv_bfloat16> d_router_out(std::size_t(k_m) * k_experts);
    DeviceArray<__nv_bfloat16> d_shared_out(std::size_t(k_m) * k_hidden);

    auto make_bf16_lin = [&](const __nv_bfloat16* w, int rows, int cols) {
        nn::Linear lin{};
        lin.w = weights::Dense{
            .data = w,
            .rows = rows,
            .cols = cols,
            .format = weights::QuantFormat::bf16,
        };
        lin.facts = &gpu.facts;
        lin.paths = &gpu.paths;
        lin.blas_workspace_bytes = std::size_t{4} << 20;
        return lin;
    };

    const nn::Linear router = make_bf16_lin(d_w_router.get(), k_experts, k_hidden);
    const nn::Mlp shared_mlp{
        .fc1 = make_bf16_lin(d_w_gate.get(), k_shared_inter, k_hidden),
        .up = make_bf16_lin(d_w_up.get(), k_shared_inter, k_hidden),
        .fc2 = make_bf16_lin(d_w_down.get(), k_hidden, k_shared_inter),
        .act = Activation::swiglu,
    };

    nn::Ctx mc_main = nn::Ctx::measure();
    router.forward(mc_main, {nullptr, k_m, k_hidden}, {nullptr, k_m, k_experts});
    nn::Ctx mc_side = nn::Ctx::measure();
    shared_mlp.forward(mc_side, {nullptr, k_m, k_hidden}, {nullptr, k_m, k_hidden});

    cuda::Arena main_scratch(std::max<std::size_t>(mc_main.total_bytes(), 256));
    cuda::Arena side_scratch(std::max<std::size_t>(mc_side.total_bytes(), 256));
    cuda::OwnedStream side_stream = cuda::OwnedStream::create();
    cuda::Event fork_ev = cuda::Event::create();
    cuda::Event join_ev = cuda::Event::create();
    TestQ8Workspace side_q8_ws(side_stream.get());
    gpu.sync();
    CUDA_CHECK(cudaStreamSynchronize(side_stream.get()));

    const auto ref_router = cpu_gemm_ref(x_h, w_router_h, k_m, k_experts, k_hidden);
    const auto g_ref = cpu_gemm_ref(x_h, w_gate_h, k_m, k_shared_inter, k_hidden);
    const auto u_ref = cpu_gemm_ref(x_h, w_up_h, k_m, k_shared_inter, k_hidden);
    std::vector<__nv_bfloat16> act_ref(std::size_t(k_m) * k_shared_inter);
    for (std::size_t i = 0; i < act_ref.size(); ++i) {
        act_ref[i] = __float2bfloat16_rn(static_cast<float>(silu_f64(g_ref[i]) * u_ref[i]));
    }
    const auto ref_shared = cpu_gemm_ref(act_ref, w_down_h, k_m, k_hidden, k_shared_inter);

    auto check_split_done_zero = [](weights::Q8WorkspaceView ws) {
        constexpr std::size_t k_done_elems = 1024;
        constexpr std::size_t k_done_bytes = k_done_elems * sizeof(uint32_t);
        std::vector<uint32_t> done(k_done_elems, 0xDEADBEEFu);
        const auto* dev_done =
            static_cast<const std::byte*>(ws.data) + (ws.bytes - k_done_bytes);
        CUDA_CHECK(cudaMemcpy(done.data(), dev_done, k_done_bytes, cudaMemcpyDeviceToHost));
        for (uint32_t v : done) SEPPIA_TEST_EQ(v, 0u);
    };

    for (int iter = 0; iter < k_iters; ++iter) {
        fork_ev.record(gpu.stream.get());
        CUDA_CHECK(cudaStreamWaitEvent(side_stream.get(), fork_ev.get(), 0));

        nn::Ctx side_c = nn::Ctx::over(side_scratch.at(0), side_scratch.capacity_bytes(),
                                       side_stream.get(), {}, side_q8_ws.view());
        shared_mlp.forward(side_c, {d_x.get(), k_m, k_hidden}, {d_shared_out.get(), k_m, k_hidden});
        join_ev.record(side_stream.get());

        nn::Ctx main_c = nn::Ctx::over(main_scratch.at(0), main_scratch.capacity_bytes(),
                                       gpu.stream.get(), {}, main_q8_ws);
        router.forward(main_c, {d_x.get(), k_m, k_hidden}, {d_router_out.get(), k_m, k_experts});
        CUDA_CHECK(cudaStreamWaitEvent(gpu.stream.get(), join_ev.get(), 0));
    }
    gpu.sync();
    CUDA_CHECK(cudaStreamSynchronize(side_stream.get()));

    const auto got_router = d_router_out.download();
    const auto got_shared = d_shared_out.download();
    for (const __nv_bfloat16 v : got_router) SEPPIA_TEST_CHECK(std::isfinite(__bfloat162float(v)));
    for (const __nv_bfloat16 v : got_shared) SEPPIA_TEST_CHECK(std::isfinite(__bfloat162float(v)));
    SEPPIA_TEST_CHECK(rel_l2(got_router, ref_router) < 1.5e-2);
    SEPPIA_TEST_CHECK(rel_l2(got_shared, ref_shared) < 2.0e-2);
    check_split_done_zero(main_q8_ws);
    check_split_done_zero(side_q8_ws.view());
}

void test_lm_head_measure_and_unaligned_x(Rng& rng, const GpuContext& gpu,
                                          weights::Q8WorkspaceView q8_ws) {
    constexpr int k_vocab = 512;
    constexpr int k_hidden = 512;

    const auto w_bf = rand_bf16(rng, std::size_t(k_vocab) * k_hidden, 0.25);
    DeviceArray<__nv_bfloat16> d_w_bf(w_bf);
    DeviceArray<uint8_t> d_w_fp8(std::size_t(k_vocab) * k_hidden);
    DeviceArray<float> d_s_fp8(k_vocab);
    kernels::dense::quantize_fp8_rows(d_w_bf.get(), k_vocab, k_hidden, d_w_fp8.get(),
                                      d_s_fp8.get(), gpu.stream.get());
    gpu.sync();

    gpu::Paths tc_paths = gpu.paths;
    tc_paths.dense_m1 = gpu::DenseM1Path::tensor_core;
    {
        weights::Dense w_null{};
        w_null.rows = k_vocab;
        w_null.cols = k_hidden;
        w_null.format = weights::QuantFormat::bf16;
        weights::Dense w_live = w_null;
        w_live.data = d_w_bf.get();

        for (int m : {1, 4}) {
            const auto x = rand_bf16(rng, std::size_t(m) * k_hidden, 0.35);
            DeviceArray<__nv_bfloat16> d_x(x);
            DeviceArray<float> d_logits(std::size_t(m) * k_vocab);

            const nn::LmHead head_null{w_null, &gpu.facts, &tc_paths, std::size_t{4} << 20};
            const nn::LmHead head_live{w_live, &gpu.facts, &tc_paths, std::size_t{4} << 20};
            nn::Ctx mc_null = nn::Ctx::measure();
            head_null.forward(mc_null, {nullptr, m, k_hidden}, {nullptr, m, k_vocab});
            nn::Ctx mc_live = nn::Ctx::measure();
            head_live.forward(mc_live, {nullptr, m, k_hidden}, {nullptr, m, k_vocab});
            SEPPIA_TEST_EQ(mc_null.total_bytes(), mc_live.total_bytes());

            cuda::Arena scratch(std::max<std::size_t>(mc_null.total_bytes(), 256));
            nn::Ctx c =
                nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);
            head_live.forward(c, {d_x.get(), m, k_hidden}, {d_logits.get(), m, k_vocab});
            gpu.sync();
            SEPPIA_TEST_CHECK(rel_l2(d_logits.download(), cpu_gemm_ref(x, w_bf, m, k_vocab, k_hidden)) <
                              1.5e-2);
        }
    }

    {
        constexpr int k_m = 4;
        weights::Dense w_null{};
        w_null.rows = k_vocab;
        w_null.cols = k_hidden;
        w_null.format = weights::QuantFormat::fp8;
        weights::Dense w_live = w_null;
        w_live.data = d_w_fp8.get();
        w_live.scales = d_s_fp8.get();

        const auto x = rand_bf16(rng, std::size_t(k_m) * k_hidden, 0.35);
        DeviceArray<__nv_bfloat16> d_x(x);
        DeviceArray<float> d_logits(std::size_t(k_m) * k_vocab);

        const nn::LmHead head_null{w_null, &gpu.facts, &gpu.paths, std::size_t{4} << 20};
        const nn::LmHead head_live{w_live, &gpu.facts, &gpu.paths, std::size_t{4} << 20};
        nn::Ctx mc_null = nn::Ctx::measure();
        head_null.forward(mc_null, {nullptr, k_m, k_hidden}, {nullptr, k_m, k_vocab});
        nn::Ctx mc_live = nn::Ctx::measure();
        head_live.forward(mc_live, {nullptr, k_m, k_hidden}, {nullptr, k_m, k_vocab});
        SEPPIA_TEST_EQ(mc_null.total_bytes(), mc_live.total_bytes());

        cuda::Arena scratch(std::max<std::size_t>(mc_null.total_bytes(), 256));
        nn::Ctx c =
            nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);
        head_live.forward(c, {d_x.get(), k_m, k_hidden}, {d_logits.get(), k_m, k_vocab});
        gpu.sync();
        SEPPIA_TEST_CHECK(rel_l2(d_logits.download(), cpu_gemm_ref(x, w_bf, k_m, k_vocab, k_hidden)) <
                          3.5e-2);
    }

    {
        constexpr int k_m = 12;
        std::vector<uint8_t> w_q(std::size_t(k_vocab) * (k_hidden / 2), uint8_t{0x22});
        std::vector<uint8_t> w_s(std::size_t(k_vocab) * (k_hidden / 16), f32_to_fp8_e4m3(0.5f));
        std::vector<__nv_bfloat16> w_ref(std::size_t(k_vocab) * k_hidden,
                                         __float2bfloat16_rn(0.5f));
        DeviceArray<uint8_t> d_wq(w_q);
        DeviceArray<uint8_t> d_ws(w_s);

        weights::Dense w_nv{};
        w_nv.data = d_wq.get();
        w_nv.scales = d_ws.get();
        w_nv.rows = k_vocab;
        w_nv.cols = k_hidden;
        w_nv.format = weights::QuantFormat::nvfp4;
        w_nv.global_scale = 1.0f;

        const nn::HeadPath hp_unaligned = nn::pick_head_path({
            .w = w_nv,
            .rows = k_m,
            .facts = gpu.facts,
            .paths = gpu.paths,
            .allow_mxfp8_lt = false,
            .x_aligned16 = false,
        });
        SEPPIA_TEST_CHECK(hp_unaligned != nn::HeadPath::mx_mma &&
                          hp_unaligned != nn::HeadPath::mx_mma_strip);

        const auto x_raw = rand_bf16(rng, std::size_t(k_m) * k_hidden + 1, 0.35);
        std::vector<__nv_bfloat16> x_shifted(x_raw.begin() + 1, x_raw.end());
        DeviceArray<__nv_bfloat16> d_x_raw(x_raw);
        const __nv_bfloat16* x_unaligned = d_x_raw.get() + 1;
        SEPPIA_TEST_CHECK((reinterpret_cast<std::uintptr_t>(x_unaligned) & 15u) != 0u);
        DeviceArray<float> d_logits(std::size_t(k_m) * k_vocab);

        const nn::LmHead head_nv{w_nv, &gpu.facts, &gpu.paths, std::size_t{4} << 20};
        nn::Ctx mc = nn::Ctx::measure();
        head_nv.forward(mc, {x_unaligned, k_m, k_hidden}, {nullptr, k_m, k_vocab});
        cuda::Arena scratch(std::max<std::size_t>(mc.total_bytes(), 256));
        nn::Ctx c =
            nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);
        head_nv.forward(c, {x_unaligned, k_m, k_hidden}, {d_logits.get(), k_m, k_vocab});
        gpu.sync();
        SEPPIA_TEST_CHECK(
            rel_l2(d_logits.download(), cpu_gemm_ref(x_shifted, w_ref, k_m, k_vocab, k_hidden)) <
            1.5e-2);
    }
}

void test_fp8_linear_small_m_row_parity(Rng& rng, const GpuContext& gpu,
                                       weights::Q8WorkspaceView q8_ws) {
    if (!gpu.facts.has_fp8) return;
    constexpr int k_max_m = 17;
    constexpr int k_n = 256;
    constexpr int k_k = 512;

    const auto w = rand_bf16(rng, std::size_t(k_n) * k_k, 0.2);
    const auto x_all = rand_bf16(rng, std::size_t(k_max_m) * k_k, 0.25);
    const auto h0_all = rand_bf16(rng, std::size_t(k_max_m) * k_n, 0.2);
    DeviceArray<__nv_bfloat16> d_w_bf16(w), d_x_all(x_all);
    DeviceArray<uint8_t> d_w_fp8(std::size_t(k_n) * k_k);
    DeviceArray<float> d_w_scales(k_n);
    kernels::dense::quantize_fp8_rows(d_w_bf16.get(), k_n, k_k, d_w_fp8.get(), d_w_scales.get(),
                                      gpu.stream.get());
    gpu.sync();

    nn::Linear lin{};
    lin.w = {.data = d_w_fp8.get(),
             .scales = d_w_scales.get(),
             .rows = k_n,
             .cols = k_k,
             .format = weights::QuantFormat::fp8};
    lin.facts = &gpu.facts;
    lin.paths = &gpu.paths;
    lin.blas_workspace_bytes = std::size_t{4} << 20;

    std::vector<std::vector<double>> m1_rows(k_max_m);
    {
        nn::Ctx mc = nn::Ctx::measure();
        lin.forward(mc, {nullptr, 1, k_k}, {nullptr, 1, k_n});
        cuda::Arena scratch(std::max<std::size_t>(mc.total_bytes(), 256));
        DeviceArray<__nv_bfloat16> d_y1(k_n);
        for (int r = 0; r < k_max_m; ++r) {
            nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {},
                                      q8_ws);
            lin.forward(c, {d_x_all.get() + std::size_t(r) * k_k, 1, k_k}, {d_y1.get(), 1, k_n});
            gpu.sync();
            const auto row = d_y1.download();
            m1_rows[std::size_t(r)].resize(k_n);
            for (int col = 0; col < k_n; ++col) {
                m1_rows[std::size_t(r)][std::size_t(col)] = to_f64(row[std::size_t(col)]);
            }
        }
    }

    const auto cpu_ref = cpu_gemm_ref(x_all, w, k_max_m, k_n, k_k);

    for (const int m : {1, 2, 3, 4, 8, 16, 17}) {
        const std::size_t out_n = std::size_t(m) * k_n;
        std::vector<__nv_bfloat16> h0(h0_all.begin(),
                                      h0_all.begin() + static_cast<std::ptrdiff_t>(out_n));
        DeviceArray<__nv_bfloat16> d_y1(out_n), d_y2(out_n), d_h(h0);

        nn::Ctx mc = nn::Ctx::measure();
        lin.forward(mc, {nullptr, m, k_k}, {nullptr, m, k_n});
        lin.add_to(mc, {nullptr, m, k_k}, {nullptr, m, k_n});
        cuda::Arena scratch(std::max<std::size_t>(mc.total_bytes(), 256));

        {
            nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {},
                                      q8_ws);
            lin.forward(c, {d_x_all.get(), m, k_k}, {d_y1.get(), m, k_n});
        }
        {
            nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {},
                                      q8_ws);
            lin.forward(c, {d_x_all.get(), m, k_k}, {d_y2.get(), m, k_n});
        }
        {
            nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {},
                                      q8_ws);
            lin.add_to(c, {d_x_all.get(), m, k_k}, {d_h.get(), m, k_n});
        }
        gpu.sync();

        const auto y1 = d_y1.download();
        const auto y2 = d_y2.download();
        const auto yh = d_h.download();
        SEPPIA_TEST_EQ(std::memcmp(y1.data(), y2.data(), out_n * sizeof(__nv_bfloat16)), 0);

        std::vector<double> ref_slice(cpu_ref.begin(),
                                      cpu_ref.begin() + static_cast<std::ptrdiff_t>(out_n));
        SEPPIA_TEST_CHECK(rel_l2(y1, ref_slice) < 6e-2);

        std::vector<double> ref_h(out_n);
        for (int r = 0; r < m; ++r) {
            const std::size_t off = std::size_t(r) * k_n;
            std::vector<__nv_bfloat16> got_row(y1.begin() + static_cast<std::ptrdiff_t>(off),
                                               y1.begin() + static_cast<std::ptrdiff_t>(off + k_n));
            SEPPIA_TEST_CHECK(rel_l2(got_row, m1_rows[std::size_t(r)]) < 5e-2);
            for (int col = 0; col < k_n; ++col) {
                ref_h[off + std::size_t(col)] =
                    to_f64(h0[off + std::size_t(col)]) + m1_rows[std::size_t(r)][std::size_t(col)];
            }
        }
        SEPPIA_TEST_CHECK(rel_l2(yh, ref_h) < 5e-2);
    }
}

void test_linear_honest_measure_nvfp4_no_block_scaled_mma(Rng& rng, const GpuContext& gpu,
                                                          weights::Q8WorkspaceView q8_ws) {
    constexpr int k_rows = 256;
    constexpr int k_cols = 512;
    constexpr int k_m = 64;
    const auto x = rand_bf16(rng, std::size_t(k_m) * k_cols, 0.35);
    std::vector<uint8_t> q_h(std::size_t(k_rows) * (k_cols / 2), 0x22u);
    std::vector<uint8_t> sc_h(std::size_t(k_rows) * (k_cols / 16), 0x38u);
    DeviceArray<__nv_bfloat16> d_x(x);
    DeviceArray<uint8_t> d_q(q_h), d_sc(sc_h);
    DeviceArray<__nv_bfloat16> d_y(std::size_t(k_m) * k_rows);

    gpu::Facts no_blk_facts = gpu.facts;
    no_blk_facts.has_block_scaled_mma = false;

    nn::Linear lin{};
    lin.w = {
        .data = d_q.get(),
        .scales = d_sc.get(),
        .rows = k_rows,
        .cols = k_cols,
        .format = weights::QuantFormat::nvfp4,
        .global_scale = 1.0f,
        .swizzled_scales = d_sc.get(),
    };
    lin.facts = &no_blk_facts;
    lin.paths = &gpu.paths;
    lin.blas_workspace_bytes = std::size_t{4} << 20;

    nn::Ctx mc = nn::Ctx::measure();
    lin.forward(mc, {nullptr, k_m, k_cols}, {nullptr, k_m, k_rows});
    SEPPIA_TEST_CHECK(mc.total_bytes() > 0u);
    cuda::Arena scratch(std::max<std::size_t>(mc.total_bytes(), 256));
    nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {}, q8_ws);
    lin.forward(c, {d_x.get(), k_m, k_cols}, {d_y.get(), k_m, k_rows});
    gpu.sync();
    const auto y_out = d_y.download();
    for (const __nv_bfloat16 v : y_out) {
        SEPPIA_TEST_CHECK(std::isfinite(static_cast<float>(v)));
    }
}

void test_lm_head_topk_all_modes_and_prob_out(Rng& rng, const GpuContext& gpu,
                                              weights::Q8WorkspaceView q8_ws) {
    constexpr int k_m = 4;
    constexpr int k_vocab = 512;
    constexpr int k_hidden = 2048;
    constexpr int k_topk = 8;

    const auto x_h = rand_bf16(rng, std::size_t(k_m) * k_hidden, 0.35);
    const auto w_h = rand_bf16(rng, std::size_t(k_vocab) * k_hidden, 0.35);
    DeviceArray<__nv_bfloat16> d_x(x_h);
    DeviceArray<__nv_bfloat16> d_w(w_h);
    const weights::Dense w_bf16{d_w.get(), nullptr, nullptr, nullptr, k_vocab, k_hidden, 0,
                                weights::QuantFormat::bf16};

    auto oracle_topk = [](const std::vector<double>& logits, int m, int vocab, int limit, int k,
                          float mult, float cap, const std::vector<int32_t>* row_map,
                          std::vector<int32_t>& out_ids, std::vector<double>& out_vals,
                          std::vector<double>* out_prob0 = nullptr) {
        out_ids.resize(std::size_t(m) * k);
        out_vals.resize(std::size_t(m) * k);
        if (out_prob0 != nullptr) out_prob0->resize(static_cast<std::size_t>(m));
        const int eff = std::min(vocab, limit);
        for (int r = 0; r < m; ++r) {
            std::vector<std::pair<double, int32_t>> scored;
            scored.reserve(static_cast<std::size_t>(eff));
            for (int v = 0; v < eff; ++v) {
                const int32_t mapped =
                    row_map != nullptr ? (*row_map)[static_cast<std::size_t>(v)] : v;
                double val = logits[std::size_t(r) * vocab + static_cast<std::size_t>(mapped)] *
                             mult;
                if (cap > 0.0f) val = static_cast<double>(cap) * std::tanh(val / cap);
                scored.emplace_back(val, mapped);
            }
            std::partial_sort(scored.begin(), scored.begin() + k, scored.end(),
                              [](const auto& a, const auto& b) {
                                  return a.first != b.first ? a.first > b.first : a.second < b.second;
                              });
            for (int j = 0; j < k; ++j) {
                out_ids[std::size_t(r) * k + std::size_t(j)] = scored[static_cast<std::size_t>(j)].second;
                out_vals[std::size_t(r) * k + std::size_t(j)] = scored[static_cast<std::size_t>(j)].first;
            }
            if (out_prob0 != nullptr) {
                const double mx = scored[0].first;
                double z = 0.0;
                for (const auto& s : scored) z += std::exp(s.first - mx);
                (*out_prob0)[static_cast<std::size_t>(r)] = 1.0 / z;
            }
        }
    };

    auto run_measured_topk = [&](const nn::LmHead& head, const nn::HeadTopkArgs& args) {
        nn::Ctx mc = nn::Ctx::measure();
        head.topk(mc, {d_x.get(), k_m, k_hidden}, args);
        const std::size_t need = std::max<std::size_t>(mc.total_bytes(), 256u);
        cuda::Arena arena(need);
        nn::Ctx c = nn::Ctx::over(arena.at(0), arena.capacity_bytes(), gpu.stream.get(), {}, q8_ws);
        head.topk(c, {d_x.get(), k_m, k_hidden}, args);
        SEPPIA_TEST_CHECK(c.total_bytes() <= need);
        gpu.sync();
    };

    DeviceArray<int32_t> d_ids(std::size_t(k_m) * k_topk);
    DeviceArray<float> d_vals(std::size_t(k_m) * k_topk);
    DeviceArray<float> d_prob(k_m);

    const std::vector<double> ref_bf16 = cpu_gemm_ref(x_h, w_h, k_m, k_vocab, k_hidden);
    std::vector<int32_t> h_row_map(k_vocab);
    for (int i = 0; i < k_vocab; ++i) h_row_map[static_cast<std::size_t>(i)] = (i * 13 + 7) % k_vocab;
    DeviceArray<int32_t> d_row_map(h_row_map);

    {
        const nn::LmHead head{w_bf16, &gpu.facts, &gpu.paths, std::size_t{4} << 20, 0.85f, 25.0f,
                              k_vocab};
        const nn::HeadTopkArgs args{
            .mode = nn::FastHeadMode::gemv_topk,
            .top_k = k_topk,
            .ids_out = d_ids.get(),
            .vals_out = d_vals.get(),
            .row_map = d_row_map.get(),
            .mask_limit = 400,
        };
        run_measured_topk(head, args);
        std::vector<int32_t> want_ids;
        std::vector<double> want_vals;
        oracle_topk(ref_bf16, k_m, k_vocab, 400, k_topk, 0.85f, 25.0f, &h_row_map, want_ids,
                    want_vals);
        const auto got_ids = d_ids.download();
        const auto got_vals = d_vals.download();
        for (int r = 0; r < k_m; ++r) {
            SEPPIA_TEST_EQ(got_ids[std::size_t(r) * k_topk], want_ids[std::size_t(r) * k_topk]);
            SEPPIA_TEST_NEAR(got_vals[std::size_t(r) * k_topk], want_vals[std::size_t(r) * k_topk],
                             2e-2);
        }
    }

    {
        nn::PrunedHead ph;
        SEPPIA_TEST_CHECK(ph.try_init(true, w_bf16, k_vocab, gpu.facts, gpu.stream.get()));
        const auto ph_handle = ph.handle();

        const nn::LmHead head_arg{w_bf16, &gpu.facts, &gpu.paths, std::size_t{4} << 20, 1.0f, 30.0f,
                                  k_vocab};
        run_measured_topk(head_arg, nn::HeadTopkArgs{
                                        .mode = nn::FastHeadMode::pruned_argmax,
                                        .top_k = 1,
                                        .ids_out = d_ids.get(),
                                        .pruned = &ph_handle,
                                        .mask_limit = 384,
                                        .prob_out = d_prob.get(),
                                    });
        std::vector<int32_t> want_ids;
        std::vector<double> want_vals;
        std::vector<double> want_prob;
        oracle_topk(ref_bf16, k_m, k_vocab, 384, 1, 1.0f, 30.0f, nullptr, want_ids, want_vals,
                    &want_prob);
        const auto got_arg = d_ids.download();
        const auto got_prob = d_prob.download();
        for (int r = 0; r < k_m; ++r) {
            SEPPIA_TEST_EQ(got_arg[static_cast<std::size_t>(r)], want_ids[static_cast<std::size_t>(r)]);
            SEPPIA_TEST_NEAR(got_prob[static_cast<std::size_t>(r)],
                             want_prob[static_cast<std::size_t>(r)], 5e-2);
        }

        const nn::LmHead head_tk{w_bf16, &gpu.facts, &gpu.paths, std::size_t{4} << 20, 1.0f, 20.0f,
                                 k_vocab};
        run_measured_topk(head_tk, nn::HeadTopkArgs{
                                       .mode = nn::FastHeadMode::pruned_topk,
                                       .top_k = k_topk,
                                       .ids_out = d_ids.get(),
                                       .vals_out = d_vals.get(),
                                       .pruned = &ph_handle,
                                   });
        oracle_topk(ref_bf16, k_m, k_vocab, k_vocab, k_topk, 1.0f, 20.0f, nullptr, want_ids,
                    want_vals);
        const auto got_tk_ids = d_ids.download();
        const auto got_tk_vals = d_vals.download();
        for (int r = 0; r < k_m; ++r) {
            SEPPIA_TEST_EQ(got_tk_ids[std::size_t(r) * k_topk], want_ids[std::size_t(r) * k_topk]);
            SEPPIA_TEST_NEAR(got_tk_vals[std::size_t(r) * k_topk],
                             want_vals[std::size_t(r) * k_topk], 2e-2);
        }
    }

    {
        const int nchunks = k_hidden / 256;
        std::vector<uint8_t> raw_q6(
            std::size_t(k_vocab) * static_cast<std::size_t>(nchunks) * sizeof(kernels::BlockQ6_K));
        for (int r = 0; r < k_vocab; ++r) {
            uint8_t* rp = raw_q6.data() +
                          std::size_t(r) * static_cast<std::size_t>(nchunks) *
                              sizeof(kernels::BlockQ6_K);
            for (int b = 0; b < nchunks; ++b) {
                kernels::BlockQ6_K blk{};
                blk.d = f32_to_f16(static_cast<float>(0.002 * rng.uniform(0.5, 1.5)));
                for (uint8_t& v : blk.ql) v = static_cast<uint8_t>(rng.next() & 0xFFu);
                for (uint8_t& v : blk.qh) v = static_cast<uint8_t>(rng.next() & 0xFFu);
                for (int8_t& s : blk.scales) {
                    s = static_cast<int8_t>(static_cast<int>(rng.next() % 127) - 63);
                }
                std::memcpy(rp + std::size_t(b) * sizeof(kernels::BlockQ6_K), &blk, sizeof(blk));
            }
        }
        DeviceArray<uint8_t> d_q6(raw_q6);
        const weights::Dense w_q6{d_q6.get(), nullptr, nullptr, nullptr, k_vocab, k_hidden, 0,
                                  weights::QuantFormat::q6_k};
        DeviceArray<__nv_bfloat16> d_q6_deq(std::size_t(k_vocab) * k_hidden);
        kernels::dense::dequant_rows(w_q6, d_q6_deq.get(), gpu.stream.get());
        gpu.sync();
        const auto ref_q6 = cpu_gemm_ref(x_h, d_q6_deq.download(), k_m, k_vocab, k_hidden);

        const nn::LmHead head_q6{w_q6, &gpu.facts, &gpu.paths, std::size_t{4} << 20, 1.0f, 30.0f,
                                 k_vocab};
        run_measured_topk(head_q6, nn::HeadTopkArgs{
                                       .mode = nn::FastHeadMode::q6k_topk,
                                       .top_k = k_topk,
                                       .ids_out = d_ids.get(),
                                       .vals_out = d_vals.get(),
                                       .mask_limit = 448,
                                   });
        std::vector<int32_t> want_ids;
        std::vector<double> want_vals;
        oracle_topk(ref_q6, k_m, k_vocab, 448, k_topk, 1.0f, 30.0f, nullptr, want_ids, want_vals);
        const auto got_q6_ids = d_ids.download();
        const auto got_q6_vals = d_vals.download();
        for (int r = 0; r < k_m; ++r) {
            SEPPIA_TEST_EQ(got_q6_ids[std::size_t(r) * k_topk], want_ids[std::size_t(r) * k_topk]);
            SEPPIA_TEST_NEAR(got_q6_vals[std::size_t(r) * k_topk],
                             want_vals[std::size_t(r) * k_topk], 5e-2);
        }

        const std::size_t s8_bytes =
            kernels::dense::s8tc_matrix_bytes(weights::QuantFormat::q6_k, k_vocab, k_hidden);
        SEPPIA_TEST_CHECK(s8_bytes > 0);
        DeviceArray<uint8_t> d_s8(s8_bytes);
        kernels::dense::repack_to_s8tc(w_q6.data, weights::QuantFormat::q6_k, k_vocab, k_hidden,
                                       d_s8.get(), gpu.stream.get());
        gpu.sync();
        weights::Dense w_s8 = w_q6;
        w_s8.data = d_s8.get();
        w_s8.layout = weights::DenseLayout::s8tc_16x32;
        SEPPIA_TEST_CHECK(kernels::dense::supports_s8tc_q6k_topk(w_s8, k_m, k_topk));
        const nn::LmHead head_s8{w_s8, &gpu.facts, &gpu.paths, std::size_t{4} << 20, 1.0f, 30.0f,
                                 k_vocab};
        run_measured_topk(head_s8, nn::HeadTopkArgs{
                                       .mode = nn::FastHeadMode::s8tc_q6k_topk,
                                       .top_k = k_topk,
                                       .ids_out = d_ids.get(),
                                       .vals_out = d_vals.get(),
                                       .mask_limit = 448,
                                   });
        const auto got_s8_ids = d_ids.download();
        const auto got_s8_vals = d_vals.download();
        for (int r = 0; r < k_m; ++r) {
            SEPPIA_TEST_EQ(got_s8_ids[std::size_t(r) * k_topk], want_ids[std::size_t(r) * k_topk]);
            SEPPIA_TEST_NEAR(got_s8_vals[std::size_t(r) * k_topk],
                             want_vals[std::size_t(r) * k_topk], 8e-2);
        }
    }

    {
        constexpr int k_bits = 4;
        const std::size_t words =
            std::size_t(k_hidden / 16) * std::size_t(k_vocab / 16) * std::size_t(8 * k_bits);
        std::vector<uint32_t> h_tr(words);
        for (uint32_t& u : h_tr) u = static_cast<uint32_t>(rng.next());
        std::vector<uint16_t> h_suh(k_hidden), h_svh(k_vocab);
        for (uint16_t& u : h_suh) u = f32_to_f16(static_cast<float>(0.25 * rng.uniform(-1.0, 1.0)));
        for (uint16_t& u : h_svh) u = f32_to_f16(static_cast<float>(0.25 * rng.uniform(-1.0, 1.0)));
        DeviceArray<uint32_t> d_tr(h_tr), d_strip(words);
        DeviceArray<uint16_t> d_suh(h_suh), d_svh(h_svh);
        kernels::dense::exl3_repack_strips(d_tr.get(), d_strip.get(), k_vocab, k_hidden, k_bits,
                                           gpu.stream.get());
        weights::Dense w_exl3{d_strip.get(), d_suh.get(), d_svh.get(), nullptr, k_vocab, k_hidden,
                              128, weights::QuantFormat::exl3, static_cast<uint8_t>(k_bits),
                              static_cast<uint8_t>(weights::Exl3Codebook::mcg),
                              weights::k_exl3_flag_strips};
        DeviceArray<__nv_bfloat16> d_ex_deq(std::size_t(k_vocab) * k_hidden);
        kernels::dense::exl3_dequant_rows_bf16(w_exl3, d_ex_deq.get(), gpu.stream.get());
        gpu.sync();
        const auto ref_ex = cpu_gemm_ref(x_h, d_ex_deq.download(), k_m, k_vocab, k_hidden);

        const nn::LmHead head_ex{w_exl3, &gpu.facts, &gpu.paths, std::size_t{4} << 20, 1.0f, 30.0f,
                                 k_vocab};
        run_measured_topk(head_ex, nn::HeadTopkArgs{
                                       .mode = nn::FastHeadMode::exl3_gemv_topk,
                                       .top_k = k_topk,
                                       .ids_out = d_ids.get(),
                                       .vals_out = d_vals.get(),
                                       .mask_limit = 448,
                                   });
        std::vector<int32_t> want_ids;
        std::vector<double> want_vals;
        oracle_topk(ref_ex, k_m, k_vocab, 448, k_topk, 1.0f, 30.0f, nullptr, want_ids, want_vals);
        const auto got_ex_ids = d_ids.download();
        const auto got_ex_vals = d_vals.download();
        for (int r = 0; r < k_m; ++r) {
            SEPPIA_TEST_EQ(got_ex_ids[std::size_t(r) * k_topk], want_ids[std::size_t(r) * k_topk]);
            SEPPIA_TEST_NEAR(got_ex_vals[std::size_t(r) * k_topk],
                             want_vals[std::size_t(r) * k_topk], 5e-2);
        }
    }
}

}

int main() {
    if (!require_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("nn_primitives", [] {
        Rng rng{20261204};
        GpuContext gpu;
        TestQ8Workspace q8_ws(gpu.stream.get());
        test_rms_and_layer_norm(rng, gpu, q8_ws.view());
        test_add_inplace_and_activations(rng, gpu, q8_ws.view());
        test_linear(rng, gpu, q8_ws.view());
        test_fp8_linear_small_m_row_parity(rng, gpu, q8_ws.view());
        test_dense_quant_and_scale_prefill_shapes(rng, gpu);
        test_bf16_gemm_odd_m_shapes(rng, gpu);
        test_large_int8_linear(rng, gpu, q8_ws.view());
        test_linear_and_mlp_mx_paths(rng, gpu, q8_ws.view());
        test_lm_head_wide_no_dequant_fallback(rng, gpu, q8_ws.view());
        test_native_wide_linear(rng, gpu, q8_ws.view());
        test_moe_nvfp4_fp16tc_outlier_and_batch_r32(rng, gpu, q8_ws.view());
        test_r6b_moe_prefill_backed_measure_and_lmhead_mxfp8_fallback(gpu);
        test_mlp(rng, gpu, q8_ws.view());
        test_nemochonk_squared_relu_tanh_and_nongated_moe(rng, gpu, q8_ws.view());
        test_embedding(rng, gpu, q8_ws.view());
        test_ctx_and_graph_cache(rng, gpu, q8_ws.view());
        test_linear_dense_epilogue(rng, gpu, q8_ws.view());
        test_linear_mid_m_no_bf16_dequant_dead_zone(rng, gpu, q8_ws.view());
        test_concurrent_side_stream_q8_workspace_isolation(rng, gpu, q8_ws.view());
        test_lm_head_measure_and_unaligned_x(rng, gpu, q8_ws.view());
        test_linear_honest_measure_nvfp4_no_block_scaled_mma(rng, gpu, q8_ws.view());
        test_lm_head_topk_all_modes_and_prob_out(rng, gpu, q8_ws.view());
    });
}
