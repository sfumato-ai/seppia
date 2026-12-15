#include "core/arena.h"
#include "core/memory.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "l0_common.h"
#include "models/common/graph.h"
#include "nn/ctx.h"
#include "nn/embedding.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/norm.h"
#include "nn/tensor.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

void test_rms_and_layer_norm(Rng& rng, const GpuContext& gpu) {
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
    nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());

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

    run_rms(nn::RmsNorm<__nv_bfloat16, __nv_bfloat16>{d_w_bf.get(), k_eps}, d_x_bf, x_bf, &w_bf, 3e-2);
    run_rms(nn::RmsNorm<__nv_bfloat16, float>{d_w_f32.get(), k_eps}, d_x_bf, x_bf, &w_f32, 3e-2);
    run_rms(nn::RmsNorm<__nv_bfloat16, __nv_bfloat16>{nullptr, k_eps}, d_x_bf, x_bf,
            static_cast<const std::vector<__nv_bfloat16>*>(nullptr), 3e-2);
    run_rms(nn::RmsNorm<__half, __half>{d_w_f16.get(), k_eps}, d_x_f16, x_f16, &w_f16, 1e-2);
    run_rms(nn::RmsNorm<__half, float>{d_w_f32.get(), k_eps}, d_x_f16, x_f16, &w_f32, 1e-2);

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

    run_ln(nn::LayerNorm<__nv_bfloat16, __nv_bfloat16>{d_w_bf.get(), d_b_bf.get(), k_eps}, d_x_bf,
           x_bf, &w_bf, &b_bf, 4e-2);
    run_ln(nn::LayerNorm<__nv_bfloat16, float>{d_w_f32.get(), d_b_f32.get(), k_eps}, d_x_bf, x_bf,
           &w_f32, &b_f32, 4e-2);
    run_ln(nn::LayerNorm<__half, __half>{d_w_f16.get(), d_b_f16.get(), k_eps}, d_x_f16, x_f16, &w_f16,
           &b_f16, 1e-2);
    run_ln(nn::LayerNorm<float, __nv_bfloat16>{d_w_bf.get(), d_b_bf.get(), k_eps}, d_x_f32, x_f32,
           &w_bf, &b_bf, 2e-5);
    run_ln(nn::LayerNorm<float, float>{d_w_f32.get(), d_b_f32.get(), k_eps}, d_x_f32, x_f32, &w_f32,
           &b_f32, 2e-5);
}

void test_add_inplace_and_activations(Rng& rng, const GpuContext& gpu) {
    for (const int count : {512, 513}) {
        const auto a = rand_bf16(rng, count);
        const auto b = rand_bf16(rng, count);
        DeviceArray<__nv_bfloat16> d_a(a), d_b(b);
        cuda::Arena scratch(4096);
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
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

void test_linear(Rng& rng, const GpuContext& gpu) {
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
        lin.w = {.data = d_w.get(), .rows = k_n, .cols = k_k, .format = weights::DenseFormat::bf16};
        lin.bias = d_bias.get();
        lin.facts = &gpu.facts;
        lin.paths = &gpu.paths;
        lin.blas_workspace_bytes = std::size_t{4} << 20;

        nn::Ctx mc = nn::Ctx::measure();
        lin.forward(mc, {nullptr, k_m, k_k}, {nullptr, k_m, k_n});
        lin.add_to(mc, {nullptr, k_m, k_k}, {nullptr, k_m, k_n});
        cuda::Arena scratch(mc.total_bytes());
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());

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
        lin.w = {.data = d_w.get(), .rows = k_n, .cols = k_k, .format = weights::DenseFormat::bf16};
        lin.facts = &gpu.facts;
        lin.paths = &gpu.paths;

        nn::Ctx mc = nn::Ctx::measure();
        lin.forward(mc, {nullptr, k_m, k_k}, {nullptr, k_m, k_n});
        lin.add_to(mc, {nullptr, k_m, k_k}, {nullptr, k_m, k_n});
        SEPPIA_TEST_CHECK(mc.total_bytes() < (std::size_t{1} << 20));
        cuda::Arena scratch(mc.total_bytes());
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());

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
        lin.w = {.data = d_w.get(), .rows = k_n, .cols = k_k, .format = weights::DenseFormat::bf16};
        lin.facts = &gpu.facts;
        lin.paths = &gpu.paths;
        lin.blas_workspace_bytes = std::size_t{4} << 20;

        nn::Ctx mc = nn::Ctx::measure();
        lin.forward(mc, {nullptr, k_m, k_k}, {nullptr, k_m, k_n});
        lin.add_to(mc, {nullptr, k_m, k_k}, {nullptr, k_m, k_n});
        cuda::Arena scratch(mc.total_bytes());
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());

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
                 .format = weights::DenseFormat::fp8};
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
            cuda::Arena scratch(mc.total_bytes());
            nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());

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
                       .format = weights::DenseFormat::fp8};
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
                cuda::Arena scratch(mc.total_bytes());
                nn::Ctx c =
                    nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());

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
                       .format = weights::DenseFormat::fp8};
            lin_b.facts = &gpu.facts;
            lin_b.paths = &gpu.paths;
            lin_b.blas_workspace_bytes = std::size_t{4} << 20;

            nn::Ctx mc = nn::Ctx::measure();
            lin_b.forward(mc, {nullptr, k_bm, k_bk}, {nullptr, k_bm, k_bn});
            cuda::Arena scratch(mc.total_bytes());
            nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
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
                        .format = weights::DenseFormat::int8};
            lin_i8.bias = d_bias.get();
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
                    nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());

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

void test_mlp(Rng& rng, const GpuContext& gpu) {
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
        l.w = {.data = w_ptr, .rows = out_f, .cols = in_f, .format = weights::DenseFormat::bf16};
        l.facts = &gpu.facts;
        l.paths = &gpu.paths;
        l.blas_workspace_bytes = std::size_t{4} << 20;
        return l;
    };

    const nn::Mlp fused_swiglu{
          .fc1 = make_lin(d_w_fused.get(), 2 * k_hid, k_in),
          .fc2 = make_lin(d_w_down.get(), k_out, k_hid),
          .act = nn::Activation::swiglu,
    };
    const nn::Mlp split_swiglu{
          .fc1 = make_lin(d_w_gate.get(), k_hid, k_in),
          .up = make_lin(d_w_up.get(), k_hid, k_in),
          .fc2 = make_lin(d_w_down.get(), k_out, k_hid),
          .act = nn::Activation::swiglu,
    };
    const nn::Mlp gelu_mlp{
          .fc1 = make_lin(d_w_gate.get(), k_hid, k_in),
          .fc2 = make_lin(d_w_down.get(), k_out, k_hid),
          .act = nn::Activation::gelu_tanh,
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
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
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
}

void test_embedding(Rng& rng, const GpuContext& gpu) {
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
    nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());

    nn::Embedding emb_dev{};
    emb_dev.table = {.data = d_table.get(), .rows = k_vocab, .cols = k_dim,
                       .format = weights::DenseFormat::bf16};
    emb_dev.forward(c, d_ids.get(), tokens, {d_out_dev.get(), tokens, k_dim});

    nn::Embedding emb_host{};
    emb_host.table = {.data = table.data(), .rows = k_vocab, .cols = k_dim,
                        .format = weights::DenseFormat::bf16};
    emb_host.norm_w = d_norm_w.get();
    emb_host.forward_host(c, ids, {d_out_host.get(), tokens, k_dim});
    gpu.sync();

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

void test_ctx_and_graph_cache(Rng& rng, const GpuContext& gpu) {
    constexpr int k_rows = 32;
    constexpr int k_cols = 256;
    constexpr float k_eps = 1e-5f;

    const auto h_init = rand_bf16(rng, std::size_t(k_rows) * k_cols, 0.7);
    const auto w1 = rand_bf16(rng, k_cols, 0.9);
    const auto w2 = rand_bf16(rng, k_cols, 0.9);
    const auto b2 = rand_bf16(rng, k_cols, 0.1);

    DeviceArray<__nv_bfloat16> d_w1(w1), d_w2(w2), d_b2(b2);
    const nn::RmsNorm<__nv_bfloat16> rms{d_w1.get(), k_eps};
    const nn::LayerNorm<__nv_bfloat16> ln{d_w2.get(), d_b2.get(), k_eps};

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
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
        run_body(c, d_eager.get());
    }
    gpu.sync();
    const auto eager_out = d_eager.download();

    model::GraphCache<int, int, 2> cache;
    const auto r1 = model::capture_or_replay(
        cache, 1, gpu.stream.get(),
        [&] {
            nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
            run_body(c, d_graph.get());
        },
        [] { return 42; });
    SEPPIA_TEST_EQ(r1.status, model::GraphReplay::captured);
    SEPPIA_TEST_CHECK(cache.contains(1));
    gpu.sync();
    const auto graph_out_1 = d_graph.download();

    for (std::size_t i = 0; i < eager_out.size(); ++i) {
        SEPPIA_TEST_CHECK(__bfloat162float(eager_out[i]) == __bfloat162float(graph_out_1[i]));
    }

    d_graph.upload(h_init);
    const auto r2 = model::capture_or_replay(
        cache, 1, gpu.stream.get(), [&] { throw std::logic_error("must hit cache"); },
        [] { return 99; });
    SEPPIA_TEST_EQ(r2.status, model::GraphReplay::hit);
    gpu.sync();
    const auto graph_out_2 = d_graph.download();
    for (std::size_t i = 0; i < eager_out.size(); ++i) {
        SEPPIA_TEST_CHECK(__bfloat162float(eager_out[i]) == __bfloat162float(graph_out_2[i]));
    }

    for (const int key : {2, 3}) {
        const auto res = model::capture_or_replay(cache, key, gpu.stream.get(), [&] {
            nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
            run_body(c, d_graph.get());
        });
        SEPPIA_TEST_EQ(res.status, model::GraphReplay::captured);
    }
    gpu.sync();
    SEPPIA_TEST_CHECK(!cache.contains(1));
    SEPPIA_TEST_CHECK(cache.contains(2));
    SEPPIA_TEST_CHECK(cache.contains(3));

    cache.clear();
    SEPPIA_TEST_CHECK(cache.entries.empty());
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
}

void run_w8a8_bench(const GpuContext& gpu) {
    struct Shape {
        int m;
        int n;
        int k;
        const char* tag;
    };
    const Shape shapes[] = {
        {128, 2048, 2048, "M128_2048x2048"},
        {128, 8192, 2048, "M128_8192x2048"},
        {256, 2048, 4096, "M256_2048x4096"},
        {512, 6144, 2304, "M512_6144x2304"},
        {1024, 4096, 2048, "M1024_4096x2048"},
        {2048, 260, 8192, "q4_hc_down"},
        {2048, 8192, 256, "q4_hc_up"},
        {2048, 512, 2048, "q4_sh_gate"},
        {2048, 2048, 512, "q4_sh_down"},
        {2048, 2048, 4096, "q4_ssm_out"},
        {2048, 9216, 2048, "q4_qsa_qkv"},
        {2048, 12288, 2048, "q4_gdn_qkvz"},
        {2048, 8600, 2304, "i2_wproj"},
        {2048, 2304, 3072, "i2_wo"},
        {4096, 4096, 4096, "M4096_4096x4096"},
        {4096, 10240, 2048, "M4096_10240x2048"},
    };
    cuda::DeviceBuffer blas_ws(kernels::blas::k_default_workspace_bytes);
    cudaEvent_t e0 = nullptr;
    cudaEvent_t e1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    auto time_ms = [&](auto&& fn, int warm, int iters) -> double {
        for (int i = 0; i < warm; ++i) fn();
        CUDA_CHECK(cudaEventRecord(e0, gpu.stream.get()));
        for (int i = 0; i < iters; ++i) fn();
        CUDA_CHECK(cudaEventRecord(e1, gpu.stream.get()));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        return static_cast<double>(ms) / static_cast<double>(iters);
    };

    std::printf("%-18s %5s %5s %5s | %8s %8s %8s %8s %8s | %s\n", "shape", "M", "N", "K",
                "w8a8(T)", "sm(T)", "lt8+s(T)", "fp8+s(T)", "bf16(T)", "winner");
    for (const Shape& s : shapes) {
        const int n_pad = math::align_up(s.n, 16);
        const int m_pad = math::align_up(s.m, 16);
        DeviceArray<int8_t> d_x(std::size_t(m_pad) * s.k);
        DeviceArray<int8_t> d_w(std::size_t(n_pad) * s.k);
        DeviceArray<float> d_sx(m_pad);
        DeviceArray<float> d_sw(n_pad);
        DeviceArray<__nv_bfloat16> d_xb(std::size_t(s.m) * s.k);
        DeviceArray<__nv_bfloat16> d_wb(std::size_t(s.n) * s.k);
        DeviceArray<__nv_bfloat16> d_y(std::size_t(m_pad) * n_pad);
        DeviceArray<int32_t> d_yi32(std::size_t(m_pad) * n_pad);
        CUDA_CHECK(cudaMemsetAsync(d_x.get(), 1, d_x.bytes(), gpu.stream.get()));
        CUDA_CHECK(cudaMemsetAsync(d_w.get(), 1, d_w.bytes(), gpu.stream.get()));
        CUDA_CHECK(cudaMemsetAsync(d_sx.get(), 0, d_sx.bytes(), gpu.stream.get()));
        CUDA_CHECK(cudaMemsetAsync(d_sw.get(), 0, d_sw.bytes(), gpu.stream.get()));
        CUDA_CHECK(cudaMemsetAsync(d_xb.get(), 0, d_xb.bytes(), gpu.stream.get()));
        CUDA_CHECK(cudaMemsetAsync(d_wb.get(), 0, d_wb.bytes(), gpu.stream.get()));

        const double ops = 2.0 * s.m * s.n * s.k;
        const int iters = (ops > 1e11) ? 10 : 30;

        const double t_w8 = time_ms(
            [&] {
                kernels::dense::w8a8_gemm(
                    kernels::dense::W8A8Gemm{d_x.get(), s.k, d_w.get(), s.k, d_sx.get(), d_sw.get(),
                                             d_y.get(), s.n, s.m, s.n, s.k, false},
                    gpu.facts, gpu.stream.get());
            },
            5, iters);
        const double t_sm = time_ms(
            [&] {
                kernels::dense::w8a8_gemm(
                    kernels::dense::W8A8Gemm{d_x.get(), s.k, d_w.get(), s.k, d_sx.get(), d_sw.get(),
                                             d_y.get(), s.n, s.m, s.n, s.k, true},
                    gpu.facts, gpu.stream.get());
            },
            5, iters);
        const double t_lt8 = time_ms(
            [&] {
                kernels::blas::int8_gemm(d_x.get(), s.k, d_w.get(), s.k, d_yi32.get(), n_pad, m_pad,
                                         n_pad, s.k, blas_ws.data(), blas_ws.bytes(),
                                         gpu.stream.get(), gpu.paths.prefill_gemm, gpu.facts.sms);
                kernels::dense::scale_i32_to_bf16(d_yi32.get(), n_pad, d_y.get(), n_pad, d_sx.get(),
                                                  d_sw.get(), s.m, n_pad, gpu.stream.get());
            },
            5, iters);
        double t_fp8 = 0.0;
        if (gpu.facts.has_fp8) {
            t_fp8 = time_ms(
                [&] {
                    kernels::blas::fp8_gemm(d_x.get(), s.k, d_w.get(), s.k, d_y.get(), n_pad, false,
                                            m_pad, n_pad, s.k, false, blas_ws.data(),
                                            blas_ws.bytes(), gpu.stream.get(),
                                            gpu.paths.prefill_gemm, gpu.facts.sms);
                    kernels::dense::scale_bf16_rows_cols(d_y.get(), n_pad, d_sx.get(), d_sw.get(),
                                                         s.m, n_pad, gpu.stream.get());
                },
                5, iters);
        }
        const double t_bf16 = time_ms(
            [&] {
                kernels::blas::bf16_gemm(d_xb.get(), s.k, d_wb.get(), s.k, d_y.get(), s.n, false,
                                         s.m, s.n, s.k, blas_ws.data(), blas_ws.bytes(),
                                         gpu.stream.get(), gpu.paths.prefill_gemm, gpu.facts.sms);
            },
            5, iters);

        const double g_w8 = ops / (t_w8 * 1e9);
        const double g_sm = ops / (t_sm * 1e9);
        const double g_lt8 = ops / (t_lt8 * 1e9);
        const double g_fp8 = t_fp8 > 0.0 ? (ops / (t_fp8 * 1e9)) : 0.0;
        const double g_bf16 = ops / (t_bf16 * 1e9);
        const char* win = (t_w8 <= t_lt8) ? "w8a8" : "lt8+s";
        std::printf("%-18s %5d %5d %5d | %8.1f %8.1f %8.1f %8.1f %8.1f | %s (%.2fx)\n", s.tag,
                    s.m, s.n, s.k, g_w8, g_sm, g_lt8, g_fp8, g_bf16, win, t_lt8 / t_w8);
    }
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
}

}

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("nn_primitives", [] {
        Rng rng{20261204};
        GpuContext gpu;
        if (const char* env = std::getenv("SEPPIA_W8A8_BENCH");
            env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0) {
            run_w8a8_bench(gpu);
            return;
        }
        test_rms_and_layer_norm(rng, gpu);
        test_add_inplace_and_activations(rng, gpu);
        test_linear(rng, gpu);
        test_dense_quant_and_scale_prefill_shapes(rng, gpu);
        test_bf16_gemm_odd_m_shapes(rng, gpu);
        test_mlp(rng, gpu);
        test_embedding(rng, gpu);
        test_ctx_and_graph_cache(rng, gpu);
    });
}
