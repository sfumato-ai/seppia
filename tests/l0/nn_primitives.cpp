#include "core/cuda/arena.h"
#include "kernels/norm/norm.h"
#include "l0_common.h"
#include "models/common/graph.h"
#include "nn/ctx.h"
#include "nn/norm.h"
#include "nn/tensor.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;

double to_f64(float v) noexcept { return static_cast<double>(v); }
double to_f64(__nv_bfloat16 v) noexcept { return static_cast<double>(__bfloat162float(v)); }
double to_f64(__half v) noexcept { return static_cast<double>(__half2float(v)); }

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

template <class T>
double max_abs_diff(const std::vector<T>& got, const std::vector<double>& ref) {
  SEPPIA_TEST_EQ(got.size(), ref.size());
  double worst = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = std::fabs(to_f64(got[i]) - ref[i]);
    if (d > worst) worst = d;
  }
  return worst;
}

template <class T>
std::vector<T> download_tensor(nn::Tensor<const T> t, cudaStream_t stream) {
  std::vector<T> out(t.numel());
  if (!out.empty()) {
    CUDA_CHECK(cudaMemcpyAsync(out.data(), t.data, t.bytes(), cudaMemcpyDeviceToHost, stream));
    cuda::sync_download(stream);
  }
  return out;
}

void test_rms_and_layer_norm(Rng& rng, const GpuContext& gpu) {
  constexpr int k_rows = 19;
  constexpr int k_cols = 257;
  constexpr float k_eps = 1e-5f;
  const std::size_t n = std::size_t(k_rows) * std::size_t(k_cols);

  const auto x_bf = rand_bf16(rng, n, 1.5);
  const auto x_f16 = rand_f16(rng, n, 1.5);
  const auto x_f32 = rand_f32(rng, n, 1.5);
  const auto w_bf = rand_bf16(rng, k_cols, 0.9);
  const auto b_bf = rand_bf16(rng, k_cols, 0.25);
  const auto w_f16 = rand_f16(rng, k_cols, 0.9);
  const auto b_f16 = rand_f16(rng, k_cols, 0.25);
  const auto w_f32 = rand_f32(rng, k_cols, 0.9);
  const auto b_f32 = rand_f32(rng, k_cols, 0.25);

  DeviceArray<__nv_bfloat16> d_x_bf(x_bf), d_w_bf(w_bf), d_b_bf(b_bf);
  DeviceArray<__half> d_x_f16(x_f16), d_w_f16(w_f16), d_b_f16(b_f16);
  DeviceArray<float> d_x_f32(x_f32), d_w_f32(w_f32), d_b_f32(b_f32);

  cuda::Arena scratch(std::size_t{4} << 20);
  nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());

  auto check = [&](auto out_t, const std::vector<double>& ref, double tol) {
    using Elem = std::remove_pointer_t<decltype(out_t.data)>;
    const auto got = download_tensor<Elem>(out_t, gpu.stream.get());
    SEPPIA_TEST_CHECK(max_abs_diff(got, ref) < tol);
  };

  {
    auto sc = c.scope();
    check(nn::RmsNorm<__nv_bfloat16, __nv_bfloat16>{d_w_bf.get(), k_eps}(
              c, {d_x_bf.get(), k_rows, k_cols}),
          cpu_norm_ref(x_bf, k_rows, k_cols, k_eps, false, &w_bf), 3e-2);
    check(nn::RmsNorm<__nv_bfloat16, float>{d_w_f32.get(), k_eps}(
              c, {d_x_bf.get(), k_rows, k_cols}),
          cpu_norm_ref(x_bf, k_rows, k_cols, k_eps, false, &w_f32), 3e-2);
    check(nn::RmsNorm<__nv_bfloat16, __nv_bfloat16>{nullptr, k_eps}(
              c, {d_x_bf.get(), k_rows, k_cols}),
          cpu_norm_ref<__nv_bfloat16, __nv_bfloat16>(x_bf, k_rows, k_cols, k_eps, false), 3e-2);
    check(nn::RmsNorm<__half, __half>{d_w_f16.get(), k_eps}(c, {d_x_f16.get(), k_rows, k_cols}),
          cpu_norm_ref(x_f16, k_rows, k_cols, k_eps, false, &w_f16), 8e-3);
    check(nn::RmsNorm<__half, float>{d_w_f32.get(), k_eps}(c, {d_x_f16.get(), k_rows, k_cols}),
          cpu_norm_ref(x_f16, k_rows, k_cols, k_eps, false, &w_f32), 8e-3);

    DeviceArray<__nv_bfloat16> d_inplace(x_bf);
    nn::RmsNorm<__nv_bfloat16, float>{d_w_f32.get(), k_eps}.forward(
        c, {d_inplace.get(), k_rows, k_cols}, {d_inplace.get(), k_rows, k_cols});
    gpu.sync();
    SEPPIA_TEST_CHECK(max_abs_diff(d_inplace.download(),
                                   cpu_norm_ref(x_bf, k_rows, k_cols, k_eps, false, &w_f32)) <
                      3e-2);
  }

  {
    auto sc = c.scope();
    check(nn::LayerNorm<__nv_bfloat16, __nv_bfloat16>{d_w_bf.get(), d_b_bf.get(), k_eps}(
              c, {d_x_bf.get(), k_rows, k_cols}),
          cpu_norm_ref(x_bf, k_rows, k_cols, k_eps, true, &w_bf, &b_bf), 3e-2);
    check(nn::LayerNorm<__nv_bfloat16, __half>{d_w_f16.get(), d_b_f16.get(), k_eps}(
              c, {d_x_bf.get(), k_rows, k_cols}),
          cpu_norm_ref(x_bf, k_rows, k_cols, k_eps, true, &w_f16, &b_f16), 3e-2);
    check(nn::LayerNorm<__nv_bfloat16, float>{d_w_f32.get(), d_b_f32.get(), k_eps}(
              c, {d_x_bf.get(), k_rows, k_cols}),
          cpu_norm_ref(x_bf, k_rows, k_cols, k_eps, true, &w_f32, &b_f32), 3e-2);
    check(nn::LayerNorm<__half, __nv_bfloat16>{d_w_bf.get(), d_b_bf.get(), k_eps}(
              c, {d_x_f16.get(), k_rows, k_cols}),
          cpu_norm_ref(x_f16, k_rows, k_cols, k_eps, true, &w_bf, &b_bf), 8e-3);
    check(nn::LayerNorm<__half, __half>{d_w_f16.get(), d_b_f16.get(), k_eps}(
              c, {d_x_f16.get(), k_rows, k_cols}),
          cpu_norm_ref(x_f16, k_rows, k_cols, k_eps, true, &w_f16, &b_f16), 8e-3);
    check(nn::LayerNorm<__half, float>{d_w_f32.get(), d_b_f32.get(), k_eps}(
              c, {d_x_f16.get(), k_rows, k_cols}),
          cpu_norm_ref(x_f16, k_rows, k_cols, k_eps, true, &w_f32, &b_f32), 8e-3);
    check(nn::LayerNorm<float, __nv_bfloat16>{d_w_bf.get(), d_b_bf.get(), k_eps}(
              c, {d_x_f32.get(), k_rows, k_cols}),
          cpu_norm_ref(x_f32, k_rows, k_cols, k_eps, true, &w_bf, &b_bf), 1e-4);
    check(nn::LayerNorm<float, __half>{d_w_f16.get(), d_b_f16.get(), k_eps}(
              c, {d_x_f32.get(), k_rows, k_cols}),
          cpu_norm_ref(x_f32, k_rows, k_cols, k_eps, true, &w_f16, &b_f16), 1e-4);
    check(nn::LayerNorm<float, float>{d_w_f32.get(), d_b_f32.get(), k_eps}(
              c, {d_x_f32.get(), k_rows, k_cols}),
          cpu_norm_ref(x_f32, k_rows, k_cols, k_eps, true, &w_f32, &b_f32), 1e-4);
    check(nn::LayerNorm<float, float>{nullptr, nullptr, k_eps}(c, {d_x_f32.get(), k_rows, k_cols}),
          cpu_norm_ref<float, float>(x_f32, k_rows, k_cols, k_eps, true), 1e-4);
  }
}

void test_add_inplace_and_activations(Rng& rng, const GpuContext& gpu) {
  cuda::Arena scratch(std::size_t{1} << 20);
  nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());

  for (const int cols : {128, 129}) {
    constexpr int k_rows = 13;
    const std::size_t n = std::size_t(k_rows) * std::size_t(cols);
    const auto a = rand_bf16(rng, n, 2.0);
    const auto b = rand_bf16(rng, n, 2.0);
    DeviceArray<__nv_bfloat16> d_a(a), d_b(b);
    nn::add_inplace(c, {d_a.get(), k_rows, cols}, {d_b.get(), k_rows, cols});
    gpu.sync();
    std::vector<double> ref(n);
    for (std::size_t i = 0; i < n; ++i) ref[i] = to_f64(a[i]) + to_f64(b[i]);
    SEPPIA_TEST_CHECK(max_abs_diff(d_a.download(), ref) < 3e-2);
  }

  constexpr std::size_t k_n = 1031;
  const auto x_f32 = rand_f32(rng, k_n, 4.0);
  const auto x_bf = rand_bf16(rng, k_n, 4.0);

  auto ref_silu = [](double v) { return v / (1.0 + std::exp(-v)); };
  auto ref_gelu_tanh = [](double v) {
    constexpr double k_c = 0.7978845608028654;
    return 0.5 * v * (1.0 + std::tanh(k_c * (v + 0.044715 * v * v * v)));
  };
  auto ref_gelu_exact = [](double v) {
    constexpr double k_inv_sqrt2 = 0.7071067811865475;
    return 0.5 * v * (1.0 + std::erf(v * k_inv_sqrt2));
  };

  {
    DeviceArray<float> d_s(x_f32), d_gt(x_f32), d_ge(x_f32);
    kernels::norm::silu(d_s.get(), k_n, gpu.stream.get());
    kernels::norm::gelu_tanh(d_gt.get(), k_n, gpu.stream.get());
    kernels::norm::gelu_exact(d_ge.get(), k_n, gpu.stream.get());
    gpu.sync();
    std::vector<double> r_s(k_n), r_gt(k_n), r_ge(k_n);
    for (std::size_t i = 0; i < k_n; ++i) {
      r_s[i] = ref_silu(to_f64(x_f32[i]));
      r_gt[i] = ref_gelu_tanh(to_f64(x_f32[i]));
      r_ge[i] = ref_gelu_exact(to_f64(x_f32[i]));
    }
    SEPPIA_TEST_CHECK(max_abs_diff(d_s.download(), r_s) < 1e-5);
    SEPPIA_TEST_CHECK(max_abs_diff(d_gt.download(), r_gt) < 1e-5);
    SEPPIA_TEST_CHECK(max_abs_diff(d_ge.download(), r_ge) < 1e-5);
  }

  {
    DeviceArray<__nv_bfloat16> d_s(x_bf), d_gt(x_bf), d_ge(x_bf);
    kernels::norm::silu(d_s.get(), k_n, gpu.stream.get());
    kernels::norm::gelu_tanh(d_gt.get(), k_n, gpu.stream.get());
    kernels::norm::gelu_exact(d_ge.get(), k_n, gpu.stream.get());
    gpu.sync();
    std::vector<double> r_s(k_n), r_gt(k_n), r_ge(k_n);
    for (std::size_t i = 0; i < k_n; ++i) {
      r_s[i] = ref_silu(to_f64(x_bf[i]));
      r_gt[i] = ref_gelu_tanh(to_f64(x_bf[i]));
      r_ge[i] = ref_gelu_exact(to_f64(x_bf[i]));
    }
    SEPPIA_TEST_CHECK(max_abs_diff(d_s.download(), r_s) < 6e-2);
    SEPPIA_TEST_CHECK(max_abs_diff(d_gt.download(), r_gt) < 6e-2);
    SEPPIA_TEST_CHECK(max_abs_diff(d_ge.download(), r_ge) < 6e-2);
  }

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
      ref_sw_f32[dst] = ref_silu(to_f64(sw_f32[base])) * to_f64(sw_f32[base + k_sw_cols]);
      ref_sw_bf[dst] = ref_silu(to_f64(sw_bf[base])) * to_f64(sw_bf[base + k_sw_cols]);
    }
  }
  SEPPIA_TEST_CHECK(max_abs_diff(d_sw_out_f32.download(), ref_sw_f32) < 1e-5);
  SEPPIA_TEST_CHECK(max_abs_diff(d_sw_out_bf.download(), ref_sw_bf) < 8e-2);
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

  cache.evict_if([](const auto& e) { return e.key == 2; });
  SEPPIA_TEST_CHECK(!cache.contains(2));
  SEPPIA_TEST_CHECK(cache.contains(3));
  cache.clear();
  SEPPIA_TEST_CHECK(cache.entries.empty());
}

}

int main() {
  if (skip_without_gpu()) return seppia::test::k_skip_code;
  return seppia::test::run("nn_primitives", [] {
    Rng rng{20261204};
    GpuContext gpu;
    test_rms_and_layer_norm(rng, gpu);
    test_add_inplace_and_activations(rng, gpu);
    test_ctx_and_graph_cache(rng, gpu);
  });
}
