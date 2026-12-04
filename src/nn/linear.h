#pragma once

#include "kernels/blas/blas.h"
#include "nn/ctx.h"
#include "nn/norm.h"
#include "nn/tensor.h"
#include "seppia/gpu_facts.h"
#include "seppia/weights.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <type_traits>

namespace seppia::nn {

struct DenseGemm {
  const __nv_bfloat16* x = nullptr;
  int ldx = 0;
  const __nv_bfloat16* w = nullptr;
  int ldw = 0;
  void* y = nullptr;
  int ldy = 0;
  bool y_f32 = false;
  int m = 0;
  int n = 0;
  int k = 0;
  gpu::PrefillGemmPath path = gpu::PrefillGemmPath::heuristic;
  int sms = 0;
  std::size_t workspace_bytes = kernels::blas::k_default_workspace_bytes;
};

struct Linear {
  weights::Dense w{};
  const __nv_bfloat16* bias = nullptr;
  const gpu::Facts* facts = nullptr;
  const gpu::Paths* paths = nullptr;
  int chunk_rows = 4096;
  std::size_t blas_workspace_bytes = kernels::blas::k_default_workspace_bytes;

  constexpr int out_features() const noexcept { return w.rows; }
  constexpr int in_features() const noexcept { return w.cols; }
  constexpr bool has_bias() const noexcept { return bias != nullptr; }

  Tensor<__nv_bfloat16> operator()(Ctx& c, Tensor<const __nv_bfloat16> x) const {
    auto y = c.alloc<__nv_bfloat16>(x.rows, out_features());
    forward(c, x, y);
    return y;
  }
  void forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> y) const;

  Tensor<__nv_bfloat16> operator()(Ctx& c, const RmsNorm<__nv_bfloat16>& norm,
                                   Tensor<const __nv_bfloat16> x) const {
    auto y = c.alloc<__nv_bfloat16>(x.rows, out_features());
    forward(c, norm, x, y);
    return y;
  }
  void forward(Ctx& c, const RmsNorm<__nv_bfloat16>& norm, Tensor<const __nv_bfloat16> x,
               Tensor<__nv_bfloat16> y) const;

  Tensor<__nv_bfloat16> operator()(Ctx& c, const RmsNorm<__nv_bfloat16, float>& norm,
                                   Tensor<const __nv_bfloat16> x) const {
    auto y = c.alloc<__nv_bfloat16>(x.rows, out_features());
    forward(c, norm, x, y);
    return y;
  }
  void forward(Ctx& c, const RmsNorm<__nv_bfloat16, float>& norm, Tensor<const __nv_bfloat16> x,
               Tensor<__nv_bfloat16> y) const;

  void add_to(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> h) const;
  void add_to(Ctx& c, const RmsNorm<__nv_bfloat16>& norm, Tensor<const __nv_bfloat16> x,
              Tensor<__nv_bfloat16> h) const;
  void add_to(Ctx& c, const RmsNorm<__nv_bfloat16, float>& norm, Tensor<const __nv_bfloat16> x,
              Tensor<__nv_bfloat16> h) const;
};

static_assert(std::is_trivially_copyable_v<DenseGemm>);
static_assert(!std::is_polymorphic_v<DenseGemm>);
static_assert(std::is_trivially_copyable_v<Linear>);
static_assert(!std::is_polymorphic_v<Linear>);

void dense_gemm(Ctx& c, const DenseGemm& args);

}
