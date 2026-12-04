#pragma once

#include "core/cuda/check.h"
#include "kernels/dense/dense.h"
#include "nn/ctx.h"
#include "seppia/gpu_facts.h"
#include "seppia/weights.h"

#include <cuda_runtime_api.h>

#include <cstdint>

namespace seppia::nn::detail {

inline const gpu::Facts& resolve_facts(const gpu::Facts* facts) noexcept {
  static const gpu::Facts k_default{};
  return facts ? *facts : k_default;
}

inline const gpu::Paths& resolve_paths(const gpu::Paths* paths) noexcept {
  static const gpu::Paths k_default{};
  return paths ? *paths : k_default;
}

inline bool can_use_dense_gemv(const weights::Dense& w, int rows) noexcept {
  if (rows <= 0 || rows > kernels::dense::k_max_decode_m) return false;
  const bool native = w.format == weights::DenseFormat::bf16 ||
                      w.format == weights::DenseFormat::fp8 ||
                      w.format == weights::DenseFormat::int8;
  if (!native) return true;
  return w.cols == 2304 || w.cols == 3072 || w.cols == 9216;
}

template <class Ws, class Wb>
bool bind_scratch(Ctx& c, Ws& ws, const Wb& wb) {
  if (ws.scratch != nullptr) return !c.is_measuring();
  auto scratch = c.alloc_ws(wb.scratch_bytes);
  Workspace ctr{};
  const bool alloc_ctr = (ws.counters == nullptr && wb.counter_bytes > 0);
  if (alloc_ctr) ctr = c.alloc_ws(wb.counter_bytes);
  if (c.is_measuring()) return false;
  if (alloc_ctr) CUDA_CHECK(cudaMemsetAsync(ctr.data, 0, ctr.bytes, c.stream));
  ws.scratch = scratch.data;
  ws.scratch_bytes = scratch.bytes;
  if (alloc_ctr) {
    ws.counters = static_cast<std::uint32_t*>(ctr.data);
    ws.counter_bytes = ctr.bytes;
  }
  return true;
}

}
