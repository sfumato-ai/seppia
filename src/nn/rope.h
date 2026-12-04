#pragma once

#include "kernels/rope/rope.h"
#include "nn/ctx.h"
#include "nn/tensor.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <type_traits>

namespace seppia::nn {

struct RoPE {
  kernels::rope::Params params{};

  constexpr int head_dim() const noexcept { return params.head_dim; }
  constexpr int rotary_dim() const noexcept {
    return params.rotary_dim > 0 ? params.rotary_dim : params.head_dim;
  }

  void apply(Ctx& c, Tensor<__nv_bfloat16> q, Tensor<__nv_bfloat16> k, int q_heads, int kv_heads,
             std::int64_t pos_offset = 0) const;

  void apply(Ctx& c, Tensor<__nv_bfloat16> q, Tensor<__nv_bfloat16> k, int q_heads, int kv_heads,
             const std::int64_t* positions, int pos_stride, std::int64_t pos_offset = 0) const;

  void apply_qkv(Ctx& c, Tensor<__nv_bfloat16> qkv, int q_heads, int kv_heads,
                 std::int64_t pos_offset = 0) const;

  void apply_qkv(Ctx& c, Tensor<__nv_bfloat16> qkv, int q_heads, int kv_heads,
                 const std::int64_t* positions, int pos_stride,
                 std::int64_t pos_offset = 0) const;
};

static_assert(std::is_trivially_copyable_v<RoPE>);
static_assert(!std::is_polymorphic_v<RoPE>);

}
