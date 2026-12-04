#include "nn/rope.h"

#include <cstddef>
#include <stdexcept>

namespace seppia::nn {
namespace {

void validate_params(const kernels::rope::Params& p) {
  const int hd = p.head_dim;
  const int rd = p.rotary_dim > 0 ? p.rotary_dim : hd;
  if (hd <= 0 || rd <= 0 || rd > hd || (rd % 2) != 0 || p.theta <= 1.0f || p.scale <= 0.0f)
    throw std::invalid_argument("RoPE: invalid rotary parameters");
}

}

void RoPE::apply(Ctx& c, Tensor<__nv_bfloat16> q, Tensor<__nv_bfloat16> k, int q_heads,
                 int kv_heads, std::int64_t pos_offset) const {
  apply(c, q, k, q_heads, kv_heads, nullptr, 1, pos_offset);
}

void RoPE::apply(Ctx& c, Tensor<__nv_bfloat16> q, Tensor<__nv_bfloat16> k, int q_heads,
                 int kv_heads, const std::int64_t* positions, int pos_stride,
                 std::int64_t pos_offset) const {
  validate_params(params);
  if (q_heads <= 0 || q.cols != q_heads * head_dim())
    throw std::invalid_argument("RoPE::apply: q shape mismatch");
  if (!k.empty()) {
    if (kv_heads <= 0 || k.rows != q.rows || k.cols != kv_heads * head_dim())
      throw std::invalid_argument("RoPE::apply: k shape mismatch");
  }
  if (q.empty() || c.is_measuring()) return;
  kernels::rope::apply_neox(
      {
          .q = q.data,
          .k = k.empty() ? nullptr : k.data,
          .tokens = q.rows,
          .q_heads = q_heads,
          .kv_heads = k.empty() ? 0 : kv_heads,
          .q_row_stride = q.cols,
          .k_row_stride = k.empty() ? 0 : k.cols,
          .pos_offset = pos_offset,
          .positions = positions,
          .pos_stride = pos_stride,
          .params = params,
      },
      c.stream);
}

void RoPE::apply_qkv(Ctx& c, Tensor<__nv_bfloat16> qkv, int q_heads, int kv_heads,
                     std::int64_t pos_offset) const {
  apply_qkv(c, qkv, q_heads, kv_heads, nullptr, 1, pos_offset);
}

void RoPE::apply_qkv(Ctx& c, Tensor<__nv_bfloat16> qkv, int q_heads, int kv_heads,
                     const std::int64_t* positions, int pos_stride,
                     std::int64_t pos_offset) const {
  validate_params(params);
  const int want_cols = (q_heads + 2 * kv_heads) * head_dim();
  if (q_heads <= 0 || kv_heads <= 0 || qkv.cols != want_cols)
    throw std::invalid_argument("RoPE::apply_qkv: qkv shape mismatch");
  if (qkv.empty() || c.is_measuring()) return;
  const std::size_t k_off = std::size_t(q_heads) * std::size_t(head_dim());
  kernels::rope::apply_neox(
      {
          .q = qkv.data,
          .k = qkv.data ? qkv.data + k_off : nullptr,
          .tokens = qkv.rows,
          .q_heads = q_heads,
          .kv_heads = kv_heads,
          .q_row_stride = qkv.cols,
          .k_row_stride = qkv.cols,
          .pos_offset = pos_offset,
          .positions = positions,
          .pos_stride = pos_stride,
          .params = params,
      },
      c.stream);
}

}
