#include "nn/norm.h"

#include <cstddef>
#include <stdexcept>
#include <string>

namespace seppia::nn {

namespace detail {

[[noreturn]] void throw_oob(const char* op, std::int64_t r0, std::int64_t n, int rows) {
  throw std::out_of_range(std::string(op) + ": [" + std::to_string(r0) + ", " +
                          std::to_string(r0 + n) + ") out of bounds for rows=" +
                          std::to_string(rows));
}

[[noreturn]] void throw_bad_view(std::size_t got_bytes, std::size_t want_bytes) {
  throw std::invalid_argument("Tensor::view_as: size mismatch (got " + std::to_string(got_bytes) +
                              " bytes, want " + std::to_string(want_bytes) + " bytes)");
}

[[noreturn]] void throw_bad_slice(const char* msg) { throw std::invalid_argument(msg); }

[[noreturn]] void throw_bad_scope(std::size_t off, std::size_t cur) {
  throw std::logic_error("Ctx::rewind_to: LIFO violation (target=" + std::to_string(off) +
                         " > current=" + std::to_string(cur) + ")");
}

}

template <class ActT, class WeightT>
void RmsNorm<ActT, WeightT>::forward(Ctx& c, Tensor<const ActT> x, Tensor<ActT> out) const {
  if (x.rows != out.rows || x.cols != out.cols)
    throw std::invalid_argument("RmsNorm::forward: shape mismatch");
  if (x.empty() || c.is_measuring()) return;
  kernels::norm::rms_norm(x.data, weight, x.rows, x.cols, eps, out.data, c.stream);
}

template <class ActT, class WeightT>
void LayerNorm<ActT, WeightT>::forward(Ctx& c, Tensor<const ActT> x, Tensor<ActT> out) const {
  if (x.rows != out.rows || x.cols != out.cols)
    throw std::invalid_argument("LayerNorm::forward: shape mismatch");
  if (x.empty() || c.is_measuring()) return;
  kernels::norm::layer_norm(x.data, weight, bias, x.rows, x.cols, eps, out.data, c.stream);
}

template struct RmsNorm<__nv_bfloat16, __nv_bfloat16>;
template struct RmsNorm<__nv_bfloat16, float>;
template struct RmsNorm<__half, __half>;
template struct RmsNorm<__half, float>;

template struct LayerNorm<__nv_bfloat16, __nv_bfloat16>;
template struct LayerNorm<__nv_bfloat16, __half>;
template struct LayerNorm<__nv_bfloat16, float>;
template struct LayerNorm<__half, __nv_bfloat16>;
template struct LayerNorm<__half, __half>;
template struct LayerNorm<__half, float>;
template struct LayerNorm<float, __nv_bfloat16>;
template struct LayerNorm<float, __half>;
template struct LayerNorm<float, float>;

void add_inplace(Ctx& c, Tensor<__nv_bfloat16> dst, Tensor<const __nv_bfloat16> src) {
  if (dst.rows != src.rows || dst.cols != src.cols)
    throw std::invalid_argument("nn::add_inplace: shape mismatch");
  if (dst.empty() || c.is_measuring()) return;
  kernels::norm::add_inplace(dst.data, src.data, dst.numel(), c.stream);
}

}
