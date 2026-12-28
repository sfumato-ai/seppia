#include "nn/norm.h"

#include "kernels/norm/norm.h"
#include "nn/nn_internal.h"

#include <cstddef>
#include <stdexcept>
#include <string>

namespace seppia::nn {

namespace {
template <class T>
auto to_dev_ptr(T* p) noexcept {
    if constexpr (std::is_same_v<T, Bf16>) return detail::as_bf16(p);
    else if constexpr (std::is_same_v<T, const Bf16>) return detail::as_bf16(p);
    else if constexpr (std::is_same_v<T, F16>) return detail::as_f16(p);
    else if constexpr (std::is_same_v<T, const F16>) return detail::as_f16(p);
    else return p;
}
}  // namespace

template <class ActT, class WeightT>
void RmsNorm<ActT, WeightT>::forward(Ctx& c, Tensor<const ActT> x, Tensor<ActT> out) const {
    if (x.rows != out.rows || x.cols != out.cols) {
        throw std::invalid_argument("RmsNorm::forward: shape mismatch");
    }
    if (x.empty() || c.is_measuring()) return;
    kernels::norm::rms_norm(to_dev_ptr(x.data), to_dev_ptr(weight), x.rows, x.cols, eps,
                            to_dev_ptr(out.data), c.stream);
}

template <class ActT, class WeightT>
void LayerNorm<ActT, WeightT>::forward(Ctx& c, Tensor<const ActT> x, Tensor<ActT> out) const {
    if (x.rows != out.rows || x.cols != out.cols) {
        throw std::invalid_argument("LayerNorm::forward: shape mismatch");
    }
    if (x.empty() || c.is_measuring()) return;
    kernels::norm::layer_norm(to_dev_ptr(x.data), to_dev_ptr(weight), to_dev_ptr(bias), x.rows,
                              x.cols, eps, to_dev_ptr(out.data), c.stream);
}

template struct RmsNorm<Bf16, Bf16>;
template struct RmsNorm<Bf16, float>;
template struct RmsNorm<F16, F16>;
template struct RmsNorm<F16, float>;

template struct LayerNorm<Bf16, Bf16>;
template struct LayerNorm<Bf16, float>;
template struct LayerNorm<F16, F16>;
template struct LayerNorm<float, Bf16>;
template struct LayerNorm<float, float>;

void add_inplace(Ctx& c, Tensor<Bf16> dst, Tensor<const Bf16> src) {
    if (dst.rows != src.rows || dst.cols != src.cols) {
        throw std::invalid_argument("nn::add_inplace: shape mismatch");
    }
    if (dst.empty() || c.is_measuring()) return;
    kernels::norm::add_inplace(detail::as_bf16(dst.data), detail::as_bf16(src.data), dst.numel(),
                               c.stream);
}

}  // namespace seppia::nn
