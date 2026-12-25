#include "nn/norm.h"

#include <cstddef>
#include <stdexcept>
#include <string>

namespace seppia::nn {

template <class ActT, class WeightT>
void RmsNorm<ActT, WeightT>::forward(Ctx& c, Tensor<const ActT> x, Tensor<ActT> out) const {
    if (x.rows != out.rows || x.cols != out.cols) {
        throw std::invalid_argument("RmsNorm::forward: shape mismatch");
    }
    if (x.empty() || c.is_measuring()) return;
    kernels::norm::rms_norm(x.data, weight, x.rows, x.cols, eps, out.data, c.stream);
}

template <class ActT, class WeightT>
void LayerNorm<ActT, WeightT>::forward(Ctx& c, Tensor<const ActT> x, Tensor<ActT> out) const {
    if (x.rows != out.rows || x.cols != out.cols) {
        throw std::invalid_argument("LayerNorm::forward: shape mismatch");
    }
    if (x.empty() || c.is_measuring()) return;
    kernels::norm::layer_norm(x.data, weight, bias, x.rows, x.cols, eps, out.data, c.stream);
}

template struct RmsNorm<__nv_bfloat16, __nv_bfloat16>;
template struct RmsNorm<__nv_bfloat16, float>;
template struct RmsNorm<__half, __half>;
template struct RmsNorm<__half, float>;

template struct LayerNorm<__nv_bfloat16, __nv_bfloat16>;
template struct LayerNorm<__nv_bfloat16, float>;
template struct LayerNorm<__half, __half>;
template struct LayerNorm<float, __nv_bfloat16>;
template struct LayerNorm<float, float>;

void add_inplace(Ctx& c, Tensor<__nv_bfloat16> dst, Tensor<const __nv_bfloat16> src) {
    if (dst.rows != src.rows || dst.cols != src.cols) {
        throw std::invalid_argument("nn::add_inplace: shape mismatch");
    }
    if (dst.empty() || c.is_measuring()) return;
    kernels::norm::add_inplace(dst.data, src.data, dst.numel(), c.stream);
}

}
