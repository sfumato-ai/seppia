#pragma once

#include "kernels/norm/norm.h"
#include "nn/ctx.h"
#include "nn/tensor.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <type_traits>

namespace seppia::nn {

template <class ActT, class WeightT = ActT>
struct RmsNorm {
    static_assert((std::is_same_v<ActT, __nv_bfloat16> &&
                   (std::is_same_v<WeightT, __nv_bfloat16> || std::is_same_v<WeightT, float>)) ||
                  (std::is_same_v<ActT, __half> &&
                   (std::is_same_v<WeightT, __half> || std::is_same_v<WeightT, float>)));
    const WeightT* weight = nullptr;
    float eps = 1e-6f;

    Tensor<ActT> operator()(Ctx& c, Tensor<const ActT> x) const {
        auto out = c.alloc<ActT>(x.rows, x.cols);
        forward(c, x, out);
        return out;
    }
    void forward(Ctx& c, Tensor<const ActT> x, Tensor<ActT> out) const;
};

template <class ActT, class WeightT = ActT>
struct LayerNorm {
    static_assert(std::is_same_v<ActT, __nv_bfloat16> || std::is_same_v<ActT, __half> ||
                  std::is_same_v<ActT, float>);
    static_assert(std::is_same_v<WeightT, __nv_bfloat16> || std::is_same_v<WeightT, __half> ||
                  std::is_same_v<WeightT, float>);
    const WeightT* weight = nullptr;
    const WeightT* bias = nullptr;
    float eps = 1e-6f;

    Tensor<ActT> operator()(Ctx& c, Tensor<const ActT> x) const {
        auto out = c.alloc<ActT>(x.rows, x.cols);
        forward(c, x, out);
        return out;
    }
    void forward(Ctx& c, Tensor<const ActT> x, Tensor<ActT> out) const;
};

void add_inplace(Ctx& c, Tensor<__nv_bfloat16> dst, Tensor<const __nv_bfloat16> src);
static_assert(std::is_trivially_copyable_v<RmsNorm<__nv_bfloat16>>);
static_assert(std::is_trivially_copyable_v<LayerNorm<float, __nv_bfloat16>>);
static_assert(!std::is_polymorphic_v<RmsNorm<__nv_bfloat16>>);
static_assert(!std::is_polymorphic_v<LayerNorm<float, __nv_bfloat16>>);

}
