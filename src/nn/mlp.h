#pragma once

#include "nn/ctx.h"
#include "nn/dispatch.h"
#include "nn/linear.h"
#include "nn/norm.h"
#include "nn/tensor.h"
#include "seppia/types.h"

#include <cstdint>
#include <type_traits>

namespace seppia::nn {

struct Mlp {
    Linear fc1{};
    Linear up{};
    Linear fc2{};
    Activation act = Activation::swiglu;
    int chunk_rows = 4096;
    float act_clamp = 0.0f;

    constexpr bool is_split_gate() const noexcept { return up.out_features() > 0; }
    constexpr int in_features() const noexcept { return fc1.in_features(); }
    constexpr int hidden_features() const noexcept { return fc2.in_features(); }
    constexpr int out_features() const noexcept { return fc2.out_features(); }

    Tensor<Bf16> operator()(Ctx& c, Tensor<const Bf16> x) const {
        auto y = c.alloc<Bf16>(x.rows, out_features());
        forward(c, x, y);
        return y;
    }
    void forward(Ctx& c, Tensor<const Bf16> x, Tensor<Bf16> y) const;

    Tensor<Bf16> operator()(Ctx& c, RmsNormRef norm, Tensor<const Bf16> x) const {
        auto y = c.alloc<Bf16>(x.rows, out_features());
        forward(c, norm, x, y);
        return y;
    }
    void forward(Ctx& c, RmsNormRef norm, Tensor<const Bf16> x, Tensor<Bf16> y) const;

    void add_to(Ctx& c, Tensor<const Bf16> x, Tensor<Bf16> h) const;
    void add_to(Ctx& c, RmsNormRef norm, Tensor<Bf16> h) const;
};

static_assert(std::is_trivially_copyable_v<Mlp>);

}  // namespace seppia::nn
