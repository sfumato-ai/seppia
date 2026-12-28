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

inline SplitMlpPath pick_split_mlp_path(const Mlp& mlp, int rows, const gpu::Facts& facts,
                                        const gpu::Paths& paths) noexcept {
    return pick_mlp_path(mlp.fc1.w, mlp.up.w, mlp.act, mlp.fc1.has_bias() || mlp.up.has_bias(),
                         mlp.act_clamp, mlp.hidden_features(), rows, facts, paths,
                         mlp.fc1.allow_native_wide && (!mlp.is_split_gate() || mlp.up.allow_native_wide),
                         mlp.fc1.prefer_a16_decode && (!mlp.is_split_gate() || mlp.up.prefer_a16_decode));
}

static_assert(std::is_trivially_copyable_v<Mlp>);
static_assert(!std::is_polymorphic_v<Mlp>);

}  // namespace seppia::nn
