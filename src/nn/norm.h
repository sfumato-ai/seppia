#pragma once

#include "nn/ctx.h"
#include "nn/tensor.h"
#include "seppia/types.h"

#include <cstdint>
#include <type_traits>

namespace seppia::nn {

template <class ActT, class WeightT = ActT>
struct RmsNorm {
    static_assert((std::is_same_v<ActT, Bf16> &&
                   (std::is_same_v<WeightT, Bf16> || std::is_same_v<WeightT, float>)) ||
                  (std::is_same_v<ActT, F16> &&
                   (std::is_same_v<WeightT, F16> || std::is_same_v<WeightT, float>)));
    const WeightT* weight = nullptr;
    float eps = 1e-6f;

    Tensor<ActT> operator()(Ctx& c, Tensor<const ActT> x) const {
        auto out = c.alloc<ActT>(x.rows, x.cols);
        forward(c, x, out);
        return out;
    }
    void forward(Ctx& c, Tensor<const ActT> x, Tensor<ActT> out) const;
};

struct RmsNormRef {
    enum class WeightKind : std::uint8_t { none = 0, bf16 = 1, f32 = 2 };

    WeightKind kind = WeightKind::none;
    const void* weight = nullptr;
    float eps = 1e-6f;

    constexpr RmsNormRef() noexcept = default;
    constexpr RmsNormRef(const RmsNorm<Bf16>& n) noexcept
        : kind(WeightKind::bf16), weight(n.weight), eps(n.eps) {}
    constexpr RmsNormRef(const RmsNorm<Bf16, float>& n) noexcept
        : kind(WeightKind::f32), weight(n.weight), eps(n.eps) {}

    constexpr bool active() const noexcept { return kind != WeightKind::none; }

    void apply(Ctx& c, Tensor<const Bf16> x, Tensor<Bf16> out) const {
        if (kind == WeightKind::bf16) {
            RmsNorm<Bf16>{static_cast<const Bf16*>(weight), eps}.forward(c, x, out);
        } else if (kind == WeightKind::f32) {
            RmsNorm<Bf16, float>{static_cast<const float*>(weight), eps}.forward(c, x, out);
        }
    }
};
static_assert(std::is_trivially_copyable_v<RmsNormRef>);
static_assert(!std::is_polymorphic_v<RmsNormRef>);

template <class ActT, class WeightT = ActT>
struct LayerNorm {
    static_assert(std::is_same_v<ActT, Bf16> || std::is_same_v<ActT, F16> ||
                  std::is_same_v<ActT, float>);
    static_assert(std::is_same_v<WeightT, Bf16> || std::is_same_v<WeightT, F16> ||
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

void add_inplace(Ctx& c, Tensor<Bf16> dst, Tensor<const Bf16> src);
static_assert(std::is_trivially_copyable_v<RmsNorm<Bf16>>);
static_assert(std::is_trivially_copyable_v<LayerNorm<float, Bf16>>);
static_assert(!std::is_polymorphic_v<RmsNorm<Bf16>>);
static_assert(!std::is_polymorphic_v<LayerNorm<float, Bf16>>);

}  // namespace seppia::nn
