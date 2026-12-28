#pragma once

#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "nn/ctx.h"
#include "nn/dispatch.h"
#include "nn/norm.h"
#include "nn/tensor.h"
#include "seppia/gpu_facts.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <type_traits>

namespace seppia::nn {

QuantAct prepare_quant_act(Ctx& c, Tensor<const Bf16> x,
                           std::span<const weights::Dense* const> ws, const gpu::Facts& facts,
                           const gpu::Paths& paths);

inline QuantAct prepare_quant_act(Ctx& c, Tensor<const Bf16> x,
                                  std::initializer_list<const weights::Dense*> ws,
                                  const gpu::Facts& facts, const gpu::Paths& paths) {
    return prepare_quant_act(c, x, std::span<const weights::Dense* const>(ws.begin(), ws.size()),
                             facts, paths);
}

struct Linear {
    weights::Dense w{};
    const Bf16* bias = nullptr;
    const gpu::Facts* facts = nullptr;
    const gpu::Paths* paths = nullptr;
    int chunk_rows = 4096;
    std::size_t blas_workspace_bytes = kernels::blas::k_default_workspace_bytes;
    bool allow_native_wide = true;
    bool prefer_a16_decode = true;

    constexpr int out_features() const noexcept { return w.rows; }
    constexpr int in_features() const noexcept { return w.cols; }
    constexpr bool has_bias() const noexcept { return bias != nullptr; }

    Tensor<Bf16> operator()(Ctx& c, Tensor<const Bf16> x,
                            const QuantAct* prefill_act = nullptr) const {
        auto y = c.alloc<Bf16>(x.rows, out_features());
        forward(c, x, y, prefill_act);
        return y;
    }
    void forward(Ctx& c, Tensor<const Bf16> x, Tensor<Bf16> y,
                 const QuantAct* prefill_act = nullptr) const;
    void forward_with_epilogue(Ctx& c, Tensor<const Bf16> x, Tensor<Bf16> y,
                               kernels::dense::DenseEpilogue epi,
                               const QuantAct* prefill_act = nullptr) const;

    Tensor<Bf16> operator()(Ctx& c, RmsNormRef norm, Tensor<const Bf16> x) const {
        auto y = c.alloc<Bf16>(x.rows, out_features());
        forward(c, norm, x, y);
        return y;
    }
    void forward(Ctx& c, RmsNormRef norm, Tensor<const Bf16> x, Tensor<Bf16> y) const;

    void add_to(Ctx& c, Tensor<const Bf16> x, Tensor<Bf16> h,
                const QuantAct* prefill_act = nullptr) const;
    void add_to(Ctx& c, RmsNormRef norm, Tensor<const Bf16> x, Tensor<Bf16> h) const;
};

static_assert(std::is_trivially_copyable_v<Linear>);
static_assert(!std::is_polymorphic_v<Linear>);

}  // namespace seppia::nn
