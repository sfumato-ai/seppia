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
    bool prefer_a16_decode = false;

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

enum class Q8Input : std::uint8_t { none, prepare, ready };

bool any_dp4a_weight(int tokens, std::span<const weights::Dense* const> ws) noexcept;

inline bool any_dp4a_weight(int tokens,
                            std::initializer_list<const weights::Dense*> ws) noexcept {
    return any_dp4a_weight(tokens, std::span<const weights::Dense* const>(ws.begin(), ws.size()));
}

inline kernels::dense::Q8Scratch q8_scratch_if(const Ctx& c, bool enabled, int slot = 0) {
    return enabled ? kernels::dense::q8_1_scratch(c.q8_ws, slot) : kernels::dense::Q8Scratch{};
}

bool prepare_shared_q8(Ctx& c, Tensor<const Bf16> x,
                       std::span<const weights::Dense* const> ws);

inline bool prepare_shared_q8(Ctx& c, Tensor<const Bf16> x,
                              std::initializer_list<const weights::Dense*> ws) {
    return prepare_shared_q8(c, x, std::span<const weights::Dense* const>(ws.begin(), ws.size()));
}

void run_dense_proj(Ctx& c, Tensor<const Bf16> x, const weights::Dense& w, Tensor<Bf16> out,
                    const gpu::Facts& facts, const gpu::Paths& paths, bool x_q8_ready = false,
                    int q8_slot = 0, bool prefer_a16_decode = false);

inline std::size_t dense_l2_warm_bytes(const weights::Dense& w) noexcept {
    if (w.data == nullptr || w.rows <= 0 || w.cols <= 0) return 0;
    if (w.layout == weights::DenseLayout::s8tc_16x32) {
        return kernels::dense::s8tc_matrix_bytes(w.format, w.rows, w.cols);
    }
    if (w.layout != weights::DenseLayout::row_major) return 0;
    const weights::FormatSpec spec = weights::format_spec(w.format);
    if ((w.format == weights::QuantFormat::q8_0 && w.scales != nullptr) ||
        weights::has_cap(spec.caps, weights::QuantCap::dense_tail_cols)) {
        return static_cast<std::size_t>(w.rows) * static_cast<std::size_t>(w.cols);
    }
    if (spec.qk <= 0 || spec.block_bytes == 0 || (w.cols % spec.qk) != 0) return 0;
    return static_cast<std::size_t>(w.rows) * static_cast<std::size_t>(w.cols / spec.qk) *
           spec.block_bytes;
}

}  // namespace seppia::nn
