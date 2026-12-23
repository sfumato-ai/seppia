#pragma once

#include "kernels/blas/blas.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "nn/ctx.h"
#include "nn/tensor.h"
#include "seppia/gpu_facts.h"
#include "seppia/weights.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::nn {

enum class HeadPath : std::uint8_t {
    exl3_gemv,
    mxfp8_lt,
    block_gemm_120a,
    mx_mma,
    head_gemv,
    fp8_a16,
    gemv,
    small_gemm_q8_strip,
    mx_mma_strip,
    gemv_strip,
    bf16_dequant,
};

HeadPath pick_head_path(const weights::Dense& w, int rows, const gpu::Facts& facts,
                        const gpu::Paths& paths, bool allow_mxfp8_lt = true) noexcept;

struct LmHead {
    weights::Dense w{};
    const gpu::Facts* facts = nullptr;
    const gpu::Paths* paths = nullptr;
    std::size_t blas_workspace_bytes = kernels::blas::k_default_workspace_bytes;

    constexpr int vocab_size() const noexcept { return w.rows; }
    constexpr int in_features() const noexcept { return w.cols; }
    constexpr bool supports_pruned() const noexcept {
        return kernels::head::pruned::supports_weights(w);
    }

    Tensor<float> operator()(Ctx& c, Tensor<const __nv_bfloat16> x) const {
        auto logits = c.alloc<float>(x.rows, vocab_size());
        forward(c, x, logits);
        return logits;
    }
    void forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<float> logits) const;
};

struct Sampler {
    kernels::head::SamplingParams params{};

    static constexpr kernels::head::WorkspaceBytes workspace_bytes(int max_m) noexcept {
        return kernels::head::workspace_bytes(max_m);
    }

    void argmax(Ctx& c, Tensor<const float> logits, std::int32_t* out,
                std::int64_t stride_elems = 0, const kernels::head::Workspace& ws = {}) const;

    void sample(Ctx& c, Tensor<const float> logits, kernels::head::SamplerRng& rng,
                std::int32_t* out, std::int64_t stride_elems = 0,
                const kernels::head::Workspace& ws = {}) const;

    void verify(Ctx& c, Tensor<const float> target_logits, const draft::Proposal& proposal,
                kernels::head::SamplerRng& rng, kernels::head::AcceptResult* out,
                std::int64_t stride_elems = 0,
                const kernels::head::VerifyScratch& verify_scratch = {},
                const kernels::head::Workspace& ws = {}) const;
};

static_assert(std::is_trivially_copyable_v<LmHead>);
static_assert(!std::is_polymorphic_v<LmHead>);
static_assert(std::is_trivially_copyable_v<Sampler>);
static_assert(!std::is_polymorphic_v<Sampler>);

}
