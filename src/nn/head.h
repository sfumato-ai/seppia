#pragma once

#include "kernels/blas/blas.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "nn/ctx.h"
#include "nn/dispatch.h"
#include "nn/tensor.h"
#include "seppia/gpu_facts.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::nn {

enum class FastHeadMode : std::uint8_t {
    pruned_argmax = 0,
    pruned_topk = 1,
    s8tc_q6k_topk = 2,
    exl3_gemv_topk = 3,
    gemv_topk = 4,
    q6k_topk = 5,
};

struct HeadTopkArgs {
    FastHeadMode mode = FastHeadMode::pruned_argmax;
    int top_k = 1;
    std::int32_t* ids_out = nullptr;
    float* vals_out = nullptr;
    const kernels::head::pruned::Handle* pruned = nullptr;
    const std::int32_t* active_k_dev = nullptr;
    bool round_bf16_out = false;
    const std::int32_t* row_map = nullptr;
    const std::int32_t* strip_map = nullptr;
    int map_strips = 0;
    int mask_limit = 0;
    float* prob_out = nullptr;
};
static_assert(std::is_trivially_copyable_v<HeadTopkArgs>);

struct LmHead {
    weights::Dense w{};
    const gpu::Facts* facts = nullptr;
    const gpu::Paths* paths = nullptr;
    std::size_t blas_workspace_bytes = kernels::blas::k_default_workspace_bytes;
    float output_multiplier = 1.0f;
    float softcap = 0.0f;
    int valid_vocab = 0;

    constexpr int vocab_size() const noexcept { return w.rows; }
    constexpr int effective_vocab() const noexcept { return valid_vocab > 0 ? valid_vocab : w.rows; }
    constexpr int in_features() const noexcept { return w.cols; }
    constexpr bool supports_pruned() const noexcept {
        return kernels::head::pruned::supports_weights(w);
    }

    Tensor<float> operator()(Ctx& c, Tensor<const Bf16> x) const {
        auto logits = c.alloc<float>(x.rows, vocab_size());
        forward(c, x, logits);
        return logits;
    }
    void forward(Ctx& c, Tensor<const Bf16> x, Tensor<float> logits) const;
    void topk(Ctx& c, Tensor<const Bf16> x, const HeadTopkArgs& args) const;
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

    void verify(Ctx& c, Tensor<const float> target_logits, const spec::Proposal& proposal,
                kernels::head::SamplerRng& rng, kernels::head::Acceptance* out,
                std::int64_t stride_elems = 0,
                const kernels::head::VerifyScratch& verify_scratch = {},
                const kernels::head::Workspace& ws = {}) const;
};

static_assert(std::is_trivially_copyable_v<LmHead>);
static_assert(std::is_trivially_copyable_v<Sampler>);

}  // namespace seppia::nn
