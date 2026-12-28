#pragma once

#include "kernels/blas/blas.h"
#include "kernels/moe/cache.h"
#include "kernels/moe/moe.h"
#include "nn/ctx.h"
#include "nn/dispatch.h"
#include "nn/tensor.h"
#include "seppia/gpu_facts.h"
#include "seppia/model_config.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>

namespace seppia::nn {

using PrefillMissStage = kernels::PrefillMissStage;

constexpr kernels::moe::Shape moe_shape(const ModelConfig& cfg,
                                        bool has_softcap = false) noexcept {
    return kernels::moe::Shape{
        .hidden = cfg.hidden,
        .inter = cfg.inter_size,
        .experts = cfg.experts,
        .top_k = cfg.top_k,
        .softcap_act = has_softcap,
        .swiglu_limit = cfg.swiglu_limit,
    };
}

inline bool can_split_moe_fill(int rows, const kernels::moe::cache::Table& cache,
                               const weights::Expert& experts, bool fused_s8tc, bool aux_ready,
                               bool pdl) noexcept {
    return cache.active() &&
           kernels::moe::can_split_moe_fill(rows, cache.live_slots, cache.experts,
                                            cache.plane_count, fused_s8tc, aux_ready, pdl) &&
           cache.planes[0].dst == experts.w13 && cache.planes[1].dst == experts.w2;
}

struct MoE {
    weights::Expert experts{};
    const Bf16* router_w = nullptr;
    const float* router_bias = nullptr;
    const gpu::Facts* facts = nullptr;
    const gpu::Paths* paths = nullptr;
    kernels::moe::Shape shape{};
    std::size_t blas_workspace_bytes = kernels::blas::k_default_workspace_bytes;
    const kernels::moe::ExpertLora* lora = nullptr;
    RouterScore router_score = RouterScore::sigmoid;
    float routed_scaling_factor = 1.0f;
    const float* router_bias_alt = nullptr;

    kernels::moe::WorkspaceBytes workspace_bytes(int max_m, int max_prefill_tokens) const noexcept;

    void decode(Ctx& c, Tensor<const Bf16> x, const std::int32_t* idx, const float* wts,
                const float* conv_w, float* conv_state, float* out_f32,
                float* conv_hist_f32 = nullptr, const std::uint64_t* tree_mask = nullptr,
                const kernels::moe::Workspace& ws = {}, Event down_ready = nullptr,
                const std::int32_t* lora_idx = nullptr) const;

    void decode_chunked(Ctx& c, Tensor<const Bf16> x, const std::int32_t* idx, const float* wts,
                        float* out_f32, const kernels::moe::Workspace& ws = {},
                        const std::int32_t* lora_idx = nullptr) const;

    bool can_prefill_routed(int tokens, const kernels::moe::cache::Table* cache = nullptr,
                            const PrefillMissStage* prefill_miss_stage = nullptr) const noexcept;

    void prefill_routed(Ctx& c, Tensor<const Bf16> x, const float* router_logits,
                        Tensor<Bf16> down_out, Tensor<float> wts_out,
                        const kernels::moe::Workspace& ws = {},
                        const kernels::moe::cache::Table* cache = nullptr,
                        std::optional<RouterScore> score = std::nullopt,
                        const std::uint8_t* alt_bias_mask = nullptr,
                        const PrefillMissStage* prefill_miss_stage = nullptr,
                        std::int32_t* top_idx_out = nullptr) const;

    void prefill(Ctx& c, Tensor<const Bf16> x, const float* router_logits, Tensor<Bf16> out,
                 const kernels::moe::Workspace& ws = {},
                 const kernels::moe::cache::Table* cache = nullptr,
                 std::optional<RouterScore> score = std::nullopt,
                 const std::uint8_t* alt_bias_mask = nullptr,
                 const PrefillMissStage* prefill_miss_stage = nullptr,
                 std::int32_t* top_idx_out = nullptr) const;

    Tensor<Bf16> prefill(Ctx& c, Tensor<const Bf16> x, const float* router_logits,
                         const kernels::moe::Workspace& ws = {},
                         const kernels::moe::cache::Table* cache = nullptr,
                         std::optional<RouterScore> score = std::nullopt,
                         const std::uint8_t* alt_bias_mask = nullptr,
                         const PrefillMissStage* prefill_miss_stage = nullptr,
                         std::int32_t* top_idx_out = nullptr) const {
        auto out = c.alloc<Bf16>(x.rows, x.cols);
        prefill(c, x, router_logits, out, ws, cache, score, alt_bias_mask, prefill_miss_stage,
                top_idx_out);
        return out;
    }
};

static_assert(std::is_trivially_copyable_v<MoE>);
static_assert(!std::is_polymorphic_v<MoE>);

}  // namespace seppia::nn
