#pragma once

#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/cache.h"
#include "kernels/moe/moe.h"
#include "moe/spill.h"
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
                               const weights::Expert& experts,
                               weights::MoeSplitFillCaps caps) noexcept {
    return cache.active() &&
           kernels::moe::can_split_moe_fill(rows, cache.live_slots, cache.experts,
                                            cache.plane_count, caps) &&
           cache.planes[0].dst == experts.w13 && cache.planes[1].dst == experts.w2;
}

struct MoeDecodeArgs {
    Tensor<const Bf16> x{};
    const std::int32_t* idx = nullptr;
    const float* wts = nullptr;
    float* out_f32 = nullptr;
    const float* conv_w = nullptr;
    float* conv_state = nullptr;
    float* conv_hist_f32 = nullptr;
    const std::uint64_t* tree_mask = nullptr;
    kernels::moe::Workspace ws{};
    Event down_ready = nullptr;
    const std::int32_t* lora_idx = nullptr;
};

struct MoePrefillArgs {
    Tensor<const Bf16> x{};
    Tensor<const float> router_logits{};
    Tensor<Bf16> out{};
    Tensor<Bf16> down_out{};
    Tensor<float> wts_out{};
    kernels::moe::Workspace ws{};
    const kernels::moe::cache::Table* cache = nullptr;
    std::optional<RouterScore> score = std::nullopt;
    const std::uint8_t* alt_bias_mask = nullptr;
    const weights::PrefillMissStage* prefill_miss_stage = nullptr;
    Tensor<std::int32_t> top_idx_out{};
};

struct SpillRoute {
    bool run_decode = false;
    bool run_prefill = false;
};

[[nodiscard]] inline SpillRoute route_spill_moe(
    const Ctx& c, bool is_prefill, int tokens,
    const moe::Spill::PrefillScope* active_prefill) noexcept {
    if (!is_prefill) return {.run_decode = true, .run_prefill = false};
    if (c.is_measuring()) {
        return {.run_decode = (tokens <= moe::k_spill_max_decode_rows), .run_prefill = true};
    }
    const bool staged = active_prefill != nullptr && active_prefill->is_staged();
    const bool prefill = staged || tokens > moe::k_spill_max_decode_rows;
    return {.run_decode = !prefill, .run_prefill = prefill};
}

struct SpillPrefill {
    weights::PrefillMissStage stage{};
    Tensor<std::int32_t> top_idx{};

    [[nodiscard]] const weights::PrefillMissStage* stage_ptr() const & noexcept {
        return top_idx.empty() ? nullptr : &stage;
    }
    const weights::PrefillMissStage* stage_ptr() const && = delete;
};

[[nodiscard]] inline SpillPrefill stage_spill_prefill(
    Ctx& c, moe::Spill::PrefillScope* active_prefill, int spill_index, int tokens, int top_k) {
    SpillPrefill out{};
    out.top_idx = c.alloc<std::int32_t>(tokens, top_k);
    if (!c.is_measuring() && active_prefill != nullptr && active_prefill->is_staged()) {
        out.stage = active_prefill->stage_layer(spill_index, c.stream);
    }
    return out;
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

    void decode(Ctx& c, const MoeDecodeArgs& args) const;

    void decode_chunked(Ctx& c, const MoeDecodeArgs& args) const;

    bool can_prefill_routed(int tokens, const kernels::moe::cache::Table* cache = nullptr,
                            const weights::PrefillMissStage* prefill_miss_stage = nullptr) const noexcept;

    void prefill_routed(Ctx& c, const MoePrefillArgs& args) const;

    void prefill(Ctx& c, const MoePrefillArgs& args) const;
};

static_assert(std::is_trivially_copyable_v<MoE>);

struct MoeLayerWeights {
    const Bf16* router_w = nullptr;
    weights::Expert experts{};
    kernels::moe::ExpertLora expert_lora{};
    weights::Dense shared_gate{};
    weights::Dense shared_up{};
    weights::Dense shared_down{};
    weights::Dense shared_gate_inp{};
    kernels::moe::cache::Table cache{};
    int spill_index = -1;
};

struct MoeLayerArgs {
    const gpu::Facts* facts = nullptr;
    const gpu::Paths* paths = nullptr;
    kernels::moe::Shape shape{};
    int shared_inter = 0;
    float rms_norm_eps = 1e-6f;
    RouterScore router_score = RouterScore::softmax;

    Tensor<const Bf16> x{};
    Tensor<Bf16> h{};
    const float* next_norm_w = nullptr;
    Tensor<Bf16> next_norm_out{};
    const float* cvec_dir = nullptr;

    bool is_prefill = false;
    const std::int32_t* active_rows_dev = nullptr;
    bool want_next_q8 = false;
    bool* next_q8_ready_out = nullptr;

    kernels::dense::Workspace router_ws{};
    kernels::moe::Workspace moe_ws{};
    const moe::Cache* moe_cache = nullptr;
    moe::Spill* spill_moe = nullptr;
    moe::Spill::PrefillScope* active_spill_prefill = nullptr;
    const void* next_prefetch_ptr = nullptr;
    std::size_t next_prefetch_bytes = 0;

    Stream aux_stream = nullptr;
    cuda::Event* fork_event = nullptr;
    cuda::Event* join_event = nullptr;
};

void run_moe_layer(Ctx& c, const MoeLayerWeights& mw, const MoeLayerArgs& args);

}  // namespace seppia::nn
