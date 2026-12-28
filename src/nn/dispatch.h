#pragma once

#include "kernels/moe/moe.h"
#include "seppia/gpu_facts.h"
#include "seppia/types.h"
#include "seppia/weights.h"
#include "weights/tile_layout.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::nn {

enum class StepPhase : std::uint8_t {
    decode = 0,
    verify = 1,
    prefill = 2,
};

constexpr StepPhase step_phase(int tokens) noexcept {
    if (tokens <= 1) return StepPhase::decode;
    if (tokens <= 32) return StepPhase::verify;
    return StepPhase::prefill;
}

enum class LinearPath : std::uint8_t {
    bf16_row1,
    mxfp8_lt,
    nvfp4_lt,
    block_gemm_120a,
    mx_mma,
    fp8_a16,
    gemv,
    native_fp8,
    native_wide,
    q8_tc,
    fp8_dequant,
    w8a8,
    small_gemm_q8,
    bf16_dequant,
};

enum class HeadPath : std::uint8_t {
    exl3_gemv,
    mxfp8_lt,
    block_gemm_120a,
    mx_mma,
    fp8_a16,
    gemv,
    small_gemm_q8_strip,
    mx_mma_strip,
    gemv_strip,
    bf16_dequant,
};

enum class PrefillGemmKind : std::uint8_t {
    nvfp4,
    mxfp4_120a,
    mxfp8_120a,
    fp8,
    q8,
    int8,
    bf16,
};

enum class SplitMlpPath : std::uint8_t {
    fused_mx_mma_pair,
    separate_linear_swiglu,
};

struct QuantAct {
    weights::ActMode kind = weights::ActMode::none;
    const void* data = nullptr;
    const void* scales = nullptr;
    std::size_t ws_bytes = 0;
    int rows = 0;
    int cols = 0;
    bool has_sum = false;
    bool has_bf16_source = true;

    constexpr bool valid() const noexcept { return kind != weights::ActMode::none; }

    static constexpr QuantAct fused(weights::ActMode kind, const void* data, const void* scales,
                                    int rows, int cols, std::size_t ws_bytes = 0,
                                    bool has_sum = false) noexcept {
        return QuantAct{kind, data, scales, ws_bytes, rows, cols, has_sum, false};
    }
};
static_assert(std::is_trivially_copyable_v<QuantAct>);
static_assert(!std::is_polymorphic_v<QuantAct>);

#if defined(SEPPIA_HAS_SM120A) || !defined(SEPPIA_HAS_CUDA)
inline constexpr bool k_dispatch_has_sm120a = true;
#else
inline constexpr bool k_dispatch_has_sm120a = false;
#endif

constexpr kernels::moe::LaunchConfig moe_policy(const gpu::Facts& facts,
                                                const gpu::Paths& paths = {}) noexcept {
    return kernels::moe::LaunchConfig{
        .cc = facts.cc(),
        .sms = facts.sms,
        .smem_block_optin_bytes = facts.smem_block_optin_bytes,
        .has_fp8 = facts.has_fp8,
        .has_clusters = facts.has_clusters,
        .pdl = paths.pdl && facts.has_pdl,
        .l2_evict_first = paths.l2_evict_first && facts.has_l2_evict_first,
        .block_scaled_mma =
            paths.moe_mma == gpu::MoeMmaPath::block_scaled_120a && facts.has_block_scaled_mma,
        .split_down = paths.moe_down == gpu::MoeDownPath::split_k,
    };
}

constexpr bool supports_row_dequant_8bit_format(const weights::Dense& w) noexcept {
    const weights::FormatSpec spec = weights::format_spec(w.format);
    if (!weights::has_cap(spec.caps, weights::QuantCap::row_dequant_8bit)) return false;
    if (w.format == weights::QuantFormat::mxfp4) {
        return w.layout == weights::DenseLayout::row_major && (w.cols % spec.qk) == 0;
    }
    if (w.format == weights::QuantFormat::int4) {
        return w.layout == weights::DenseLayout::row_major && w.group_elems == 128 &&
               w.scales != nullptr && (w.cols % 128) == 0;
    }
    if (w.format == weights::QuantFormat::nvfp4) {
        return w.layout == weights::DenseLayout::row_major &&
               (w.data == nullptr || w.scales != nullptr) && (w.cols % spec.qk) == 0;
    }
    if (w.format == weights::QuantFormat::exl3) {
        return w.strip_map == nullptr && (w.rows % 128) == 0 && (w.cols % 128) == 0 &&
               (w.exl3_bits == 2 || w.exl3_bits == 3 || w.exl3_bits == 4 || w.exl3_bits == 6 ||
                w.exl3_bits == 8) &&
               w.exl3_codebook == static_cast<std::uint8_t>(weights::Exl3Codebook::mcg);
    }
    return (w.cols % spec.qk) == 0;
}

bool can_w8a8_linear(const weights::Dense& w) noexcept;
bool can_prefill_fp8_dequant(const weights::Dense& w, int step, const gpu::Facts& facts,
                             bool prefer_a16_decode = true) noexcept;
bool supports_block_gemm_120a_dispatch(const weights::Dense& w, int m, const gpu::Facts& facts,
                                       const gpu::Paths& paths,
                                       bool allow_small_nvfp4 = false) noexcept;
bool supports_mx_mma_dispatch(const weights::Dense& w, int m, const gpu::Facts& facts,
                              const gpu::Paths& paths, bool pair_rows = false) noexcept;
bool supports_mx_mma_pair_dispatch(const weights::Dense& w_gate, const weights::Dense& w_up, int m,
                                   const gpu::Facts& facts, const gpu::Paths& paths) noexcept;

LinearPath pick_linear_path(const weights::Dense& w, int step, const gpu::Facts& facts,
                            const gpu::Paths& paths, bool x_aligned16 = true,
                            const QuantAct* prefill_act = nullptr,
                            bool allow_block_scaled_lt = true, bool allow_native_wide = true,
                            bool prefer_a16_decode = true) noexcept;

inline LinearPath pick_linear_path(const weights::Dense& w, int step, const gpu::Facts& facts,
                                   const gpu::Paths& paths, StepPhase phase,
                                   bool x_aligned16 = true, const QuantAct* prefill_act = nullptr,
                                   bool allow_block_scaled_lt = true,
                                   bool allow_native_wide = true) noexcept {
    return pick_linear_path(w, step, facts, paths, x_aligned16, prefill_act, allow_block_scaled_lt,
                            allow_native_wide, phase != StepPhase::prefill);
}

HeadPath pick_head_path(const weights::Dense& w, int rows, const gpu::Facts& facts,
                        const gpu::Paths& paths, bool allow_mxfp8_lt = true) noexcept;

PrefillGemmKind pick_moe_path(weights::QuantFormat fmt, weights::GateUpLayout layout,
                              bool is_gate_up, int tokens, const kernels::moe::LaunchConfig& policy,
                              const weights::MoeShape& shape, bool force_bf16 = false) noexcept;

inline PrefillGemmKind pick_moe_prefill_gemm(weights::QuantFormat fmt, weights::GateUpLayout layout,
                                             bool is_gate_up, int tokens,
                                             const kernels::moe::LaunchConfig& policy,
                                             const weights::MoeShape& shape,
                                             bool force_bf16 = false) noexcept {
    return pick_moe_path(fmt, layout, is_gate_up, tokens, policy, shape, force_bf16);
}

SplitMlpPath pick_mlp_path(const weights::Dense& fc1_w, const weights::Dense& up_w, Activation act,
                           bool has_bias, float act_clamp, int hidden, int rows,
                           const gpu::Facts& facts, const gpu::Paths& paths,
                           bool allow_native_wide = true, bool prefer_a16_decode = true) noexcept;

weights::ActMode preferred_quant_act_kind(const weights::Dense& w, int rows,
                                          const gpu::Facts& facts, const gpu::Paths& paths,
                                          bool allow_block_scaled_lt = true) noexcept;

bool supports_fused_quant_act(const weights::Dense& w, int rows, weights::ActMode kind,
                              const gpu::Facts& facts, const gpu::Paths& paths,
                              bool allow_block_scaled_lt = true) noexcept;

}  // namespace seppia::nn
