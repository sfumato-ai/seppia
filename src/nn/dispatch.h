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

inline constexpr int k_w4a4_min_tokens = 16;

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

namespace detail {

inline weights::Dense probe_dense_for_measure(const weights::Dense& w) noexcept {
    alignas(16) static constexpr std::byte k_measure_ptr[16]{};
    weights::Dense out = w;
    if (out.data == nullptr) {
        out.data = k_measure_ptr;
        if (out.scales == nullptr && weights::format_spec(w.format).needs_scales) {
            out.scales = k_measure_ptr;
        }
    }
    return out;
}

}  // namespace detail

constexpr kernels::moe::LaunchConfig moe_launch_config(const gpu::Facts& facts,
                                                       const gpu::Paths& paths = {}) noexcept {
    return kernels::moe::LaunchConfig{
        .cc = facts.cc(),
        .sms = facts.sms,
        .smem_block_optin_bytes = facts.smem_block_optin_bytes,
        .has_fp8 = facts.has_fp8,
        .has_clusters = facts.has_clusters,
        .pdl = paths.pdl && facts.has_pdl,
        .l2_evict_first = paths.l2_evict_first && facts.has_l2_evict_first,
        .block_scaled_mma = paths.moe_mma == gpu::MoeMmaPath::block_scaled_120a &&
                            facts.has_block_scaled_mma,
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

struct LinearDispatchArgs {
    const weights::Dense& w;
    int rows = 0;
    const gpu::Facts& facts;
    const gpu::Paths& paths;
    bool x_aligned16 = true;
    const QuantAct* prefill_act = nullptr;
    bool allow_block_scaled_lt = true;
    bool allow_native_wide = true;
    bool prefer_a16_decode = false;
};

struct HeadDispatchArgs {
    const weights::Dense& w;
    int rows = 0;
    const gpu::Facts& facts;
    const gpu::Paths& paths;
    bool allow_mxfp8_lt = true;
    bool x_aligned16 = true;
};

struct MoeDispatchArgs {
    weights::QuantFormat format = weights::QuantFormat::bf16;
    weights::GateUpLayout layout = weights::GateUpLayout::split;
    bool is_gate_up = true;
    int rows = 0;
    const kernels::moe::LaunchConfig& launch;
    const weights::MoeShape& shape;
    bool force_bf16 = false;
    bool has_non_nvfp4_factor = false;
};

struct MlpDispatchArgs {
    const weights::Dense& fc1_w;
    const weights::Dense& up_w;
    Activation act = Activation::swiglu;
    bool has_bias = false;
    float act_clamp = 0.0f;
    int hidden = 0;
    int rows = 0;
    const gpu::Facts& facts;
    const gpu::Paths& paths;
    bool allow_native_wide = true;
    bool prefer_a16_decode = false;
};

struct LinearStepPlan {
    LinearPath path = LinearPath::bf16_dequant;
    int step = 0;
};

LinearPath pick_linear_path(const LinearDispatchArgs& args) noexcept;
LinearStepPlan pick_linear_step(const LinearDispatchArgs& args, int max_chunk_rows) noexcept;
HeadPath pick_head_path(const HeadDispatchArgs& args) noexcept;
PrefillGemmKind pick_moe_path(const MoeDispatchArgs& args) noexcept;
SplitMlpPath pick_mlp_path(const MlpDispatchArgs& args) noexcept;

weights::ActMode preferred_quant_act_kind(const weights::Dense& w, int rows,
                                          const gpu::Facts& facts, const gpu::Paths& paths,
                                          bool allow_block_scaled_lt = true) noexcept;

bool supports_fused_quant_act(const weights::Dense& w, int rows, weights::ActMode kind,
                              const gpu::Facts& facts, const gpu::Paths& paths,
                              bool allow_block_scaled_lt = true,
                              bool prefer_a16_decode = false) noexcept;

enum class HeadSamplePath : std::uint8_t {
    dense_logits = 0,
    pruned_argmax,
    pruned_topk,
    s8tc_q6k_topk,
    exl3_gemv_topk,
    gemv_topk,
};

struct HeadSampleQuery {
    int m = 1;
    int top_k = 0;
    int pruned_max_m = 8;
    int pruned_max_k = 64;
    bool has_pruned = false;
    bool has_s8tc_q6k = false;
    bool has_exl3_topk = false;
    bool has_gemv_topk = false;
};

constexpr HeadSamplePath pick_head_path(const HeadSampleQuery& q) noexcept {
    if (q.m <= 0 || q.top_k <= 0) return HeadSamplePath::dense_logits;
    const bool pruned_ok = q.has_pruned && q.m <= q.pruned_max_m && q.top_k <= q.pruned_max_k;
    if (q.top_k == 1) {
        if (pruned_ok) return HeadSamplePath::pruned_argmax;
        if (q.has_s8tc_q6k) return HeadSamplePath::s8tc_q6k_topk;
        if (q.has_exl3_topk) return HeadSamplePath::exl3_gemv_topk;
        if (q.has_gemv_topk) return HeadSamplePath::gemv_topk;
        return HeadSamplePath::dense_logits;
    }
    if (q.has_s8tc_q6k && q.m > 1) return HeadSamplePath::s8tc_q6k_topk;
    if (pruned_ok) return HeadSamplePath::pruned_topk;
    if (q.has_s8tc_q6k) return HeadSamplePath::s8tc_q6k_topk;
    if (q.has_exl3_topk) return HeadSamplePath::exl3_gemv_topk;
    if (q.has_gemv_topk) return HeadSamplePath::gemv_topk;
    return HeadSamplePath::dense_logits;
}

constexpr bool supports_graphed_tree_verify(const HeadSampleQuery& q,
                                            bool has_dense_logits) noexcept {
    if (q.m <= 0) return false;
    if (has_dense_logits) return true;
    return pick_head_path(q) != HeadSamplePath::dense_logits;
}

struct MoePrefillQuery {
    bool is_prefill = false;
    int tokens = 0;
    int decode_limit = 0;
    bool cache_active = false;
    int live_slots = 0;
    int fetch_scratch_slots = 0;
    int experts = 0;
    int top_k = 0;
    bool allow_chunked_decode = false;
    int max_chunked_tokens = 64;
};

constexpr bool fits_moe_decode_cache(bool cache_active, int live_slots, int fetch_scratch_slots,
                                     int experts, int tokens, int top_k) noexcept {
    if (!cache_active || live_slots >= experts) return true;
    return static_cast<std::int64_t>(tokens) * top_k <=
           static_cast<std::int64_t>(live_slots) + fetch_scratch_slots;
}

constexpr bool use_prefill_moe_path(const MoePrefillQuery& q) noexcept {
    const bool fits = fits_moe_decode_cache(q.cache_active, q.live_slots, q.fetch_scratch_slots,
                                            q.experts, q.tokens, q.top_k);
    if (q.is_prefill || !fits) return true;
    if (q.allow_chunked_decode && q.tokens <= q.max_chunked_tokens) return false;
    return q.tokens > q.decode_limit;
}

}  // namespace seppia::nn
