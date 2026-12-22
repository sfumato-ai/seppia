#pragma once

#include "core/math.h"
#include "seppia/expert_types.h"
#include "kernels/common/s8tc_moe_layout.h"
#include "seppia/gpu_facts.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>

namespace seppia::kernels {

inline constexpr int k_wgemm_q8_tn = 128;

constexpr int wgemm_q8_k_align(ExpertFormat fmt) noexcept {
    switch (fmt) {
        case ExpertFormat::q8_0:
        case ExpertFormat::iq4_nl:
        case ExpertFormat::mxfp4:
            return 128;
        case ExpertFormat::iq4_xs:
        case ExpertFormat::q4_k:
        case ExpertFormat::q5_k:
        case ExpertFormat::q6_k:
        case ExpertFormat::q3_k:
            return 256;
        default:
            return 0;
    }
}

constexpr bool wgemm_q8_supported_shape(ExpertFormat fmt, GateUpLayout layout, bool is_up, int m,
                                        int n, int k, bool is_swiglu = true) noexcept {
    if (m <= 0 || n <= 0 || k <= 0) return false;
    if (is_up) {
        if (layout == GateUpLayout::nongated) {
            if (fmt != ExpertFormat::mxfp4 || is_swiglu) return false;
        } else if (!is_swiglu) {
            return false;
        }
    }
    const int k_align = wgemm_q8_k_align(fmt);
    if (k_align == 0) return false;
    return (k % k_align) == 0 && (n % k_wgemm_q8_tn) == 0;
}

constexpr bool supports_s8tc_decode_shape(ExpertFormat w13_fmt, ExpertFormat w2_fmt,
                                          GateUpLayout gate_up, int m, int hidden, int inter,
                                          int experts, int top_k, bool is_swiglu = true) noexcept {
    if (m <= 1 || m > 64) return false;
    if (gate_up == GateUpLayout::nongated || !is_swiglu) return false;
    if (hidden <= 0 || inter <= 0 || experts <= 0 || top_k <= 0) return false;
    if (m * top_k > 512 || (inter % 32) != 0) return false;
    return supports_moe_s8tc_gate_up(w13_fmt, gate_up, inter, hidden) &&
           supports_moe_s8tc(w2_fmt, hidden, inter);
}

inline bool is_split_q8_0_weight(const weights::Dense& w) noexcept {
    return w.format == weights::DenseFormat::q8_0 && w.layout == weights::DenseLayout::row_major &&
           w.scales != nullptr && w.row_map == nullptr && w.data != nullptr &&
           (reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u;
}

inline bool supports_q8_tc_gemm_shape(const weights::Dense& w, const gpu::Facts& facts) noexcept {
    if (facts.cc_major < 8) return false;
    if (w.format != weights::DenseFormat::q8_0 || w.layout != weights::DenseLayout::row_major) {
        return false;
    }
    if (w.row_map != nullptr || w.zeros != nullptr || w.group_elems != 0 || w.data == nullptr) {
        return false;
    }
    if (w.rows < 64 || w.cols < 256 || (w.cols % 64) != 0) return false;
    if (w.scales != nullptr) {
        if ((reinterpret_cast<std::uintptr_t>(w.data) & 15u) != 0u ||
            (reinterpret_cast<std::uintptr_t>(w.scales) & 3u) != 0u) {
            return false;
        }
    } else if ((reinterpret_cast<std::uintptr_t>(w.data) & 3u) != 0u) {
        return false;
    }
    return true;
}

namespace moe {

inline constexpr int k_max_decode_m = 8;
inline constexpr int k_mxfp4_max_decode_m = 32;
inline constexpr int k_mxfp4_max_slots = 320;
inline constexpr int k_nvfp4_max_decode_m = 32;
inline constexpr int k_nvfp4_max_slots = 256;
inline constexpr int k_s8tc_max_decode_m = 64;
inline constexpr int k_s8tc_max_slots = 512;
inline constexpr int k_exl3_moe_max_m = 16;
inline constexpr int k_exl3_moe_max_topk = 16;
inline constexpr int k_exl3_v2_max_slots = 128;
inline constexpr int k_exl3_v2_max_experts = 512;
inline constexpr int k_tile_rows_decode = 16;

constexpr int down_tiles(int hidden) noexcept {
    return hidden > 0 ? math::ceil_div(hidden, k_tile_rows_decode) : 0;
}

constexpr bool is_supported_exl3_moe_bits(int bits) noexcept {
    return bits == 2 || bits == 3 || bits == 4;
}

constexpr bool supports_nvfp4_bf16tc_decode_shape(const weights::Expert& expert,
                                                  const MoeShape& shape) noexcept {
    if (expert.gate_up == GateUpLayout::nongated || shape.act != MoeAct::swiglu) return false;
    if (shape.hidden <= 0 || shape.inter <= 0 || shape.experts <= 0 || shape.top_k <= 0) {
        return false;
    }
    if ((shape.hidden % 32) != 0 || (shape.inter % 32) != 0) return false;
    return expert.w13_format == ExpertFormat::nvfp4 && expert.w2_format == ExpertFormat::nvfp4;
}

constexpr bool supports_mxfp4_decode_shape(const weights::Expert& expert,
                                           const MoeShape& shape) noexcept {
    if (!is_supported_moe_act_layout(expert.gate_up, shape.act)) return false;
    if (expert.w13_format != ExpertFormat::mxfp4 || expert.w2_format != ExpertFormat::mxfp4) {
        return false;
    }
    if (expert.w13_layout != ExpertLayout::row_major) return false;
    if (expert.w2_layout == ExpertLayout::mxfp4_col_g32) {
        if ((shape.hidden % 64) != 0) return false;
    } else if (expert.w2_layout != ExpertLayout::row_major) {
        return false;
    }
    return shape.hidden > 0 && shape.inter > 0 && shape.experts > 0 && shape.top_k > 0 &&
           (shape.hidden % 32) == 0 && (shape.inter % 32) == 0;
}

constexpr bool supports_exl3_v2_decode_shape(const weights::Expert& expert,
                                             const MoeShape& shape) noexcept {
    if (shape.swiglu_limit > 0.0f) return false;
    if (!is_supported_moe_act_layout(expert.gate_up, shape.act)) return false;
    if (expert.w13_format != ExpertFormat::exl3 || expert.w2_format != ExpertFormat::exl3) {
        return false;
    }
    if (!is_supported_exl3_moe_bits(expert.exl3_w13_bits) ||
        !is_supported_exl3_moe_bits(expert.exl3_w2_bits)) {
        return false;
    }
    if (expert.exl3_codebook != static_cast<uint8_t>(Exl3Codebook::mcg)) return false;
    constexpr uint8_t k_req = k_exl3_flag_shared_w13_suh | k_exl3_flag_moe_strips;
    if ((expert.exl3_flags & k_req) != k_req) return false;
    if (shape.hidden <= 0 || shape.inter <= 0 || (shape.hidden % 128) != 0 ||
        (shape.inter % 128) != 0) {
        return false;
    }
    if (shape.top_k < 1 || shape.top_k > k_exl3_moe_max_topk) return false;
    return shape.experts >= 1 && shape.experts <= k_exl3_v2_max_experts;
}

constexpr bool can_split_moe_fill(int rows, int live_slots, int experts, int plane_count,
                                  bool fused_s8tc, bool aux_ready, bool pdl) noexcept {
    return rows > 1 && rows <= k_max_decode_m && live_slots < experts && plane_count == 2 &&
           fused_s8tc && aux_ready && !pdl;
}

constexpr int clamp_decode_rows(int max_rows, int max_slots, int top_k) noexcept {
    const int by_slots = max_slots / top_k;
    const int lim = by_slots < max_rows ? by_slots : max_rows;
    return lim > 1 ? lim : 1;
}

constexpr int decode_chunk_limit(const weights::Expert& experts, const MoeShape& shape,
                                 bool has_conv = false, bool has_tree_mask = false,
                                 bool has_lora_up = false,
                                 bool has_lora_down = false) noexcept {
    if (has_conv || has_tree_mask || shape.hidden <= 0 || shape.inter <= 0 ||
        shape.experts <= 0 || shape.top_k <= 0) {
        return k_max_decode_m;
    }
    if (!has_lora_down && experts.w13_layout == ExpertLayout::s8tc_16x256 &&
        experts.w2_layout == ExpertLayout::s8tc_16x256 &&
        supports_s8tc_decode_shape(experts.w13_format, experts.w2_format, experts.gate_up, 2,
                                   shape.hidden, shape.inter, shape.experts, shape.top_k,
                                   shape.act == MoeAct::swiglu)) {
        return clamp_decode_rows(k_s8tc_max_decode_m, k_s8tc_max_slots, shape.top_k);
    }
    if (!has_lora_down && supports_nvfp4_bf16tc_decode_shape(experts, shape)) {
        return clamp_decode_rows(k_nvfp4_max_decode_m, k_nvfp4_max_slots, shape.top_k);
    }
    if (!has_lora_up && !has_lora_down && supports_mxfp4_decode_shape(experts, shape)) {
        return clamp_decode_rows(k_mxfp4_max_decode_m, k_mxfp4_max_slots, shape.top_k);
    }
    if (!has_lora_up && !has_lora_down && supports_exl3_v2_decode_shape(experts, shape)) {
        return clamp_decode_rows(k_exl3_moe_max_m, k_exl3_v2_max_slots, shape.top_k);
    }
    return k_max_decode_m;
}

}  // namespace moe

}  // namespace seppia::kernels
