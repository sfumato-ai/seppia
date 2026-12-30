#pragma once

#include "seppia/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

namespace seppia::weights {

enum class Container : uint8_t {
    safetensors,
    gguf,
};

enum class Role : uint8_t {
    dense,
    expert,
    vision,
};

enum class QuantFormat : uint8_t {
    f32,
    f16,
    bf16,
    fp8_e4m3,
    fp8 = fp8_e4m3,
    fp8_e5m2,
    fp8_block,
    mxfp8,
    mxfp8_block32,
    mxfp6_e3m2,
    mxfp6_e2m3,
    mxfp4,
    nvfp4,
    int8,
    int4,
    exl3,
    aqlm,
    tq1_0,
    tq2_0,
    q4_0,
    q4_1,
    q5_0,
    q5_1,
    q8_0,
    q8_1,
    q2_0,
    q2_k,
    q3_k,
    q4_k,
    q5_k,
    q6_k,
    q8_k,
    iq1_s,
    iq1_m,
    iq2_xxs,
    iq2_xs,
    iq2_s,
    iq3_xxs,
    iq3_s,
    iq4_nl,
    iq4_xs,
};

inline constexpr auto k_quant_format_names =
    std::to_array<std::pair<std::string_view, QuantFormat>>({
        {"f32", QuantFormat::f32},
        {"f16", QuantFormat::f16},
        {"bf16", QuantFormat::bf16},
        {"fp8", QuantFormat::fp8_e4m3},
        {"fp8_e5m2", QuantFormat::fp8_e5m2},
        {"fp8_block", QuantFormat::fp8_block},
        {"mxfp8", QuantFormat::mxfp8},
        {"mxfp8_block32", QuantFormat::mxfp8_block32},
        {"mxfp6_e3m2", QuantFormat::mxfp6_e3m2},
        {"mxfp6_e2m3", QuantFormat::mxfp6_e2m3},
        {"mxfp4", QuantFormat::mxfp4},
        {"nvfp4", QuantFormat::nvfp4},
        {"int8", QuantFormat::int8},
        {"int4", QuantFormat::int4},
        {"exl3", QuantFormat::exl3},
        {"aqlm", QuantFormat::aqlm},
        {"tq1_0", QuantFormat::tq1_0},
        {"tq2_0", QuantFormat::tq2_0},
        {"q4_0", QuantFormat::q4_0},
        {"q4_1", QuantFormat::q4_1},
        {"q5_0", QuantFormat::q5_0},
        {"q5_1", QuantFormat::q5_1},
        {"q8_0", QuantFormat::q8_0},
        {"q8_1", QuantFormat::q8_1},
        {"q2_0", QuantFormat::q2_0},
        {"q2_k", QuantFormat::q2_k},
        {"q3_k", QuantFormat::q3_k},
        {"q4_k", QuantFormat::q4_k},
        {"q5_k", QuantFormat::q5_k},
        {"q6_k", QuantFormat::q6_k},
        {"q8_k", QuantFormat::q8_k},
        {"iq1_s", QuantFormat::iq1_s},
        {"iq1_m", QuantFormat::iq1_m},
        {"iq2_xxs", QuantFormat::iq2_xxs},
        {"iq2_xs", QuantFormat::iq2_xs},
        {"iq2_s", QuantFormat::iq2_s},
        {"iq3_xxs", QuantFormat::iq3_xxs},
        {"iq3_s", QuantFormat::iq3_s},
        {"iq4_nl", QuantFormat::iq4_nl},
        {"iq4_xs", QuantFormat::iq4_xs},
    });
inline constexpr std::size_t k_quant_format_count = k_quant_format_names.size();
static_assert(k_quant_format_count == 40);
static_assert(static_cast<std::size_t>(QuantFormat::iq4_xs) + 1 == k_quant_format_count);
static_assert([]() constexpr noexcept {
    for (std::size_t i = 0; i < k_quant_format_count; ++i) {
        if (static_cast<std::size_t>(k_quant_format_names[i].second) != i) return false;
    }
    return true;
}());

enum class Exl3DenseMode : uint8_t {
    native = 0,
    q8_0 = 1,
};

inline constexpr auto k_exl3_dense_names =
    std::to_array<std::pair<std::string_view, Exl3DenseMode>>({
        {"native", Exl3DenseMode::native},
        {"q8_0", Exl3DenseMode::q8_0},
    });

enum class Exl3Codebook : uint8_t {
    inst3 = 0,
    mcg = 1,
    mul1 = 2,
};

enum class GateUpLayout : uint8_t {
    interleaved,
    split,
    nongated,
};

constexpr int w13_rows(GateUpLayout layout, int inter) noexcept {
    return layout == GateUpLayout::nongated ? inter : (2 * inter);
}

enum class DenseLayout : uint8_t {
    row_major = 0,
    s8tc_16x32 = 1,
};

enum class ExpertLayout : uint8_t {
    row_major = 0,
    s8tc_16x256 = 1,
    mxfp4_col_g32 = 2,
};

inline constexpr auto k_dense_layout_names =
    std::to_array<std::pair<std::string_view, DenseLayout>>({
        {"row_major", DenseLayout::row_major},
        {"s8tc_16x32", DenseLayout::s8tc_16x32},
    });
inline constexpr std::size_t k_dense_layout_count = k_dense_layout_names.size();
static_assert(k_dense_layout_count == 2);
static_assert(static_cast<std::size_t>(DenseLayout::s8tc_16x32) + 1 == k_dense_layout_count);

inline constexpr auto k_expert_layout_names =
    std::to_array<std::pair<std::string_view, ExpertLayout>>({
        {"row_major", ExpertLayout::row_major},
        {"s8tc_16x256", ExpertLayout::s8tc_16x256},
        {"mxfp4_col_g32", ExpertLayout::mxfp4_col_g32},
    });
inline constexpr std::size_t k_expert_layout_count = k_expert_layout_names.size();
static_assert(k_expert_layout_count == 3);
static_assert(static_cast<std::size_t>(ExpertLayout::mxfp4_col_g32) + 1 == k_expert_layout_count);

inline constexpr auto k_gate_up_layout_names =
    std::to_array<std::pair<std::string_view, GateUpLayout>>({
        {"interleaved", GateUpLayout::interleaved},
        {"split", GateUpLayout::split},
        {"nongated", GateUpLayout::nongated},
    });
inline constexpr std::size_t k_gate_up_layout_count = k_gate_up_layout_names.size();
static_assert(k_gate_up_layout_count == 3);
static_assert(static_cast<std::size_t>(GateUpLayout::nongated) + 1 == k_gate_up_layout_count);

inline constexpr auto k_exl3_codebook_names =
    std::to_array<std::pair<std::string_view, Exl3Codebook>>({
        {"inst3", Exl3Codebook::inst3},
        {"mcg", Exl3Codebook::mcg},
        {"mul1", Exl3Codebook::mul1},
    });
inline constexpr std::size_t k_exl3_codebook_count = k_exl3_codebook_names.size();
static_assert(k_exl3_codebook_count == 3);
static_assert(static_cast<std::size_t>(Exl3Codebook::mul1) + 1 == k_exl3_codebook_count);

enum class ActMode : uint8_t {
    none = 0,
    auto_pick,
    a16,
    f32,
    fp8,
    mxfp8,
    nvfp4,
    int8,
    q8_0,
    q8_k,
    q8_small,
    q8_tc,
    exl3_had128,
};

struct ActConfig {
    ActMode decode = ActMode::auto_pick;
    ActMode prefill = ActMode::auto_pick;
    float scale = 0.0f;

    constexpr bool operator==(const ActConfig&) const noexcept = default;
};
static_assert(std::is_trivially_copyable_v<ActConfig>);

constexpr bool is_gated_moe_act(Activation act) noexcept {
    return act == Activation::swiglu || act == Activation::swiglu7;
}

constexpr bool is_supported_moe_act_layout(GateUpLayout layout, Activation act) noexcept {
    return (layout == GateUpLayout::nongated && act == Activation::squared_relu_tanh) ||
           (layout != GateUpLayout::nongated && is_gated_moe_act(act));
}

struct MoeShape {
    int hidden = 0;
    int inter = 0;
    int experts = 0;
    int top_k = 0;
    bool softcap_act = false;
    float swiglu_limit = 0.0f;
    Activation act = Activation::swiglu;
    float act_clamp = 0.0f;

    constexpr bool matches(int h, int i, int e, int k = 8) const noexcept {
        return hidden == h && inter == i && experts == e && top_k == k;
    }
};
static_assert(std::is_trivially_copyable_v<MoeShape>);

struct Dense {
    const void* data = nullptr;
    const void* scales = nullptr;
    const void* zeros = nullptr;
    const int32_t* row_map = nullptr;
    int rows = 0;
    int cols = 0;
    int group_elems = 0;
    QuantFormat format = QuantFormat::bf16;
    uint8_t exl3_bits = 0;
    uint8_t exl3_codebook = 0;
    uint8_t exl3_flags = 0;
    DenseLayout layout = DenseLayout::row_major;
    const int32_t* strip_map = nullptr;
    int map_strips = 0;
    float global_scale = 1.0f;
    const void* swizzled_scales = nullptr;
    ActConfig act{};
};

struct Expert {
    const void* w13 = nullptr;
    const void* w13_scale = nullptr;
    const float* w13_factor = nullptr;
    const void* w2 = nullptr;
    const void* w2_scale = nullptr;
    const float* w2_factor = nullptr;
    QuantFormat w13_format = QuantFormat::nvfp4;
    QuantFormat w2_format = QuantFormat::nvfp4;
    GateUpLayout gate_up = GateUpLayout::interleaved;
    ExpertLayout w13_layout = ExpertLayout::row_major;
    ExpertLayout w2_layout = ExpertLayout::row_major;
    uint8_t exl3_w13_bits = 0;
    uint8_t exl3_w2_bits = 0;
    uint8_t exl3_codebook = 0;
    uint8_t exl3_flags = 0;
    const void* w13_svh = nullptr;
    const void* w2_svh = nullptr;
};

static_assert(std::is_trivially_copyable_v<Dense>);
static_assert(std::is_trivially_copyable_v<Expert>);

enum class QuantCap : uint32_t {
    none = 0u,
    row_dequant_8bit = 1u << 0,
    wgemm_q8 = 1u << 1,
    kquant_fast = 1u << 2,
    fast_fp8_expert = 1u << 3,
    moe_s8tc = 1u << 4,
    dense_s8tc = 1u << 5,
    cpu_vnni_q8_0 = 1u << 6,
    cpu_vnni_q8_k = 1u << 7,
    block_scaled = 1u << 8,
    iq_dp4a = 1u << 9,
    grouped_proj = 1u << 10,
    draft_q4_pack = 1u << 11,
    dense = 1u << 12,
    expert = 1u << 13,
    vision = 1u << 14,
    dense_tail_cols = 1u << 15,
};

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint32_t cap_bits(QuantCap cap) noexcept { return static_cast<uint32_t>(cap); }

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint32_t operator|(QuantCap a, QuantCap b) noexcept {
    return cap_bits(a) | cap_bits(b);
}

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint32_t operator|(uint32_t a, QuantCap b) noexcept { return a | cap_bits(b); }

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr bool has_cap(uint32_t mask, QuantCap cap) noexcept {
    return (mask & cap_bits(cap)) != 0u;
}

struct FormatSpec {
    int qk = 1;
    int group_rows = 1;
    std::size_t block_bytes = 0;
    bool needs_scales = false;
    bool needs_q8_sum = false;
    std::size_t dense_s8tc_tile_bytes = 0;
    std::size_t moe_s8tc_tile_bytes = 0;
    int wgemm_q8_k_align = 0;
    uint8_t scale_elem_bytes = 0;
    uint8_t scale_row_div = 0;
    uint8_t scale_col_div = 0;
    uint32_t caps = 0u;
};
static_assert(std::is_trivially_copyable_v<FormatSpec>);

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr FormatSpec format_spec(QuantFormat fmt) noexcept {
    constexpr uint32_t k_den = cap_bits(QuantCap::dense);
    constexpr uint32_t k_exp = cap_bits(QuantCap::expert);
    constexpr uint32_t k_vis = cap_bits(QuantCap::vision);
    constexpr uint32_t k_tail = cap_bits(QuantCap::dense_tail_cols);
    constexpr uint32_t k_dq8 = cap_bits(QuantCap::row_dequant_8bit);
    constexpr uint32_t k_wq8 = cap_bits(QuantCap::wgemm_q8);
    constexpr uint32_t k_kf = cap_bits(QuantCap::kquant_fast);
    constexpr uint32_t k_ffp8 = cap_bits(QuantCap::fast_fp8_expert);
    constexpr uint32_t k_ms8 = cap_bits(QuantCap::moe_s8tc);
    constexpr uint32_t k_ds8 = cap_bits(QuantCap::dense_s8tc);
    constexpr uint32_t k_q80 = cap_bits(QuantCap::cpu_vnni_q8_0);
    constexpr uint32_t k_q8k = cap_bits(QuantCap::cpu_vnni_q8_k);
    constexpr uint32_t k_bs = cap_bits(QuantCap::block_scaled);
    constexpr uint32_t k_iqd = cap_bits(QuantCap::iq_dp4a);
    constexpr uint32_t k_gp = cap_bits(QuantCap::grouped_proj);
    constexpr uint32_t k_dq4 = cap_bits(QuantCap::draft_q4_pack);
    constexpr uint32_t k_de = k_den | k_exp;
    switch (fmt) {
        case QuantFormat::f32:           return {1, 1, 4, false, false, 0, 0, 0, 0, 0, 0, 0u};
        case QuantFormat::f16:           return {1, 1, 2, false, false, 0, 0, 0, 0, 0, 0, 0u};
        case QuantFormat::bf16:          return {1, 1, 2, false, false, 0, 0, 0, 0, 0, 0, k_de | k_vis | k_gp | k_dq4};
        case QuantFormat::fp8_e4m3:      return {1, 1, 1, true, false, 0, 0, 0, 4, 1, 0, k_de | k_vis | k_gp | k_dq4};
        case QuantFormat::fp8_e5m2:      return {1, 1, 1, true, false, 0, 0, 0, 0, 0, 0, 0u};
        case QuantFormat::fp8_block:     return {128, 128, 128, true, false, 0, 0, 0, 4, 128, 128, k_de | k_tail | k_ffp8 | k_bs};
        case QuantFormat::mxfp8:         return {32, 1, 32, true, false, 0, 0, 0, 1, 1, 32, k_de | k_vis | k_ffp8 | k_bs | k_gp | k_dq4};
        case QuantFormat::mxfp8_block32: return {32, 32, 32, true, false, 0, 0, 0, 1, 32, 32, k_de | k_tail | k_bs | k_gp};
        case QuantFormat::mxfp6_e3m2:    return {32, 1, 24, true, false, 0, 0, 0, 0, 0, 0, 0u};
        case QuantFormat::mxfp6_e2m3:    return {32, 1, 24, true, false, 0, 0, 0, 0, 0, 0, 0u};
        case QuantFormat::mxfp4:         return {32, 1, 17, false, false, 0, 0, 128, 0, 0, 0, k_de | k_dq8 | k_wq8 | k_bs | k_gp};
        case QuantFormat::nvfp4:         return {16, 1, 8, true, false, 0, 0, 0, 1, 1, 16, k_de | k_vis | k_dq8 | k_bs | k_gp};
        case QuantFormat::int8:          return {1, 1, 1, true, false, 0, 0, 0, 4, 1, 0, k_de | k_vis | k_q80};
        case QuantFormat::int4:          return {128, 1, 64, true, false, 0, 0, 0, 0, 0, 0, k_den | k_vis | k_dq8};
        case QuantFormat::exl3:          return {128, 128, 0, true, false, 0, 0, 0, 2, 0, 1, k_de | k_dq8};
        case QuantFormat::aqlm:          return {8, 1, 0, true, false, 0, 0, 0, 0, 0, 0, 0u};
        case QuantFormat::tq1_0:         return {256, 1, 54, false, false, 0, 0, 0, 0, 0, 0, 0u};
        case QuantFormat::tq2_0:         return {256, 1, 66, false, false, 0, 0, 0, 0, 0, 0, 0u};
        case QuantFormat::q4_0:          return {32, 1, 18, false, false, 288, 0, 128, 0, 0, 0, k_de | k_dq8 | k_ds8 | k_wq8 | k_q80};
        case QuantFormat::q4_1:          return {32, 1, 20, false, true, 0, 0, 0, 0, 0, 0, k_de | k_dq8 | k_q80};
        case QuantFormat::q5_0:          return {32, 1, 22, false, false, 352, 0, 0, 0, 0, 0, k_de | k_dq8 | k_ds8 | k_q80};
        case QuantFormat::q5_1:          return {32, 1, 24, false, true, 0, 0, 0, 0, 0, 0, k_de | k_dq8 | k_q80};
        case QuantFormat::q8_0:          return {32, 1, 34, false, false, 544, 0, 128, 0, 0, 0, k_de | k_dq8 | k_ds8 | k_wq8 | k_q80 | k_dq4};
        case QuantFormat::q8_1:          return {32, 1, 36, false, true, 0, 0, 0, 0, 0, 0, 0u};
        case QuantFormat::q2_0:          return {64, 1, 18, false, false, 0, 0, 0, 0, 0, 0, k_de | k_dq8 | k_q80};
        case QuantFormat::q2_k:          return {256, 1, 84, false, false, 0, 1344, 256, 0, 0, 0, k_de | k_dq8 | k_wq8 | k_ms8 | k_q8k | k_iqd};
        case QuantFormat::q3_k:          return {256, 1, 110, false, false, 256, 1760, 256, 0, 0, 0, k_de | k_dq8 | k_ds8 | k_wq8 | k_ms8 | k_q8k};
        case QuantFormat::q4_k:          return {256, 1, 144, false, true, 320, 2304, 256, 0, 0, 0, k_de | k_dq8 | k_ds8 | k_wq8 | k_kf | k_ms8 | k_q8k};
        case QuantFormat::q5_k:          return {256, 1, 176, false, true, 384, 0, 256, 0, 0, 0, k_de | k_dq8 | k_ds8 | k_wq8 | k_kf | k_q8k};
        case QuantFormat::q6_k:          return {256, 1, 210, false, false, 448, 0, 256, 0, 0, 0, k_de | k_dq8 | k_ds8 | k_wq8 | k_kf | k_q8k};
        case QuantFormat::q8_k:          return {256, 1, 292, false, true, 0, 0, 0, 0, 0, 0, 0u};
        case QuantFormat::iq1_s:         return {256, 1, 50, false, true, 0, 0, 0, 0, 0, 0, k_de | k_dq8 | k_q8k | k_iqd};
        case QuantFormat::iq1_m:         return {256, 1, 56, false, false, 0, 0, 0, 0, 0, 0, k_de | k_dq8 | k_q8k | k_iqd};
        case QuantFormat::iq2_xxs:       return {256, 1, 66, false, false, 0, 0, 0, 0, 0, 0, k_de | k_dq8 | k_q8k | k_iqd};
        case QuantFormat::iq2_xs:        return {256, 1, 74, false, false, 0, 0, 0, 0, 0, 0, k_de | k_dq8 | k_q8k | k_iqd};
        case QuantFormat::iq2_s:         return {256, 1, 82, false, false, 0, 0, 0, 0, 0, 0, k_de | k_dq8 | k_q8k | k_iqd};
        case QuantFormat::iq3_xxs:       return {256, 1, 98, false, false, 256, 0, 0, 0, 0, 0, k_de | k_dq8 | k_ds8 | k_q8k | k_iqd};
        case QuantFormat::iq3_s:         return {256, 1, 110, false, false, 288, 0, 256, 0, 0, 0, k_de | k_dq8 | k_ds8 | k_wq8 | k_q8k | k_iqd};
        case QuantFormat::iq4_nl:        return {32, 1, 18, false, false, 288, 0, 128, 0, 0, 0, k_de | k_dq8 | k_ds8 | k_wq8 | k_q80};
        case QuantFormat::iq4_xs:        return {256, 1, 136, false, false, 320, 2176, 256, 0, 0, 0, k_de | k_dq8 | k_ds8 | k_wq8 | k_kf | k_ms8 | k_q8k};
    }
    return {};
}

inline constexpr std::array<FormatSpec, k_quant_format_count> k_format_specs = []() constexpr {
    std::array<FormatSpec, k_quant_format_count> out{};
    for (std::size_t i = 0; i < k_quant_format_count; ++i) {
        out[i] = format_spec(static_cast<QuantFormat>(i));
    }
    return out;
}();

constexpr std::size_t count_formats_with_cap(QuantCap cap) noexcept {
    std::size_t count = 0;
    for (const FormatSpec& s : k_format_specs) {
        if (has_cap(s.caps, cap)) ++count;
    }
    return count;
}

inline constexpr std::size_t k_dense_format_count = count_formats_with_cap(QuantCap::dense);
inline constexpr std::size_t k_expert_format_count = count_formats_with_cap(QuantCap::expert);
inline constexpr std::size_t k_vision_format_count = count_formats_with_cap(QuantCap::vision);
static_assert(k_dense_format_count == 30);
static_assert(k_expert_format_count == 29);
static_assert(k_vision_format_count == 6);

static_assert([]() constexpr noexcept {
    for (const FormatSpec& s : k_format_specs) {
        if (s.qk < 1 || s.group_rows < 1) return false;
        if ((s.dense_s8tc_tile_bytes != 0) != has_cap(s.caps, QuantCap::dense_s8tc)) return false;
        if ((s.moe_s8tc_tile_bytes != 0) != has_cap(s.caps, QuantCap::moe_s8tc)) return false;
        if ((s.wgemm_q8_k_align > 0) != has_cap(s.caps, QuantCap::wgemm_q8)) return false;
    }
    return true;
}());

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr bool has_cap(QuantFormat fmt, QuantCap cap) noexcept {
    return has_cap(format_spec(fmt).caps, cap);
}

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr bool has_role(QuantFormat fmt, Role role) noexcept {
    switch (role) {
        case Role::dense: return has_cap(fmt, QuantCap::dense);
        case Role::expert: return has_cap(fmt, QuantCap::expert);
        case Role::vision: return has_cap(fmt, QuantCap::vision);
    }
    return false;
}

constexpr std::size_t expert_scale_plane_bytes(QuantFormat fmt, int rows, int cols) noexcept {
    const FormatSpec s = format_spec(fmt);
    if (s.scale_elem_bytes == 0) return 0;
    if (s.scale_row_div == 0) {
        return static_cast<std::size_t>(cols) * s.scale_elem_bytes;
    }
    const std::size_t r = static_cast<std::size_t>(rows / s.scale_row_div);
    const std::size_t c = s.scale_col_div > 0 ? static_cast<std::size_t>(cols / s.scale_col_div) : 1u;
    return r * c * s.scale_elem_bytes;
}

std::optional<Dense> slice_rows(const Dense& w, int row_off, int rows,
                                bool allow_null_data = false) noexcept;
void validate_dense(const Dense& w, int expected_k = 0, bool allow_row_map = true);
void validate_expert(const Expert& e, int hidden, int inter, int experts, int top_k);

constexpr std::string_view name_of(QuantFormat fmt) noexcept {
    return lookup_name(k_quant_format_names, fmt);
}
constexpr std::optional<QuantFormat> parse_quant_format(std::string_view s) noexcept {
    if (s == "fp8_e4m3") return QuantFormat::fp8_e4m3;
    return lookup_value(k_quant_format_names, s);
}

constexpr std::optional<QuantFormat> parse_dense(std::string_view s) noexcept {
    const auto fmt = parse_quant_format(s);
    if (!fmt.has_value() || !has_cap(*fmt, QuantCap::dense)) return std::nullopt;
    return fmt;
}

constexpr std::optional<QuantFormat> parse_expert(std::string_view s) noexcept {
    const auto fmt = parse_quant_format(s);
    if (!fmt.has_value() || !has_cap(*fmt, QuantCap::expert)) return std::nullopt;
    return fmt;
}

constexpr std::string_view name_of(Exl3DenseMode mode) noexcept {
    return lookup_name(k_exl3_dense_names, mode);
}
constexpr std::optional<Exl3DenseMode> parse_exl3_dense(std::string_view s) noexcept {
    return lookup_value(k_exl3_dense_names, s);
}

constexpr std::string_view name_of(DenseLayout layout) noexcept {
    return lookup_name(k_dense_layout_names, layout);
}
constexpr std::optional<DenseLayout> parse_dense_layout(std::string_view s) noexcept {
    return lookup_value(k_dense_layout_names, s);
}

constexpr std::string_view name_of(ExpertLayout layout) noexcept {
    return lookup_name(k_expert_layout_names, layout);
}
constexpr std::optional<ExpertLayout> parse_expert_layout(std::string_view s) noexcept {
    return lookup_value(k_expert_layout_names, s);
}

constexpr std::string_view name_of(GateUpLayout layout) noexcept {
    return lookup_name(k_gate_up_layout_names, layout);
}
constexpr std::optional<GateUpLayout> parse_gate_up_layout(std::string_view s) noexcept {
    return lookup_value(k_gate_up_layout_names, s);
}

constexpr std::string_view name_of(Exl3Codebook cb) noexcept {
    return lookup_name(k_exl3_codebook_names, cb);
}
constexpr std::optional<Exl3Codebook> parse_exl3_codebook(std::string_view s) noexcept {
    return lookup_value(k_exl3_codebook_names, s);
}

constexpr std::span<const int64_t> squeeze_trailing_ones(std::span<const int64_t> shape,
                                                         std::size_t min_rank = 1) noexcept {
    std::size_t rank = shape.size();
    while (rank > min_rank && shape[rank - 1u] == 1) {
        --rank;
    }
    return shape.subspan(0, rank);
}

}  // namespace seppia::weights
