#pragma once

#include "seppia/types.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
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

enum class Storage : uint8_t {
    f32,
    f16,
    bf16,
    fp8_e4m3,
    u8,
    i8,
    i16,
    i32,
    i64,
    q4_0,
    q4_1,
    q5_0,
    q8_0,
    q2_k,
    q3_k,
    q4_k,
    q5_k,
    q6_k,
    iq4_nl,
    iq4_xs,
    mxfp4,
    nvfp4_ggml,
    fp8_e5m2,
    fp8_e8m0,
    q5_1,
    q2_0,
    iq1_s,
    iq1_m,
    iq2_xxs,
    iq2_xs,
    iq2_s,
    iq3_xxs,
    iq3_s,
    mxfp8_ggml,
};

static_assert(static_cast<uint8_t>(Storage::nvfp4_ggml) == 21);

inline constexpr auto k_storage_names = std::to_array<std::pair<std::string_view, Storage>>({
    {"f32", Storage::f32},
    {"f16", Storage::f16},
    {"bf16", Storage::bf16},
    {"fp8_e4m3", Storage::fp8_e4m3},
    {"u8", Storage::u8},
    {"i8", Storage::i8},
    {"i16", Storage::i16},
    {"i32", Storage::i32},
    {"i64", Storage::i64},
    {"q4_0", Storage::q4_0},
    {"q4_1", Storage::q4_1},
    {"q5_0", Storage::q5_0},
    {"q8_0", Storage::q8_0},
    {"q2_k", Storage::q2_k},
    {"q3_k", Storage::q3_k},
    {"q4_k", Storage::q4_k},
    {"q5_k", Storage::q5_k},
    {"q6_k", Storage::q6_k},
    {"iq4_nl", Storage::iq4_nl},
    {"iq4_xs", Storage::iq4_xs},
    {"mxfp4", Storage::mxfp4},
    {"nvfp4_ggml", Storage::nvfp4_ggml},
    {"fp8_e5m2", Storage::fp8_e5m2},
    {"fp8_e8m0", Storage::fp8_e8m0},
    {"q5_1", Storage::q5_1},
    {"q2_0", Storage::q2_0},
    {"iq1_s", Storage::iq1_s},
    {"iq1_m", Storage::iq1_m},
    {"iq2_xxs", Storage::iq2_xxs},
    {"iq2_xs", Storage::iq2_xs},
    {"iq2_s", Storage::iq2_s},
    {"iq3_xxs", Storage::iq3_xxs},
    {"iq3_s", Storage::iq3_s},
    {"mxfp8_ggml", Storage::mxfp8_ggml},
});
inline constexpr std::size_t k_storage_count = k_storage_names.size();
static_assert(k_storage_count == 34);
static_assert(static_cast<std::size_t>(Storage::mxfp8_ggml) + 1 == k_storage_count);
static_assert([]() constexpr noexcept {
    for (std::size_t i = 0; i < k_storage_count; ++i) {
        if (static_cast<std::size_t>(k_storage_names[i].second) != i) return false;
    }
    return true;
}());

constexpr bool is_float_storage(Storage s) noexcept {
    return s == Storage::bf16 || s == Storage::f16 || s == Storage::f32;
}

constexpr bool is_e8m0_scale_storage(Storage s) noexcept {
    return s == Storage::fp8_e8m0 || s == Storage::u8;
}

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

inline constexpr uint32_t k_exl3_mcg_mult = 0xCBAC1FEDu;
inline constexpr uint8_t k_exl3_flag_strips = 1u << 0;
inline constexpr uint8_t k_exl3_flag_shared_w13_suh = 1u << 1;
inline constexpr uint8_t k_exl3_flag_moe_strips = 1u << 2;
static_assert((k_exl3_flag_strips & k_exl3_flag_shared_w13_suh) == 0u);
static_assert((k_exl3_flag_strips & k_exl3_flag_moe_strips) == 0u);
static_assert((k_exl3_flag_shared_w13_suh & k_exl3_flag_moe_strips) == 0u);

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

constexpr bool is_supported_moe_act_layout(GateUpLayout layout, Activation act) noexcept {
    return (layout == GateUpLayout::nongated && act == Activation::squared_relu_tanh) ||
           (layout != GateUpLayout::nongated && act == Activation::swiglu);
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

struct PrefillWaveSource {
    virtual ~PrefillWaveSource() = default;
    virtual Expert prepare_wave(int wave_idx, Stream stream) = 0;
    virtual void finish_wave(int wave_idx, Stream stream) = 0;
};

struct PrefillMissStage {
    Expert staged_experts{};
    const int32_t* slot_table_dev = nullptr;
    const int32_t* miss_slot_map_dev = nullptr;
    int wave_slots = 0;
    int wave_count = 1;
    PrefillWaveSource* waves = nullptr;
};

static_assert(std::is_trivially_copyable_v<Dense>);
static_assert(std::is_trivially_copyable_v<Expert>);
static_assert(std::is_trivially_copyable_v<PrefillMissStage>);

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
        case QuantFormat::f32:
            return {1, 1, 4, false, false, 0, 0, 0, 0u};
        case QuantFormat::f16:
            return {1, 1, 2, false, false, 0, 0, 0, 0u};
        case QuantFormat::bf16:
            return {1, 1, 2, false, false, 0, 0, 0, k_de | k_vis | k_gp | k_dq4};
        case QuantFormat::fp8_e4m3:
            return {1, 1, 1, true, false, 0, 0, 0, k_de | k_vis | k_gp | k_dq4};
        case QuantFormat::fp8_e5m2:
            return {1, 1, 1, true, false, 0, 0, 0, 0u};
        case QuantFormat::fp8_block:
            return {128, 128, 128, true, false, 0, 0, 0, k_de | k_tail | k_ffp8 | k_bs};
        case QuantFormat::mxfp8:
            return {32, 1, 32, true, false, 0, 0, 0, k_de | k_vis | k_ffp8 | k_bs | k_gp | k_dq4};
        case QuantFormat::mxfp8_block32:
            return {32, 32, 32, true, false, 0, 0, 0, k_de | k_tail | k_bs | k_gp};
        case QuantFormat::mxfp6_e3m2:
            return {32, 1, 24, true, false, 0, 0, 0, 0u};
        case QuantFormat::mxfp6_e2m3:
            return {32, 1, 24, true, false, 0, 0, 0, 0u};
        case QuantFormat::mxfp4:
            return {32, 1, 17, false, false, 0, 0, 128, k_de | k_dq8 | k_wq8 | k_bs | k_gp};
        case QuantFormat::nvfp4:
            return {16, 1, 8, true, false, 0, 0, 0, k_de | k_vis | k_dq8 | k_bs | k_gp};
        case QuantFormat::int8:
            return {1, 1, 1, true, false, 0, 0, 0, k_de | k_vis | k_q80};
        case QuantFormat::int4:
            return {128, 1, 64, true, false, 0, 0, 0, k_den | k_vis | k_dq8};
        case QuantFormat::exl3:
            return {128, 128, 0, true, false, 0, 0, 0, k_de | k_dq8};
        case QuantFormat::aqlm:
            return {8, 1, 0, true, false, 0, 0, 0, 0u};
        case QuantFormat::tq1_0:
            return {256, 1, 54, false, false, 0, 0, 0, 0u};
        case QuantFormat::tq2_0:
            return {256, 1, 66, false, false, 0, 0, 0, 0u};
        case QuantFormat::q4_0:
            return {32, 1, 18, false, false, 288, 0, 128, k_de | k_dq8 | k_ds8 | k_wq8 | k_q80};
        case QuantFormat::q4_1:
            return {32, 1, 20, false, true, 0, 0, 0, k_de | k_dq8 | k_q80};
        case QuantFormat::q5_0:
            return {32, 1, 22, false, false, 352, 0, 0, k_de | k_dq8 | k_ds8 | k_q80};
        case QuantFormat::q5_1:
            return {32, 1, 24, false, true, 0, 0, 0, k_de | k_dq8 | k_q80};
        case QuantFormat::q8_0:
            return {32, 1, 34, false, false, 544, 0, 128, k_de | k_dq8 | k_ds8 | k_wq8 | k_q80 | k_dq4};
        case QuantFormat::q8_1:
            return {32, 1, 36, false, true, 0, 0, 0, 0u};
        case QuantFormat::q2_0:
            return {64, 1, 18, false, false, 0, 0, 0, k_de | k_dq8 | k_q80};
        case QuantFormat::q2_k:
            return {256, 1, 84, false, false, 0, 1344, 256,
                    k_de | k_dq8 | k_wq8 | k_ms8 | k_q8k | k_iqd};
        case QuantFormat::q3_k:
            return {256, 1, 110, false, false, 256, 1760, 256,
                    k_de | k_dq8 | k_ds8 | k_wq8 | k_ms8 | k_q8k};
        case QuantFormat::q4_k:
            return {256, 1, 144, false, true, 320, 2304, 256,
                    k_de | k_dq8 | k_ds8 | k_wq8 | k_kf | k_ms8 | k_q8k};
        case QuantFormat::q5_k:
            return {256, 1, 176, false, true, 384, 0, 256,
                    k_de | k_dq8 | k_ds8 | k_wq8 | k_kf | k_q8k};
        case QuantFormat::q6_k:
            return {256, 1, 210, false, false, 448, 0, 256,
                    k_de | k_dq8 | k_ds8 | k_wq8 | k_kf | k_q8k};
        case QuantFormat::q8_k:
            return {256, 1, 292, false, true, 0, 0, 0, 0u};
        case QuantFormat::iq1_s:
            return {256, 1, 50, false, true, 0, 0, 0, k_de | k_dq8 | k_q8k | k_iqd};
        case QuantFormat::iq1_m:
            return {256, 1, 56, false, false, 0, 0, 0, k_de | k_dq8 | k_q8k | k_iqd};
        case QuantFormat::iq2_xxs:
            return {256, 1, 66, false, false, 0, 0, 0, k_de | k_dq8 | k_q8k | k_iqd};
        case QuantFormat::iq2_xs:
            return {256, 1, 74, false, false, 0, 0, 0, k_de | k_dq8 | k_q8k | k_iqd};
        case QuantFormat::iq2_s:
            return {256, 1, 82, false, false, 0, 0, 0, k_de | k_dq8 | k_q8k | k_iqd};
        case QuantFormat::iq3_xxs:
            return {256, 1, 98, false, false, 256, 0, 0, k_de | k_dq8 | k_ds8 | k_q8k | k_iqd};
        case QuantFormat::iq3_s:
            return {256, 1, 110, false, false, 288, 0, 256,
                    k_de | k_dq8 | k_ds8 | k_wq8 | k_q8k | k_iqd};
        case QuantFormat::iq4_nl:
            return {32, 1, 18, false, false, 288, 0, 128, k_de | k_dq8 | k_ds8 | k_wq8 | k_q80};
        case QuantFormat::iq4_xs:
            return {256, 1, 136, false, false, 320, 2176, 256,
                    k_de | k_dq8 | k_ds8 | k_wq8 | k_kf | k_ms8 | k_q8k};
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
    switch (fmt) {
        case QuantFormat::int8:
        case QuantFormat::fp8_e4m3:
            return static_cast<std::size_t>(rows) * sizeof(float);
        case QuantFormat::fp8_block:
            return static_cast<std::size_t>(rows / 128) * static_cast<std::size_t>(cols / 128) *
                   sizeof(float);
        case QuantFormat::mxfp8:
            return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 32);
        case QuantFormat::mxfp8_block32:
            return static_cast<std::size_t>(rows / 32) * static_cast<std::size_t>(cols / 32);
        case QuantFormat::nvfp4:
            return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 16);
        case QuantFormat::exl3:
            return static_cast<std::size_t>(cols) * sizeof(uint16_t);
        case QuantFormat::f32:
        case QuantFormat::f16:
        case QuantFormat::bf16:
        case QuantFormat::fp8_e5m2:
        case QuantFormat::mxfp6_e3m2:
        case QuantFormat::mxfp6_e2m3:
        case QuantFormat::mxfp4:
        case QuantFormat::int4:
        case QuantFormat::aqlm:
        case QuantFormat::tq1_0:
        case QuantFormat::tq2_0:
        case QuantFormat::q4_0:
        case QuantFormat::q4_1:
        case QuantFormat::q5_0:
        case QuantFormat::q5_1:
        case QuantFormat::q8_0:
        case QuantFormat::q8_1:
        case QuantFormat::q2_0:
        case QuantFormat::q2_k:
        case QuantFormat::q3_k:
        case QuantFormat::q4_k:
        case QuantFormat::q5_k:
        case QuantFormat::q6_k:
        case QuantFormat::q8_k:
        case QuantFormat::iq1_s:
        case QuantFormat::iq1_m:
        case QuantFormat::iq2_xxs:
        case QuantFormat::iq2_xs:
        case QuantFormat::iq2_s:
        case QuantFormat::iq3_xxs:
        case QuantFormat::iq3_s:
        case QuantFormat::iq4_nl:
        case QuantFormat::iq4_xs:
            return 0;
    }
    return 0;
}

namespace detail {

constexpr std::optional<std::size_t> checked_mul_bytes(std::size_t a, std::size_t b) noexcept {
    if (a != 0 && b > (std::numeric_limits<std::size_t>::max)() / a) return std::nullopt;
    return a * b;
}

constexpr std::optional<std::size_t> dense_row_bytes(const Dense& w,
                                                     const FormatSpec& spec) noexcept {
    if (w.format == QuantFormat::q8_0 && w.scales != nullptr) {
        if ((w.cols % 32) != 0) return std::nullopt;
        return static_cast<std::size_t>(w.cols);
    }
    if (has_cap(spec.caps, QuantCap::dense_tail_cols)) {
        if ((w.cols % 16) != 0) return std::nullopt;
        return static_cast<std::size_t>(w.cols);
    }
    if (spec.qk <= 0 || (w.cols % spec.qk) != 0) return std::nullopt;
    return checked_mul_bytes(static_cast<std::size_t>(w.cols / spec.qk), spec.block_bytes);
}

constexpr std::optional<std::size_t> dense_scale_row_bytes(const Dense& w) noexcept {
    switch (w.format) {
        case QuantFormat::fp8_e4m3:
        case QuantFormat::int8:
            return sizeof(float);
        case QuantFormat::int4:
            if (w.group_elems != 128 && w.group_elems != 32) return std::nullopt;
            return static_cast<std::size_t>(w.cols / w.group_elems) * sizeof(uint16_t);
        case QuantFormat::q8_0:
            return static_cast<std::size_t>(w.cols / 32) * sizeof(uint16_t);
        case QuantFormat::mxfp8:
        case QuantFormat::mxfp8_block32:
            return (static_cast<std::size_t>(w.cols) + 31u) / 32u;
        case QuantFormat::fp8_block:
            return ((static_cast<std::size_t>(w.cols) + 127u) / 128u) * sizeof(float);
        case QuantFormat::nvfp4:
            return static_cast<std::size_t>(w.cols / 16);
        case QuantFormat::f32:
        case QuantFormat::f16:
        case QuantFormat::bf16:
        case QuantFormat::fp8_e5m2:
        case QuantFormat::mxfp6_e3m2:
        case QuantFormat::mxfp6_e2m3:
        case QuantFormat::mxfp4:
        case QuantFormat::exl3:
        case QuantFormat::aqlm:
        case QuantFormat::tq1_0:
        case QuantFormat::tq2_0:
        case QuantFormat::q4_0:
        case QuantFormat::q4_1:
        case QuantFormat::q5_0:
        case QuantFormat::q5_1:
        case QuantFormat::q8_1:
        case QuantFormat::q2_0:
        case QuantFormat::q2_k:
        case QuantFormat::q3_k:
        case QuantFormat::q4_k:
        case QuantFormat::q5_k:
        case QuantFormat::q6_k:
        case QuantFormat::q8_k:
        case QuantFormat::iq1_s:
        case QuantFormat::iq1_m:
        case QuantFormat::iq2_xxs:
        case QuantFormat::iq2_xs:
        case QuantFormat::iq2_s:
        case QuantFormat::iq3_xxs:
        case QuantFormat::iq3_s:
        case QuantFormat::iq4_nl:
        case QuantFormat::iq4_xs:
            return std::nullopt;
    }
    return std::nullopt;
}

}  // namespace detail

inline std::optional<Dense> slice_rows(const Dense& w, int row_off, int rows,
                                       bool allow_null_data = false) noexcept {
    if ((!allow_null_data && w.data == nullptr) || row_off < 0 || rows <= 0 || w.rows <= 0 ||
        w.cols <= 0 || row_off > w.rows - rows || w.row_map != nullptr || w.strip_map != nullptr ||
        w.format == QuantFormat::exl3 || !has_cap(w.format, QuantCap::dense)) {
        return std::nullopt;
    }
    const FormatSpec spec = format_spec(w.format);
    Dense out = w;
    out.rows = rows;
    out.swizzled_scales = nullptr;

    if (w.layout == DenseLayout::s8tc_16x32) {
        if (w.scales != nullptr || w.zeros != nullptr || w.group_elems != 0 ||
            spec.dense_s8tc_tile_bytes == 0 || (w.cols % 32) != 0 || (w.cols % spec.qk) != 0 ||
            (row_off % 16) != 0 || (rows % 16) != 0) {
            return std::nullopt;
        }
        const auto row_tile_bytes = detail::checked_mul_bytes(
            static_cast<std::size_t>(w.cols / 32), spec.dense_s8tc_tile_bytes);
        if (!row_tile_bytes.has_value()) return std::nullopt;
        const auto data_off_bytes =
            detail::checked_mul_bytes(static_cast<std::size_t>(row_off / 16), *row_tile_bytes);
        if (!data_off_bytes.has_value()) return std::nullopt;
        if (w.data != nullptr) out.data = static_cast<const uint8_t*>(w.data) + *data_off_bytes;
        return out;
    }
    if (w.layout != DenseLayout::row_major || spec.block_bytes == 0) return std::nullopt;
    if (spec.group_rows > 1 && (row_off % spec.group_rows) != 0) return std::nullopt;
    if (w.format == QuantFormat::int4) {
        if ((w.group_elems != 128 && w.group_elems != 32) ||
            (w.zeros != nullptr && w.group_elems != 128)) {
            return std::nullopt;
        }
    } else if (w.group_elems != 0 || w.zeros != nullptr) {
        return std::nullopt;
    }
    if (w.data != nullptr && spec.needs_scales && w.scales == nullptr) return std::nullopt;
    if (!spec.needs_scales && w.format != QuantFormat::q8_0 && w.scales != nullptr) {
        return std::nullopt;
    }

    const auto row_bytes = detail::dense_row_bytes(w, spec);
    if (!row_bytes.has_value()) return std::nullopt;
    const auto data_off_bytes =
        detail::checked_mul_bytes(static_cast<std::size_t>(row_off), *row_bytes);
    if (!data_off_bytes.has_value()) return std::nullopt;
    if (w.data != nullptr) out.data = static_cast<const uint8_t*>(w.data) + *data_off_bytes;

    if (w.scales != nullptr) {
        const auto scale_row_bytes = detail::dense_scale_row_bytes(w);
        if (!scale_row_bytes.has_value()) return std::nullopt;
        const auto scale_off_bytes = detail::checked_mul_bytes(
            static_cast<std::size_t>(row_off / spec.group_rows), *scale_row_bytes);
        if (!scale_off_bytes.has_value()) return std::nullopt;
        out.scales = static_cast<const uint8_t*>(w.scales) + *scale_off_bytes;
    }
    if (w.zeros != nullptr) {
        const std::size_t zero_row_bytes = (static_cast<std::size_t>(w.cols / 128) + 1u) / 2u;
        const auto zero_off_bytes =
            detail::checked_mul_bytes(static_cast<std::size_t>(row_off), zero_row_bytes);
        if (!zero_off_bytes.has_value()) return std::nullopt;
        out.zeros = static_cast<const uint8_t*>(w.zeros) + *zero_off_bytes;
    }
    if ((w.format == QuantFormat::mxfp8 || w.format == QuantFormat::nvfp4) &&
        w.swizzled_scales != nullptr && (row_off % 128) == 0 && (rows % 128) == 0) {
        const std::size_t grp = (w.format == QuantFormat::nvfp4) ? 16u : 32u;
        const std::size_t sf_col_tiles = (static_cast<std::size_t>(w.cols) / grp + 3u) / 4u;
        const auto tile_row_bytes = detail::checked_mul_bytes(sf_col_tiles, std::size_t{512});
        if (!tile_row_bytes.has_value()) return std::nullopt;
        const auto swizzled_off_bytes =
            detail::checked_mul_bytes(static_cast<std::size_t>(row_off / 128), *tile_row_bytes);
        if (!swizzled_off_bytes.has_value()) return std::nullopt;
        out.swizzled_scales = static_cast<const uint8_t*>(w.swizzled_scales) + *swizzled_off_bytes;
    }
    return out;
}

inline void validate_dense(const Dense& w, int expected_k = 0, bool allow_row_map = true) {
    if (w.data == nullptr || w.rows <= 0 || w.cols <= 0) {
        throw std::runtime_error("weights::validate_dense: empty weight matrix");
    }
    if (!has_cap(w.format, QuantCap::dense)) {
        throw std::runtime_error("weights::validate_dense: unsupported dense format");
    }
    if (expected_k > 0 && w.cols != expected_k) {
        throw std::runtime_error("weights::validate_dense: unexpected weight cols");
    }
    if (!allow_row_map && w.row_map != nullptr) {
        throw std::runtime_error("weights::validate_dense: row_map not supported");
    }
    if (!std::isfinite(w.global_scale) || w.global_scale <= 0.0f) {
        throw std::runtime_error("weights::validate_dense: global_scale must be finite and > 0");
    }
    if (w.format != QuantFormat::nvfp4 && w.global_scale != 1.0f) {
        throw std::runtime_error("weights::validate_dense: global_scale != 1 only valid for nvfp4");
    }
    if (!std::isfinite(w.act.scale) || w.act.scale < 0.0f) {
        throw std::runtime_error("weights::validate_dense: act.scale must be finite and >= 0");
    }
    if (w.format != QuantFormat::nvfp4 &&
        (w.act.decode != ActMode::auto_pick || w.act.prefill != ActMode::auto_pick ||
         w.act.scale != 0.0f)) {
        throw std::runtime_error(
            "weights::validate_dense: act config override only valid for nvfp4");
    }
    const FormatSpec spec = format_spec(w.format);
    if (w.layout == DenseLayout::s8tc_16x32) {
        if (spec.dense_s8tc_tile_bytes == 0 || (w.cols % spec.qk) != 0 || (w.cols % 32) != 0 ||
            w.scales != nullptr) {
            throw std::runtime_error("weights::validate_dense: invalid s8tc_16x32 descriptor");
        }
        return;
    }
    if (w.format == QuantFormat::bf16) {
        if (w.scales != nullptr || (w.cols % 8) != 0) {
            throw std::runtime_error("weights::validate_dense: bf16 bad layout");
        }
        return;
    }
    if (w.format == QuantFormat::fp8 || w.format == QuantFormat::int8) {
        if (w.scales == nullptr || (w.cols % 16) != 0) {
            throw std::runtime_error("weights::validate_dense: fp8/int8 bad layout");
        }
        return;
    }
    if (w.format == QuantFormat::int4) {
        if (w.group_elems != 128 || w.scales == nullptr || (w.cols % 128) != 0) {
            throw std::runtime_error("weights::validate_dense: int4 requires group_elems=128");
        }
        return;
    }
    if (w.format == QuantFormat::exl3) {
        if (w.scales == nullptr || w.zeros == nullptr || w.group_elems != 128 ||
            (w.rows % 128) != 0 || (w.cols % 128) != 0 || w.row_map != nullptr) {
            throw std::runtime_error("weights::validate_dense: invalid exl3 descriptor");
        }
        return;
    }
    if (has_cap(spec.caps, QuantCap::dense_tail_cols)) {
        if (w.scales == nullptr || (w.cols % 16) != 0) {
            throw std::runtime_error("weights::validate_dense: block-scaled format bad layout");
        }
        return;
    }
    if ((w.cols % spec.qk) != 0) {
        throw std::runtime_error("weights::validate_dense: cols not aligned to qk");
    }
    if (spec.needs_scales) {
        if (w.scales == nullptr) {
            throw std::runtime_error("weights::validate_dense: missing required scales");
        }
    } else if (w.format != QuantFormat::q8_0 && w.scales != nullptr) {
        throw std::runtime_error("weights::validate_dense: unexpected scales pointer");
    }
}

inline void validate_expert(const Expert& e, int hidden, int inter, int experts, int top_k) {
    if (e.w13 == nullptr || e.w2 == nullptr) {
        throw std::runtime_error("weights::validate_expert: null expert weight pointer");
    }
    if (hidden <= 0 || inter <= 0 || experts <= 0 || top_k <= 0 || top_k > experts) {
        throw std::runtime_error("weights::validate_expert: invalid shape");
    }
    const auto check_role = [](QuantFormat fmt, ExpertLayout layout, const void* scales,
                               GateUpLayout gu, bool is_w13, int rows, int cols, int inter_dim) {
        if (!has_cap(fmt, QuantCap::expert)) {
            throw std::runtime_error("weights::validate_expert: unsupported expert format");
        }
        const FormatSpec spec = format_spec(fmt);
        if (spec.needs_scales && scales == nullptr && fmt != QuantFormat::exl3) {
            throw std::runtime_error("weights::validate_expert: missing required expert scales");
        }
        if (fmt == QuantFormat::fp8_block) {
            if ((rows % 128) != 0 || (cols % 128) != 0) {
                throw std::runtime_error(
                    "weights::validate_expert: fp8_block requires 128-aligned dims");
            }
            if (is_w13 && (gu != GateUpLayout::split || (inter_dim % 128) != 0)) {
                throw std::runtime_error(
                    "weights::validate_expert: fp8_block w13 requires split layout");
            }
        } else if (fmt == QuantFormat::mxfp8_block32) {
            if ((rows % 32) != 0 || (cols % 32) != 0) {
                throw std::runtime_error(
                    "weights::validate_expert: mxfp8_block32 requires 32-aligned dims");
            }
            if (is_w13 && (gu != GateUpLayout::split || (inter_dim % 32) != 0)) {
                throw std::runtime_error(
                    "weights::validate_expert: mxfp8_block32 w13 requires split layout");
            }
        } else if (spec.qk > 1 && (cols % spec.qk) != 0) {
            throw std::runtime_error("weights::validate_expert: cols not aligned to qk");
        }
        if (layout == ExpertLayout::s8tc_16x256) {
            if (spec.moe_s8tc_tile_bytes == 0 || (rows % 16) != 0 || (cols % 256) != 0) {
                throw std::runtime_error("weights::validate_expert: invalid s8tc_16x256 layout");
            }
            if (is_w13 && gu == GateUpLayout::split && (inter_dim % 16) != 0) {
                throw std::runtime_error(
                    "weights::validate_expert: split s8tc w13 requires inter % 16 == 0");
            }
        }
    };
    check_role(e.w13_format, e.w13_layout, e.w13_scale, e.gate_up, true,
               w13_rows(e.gate_up, inter), hidden, inter);
    check_role(e.w2_format, e.w2_layout, e.w2_scale, e.gate_up, false, hidden, inter, inter);
}

constexpr std::string_view name_of(Storage s) noexcept { return lookup_name(k_storage_names, s); }
constexpr std::optional<Storage> parse_storage(std::string_view s) noexcept {
    return lookup_value(k_storage_names, s);
}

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

constexpr std::optional<std::size_t> storage_bytes(Storage type, std::size_t row_elems,
                                                   std::size_t rows = 1) noexcept {
    std::size_t qk = 1;
    std::size_t block_bytes = 0;
    switch (type) {
        case Storage::f32:        qk = 1;   block_bytes = 4;   break;
        case Storage::f16:        qk = 1;   block_bytes = 2;   break;
        case Storage::bf16:       qk = 1;   block_bytes = 2;   break;
        case Storage::fp8_e4m3:   qk = 1;   block_bytes = 1;   break;
        case Storage::u8:         qk = 1;   block_bytes = 1;   break;
        case Storage::i8:         qk = 1;   block_bytes = 1;   break;
        case Storage::i16:        qk = 1;   block_bytes = 2;   break;
        case Storage::i32:        qk = 1;   block_bytes = 4;   break;
        case Storage::i64:        qk = 1;   block_bytes = 8;   break;
        case Storage::q4_0:       qk = 32;  block_bytes = 18;  break;
        case Storage::q4_1:       qk = 32;  block_bytes = 20;  break;
        case Storage::q5_0:       qk = 32;  block_bytes = 22;  break;
        case Storage::q8_0:       qk = 32;  block_bytes = 34;  break;
        case Storage::q2_k:       qk = 256; block_bytes = 84;  break;
        case Storage::q3_k:       qk = 256; block_bytes = 110; break;
        case Storage::q4_k:       qk = 256; block_bytes = 144; break;
        case Storage::q5_k:       qk = 256; block_bytes = 176; break;
        case Storage::q6_k:       qk = 256; block_bytes = 210; break;
        case Storage::iq4_nl:     qk = 32;  block_bytes = 18;  break;
        case Storage::iq4_xs:     qk = 256; block_bytes = 136; break;
        case Storage::mxfp4:      qk = 32;  block_bytes = 17;  break;
        case Storage::nvfp4_ggml: qk = 64;  block_bytes = 36;  break;
        case Storage::fp8_e5m2:   qk = 1;   block_bytes = 1;   break;
        case Storage::fp8_e8m0:   qk = 1;   block_bytes = 1;   break;
        case Storage::q5_1:       qk = 32;  block_bytes = 24;  break;
        case Storage::q2_0:       qk = 64;  block_bytes = 18;  break;
        case Storage::iq1_s:      qk = 256; block_bytes = 50;  break;
        case Storage::iq1_m:      qk = 256; block_bytes = 56;  break;
        case Storage::iq2_xxs:    qk = 256; block_bytes = 66;  break;
        case Storage::iq2_xs:     qk = 256; block_bytes = 74;  break;
        case Storage::iq2_s:      qk = 256; block_bytes = 82;  break;
        case Storage::iq3_xxs:    qk = 256; block_bytes = 98;  break;
        case Storage::iq3_s:      qk = 256; block_bytes = 110; break;
        case Storage::mxfp8_ggml: qk = 128; block_bytes = 132; break;
    }
    if (block_bytes == 0 || (row_elems % qk) != 0) return std::nullopt;
    if (rows == 0) return std::size_t{0};
    const std::size_t blocks_per_row = row_elems / qk;
    if (blocks_per_row > ((std::numeric_limits<std::size_t>::max)() / block_bytes) / rows) {
        return std::nullopt;
    }
    return blocks_per_row * block_bytes * rows;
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
