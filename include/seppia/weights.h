#pragma once

#include "seppia/expert_types.h"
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

enum class DenseFormat : uint8_t {
    bf16,
    fp8,
    int8,
    int4,
    q4_0,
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
    exl3,
    mxfp8,
    mxfp8_block32,
    nvfp4,
    fp8_block,
    q4_1,
    q5_1,
    q2_0,
    iq1_s,
    iq1_m,
    iq2_xxs,
    iq2_xs,
    iq2_s,
    iq3_xxs,
    iq3_s,
};

static_assert(static_cast<uint8_t>(DenseFormat::exl3) == 15);

inline constexpr auto k_dense_names = std::to_array<std::pair<std::string_view, DenseFormat>>({
    {"bf16", DenseFormat::bf16},
    {"fp8", DenseFormat::fp8},
    {"int8", DenseFormat::int8},
    {"int4", DenseFormat::int4},
    {"q4_0", DenseFormat::q4_0},
    {"q5_0", DenseFormat::q5_0},
    {"q8_0", DenseFormat::q8_0},
    {"q2_k", DenseFormat::q2_k},
    {"q3_k", DenseFormat::q3_k},
    {"q4_k", DenseFormat::q4_k},
    {"q5_k", DenseFormat::q5_k},
    {"q6_k", DenseFormat::q6_k},
    {"iq4_nl", DenseFormat::iq4_nl},
    {"iq4_xs", DenseFormat::iq4_xs},
    {"mxfp4", DenseFormat::mxfp4},
    {"exl3", DenseFormat::exl3},
    {"mxfp8", DenseFormat::mxfp8},
    {"mxfp8_block32", DenseFormat::mxfp8_block32},
    {"nvfp4", DenseFormat::nvfp4},
    {"fp8_block", DenseFormat::fp8_block},
    {"q4_1", DenseFormat::q4_1},
    {"q5_1", DenseFormat::q5_1},
    {"q2_0", DenseFormat::q2_0},
    {"iq1_s", DenseFormat::iq1_s},
    {"iq1_m", DenseFormat::iq1_m},
    {"iq2_xxs", DenseFormat::iq2_xxs},
    {"iq2_xs", DenseFormat::iq2_xs},
    {"iq2_s", DenseFormat::iq2_s},
    {"iq3_xxs", DenseFormat::iq3_xxs},
    {"iq3_s", DenseFormat::iq3_s},
});
inline constexpr std::size_t k_dense_format_count = k_dense_names.size();
static_assert(k_dense_format_count == 30);
static_assert(static_cast<std::size_t>(DenseFormat::iq3_s) + 1 == k_dense_format_count);
static_assert([]() constexpr noexcept {
    for (std::size_t i = 0; i < k_dense_format_count; ++i) {
        if (static_cast<std::size_t>(k_dense_names[i].second) != i) return false;
    }
    return true;
}());

using kernels::ExpertFormat;
static_assert(static_cast<uint8_t>(ExpertFormat::exl3) == 17);

inline constexpr auto k_expert_names = std::to_array<std::pair<std::string_view, ExpertFormat>>({
    {"nvfp4", ExpertFormat::nvfp4},
    {"mxfp8", ExpertFormat::mxfp8},
    {"bf16", ExpertFormat::bf16},
    {"fp8", ExpertFormat::fp8},
    {"fp8_block", ExpertFormat::fp8_block},
    {"int8", ExpertFormat::int8},
    {"q4_0", ExpertFormat::q4_0},
    {"q5_0", ExpertFormat::q5_0},
    {"q8_0", ExpertFormat::q8_0},
    {"q2_k", ExpertFormat::q2_k},
    {"q3_k", ExpertFormat::q3_k},
    {"q4_k", ExpertFormat::q4_k},
    {"q5_k", ExpertFormat::q5_k},
    {"q6_k", ExpertFormat::q6_k},
    {"iq4_nl", ExpertFormat::iq4_nl},
    {"iq4_xs", ExpertFormat::iq4_xs},
    {"mxfp4", ExpertFormat::mxfp4},
    {"exl3", ExpertFormat::exl3},
    {"q4_1", ExpertFormat::q4_1},
    {"q5_1", ExpertFormat::q5_1},
    {"q2_0", ExpertFormat::q2_0},
    {"iq1_s", ExpertFormat::iq1_s},
    {"iq1_m", ExpertFormat::iq1_m},
    {"iq2_xxs", ExpertFormat::iq2_xxs},
    {"iq2_xs", ExpertFormat::iq2_xs},
    {"iq2_s", ExpertFormat::iq2_s},
    {"iq3_xxs", ExpertFormat::iq3_xxs},
    {"iq3_s", ExpertFormat::iq3_s},
    {"mxfp8_block32", ExpertFormat::mxfp8_block32},
});
inline constexpr std::size_t k_expert_format_count = k_expert_names.size();
static_assert(k_expert_format_count == 29);
static_assert(static_cast<std::size_t>(ExpertFormat::mxfp8_block32) + 1 == k_expert_format_count);
static_assert([]() constexpr noexcept {
    for (std::size_t i = 0; i < k_expert_format_count; ++i) {
        if (static_cast<std::size_t>(k_expert_names[i].second) != i) return false;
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

using kernels::Exl3Codebook;
using kernels::ExpertLayout;
using kernels::GateUpLayout;
using kernels::is_supported_moe_act_layout;
using kernels::k_exl3_flag_moe_strips;
using kernels::k_exl3_flag_shared_w13_suh;
using kernels::k_exl3_flag_strips;
using kernels::k_exl3_mcg_mult;
using kernels::MoeAct;
using kernels::MoeShape;
using kernels::PrefillMissStage;
using kernels::resolve_up_act_mode;
using kernels::UpActMode;

enum class DenseLayout : uint8_t {
    row_major = 0,
    s8tc_16x32 = 1,
};

inline constexpr auto k_dense_layout_names =
    std::to_array<std::pair<std::string_view, DenseLayout>>({
        {"row_major", DenseLayout::row_major},
        {"s8tc_16x32", DenseLayout::s8tc_16x32},
    });
inline constexpr std::size_t k_dense_layout_count = k_dense_layout_names.size();
static_assert(k_dense_layout_count == 2);
static_assert(static_cast<std::size_t>(DenseLayout::s8tc_16x32) + 1 == k_dense_layout_count);
static_assert([]() constexpr noexcept {
    for (std::size_t i = 0; i < k_dense_layout_count; ++i) {
        if (static_cast<std::size_t>(k_dense_layout_names[i].second) != i) return false;
    }
    return true;
}());

inline constexpr auto k_expert_layout_names =
    std::to_array<std::pair<std::string_view, ExpertLayout>>({
        {"row_major", ExpertLayout::row_major},
        {"s8tc_16x256", ExpertLayout::s8tc_16x256},
        {"mxfp4_col_g32", ExpertLayout::mxfp4_col_g32},
    });
inline constexpr std::size_t k_expert_layout_count = k_expert_layout_names.size();
static_assert(k_expert_layout_count == 3);
static_assert(static_cast<std::size_t>(ExpertLayout::mxfp4_col_g32) + 1 == k_expert_layout_count);
static_assert([]() constexpr noexcept {
    for (std::size_t i = 0; i < k_expert_layout_count; ++i) {
        if (static_cast<std::size_t>(k_expert_layout_names[i].second) != i) return false;
    }
    return true;
}());

inline constexpr auto k_gate_up_layout_names =
    std::to_array<std::pair<std::string_view, GateUpLayout>>({
        {"interleaved", GateUpLayout::interleaved},
        {"split", GateUpLayout::split},
        {"nongated", GateUpLayout::nongated},
    });
inline constexpr std::size_t k_gate_up_layout_count = k_gate_up_layout_names.size();
static_assert(k_gate_up_layout_count == 3);
static_assert(static_cast<std::size_t>(GateUpLayout::nongated) + 1 == k_gate_up_layout_count);
static_assert([]() constexpr noexcept {
    for (std::size_t i = 0; i < k_gate_up_layout_count; ++i) {
        if (static_cast<std::size_t>(k_gate_up_layout_names[i].second) != i) return false;
    }
    return true;
}());

inline constexpr auto k_moe_act_names = std::to_array<std::pair<std::string_view, MoeAct>>({
    {"swiglu", MoeAct::swiglu},
    {"squared_relu_tanh", MoeAct::squared_relu_tanh},
});
inline constexpr std::size_t k_moe_act_count = k_moe_act_names.size();
static_assert(k_moe_act_count == 2);
static_assert(static_cast<std::size_t>(MoeAct::squared_relu_tanh) + 1 == k_moe_act_count);
static_assert([]() constexpr noexcept {
    for (std::size_t i = 0; i < k_moe_act_count; ++i) {
        if (static_cast<std::size_t>(k_moe_act_names[i].second) != i) return false;
    }
    return true;
}());

inline constexpr auto k_exl3_codebook_names =
    std::to_array<std::pair<std::string_view, Exl3Codebook>>({
        {"inst3", Exl3Codebook::inst3},
        {"mcg", Exl3Codebook::mcg},
        {"mul1", Exl3Codebook::mul1},
    });
inline constexpr std::size_t k_exl3_codebook_count = k_exl3_codebook_names.size();
static_assert(k_exl3_codebook_count == 3);
static_assert(static_cast<std::size_t>(Exl3Codebook::mul1) + 1 == k_exl3_codebook_count);
static_assert([]() constexpr noexcept {
    for (std::size_t i = 0; i < k_exl3_codebook_count; ++i) {
        if (static_cast<std::size_t>(k_exl3_codebook_names[i].second) != i) return false;
    }
    return true;
}());

enum class Nvfp4ActMode : uint8_t {
    auto_pick = 0,
    a16_only = 1,
};

struct Dense {
    const void* data = nullptr;
    const void* scales = nullptr;
    const void* zeros = nullptr;
    const int32_t* row_map = nullptr;
    int rows = 0;
    int cols = 0;
    int group_elems = 0;
    DenseFormat format = DenseFormat::bf16;
    uint8_t exl3_bits = 0;
    uint8_t exl3_codebook = 0;
    uint8_t exl3_flags = 0;
    DenseLayout layout = DenseLayout::row_major;
    const int32_t* strip_map = nullptr;
    int map_strips = 0;
    float global_scale = 1.0f;
    const void* swizzled_scales = nullptr;
    Nvfp4ActMode nvfp4_act_mode = Nvfp4ActMode::auto_pick;
    float act_scale = 0.0f;
};

using kernels::Expert;

static_assert(std::is_trivially_copyable_v<Dense>);
static_assert(!std::is_polymorphic_v<Dense>);
static_assert(std::is_trivially_copyable_v<Expert>);
static_assert(!std::is_polymorphic_v<Expert>);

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
    bool allows_tail_cols = false;
    std::size_t s8tc_tile_bytes = 0;
    int wgemm_q8_k_align = 0;
    uint32_t caps = 0u;
};
static_assert(std::is_trivially_copyable_v<FormatSpec>);

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr FormatSpec dense_spec(DenseFormat fmt) noexcept {
    constexpr uint32_t k_dq8 = cap_bits(QuantCap::row_dequant_8bit);
    constexpr uint32_t k_s8 = cap_bits(QuantCap::dense_s8tc);
    constexpr uint32_t k_bs = cap_bits(QuantCap::block_scaled);
    constexpr uint32_t k_gp = cap_bits(QuantCap::grouped_proj);
    constexpr uint32_t k_dq4 = cap_bits(QuantCap::draft_q4_pack);
    switch (fmt) {
        case DenseFormat::bf16:          return {1,   1,   2,   false, false, false, 0,   0, k_gp | k_dq4};
        case DenseFormat::fp8:           return {1,   1,   1,   true,  false, false, 0,   0, k_gp | k_dq4};
        case DenseFormat::int8:          return {1,   1,   1,   true,  false, false, 0,   0, 0u};
        case DenseFormat::int4:          return {128, 1,   64,  true,  false, false, 0,   0, k_dq8};
        case DenseFormat::q4_0:          return {32,  1,   18,  false, false, false, 288, 0, k_dq8 | k_s8};
        case DenseFormat::q5_0:          return {32,  1,   22,  false, false, false, 352, 0, k_dq8 | k_s8};
        case DenseFormat::q8_0:          return {32,  1,   34,  false, false, false, 544, 0, k_dq8 | k_s8 | k_dq4};
        case DenseFormat::q2_k:          return {256, 1,   84,  false, false, false, 0,   0, k_dq8};
        case DenseFormat::q3_k:          return {256, 1,   110, false, false, false, 256, 0, k_dq8 | k_s8};
        case DenseFormat::q4_k:          return {256, 1,   144, false, true,  false, 320, 0, k_dq8 | k_s8};
        case DenseFormat::q5_k:          return {256, 1,   176, false, true,  false, 384, 0, k_dq8 | k_s8};
        case DenseFormat::q6_k:          return {256, 1,   210, false, false, false, 448, 0, k_dq8 | k_s8};
        case DenseFormat::iq4_nl:        return {32,  1,   18,  false, false, false, 288, 0, k_dq8 | k_s8};
        case DenseFormat::iq4_xs:        return {256, 1,   136, false, false, false, 320, 0, k_dq8 | k_s8};
        case DenseFormat::mxfp4:         return {32,  1,   17,  false, false, false, 0,   0, k_dq8 | k_bs | k_gp};
        case DenseFormat::exl3:          return {128, 128, 0,   true,  false, false, 0,   0, k_dq8};
        case DenseFormat::mxfp8:         return {32,  1,   32,  true,  false, false, 0,   0, k_bs | k_gp | k_dq4};
        case DenseFormat::mxfp8_block32: return {32,  32,  32,  true,  false, true,  0,   0, k_bs | k_gp};
        case DenseFormat::nvfp4:         return {16,  1,   8,   true,  false, false, 0,   0, k_dq8 | k_bs | k_gp};
        case DenseFormat::fp8_block:     return {128, 128, 128, true,  false, true,  0,   0, k_bs};
        case DenseFormat::q4_1:          return {32,  1,   20,  false, true,  false, 0,   0, k_dq8};
        case DenseFormat::q5_1:          return {32,  1,   24,  false, true,  false, 0,   0, k_dq8};
        case DenseFormat::q2_0:          return {64,  1,   18,  false, false, false, 0,   0, k_dq8};
        case DenseFormat::iq1_s:         return {256, 1,   50,  false, true,  false, 0,   0, k_dq8};
        case DenseFormat::iq1_m:         return {256, 1,   56,  false, false, false, 0,   0, k_dq8};
        case DenseFormat::iq2_xxs:       return {256, 1,   66,  false, false, false, 0,   0, k_dq8};
        case DenseFormat::iq2_xs:        return {256, 1,   74,  false, false, false, 0,   0, k_dq8};
        case DenseFormat::iq2_s:         return {256, 1,   82,  false, false, false, 0,   0, k_dq8};
        case DenseFormat::iq3_xxs:       return {256, 1,   98,  false, false, false, 256, 0, k_dq8 | k_s8};
        case DenseFormat::iq3_s:         return {256, 1,   110, false, false, false, 288, 0, k_dq8 | k_s8};
    }
    return {};
}

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr FormatSpec expert_spec(ExpertFormat fmt) noexcept {
    constexpr uint32_t k_wq8 = cap_bits(QuantCap::wgemm_q8);
    constexpr uint32_t k_kf = cap_bits(QuantCap::kquant_fast);
    constexpr uint32_t k_ffp8 = cap_bits(QuantCap::fast_fp8_expert);
    constexpr uint32_t k_s8 = cap_bits(QuantCap::moe_s8tc);
    constexpr uint32_t k_q80 = cap_bits(QuantCap::cpu_vnni_q8_0);
    constexpr uint32_t k_q8k = cap_bits(QuantCap::cpu_vnni_q8_k);
    constexpr uint32_t k_bs = cap_bits(QuantCap::block_scaled);
    constexpr uint32_t k_iqd = cap_bits(QuantCap::iq_dp4a);
    switch (fmt) {
        case ExpertFormat::nvfp4:         return {16,  1,   8,   true,  false, false, 0,    0,   k_bs};
        case ExpertFormat::mxfp8:         return {32,  1,   32,  true,  false, false, 0,    0,   k_ffp8 | k_bs};
        case ExpertFormat::bf16:          return {1,   1,   2,   false, false, false, 0,    0,   0u};
        case ExpertFormat::fp8:           return {1,   1,   1,   true,  false, false, 0,    0,   0u};
        case ExpertFormat::fp8_block:     return {128, 128, 128, true,  false, false, 0,    0,   k_ffp8 | k_bs};
        case ExpertFormat::int8:          return {1,   1,   1,   true,  false, false, 0,    0,   k_q80};
        case ExpertFormat::q4_0:          return {32,  1,   18,  false, false, false, 0,    128, k_wq8 | k_q80};
        case ExpertFormat::q5_0:          return {32,  1,   22,  false, false, false, 0,    0,   k_q80};
        case ExpertFormat::q8_0:          return {32,  1,   34,  false, false, false, 0,    128, k_wq8 | k_q80};
        case ExpertFormat::q2_k:          return {256, 1,   84,  false, false, false, 1344, 256, k_wq8 | k_s8 | k_q8k | k_iqd};
        case ExpertFormat::q3_k:          return {256, 1,   110, false, false, false, 1760, 256, k_wq8 | k_s8 | k_q8k};
        case ExpertFormat::q4_k:          return {256, 1,   144, false, true,  false, 2304, 256, k_wq8 | k_kf | k_s8 | k_q8k};
        case ExpertFormat::q5_k:          return {256, 1,   176, false, true,  false, 0,    256, k_wq8 | k_kf | k_q8k};
        case ExpertFormat::q6_k:          return {256, 1,   210, false, false, false, 0,    256, k_wq8 | k_kf | k_q8k};
        case ExpertFormat::iq4_nl:        return {32,  1,   18,  false, false, false, 0,    128, k_wq8 | k_q80};
        case ExpertFormat::iq4_xs:        return {256, 1,   136, false, false, false, 2176, 256, k_wq8 | k_kf | k_s8 | k_q8k};
        case ExpertFormat::mxfp4:         return {32,  1,   17,  false, false, false, 0,    128, k_wq8 | k_bs};
        case ExpertFormat::exl3:          return {128, 128, 0,   true,  false, false, 0,    0,   0u};
        case ExpertFormat::q4_1:          return {32,  1,   20,  false, true,  false, 0,    0,   k_q80};
        case ExpertFormat::q5_1:          return {32,  1,   24,  false, true,  false, 0,    0,   k_q80};
        case ExpertFormat::q2_0:          return {64,  1,   18,  false, false, false, 0,    0,   k_q80};
        case ExpertFormat::iq1_s:         return {256, 1,   50,  false, true,  false, 0,    0,   k_q8k | k_iqd};
        case ExpertFormat::iq1_m:         return {256, 1,   56,  false, false, false, 0,    0,   k_q8k | k_iqd};
        case ExpertFormat::iq2_xxs:       return {256, 1,   66,  false, false, false, 0,    0,   k_q8k | k_iqd};
        case ExpertFormat::iq2_xs:        return {256, 1,   74,  false, false, false, 0,    0,   k_q8k | k_iqd};
        case ExpertFormat::iq2_s:         return {256, 1,   82,  false, false, false, 0,    0,   k_q8k | k_iqd};
        case ExpertFormat::iq3_xxs:       return {256, 1,   98,  false, false, false, 0,    0,   k_q8k | k_iqd};
        case ExpertFormat::iq3_s:         return {256, 1,   110, false, false, false, 0,    256, k_wq8 | k_q8k | k_iqd};
        case ExpertFormat::mxfp8_block32: return {32,  32,  32,  true,  false, false, 0,    0,   k_bs};
    }
    return {};
}

inline constexpr std::array<FormatSpec, k_dense_format_count> k_dense_specs = []() constexpr {
    std::array<FormatSpec, k_dense_format_count> out{};
    for (std::size_t i = 0; i < k_dense_format_count; ++i) {
        out[i] = dense_spec(static_cast<DenseFormat>(i));
    }
    return out;
}();

inline constexpr std::array<FormatSpec, k_expert_format_count> k_expert_specs = []() constexpr {
    std::array<FormatSpec, k_expert_format_count> out{};
    for (std::size_t i = 0; i < k_expert_format_count; ++i) {
        out[i] = expert_spec(static_cast<ExpertFormat>(i));
    }
    return out;
}();

static_assert([]() constexpr noexcept {
    for (const FormatSpec& s : k_dense_specs) {
        if (s.qk < 1 || s.group_rows < 1) return false;
        if ((s.s8tc_tile_bytes != 0) != has_cap(s.caps, QuantCap::dense_s8tc)) return false;
    }
    for (const FormatSpec& s : k_expert_specs) {
        if (s.qk < 1 || s.group_rows < 1) return false;
        if ((s.s8tc_tile_bytes != 0) != has_cap(s.caps, QuantCap::moe_s8tc)) return false;
        if ((s.wgemm_q8_k_align > 0) != has_cap(s.caps, QuantCap::wgemm_q8)) return false;
    }
    return true;
}());

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr bool dense_has_cap(DenseFormat fmt, QuantCap cap) noexcept {
    return has_cap(dense_spec(fmt).caps, cap);
}

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr bool expert_has_cap(ExpertFormat fmt, QuantCap cap) noexcept {
    return has_cap(expert_spec(fmt).caps, cap);
}

constexpr std::size_t expert_scale_plane_bytes(ExpertFormat fmt, int rows, int cols) noexcept {
    switch (fmt) {
        case ExpertFormat::int8:
        case ExpertFormat::fp8:
            return static_cast<std::size_t>(rows) * sizeof(float);
        case ExpertFormat::fp8_block:
            return static_cast<std::size_t>(rows / 128) * static_cast<std::size_t>(cols / 128) *
                   sizeof(float);
        case ExpertFormat::mxfp8:
            return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 32);
        case ExpertFormat::mxfp8_block32:
            return static_cast<std::size_t>(rows / 32) * static_cast<std::size_t>(cols / 32);
        case ExpertFormat::nvfp4:
            return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 16);
        case ExpertFormat::exl3:
            return static_cast<std::size_t>(cols) * sizeof(uint16_t);
        case ExpertFormat::bf16:
        case ExpertFormat::q4_0:
        case ExpertFormat::q5_0:
        case ExpertFormat::q8_0:
        case ExpertFormat::q2_k:
        case ExpertFormat::q3_k:
        case ExpertFormat::q4_k:
        case ExpertFormat::q5_k:
        case ExpertFormat::q6_k:
        case ExpertFormat::iq4_nl:
        case ExpertFormat::iq4_xs:
        case ExpertFormat::mxfp4:
        case ExpertFormat::q4_1:
        case ExpertFormat::q5_1:
        case ExpertFormat::q2_0:
        case ExpertFormat::iq1_s:
        case ExpertFormat::iq1_m:
        case ExpertFormat::iq2_xxs:
        case ExpertFormat::iq2_xs:
        case ExpertFormat::iq2_s:
        case ExpertFormat::iq3_xxs:
        case ExpertFormat::iq3_s:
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
    if (w.format == DenseFormat::q8_0 && w.scales != nullptr) {
        if ((w.cols % 32) != 0) return std::nullopt;
        return static_cast<std::size_t>(w.cols);
    }
    if (spec.allows_tail_cols) {
        if ((w.cols % 16) != 0) return std::nullopt;
        return static_cast<std::size_t>(w.cols);
    }
    if (spec.qk <= 0 || (w.cols % spec.qk) != 0) return std::nullopt;
    return checked_mul_bytes(static_cast<std::size_t>(w.cols / spec.qk), spec.block_bytes);
}

constexpr std::optional<std::size_t> dense_scale_row_bytes(const Dense& w) noexcept {
    switch (w.format) {
        case DenseFormat::fp8:
        case DenseFormat::int8:
            return sizeof(float);
        case DenseFormat::int4:
            if (w.group_elems != 128 && w.group_elems != 32) return std::nullopt;
            return static_cast<std::size_t>(w.cols / w.group_elems) * sizeof(uint16_t);
        case DenseFormat::q8_0:
            return static_cast<std::size_t>(w.cols / 32) * sizeof(uint16_t);
        case DenseFormat::mxfp8:
        case DenseFormat::mxfp8_block32:
            return (static_cast<std::size_t>(w.cols) + 31u) / 32u;
        case DenseFormat::fp8_block:
            return ((static_cast<std::size_t>(w.cols) + 127u) / 128u) * sizeof(float);
        case DenseFormat::nvfp4:
            return static_cast<std::size_t>(w.cols / 16);
        case DenseFormat::bf16:
        case DenseFormat::q4_0:
        case DenseFormat::q5_0:
        case DenseFormat::q2_k:
        case DenseFormat::q3_k:
        case DenseFormat::q4_k:
        case DenseFormat::q5_k:
        case DenseFormat::q6_k:
        case DenseFormat::iq4_nl:
        case DenseFormat::iq4_xs:
        case DenseFormat::mxfp4:
        case DenseFormat::exl3:
        case DenseFormat::q4_1:
        case DenseFormat::q5_1:
        case DenseFormat::q2_0:
        case DenseFormat::iq1_s:
        case DenseFormat::iq1_m:
        case DenseFormat::iq2_xxs:
        case DenseFormat::iq2_xs:
        case DenseFormat::iq2_s:
        case DenseFormat::iq3_xxs:
        case DenseFormat::iq3_s:
            return std::nullopt;
    }
    return std::nullopt;
}

}  // namespace detail

inline std::optional<Dense> slice_rows(const Dense& w, int row_off, int rows,
                                       bool allow_null_data = false) noexcept {
    if ((!allow_null_data && w.data == nullptr) || row_off < 0 || rows <= 0 || w.rows <= 0 ||
        w.cols <= 0 || row_off > w.rows - rows || w.row_map != nullptr || w.strip_map != nullptr ||
        w.format == DenseFormat::exl3) {
        return std::nullopt;
    }
    const FormatSpec spec = dense_spec(w.format);
    Dense out = w;
    out.rows = rows;
    out.swizzled_scales = nullptr;

    if (w.layout == DenseLayout::s8tc_16x32) {
        if (w.scales != nullptr || w.zeros != nullptr || w.group_elems != 0 ||
            spec.s8tc_tile_bytes == 0 || (w.cols % 32) != 0 || (w.cols % spec.qk) != 0 ||
            (row_off % 16) != 0 || (rows % 16) != 0) {
            return std::nullopt;
        }
        const auto row_tile_bytes =
            detail::checked_mul_bytes(static_cast<std::size_t>(w.cols / 32), spec.s8tc_tile_bytes);
        if (!row_tile_bytes.has_value()) return std::nullopt;
        const auto data_off_bytes =
            detail::checked_mul_bytes(static_cast<std::size_t>(row_off / 16), *row_tile_bytes);
        if (!data_off_bytes.has_value()) return std::nullopt;
        if (w.data != nullptr) out.data = static_cast<const uint8_t*>(w.data) + *data_off_bytes;
        return out;
    }
    if (w.layout != DenseLayout::row_major || spec.block_bytes == 0) return std::nullopt;
    if (spec.group_rows > 1 && (row_off % spec.group_rows) != 0) return std::nullopt;
    if (w.format == DenseFormat::int4) {
        if ((w.group_elems != 128 && w.group_elems != 32) ||
            (w.zeros != nullptr && w.group_elems != 128)) {
            return std::nullopt;
        }
    } else if (w.group_elems != 0 || w.zeros != nullptr) {
        return std::nullopt;
    }
    if (w.data != nullptr && spec.needs_scales && w.scales == nullptr) return std::nullopt;
    if (!spec.needs_scales && w.format != DenseFormat::q8_0 && w.scales != nullptr) {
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
    if ((w.format == DenseFormat::mxfp8 || w.format == DenseFormat::nvfp4) &&
        w.swizzled_scales != nullptr && (row_off % 128) == 0 && (rows % 128) == 0) {
        const std::size_t grp = (w.format == DenseFormat::nvfp4) ? 16u : 32u;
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
    if (expected_k > 0 && w.cols != expected_k) {
        throw std::runtime_error("weights::validate_dense: unexpected weight cols");
    }
    if (!allow_row_map && w.row_map != nullptr) {
        throw std::runtime_error("weights::validate_dense: row_map not supported");
    }
    if (!std::isfinite(w.global_scale) || w.global_scale <= 0.0f) {
        throw std::runtime_error("weights::validate_dense: global_scale must be finite and > 0");
    }
    if (w.format != DenseFormat::nvfp4 && w.global_scale != 1.0f) {
        throw std::runtime_error("weights::validate_dense: global_scale != 1 only valid for nvfp4");
    }
    if (w.nvfp4_act_mode != Nvfp4ActMode::auto_pick &&
        w.nvfp4_act_mode != Nvfp4ActMode::a16_only) {
        throw std::runtime_error("weights::validate_dense: invalid nvfp4_act_mode");
    }
    if (!std::isfinite(w.act_scale) || w.act_scale < 0.0f) {
        throw std::runtime_error("weights::validate_dense: act_scale must be finite and >= 0");
    }
    if (w.format != DenseFormat::nvfp4 &&
        (w.nvfp4_act_mode != Nvfp4ActMode::auto_pick || w.act_scale != 0.0f)) {
        throw std::runtime_error(
            "weights::validate_dense: nvfp4_act_mode/act_scale only valid for nvfp4");
    }
    const FormatSpec spec = dense_spec(w.format);
    if (w.layout == DenseLayout::s8tc_16x32) {
        if (spec.s8tc_tile_bytes == 0 || (w.cols % spec.qk) != 0 || (w.cols % 32) != 0 ||
            w.scales != nullptr) {
            throw std::runtime_error("weights::validate_dense: invalid s8tc_16x32 descriptor");
        }
        return;
    }
    if (w.format == DenseFormat::bf16) {
        if (w.scales != nullptr || (w.cols % 8) != 0) {
            throw std::runtime_error("weights::validate_dense: bf16 bad layout");
        }
        return;
    }
    if (w.format == DenseFormat::fp8 || w.format == DenseFormat::int8) {
        if (w.scales == nullptr || (w.cols % 16) != 0) {
            throw std::runtime_error("weights::validate_dense: fp8/int8 bad layout");
        }
        return;
    }
    if (w.format == DenseFormat::int4) {
        if (w.group_elems != 128 || w.scales == nullptr || (w.cols % 128) != 0) {
            throw std::runtime_error("weights::validate_dense: int4 requires group_elems=128");
        }
        return;
    }
    if (w.format == DenseFormat::exl3) {
        if (w.scales == nullptr || w.zeros == nullptr || w.group_elems != 128 ||
            (w.rows % 128) != 0 || (w.cols % 128) != 0 || w.row_map != nullptr) {
            throw std::runtime_error("weights::validate_dense: invalid exl3 descriptor");
        }
        return;
    }
    if (spec.allows_tail_cols) {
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
    } else if (w.format != DenseFormat::q8_0 && w.scales != nullptr) {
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
    const auto check_role = [](ExpertFormat fmt, ExpertLayout layout, const void* scales,
                               GateUpLayout gu, bool is_w13, int rows, int cols, int inter_dim) {
        const FormatSpec spec = expert_spec(fmt);
        if (spec.needs_scales && scales == nullptr && fmt != ExpertFormat::exl3) {
            throw std::runtime_error("weights::validate_expert: missing required expert scales");
        }
        if (fmt == ExpertFormat::fp8_block) {
            if ((rows % 128) != 0 || (cols % 128) != 0) {
                throw std::runtime_error("weights::validate_expert: fp8_block requires 128-aligned dims");
            }
            if (is_w13 && (gu != GateUpLayout::split || (inter_dim % 128) != 0)) {
                throw std::runtime_error("weights::validate_expert: fp8_block w13 requires split layout");
            }
        } else if (fmt == ExpertFormat::mxfp8_block32) {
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
            if (spec.s8tc_tile_bytes == 0 || (rows % 16) != 0 || (cols % 256) != 0) {
                throw std::runtime_error("weights::validate_expert: invalid s8tc_16x256 layout");
            }
            if (is_w13 && gu == GateUpLayout::split && (inter_dim % 16) != 0) {
                throw std::runtime_error("weights::validate_expert: split s8tc w13 requires inter % 16 == 0");
            }
        }
    };
    check_role(e.w13_format, e.w13_layout, e.w13_scale, e.gate_up, true,
               kernels::w13_rows(e.gate_up, inter), hidden, inter);
    check_role(e.w2_format, e.w2_layout, e.w2_scale, e.gate_up, false, hidden, inter, inter);
}

constexpr std::string_view name_of(Storage s) noexcept { return lookup_name(k_storage_names, s); }
constexpr std::optional<Storage> parse_storage(std::string_view s) noexcept {
    return lookup_value(k_storage_names, s);
}

constexpr std::string_view name_of(DenseFormat fmt) noexcept { return lookup_name(k_dense_names, fmt); }
constexpr std::optional<DenseFormat> parse_dense(std::string_view s) noexcept {
    return lookup_value(k_dense_names, s);
}

constexpr std::string_view name_of(ExpertFormat fmt) noexcept { return lookup_name(k_expert_names, fmt); }
constexpr std::optional<ExpertFormat> parse_expert(std::string_view s) noexcept {
    return lookup_value(k_expert_names, s);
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

constexpr std::string_view name_of(MoeAct act) noexcept {
    return lookup_name(k_moe_act_names, act);
}
constexpr std::optional<MoeAct> parse_moe_act(std::string_view s) noexcept {
    return lookup_value(k_moe_act_names, s);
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
