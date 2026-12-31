#pragma once

#include "seppia/types.h"
#include "seppia/weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::weights {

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

constexpr std::string_view strip_weight_suffix(std::string_view name) noexcept {
    constexpr std::string_view k_suffix = ".weight";
    return (name.size() > k_suffix.size() && name.ends_with(k_suffix))
               ? name.substr(0, name.size() - k_suffix.size())
               : name;
}

constexpr std::string_view name_of(Storage s) noexcept { return lookup_name(k_storage_names, s); }

constexpr std::optional<Storage> parse_storage(std::string_view s) noexcept {  // dead-wiring-ok: test-hook
    return lookup_value(k_storage_names, s);
}

namespace detail {

constexpr std::optional<QuantFormat> wire_quant_format(Storage type) noexcept {
    switch (type) {
        case Storage::f32:      return QuantFormat::f32;
        case Storage::f16:      return QuantFormat::f16;
        case Storage::bf16:     return QuantFormat::bf16;
        case Storage::fp8_e4m3: return QuantFormat::fp8_e4m3;
        case Storage::fp8_e5m2: return QuantFormat::fp8_e5m2;
        case Storage::q4_0:     return QuantFormat::q4_0;
        case Storage::q4_1:     return QuantFormat::q4_1;
        case Storage::q5_0:     return QuantFormat::q5_0;
        case Storage::q5_1:     return QuantFormat::q5_1;
        case Storage::q8_0:     return QuantFormat::q8_0;
        case Storage::q2_0:     return QuantFormat::q2_0;
        case Storage::q2_k:     return QuantFormat::q2_k;
        case Storage::q3_k:     return QuantFormat::q3_k;
        case Storage::q4_k:     return QuantFormat::q4_k;
        case Storage::q5_k:     return QuantFormat::q5_k;
        case Storage::q6_k:     return QuantFormat::q6_k;
        case Storage::iq1_s:    return QuantFormat::iq1_s;
        case Storage::iq1_m:    return QuantFormat::iq1_m;
        case Storage::iq2_xxs:  return QuantFormat::iq2_xxs;
        case Storage::iq2_xs:   return QuantFormat::iq2_xs;
        case Storage::iq2_s:    return QuantFormat::iq2_s;
        case Storage::iq3_xxs:  return QuantFormat::iq3_xxs;
        case Storage::iq3_s:    return QuantFormat::iq3_s;
        case Storage::iq4_nl:   return QuantFormat::iq4_nl;
        case Storage::iq4_xs:   return QuantFormat::iq4_xs;
        case Storage::mxfp4:    return QuantFormat::mxfp4;
        case Storage::u8:
        case Storage::i8:
        case Storage::i16:
        case Storage::i32:
        case Storage::i64:
        case Storage::fp8_e8m0:
        case Storage::nvfp4_ggml:
        case Storage::mxfp8_ggml:
            return std::nullopt;
    }
    return std::nullopt;
}

}  // namespace detail

constexpr std::optional<std::size_t> storage_bytes(Storage type, std::size_t row_elems,
                                                   std::size_t rows = 1) noexcept {
    std::size_t qk = 1;
    std::size_t block_bytes = 0;
    if (const auto fmt = detail::wire_quant_format(type); fmt.has_value()) {
        const FormatSpec spec = format_spec(*fmt);
        qk = static_cast<std::size_t>(spec.qk);
        block_bytes = spec.block_bytes;
    } else if (type == Storage::u8 || type == Storage::i8 || type == Storage::fp8_e8m0) {
        qk = 1;
        block_bytes = 1;
    } else if (type == Storage::i16) {
        qk = 1;
        block_bytes = 2;
    } else if (type == Storage::i32) {
        qk = 1;
        block_bytes = 4;
    } else if (type == Storage::i64) {
        qk = 1;
        block_bytes = 8;
    } else if (type == Storage::nvfp4_ggml) {
        qk = 64;
        block_bytes = 36;
    } else if (type == Storage::mxfp8_ggml) {
        qk = 128;
        block_bytes = 132;
    } else {
        return std::nullopt;
    }
    if (block_bytes == 0 || (row_elems % qk) != 0) return std::nullopt;
    if (rows == 0) return std::size_t{0};
    const std::size_t blocks_per_row = row_elems / qk;
    if (blocks_per_row > ((std::numeric_limits<std::size_t>::max)() / block_bytes) / rows) {
        return std::nullopt;
    }
    return blocks_per_row * block_bytes * rows;
}

std::vector<float> decode_scalar_f32(Storage storage, const std::byte* data, std::size_t bytes,
                                     std::size_t numel, std::string_view context,
                                     bool allow_fp8 = true);

}  // namespace seppia::weights
