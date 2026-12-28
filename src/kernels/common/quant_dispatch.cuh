#pragma once

#include "core/check.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace seppia::kernels::quant {

using weights::QuantFormat;

__host__ __device__ constexpr weights::FormatSpec expert_spec_hd(QuantFormat fmt) noexcept {
    return weights::format_spec(fmt);
}

__host__ __device__ constexpr weights::FormatSpec dense_spec_hd(weights::QuantFormat fmt) noexcept {
    return weights::format_spec(fmt);
}

__host__ __device__ constexpr int expert_block_qk(QuantFormat fmt) noexcept {
    return expert_spec_hd(fmt).qk;
}

__host__ __device__ constexpr std::size_t expert_row_bytes(QuantFormat fmt, int cols) noexcept {
    const weights::FormatSpec spec = expert_spec_hd(fmt);
    if (spec.block_bytes == 0 || spec.qk <= 0) return 0;
    const auto c = static_cast<std::size_t>(cols);
    if (spec.block_bytes == static_cast<std::size_t>(spec.qk)) return c;
    return (c / static_cast<std::size_t>(spec.qk)) * spec.block_bytes;
}

namespace detail {

template <weights::QuantCap Cap, weights::QuantFormat Fmt, class Fn>
inline bool invoke_dense_if_cap(Fn&& fn) {
    if constexpr (weights::has_cap(Fmt, Cap)) {
        fn(std::integral_constant<weights::QuantFormat, Fmt>{});
        return true;
    } else {
        (void)fn;
        return false;
    }
}

template <weights::QuantCap Cap, QuantFormat Fmt, class Fn>
inline bool invoke_expert_if_cap(Fn&& fn) {
    if constexpr (weights::has_cap(Fmt, Cap)) {
        fn(std::integral_constant<QuantFormat, Fmt>{});
        return true;
    } else {
        (void)fn;
        return false;
    }
}

}  // namespace detail

template <weights::QuantCap Cap, class Fn>
inline void dispatch_dense_cap(weights::QuantFormat fmt, Fn&& fn) {
    bool handled = false;
    switch (fmt) {
        case weights::QuantFormat::bf16:
            handled = detail::invoke_dense_if_cap<Cap, weights::QuantFormat::bf16>(fn);
            break;
        case weights::QuantFormat::fp8:
            handled = detail::invoke_dense_if_cap<Cap, weights::QuantFormat::fp8>(fn);
            break;
        case weights::QuantFormat::int8:
            handled = detail::invoke_dense_if_cap<Cap, weights::QuantFormat::int8>(fn);
            break;
        case weights::QuantFormat::int4:
            handled = detail::invoke_dense_if_cap<Cap, weights::QuantFormat::int4>(fn);
            break;
        case weights::QuantFormat::q4_0:
            handled = detail::invoke_dense_if_cap<Cap, weights::QuantFormat::q4_0>(fn);
            break;
        case weights::QuantFormat::q5_0:
            handled = detail::invoke_dense_if_cap<Cap, weights::QuantFormat::q5_0>(fn);
            break;
        case weights::QuantFormat::q8_0:
            handled = detail::invoke_dense_if_cap<Cap, weights::QuantFormat::q8_0>(fn);
            break;
        case weights::QuantFormat::q2_k:
            handled = detail::invoke_dense_if_cap<Cap, weights::QuantFormat::q2_k>(fn);
            break;
        case weights::QuantFormat::q3_k:
            handled = detail::invoke_dense_if_cap<Cap, weights::QuantFormat::q3_k>(fn);
            break;
        case weights::QuantFormat::q4_k:
            handled = detail::invoke_dense_if_cap<Cap, weights::QuantFormat::q4_k>(fn);
            break;
        case weights::QuantFormat::q5_k:
            handled = detail::invoke_dense_if_cap<Cap, weights::QuantFormat::q5_k>(fn);
            break;
        case weights::QuantFormat::q6_k:
            handled = detail::invoke_dense_if_cap<Cap, weights::QuantFormat::q6_k>(fn);
            break;
        case weights::QuantFormat::iq4_nl:
            handled = detail::invoke_dense_if_cap<Cap, weights::QuantFormat::iq4_nl>(fn);
            break;
        case weights::QuantFormat::iq4_xs:
            handled = detail::invoke_dense_if_cap<Cap, weights::QuantFormat::iq4_xs>(fn);
            break;
        case weights::QuantFormat::mxfp4:
            handled = detail::invoke_dense_if_cap<Cap, weights::QuantFormat::mxfp4>(fn);
            break;
        case weights::QuantFormat::exl3:
            handled = detail::invoke_dense_if_cap<Cap, weights::QuantFormat::exl3>(fn);
            break;
        case weights::QuantFormat::mxfp8:
            handled = detail::invoke_dense_if_cap<Cap, weights::QuantFormat::mxfp8>(fn);
            break;
        case weights::QuantFormat::mxfp8_block32:
            handled = detail::invoke_dense_if_cap<Cap, weights::QuantFormat::mxfp8_block32>(fn);
            break;
        case weights::QuantFormat::nvfp4:
            handled = detail::invoke_dense_if_cap<Cap, weights::QuantFormat::nvfp4>(fn);
            break;
        case weights::QuantFormat::fp8_block:
            handled = detail::invoke_dense_if_cap<Cap, weights::QuantFormat::fp8_block>(fn);
            break;
        case weights::QuantFormat::q4_1:
            handled = detail::invoke_dense_if_cap<Cap, weights::QuantFormat::q4_1>(fn);
            break;
        case weights::QuantFormat::q5_1:
            handled = detail::invoke_dense_if_cap<Cap, weights::QuantFormat::q5_1>(fn);
            break;
        case weights::QuantFormat::q2_0:
            handled = detail::invoke_dense_if_cap<Cap, weights::QuantFormat::q2_0>(fn);
            break;
        case weights::QuantFormat::iq1_s:
            handled = detail::invoke_dense_if_cap<Cap, weights::QuantFormat::iq1_s>(fn);
            break;
        case weights::QuantFormat::iq1_m:
            handled = detail::invoke_dense_if_cap<Cap, weights::QuantFormat::iq1_m>(fn);
            break;
        case weights::QuantFormat::iq2_xxs:
            handled = detail::invoke_dense_if_cap<Cap, weights::QuantFormat::iq2_xxs>(fn);
            break;
        case weights::QuantFormat::iq2_xs:
            handled = detail::invoke_dense_if_cap<Cap, weights::QuantFormat::iq2_xs>(fn);
            break;
        case weights::QuantFormat::iq2_s:
            handled = detail::invoke_dense_if_cap<Cap, weights::QuantFormat::iq2_s>(fn);
            break;
        case weights::QuantFormat::iq3_xxs:
            handled = detail::invoke_dense_if_cap<Cap, weights::QuantFormat::iq3_xxs>(fn);
            break;
        case weights::QuantFormat::iq3_s:
            handled = detail::invoke_dense_if_cap<Cap, weights::QuantFormat::iq3_s>(fn);
            break;
        case weights::QuantFormat::f32:
        case weights::QuantFormat::f16:
        case weights::QuantFormat::fp8_e5m2:
        case weights::QuantFormat::mxfp6_e3m2:
        case weights::QuantFormat::mxfp6_e2m3:
        case weights::QuantFormat::aqlm:
        case weights::QuantFormat::tq1_0:
        case weights::QuantFormat::tq2_0:
        case weights::QuantFormat::q8_1:
        case weights::QuantFormat::q8_k:
            break;
    }
    if (!handled) throw std::invalid_argument("quant::dispatch_dense_cap: unsupported format");
}

template <weights::QuantCap Cap, class Fn>
inline void dispatch_expert_cap(QuantFormat fmt, Fn&& fn) {
    bool handled = false;
    switch (fmt) {
        case QuantFormat::nvfp4:
            handled = detail::invoke_expert_if_cap<Cap, QuantFormat::nvfp4>(fn);
            break;
        case QuantFormat::mxfp8:
            handled = detail::invoke_expert_if_cap<Cap, QuantFormat::mxfp8>(fn);
            break;
        case QuantFormat::bf16:
            handled = detail::invoke_expert_if_cap<Cap, QuantFormat::bf16>(fn);
            break;
        case QuantFormat::fp8:
            handled = detail::invoke_expert_if_cap<Cap, QuantFormat::fp8>(fn);
            break;
        case QuantFormat::fp8_block:
            handled = detail::invoke_expert_if_cap<Cap, QuantFormat::fp8_block>(fn);
            break;
        case QuantFormat::int8:
            handled = detail::invoke_expert_if_cap<Cap, QuantFormat::int8>(fn);
            break;
        case QuantFormat::q4_0:
            handled = detail::invoke_expert_if_cap<Cap, QuantFormat::q4_0>(fn);
            break;
        case QuantFormat::q5_0:
            handled = detail::invoke_expert_if_cap<Cap, QuantFormat::q5_0>(fn);
            break;
        case QuantFormat::q8_0:
            handled = detail::invoke_expert_if_cap<Cap, QuantFormat::q8_0>(fn);
            break;
        case QuantFormat::q2_k:
            handled = detail::invoke_expert_if_cap<Cap, QuantFormat::q2_k>(fn);
            break;
        case QuantFormat::q3_k:
            handled = detail::invoke_expert_if_cap<Cap, QuantFormat::q3_k>(fn);
            break;
        case QuantFormat::q4_k:
            handled = detail::invoke_expert_if_cap<Cap, QuantFormat::q4_k>(fn);
            break;
        case QuantFormat::q5_k:
            handled = detail::invoke_expert_if_cap<Cap, QuantFormat::q5_k>(fn);
            break;
        case QuantFormat::q6_k:
            handled = detail::invoke_expert_if_cap<Cap, QuantFormat::q6_k>(fn);
            break;
        case QuantFormat::iq4_nl:
            handled = detail::invoke_expert_if_cap<Cap, QuantFormat::iq4_nl>(fn);
            break;
        case QuantFormat::iq4_xs:
            handled = detail::invoke_expert_if_cap<Cap, QuantFormat::iq4_xs>(fn);
            break;
        case QuantFormat::mxfp4:
            handled = detail::invoke_expert_if_cap<Cap, QuantFormat::mxfp4>(fn);
            break;
        case QuantFormat::exl3:
            handled = detail::invoke_expert_if_cap<Cap, QuantFormat::exl3>(fn);
            break;
        case QuantFormat::q4_1:
            handled = detail::invoke_expert_if_cap<Cap, QuantFormat::q4_1>(fn);
            break;
        case QuantFormat::q5_1:
            handled = detail::invoke_expert_if_cap<Cap, QuantFormat::q5_1>(fn);
            break;
        case QuantFormat::q2_0:
            handled = detail::invoke_expert_if_cap<Cap, QuantFormat::q2_0>(fn);
            break;
        case QuantFormat::iq1_s:
            handled = detail::invoke_expert_if_cap<Cap, QuantFormat::iq1_s>(fn);
            break;
        case QuantFormat::iq1_m:
            handled = detail::invoke_expert_if_cap<Cap, QuantFormat::iq1_m>(fn);
            break;
        case QuantFormat::iq2_xxs:
            handled = detail::invoke_expert_if_cap<Cap, QuantFormat::iq2_xxs>(fn);
            break;
        case QuantFormat::iq2_xs:
            handled = detail::invoke_expert_if_cap<Cap, QuantFormat::iq2_xs>(fn);
            break;
        case QuantFormat::iq2_s:
            handled = detail::invoke_expert_if_cap<Cap, QuantFormat::iq2_s>(fn);
            break;
        case QuantFormat::iq3_xxs:
            handled = detail::invoke_expert_if_cap<Cap, QuantFormat::iq3_xxs>(fn);
            break;
        case QuantFormat::iq3_s:
            handled = detail::invoke_expert_if_cap<Cap, QuantFormat::iq3_s>(fn);
            break;
        case QuantFormat::mxfp8_block32:
            handled = detail::invoke_expert_if_cap<Cap, QuantFormat::mxfp8_block32>(fn);
            break;
        case QuantFormat::f32:
        case QuantFormat::f16:
        case QuantFormat::fp8_e5m2:
        case QuantFormat::mxfp6_e3m2:
        case QuantFormat::mxfp6_e2m3:
        case QuantFormat::int4:
        case QuantFormat::aqlm:
        case QuantFormat::tq1_0:
        case QuantFormat::tq2_0:
        case QuantFormat::q8_1:
        case QuantFormat::q8_k:
            break;
    }
    if (!handled) throw std::invalid_argument("quant::dispatch_expert_cap: unsupported format");
}

}  // namespace seppia::kernels::quant
