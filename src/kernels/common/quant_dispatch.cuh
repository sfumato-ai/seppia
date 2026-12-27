#pragma once

#include "core/check.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace seppia::kernels::quant {

__host__ __device__ constexpr weights::FormatSpec expert_spec_hd(ExpertFormat fmt) noexcept {
    return weights::expert_spec(fmt);
}

__host__ __device__ constexpr weights::FormatSpec dense_spec_hd(weights::DenseFormat fmt) noexcept {
    return weights::dense_spec(fmt);
}

__host__ __device__ constexpr int expert_block_qk(ExpertFormat fmt) noexcept {
    return expert_spec_hd(fmt).qk;
}

__host__ __device__ constexpr std::size_t expert_row_bytes(ExpertFormat fmt, int cols) noexcept {
    const weights::FormatSpec spec = expert_spec_hd(fmt);
    if (spec.block_bytes == 0 || spec.qk <= 0) return 0;
    const auto c = static_cast<std::size_t>(cols);
    if (spec.block_bytes == static_cast<std::size_t>(spec.qk)) return c;
    return (c / static_cast<std::size_t>(spec.qk)) * spec.block_bytes;
}

namespace detail {

template <weights::QuantCap Cap, weights::DenseFormat Fmt, class Fn>
inline bool invoke_dense_if_cap(Fn&& fn) {
    if constexpr (weights::dense_has_cap(Fmt, Cap)) {
        fn(std::integral_constant<weights::DenseFormat, Fmt>{});
        return true;
    } else {
        (void)fn;
        return false;
    }
}

template <weights::QuantCap Cap, ExpertFormat Fmt, class Fn>
inline bool invoke_expert_if_cap(Fn&& fn) {
    if constexpr (weights::expert_has_cap(Fmt, Cap)) {
        fn(std::integral_constant<ExpertFormat, Fmt>{});
        return true;
    } else {
        (void)fn;
        return false;
    }
}

}  // namespace detail

template <weights::QuantCap Cap, class Fn>
inline void dispatch_dense_cap(weights::DenseFormat fmt, Fn&& fn) {
    bool handled = false;
    switch (fmt) {
        case weights::DenseFormat::bf16:
            handled = detail::invoke_dense_if_cap<Cap, weights::DenseFormat::bf16>(fn);
            break;
        case weights::DenseFormat::fp8:
            handled = detail::invoke_dense_if_cap<Cap, weights::DenseFormat::fp8>(fn);
            break;
        case weights::DenseFormat::int8:
            handled = detail::invoke_dense_if_cap<Cap, weights::DenseFormat::int8>(fn);
            break;
        case weights::DenseFormat::int4:
            handled = detail::invoke_dense_if_cap<Cap, weights::DenseFormat::int4>(fn);
            break;
        case weights::DenseFormat::q4_0:
            handled = detail::invoke_dense_if_cap<Cap, weights::DenseFormat::q4_0>(fn);
            break;
        case weights::DenseFormat::q5_0:
            handled = detail::invoke_dense_if_cap<Cap, weights::DenseFormat::q5_0>(fn);
            break;
        case weights::DenseFormat::q8_0:
            handled = detail::invoke_dense_if_cap<Cap, weights::DenseFormat::q8_0>(fn);
            break;
        case weights::DenseFormat::q2_k:
            handled = detail::invoke_dense_if_cap<Cap, weights::DenseFormat::q2_k>(fn);
            break;
        case weights::DenseFormat::q3_k:
            handled = detail::invoke_dense_if_cap<Cap, weights::DenseFormat::q3_k>(fn);
            break;
        case weights::DenseFormat::q4_k:
            handled = detail::invoke_dense_if_cap<Cap, weights::DenseFormat::q4_k>(fn);
            break;
        case weights::DenseFormat::q5_k:
            handled = detail::invoke_dense_if_cap<Cap, weights::DenseFormat::q5_k>(fn);
            break;
        case weights::DenseFormat::q6_k:
            handled = detail::invoke_dense_if_cap<Cap, weights::DenseFormat::q6_k>(fn);
            break;
        case weights::DenseFormat::iq4_nl:
            handled = detail::invoke_dense_if_cap<Cap, weights::DenseFormat::iq4_nl>(fn);
            break;
        case weights::DenseFormat::iq4_xs:
            handled = detail::invoke_dense_if_cap<Cap, weights::DenseFormat::iq4_xs>(fn);
            break;
        case weights::DenseFormat::mxfp4:
            handled = detail::invoke_dense_if_cap<Cap, weights::DenseFormat::mxfp4>(fn);
            break;
        case weights::DenseFormat::exl3:
            handled = detail::invoke_dense_if_cap<Cap, weights::DenseFormat::exl3>(fn);
            break;
        case weights::DenseFormat::mxfp8:
            handled = detail::invoke_dense_if_cap<Cap, weights::DenseFormat::mxfp8>(fn);
            break;
        case weights::DenseFormat::mxfp8_block32:
            handled = detail::invoke_dense_if_cap<Cap, weights::DenseFormat::mxfp8_block32>(fn);
            break;
        case weights::DenseFormat::nvfp4:
            handled = detail::invoke_dense_if_cap<Cap, weights::DenseFormat::nvfp4>(fn);
            break;
        case weights::DenseFormat::fp8_block:
            handled = detail::invoke_dense_if_cap<Cap, weights::DenseFormat::fp8_block>(fn);
            break;
        case weights::DenseFormat::q4_1:
            handled = detail::invoke_dense_if_cap<Cap, weights::DenseFormat::q4_1>(fn);
            break;
        case weights::DenseFormat::q5_1:
            handled = detail::invoke_dense_if_cap<Cap, weights::DenseFormat::q5_1>(fn);
            break;
        case weights::DenseFormat::q2_0:
            handled = detail::invoke_dense_if_cap<Cap, weights::DenseFormat::q2_0>(fn);
            break;
        case weights::DenseFormat::iq1_s:
            handled = detail::invoke_dense_if_cap<Cap, weights::DenseFormat::iq1_s>(fn);
            break;
        case weights::DenseFormat::iq1_m:
            handled = detail::invoke_dense_if_cap<Cap, weights::DenseFormat::iq1_m>(fn);
            break;
        case weights::DenseFormat::iq2_xxs:
            handled = detail::invoke_dense_if_cap<Cap, weights::DenseFormat::iq2_xxs>(fn);
            break;
        case weights::DenseFormat::iq2_xs:
            handled = detail::invoke_dense_if_cap<Cap, weights::DenseFormat::iq2_xs>(fn);
            break;
        case weights::DenseFormat::iq2_s:
            handled = detail::invoke_dense_if_cap<Cap, weights::DenseFormat::iq2_s>(fn);
            break;
        case weights::DenseFormat::iq3_xxs:
            handled = detail::invoke_dense_if_cap<Cap, weights::DenseFormat::iq3_xxs>(fn);
            break;
        case weights::DenseFormat::iq3_s:
            handled = detail::invoke_dense_if_cap<Cap, weights::DenseFormat::iq3_s>(fn);
            break;
    }
    if (!handled) throw std::invalid_argument("quant::dispatch_dense_cap: unsupported format");
}

template <weights::QuantCap Cap, class Fn>
inline void dispatch_expert_cap(ExpertFormat fmt, Fn&& fn) {
    bool handled = false;
    switch (fmt) {
        case ExpertFormat::nvfp4:
            handled = detail::invoke_expert_if_cap<Cap, ExpertFormat::nvfp4>(fn);
            break;
        case ExpertFormat::mxfp8:
            handled = detail::invoke_expert_if_cap<Cap, ExpertFormat::mxfp8>(fn);
            break;
        case ExpertFormat::bf16:
            handled = detail::invoke_expert_if_cap<Cap, ExpertFormat::bf16>(fn);
            break;
        case ExpertFormat::fp8:
            handled = detail::invoke_expert_if_cap<Cap, ExpertFormat::fp8>(fn);
            break;
        case ExpertFormat::fp8_block:
            handled = detail::invoke_expert_if_cap<Cap, ExpertFormat::fp8_block>(fn);
            break;
        case ExpertFormat::int8:
            handled = detail::invoke_expert_if_cap<Cap, ExpertFormat::int8>(fn);
            break;
        case ExpertFormat::q4_0:
            handled = detail::invoke_expert_if_cap<Cap, ExpertFormat::q4_0>(fn);
            break;
        case ExpertFormat::q5_0:
            handled = detail::invoke_expert_if_cap<Cap, ExpertFormat::q5_0>(fn);
            break;
        case ExpertFormat::q8_0:
            handled = detail::invoke_expert_if_cap<Cap, ExpertFormat::q8_0>(fn);
            break;
        case ExpertFormat::q2_k:
            handled = detail::invoke_expert_if_cap<Cap, ExpertFormat::q2_k>(fn);
            break;
        case ExpertFormat::q3_k:
            handled = detail::invoke_expert_if_cap<Cap, ExpertFormat::q3_k>(fn);
            break;
        case ExpertFormat::q4_k:
            handled = detail::invoke_expert_if_cap<Cap, ExpertFormat::q4_k>(fn);
            break;
        case ExpertFormat::q5_k:
            handled = detail::invoke_expert_if_cap<Cap, ExpertFormat::q5_k>(fn);
            break;
        case ExpertFormat::q6_k:
            handled = detail::invoke_expert_if_cap<Cap, ExpertFormat::q6_k>(fn);
            break;
        case ExpertFormat::iq4_nl:
            handled = detail::invoke_expert_if_cap<Cap, ExpertFormat::iq4_nl>(fn);
            break;
        case ExpertFormat::iq4_xs:
            handled = detail::invoke_expert_if_cap<Cap, ExpertFormat::iq4_xs>(fn);
            break;
        case ExpertFormat::mxfp4:
            handled = detail::invoke_expert_if_cap<Cap, ExpertFormat::mxfp4>(fn);
            break;
        case ExpertFormat::exl3:
            handled = detail::invoke_expert_if_cap<Cap, ExpertFormat::exl3>(fn);
            break;
        case ExpertFormat::q4_1:
            handled = detail::invoke_expert_if_cap<Cap, ExpertFormat::q4_1>(fn);
            break;
        case ExpertFormat::q5_1:
            handled = detail::invoke_expert_if_cap<Cap, ExpertFormat::q5_1>(fn);
            break;
        case ExpertFormat::q2_0:
            handled = detail::invoke_expert_if_cap<Cap, ExpertFormat::q2_0>(fn);
            break;
        case ExpertFormat::iq1_s:
            handled = detail::invoke_expert_if_cap<Cap, ExpertFormat::iq1_s>(fn);
            break;
        case ExpertFormat::iq1_m:
            handled = detail::invoke_expert_if_cap<Cap, ExpertFormat::iq1_m>(fn);
            break;
        case ExpertFormat::iq2_xxs:
            handled = detail::invoke_expert_if_cap<Cap, ExpertFormat::iq2_xxs>(fn);
            break;
        case ExpertFormat::iq2_xs:
            handled = detail::invoke_expert_if_cap<Cap, ExpertFormat::iq2_xs>(fn);
            break;
        case ExpertFormat::iq2_s:
            handled = detail::invoke_expert_if_cap<Cap, ExpertFormat::iq2_s>(fn);
            break;
        case ExpertFormat::iq3_xxs:
            handled = detail::invoke_expert_if_cap<Cap, ExpertFormat::iq3_xxs>(fn);
            break;
        case ExpertFormat::iq3_s:
            handled = detail::invoke_expert_if_cap<Cap, ExpertFormat::iq3_s>(fn);
            break;
        case ExpertFormat::mxfp8_block32:
            handled = detail::invoke_expert_if_cap<Cap, ExpertFormat::mxfp8_block32>(fn);
            break;
    }
    if (!handled) throw std::invalid_argument("quant::dispatch_expert_cap: unsupported format");
}

}  // namespace seppia::kernels::quant
