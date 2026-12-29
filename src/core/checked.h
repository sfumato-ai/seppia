#pragma once

#include "core/math.h"

#include <concepts>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace seppia::checked {

template <std::integral T>
constexpr T narrow(std::integral auto value) {
    if (std::cmp_less(value, 0) || !std::in_range<T>(value)) {
        throw std::overflow_error("count out of range");
    }
    return static_cast<T>(value);
}

constexpr std::size_t add(std::integral auto a, std::integral auto b) {
    const auto x = narrow<std::size_t>(a);
    const auto y = narrow<std::size_t>(b);
    if (x > std::numeric_limits<std::size_t>::max() - y) {
        throw std::overflow_error("sum overflow");
    }
    return x + y;
}

constexpr std::size_t mul(std::integral auto a, std::integral auto b) {
    const auto x = narrow<std::size_t>(a);
    const auto y = narrow<std::size_t>(b);
    if (y != 0 && x > std::numeric_limits<std::size_t>::max() / y) {
        throw std::overflow_error("product overflow");
    }
    return x * y;
}

constexpr std::optional<std::size_t> try_mul_bytes(std::size_t a, std::size_t b) noexcept {
    if (a != 0 && b > (std::numeric_limits<std::size_t>::max)() / a) return std::nullopt;
    return a * b;
}

inline std::size_t mul_bytes(std::size_t a, std::size_t b, std::string_view what) {
    if (const auto out = try_mul_bytes(a, b); out.has_value()) return *out;
    throw std::overflow_error("size overflow in " + std::string(what));
}

constexpr std::size_t ceil_div(std::integral auto value, std::integral auto divisor) {
    const auto unit = narrow<std::size_t>(divisor);
    if (unit == 0) throw std::invalid_argument("zero divisor");
    return math::ceil_div(narrow<std::size_t>(value), unit);
}

constexpr std::size_t round_up(std::integral auto value, std::integral auto unit) {
    return mul(ceil_div(value, unit), unit);
}

constexpr std::size_t align_up(std::integral auto value, std::integral auto alignment) {
    if (!math::is_pow2(narrow<std::size_t>(alignment))) {
        throw std::invalid_argument("alignment must be a power of two");
    }
    return round_up(value, alignment);
}

}  // namespace seppia::checked
