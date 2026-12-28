#pragma once

#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace seppia::nn {

namespace detail {
[[noreturn]] inline void throw_oob(const char* op, std::int64_t r0, std::int64_t n, int rows) {
    throw std::out_of_range(std::string(op) + ": [" + std::to_string(r0) + ", " +
                            std::to_string(r0 + n) + ") out of bounds for rows=" +
                            std::to_string(rows));
}

[[noreturn]] inline void throw_bad_view(std::size_t got_bytes, std::size_t want_bytes) {
    throw std::invalid_argument("Tensor::view_as: size mismatch (got " + std::to_string(got_bytes) +
                                " bytes, want " + std::to_string(want_bytes) + " bytes)");
}
}  // namespace detail

template <class T>
struct Tensor {
    T* data = nullptr;
    int rows = 0;
    int cols = 0;

    constexpr Tensor() noexcept = default;
    constexpr Tensor(T* p, int r, int c) noexcept : data(p), rows(r), cols(c) {}

    template <class U, std::enable_if_t<std::is_same_v<T, const U>, int> = 0>
    constexpr Tensor(Tensor<U> other) noexcept
        : data(other.data), rows(other.rows), cols(other.cols) {}

    template <class U,
              std::enable_if_t<sizeof(U) == sizeof(T) &&
                                   !std::is_same_v<std::remove_const_t<U>, std::remove_const_t<T>> &&
                                   std::is_class_v<U> && std::is_class_v<T> &&
                                   (std::is_const_v<T> || !std::is_const_v<U>),
                               int> = 0>
    Tensor(Tensor<U> other) noexcept
        : data(reinterpret_cast<T*>(other.data)), rows(other.rows), cols(other.cols) {}

    template <class U,
              std::enable_if_t<sizeof(U) == sizeof(T) &&
                                   !std::is_same_v<std::remove_const_t<U>, std::remove_const_t<T>> &&
                                   std::is_class_v<U> && std::is_class_v<T> &&
                                   (std::is_const_v<T> || !std::is_const_v<U>),
                               int> = 0>
    Tensor(U* p, int r, int c) noexcept
        : data(reinterpret_cast<T*>(p)), rows(r), cols(c) {}

    constexpr bool empty() const noexcept { return rows <= 0 || cols <= 0; }
    constexpr bool has_data() const noexcept { return data != nullptr; }
    constexpr std::size_t numel() const noexcept { return std::size_t(rows) * std::size_t(cols); }
    constexpr std::size_t bytes() const noexcept { return numel() * sizeof(T); }
    constexpr T* row(int r) const noexcept { return data + std::size_t(r) * std::size_t(cols); }

    template <class U>
    U* as() const noexcept {
        static_assert(sizeof(U) == sizeof(T));
        static_assert(!std::is_const_v<T> || std::is_const_v<U>);
        return reinterpret_cast<U*>(data);
    }

    Tensor<T> slice(int r0, int n) const {
        if (r0 < 0 || n < 0 || r0 > rows || n > rows - r0) [[unlikely]] {
            detail::throw_oob("Tensor::slice", r0, n, rows);
        }
        return {(data == nullptr || n == 0) ? nullptr : row(r0), n, cols};
    }

    template <class U>
    Tensor<U> view_as(int r, int c) const {
        if (r < 0 || c < 0 || rows < 0 || cols < 0) [[unlikely]] detail::throw_bad_view(0, 0);
        const std::size_t want = std::size_t(r) * std::size_t(c) * sizeof(U);
        if (want != bytes()) [[unlikely]] detail::throw_bad_view(bytes(), want);
        return {reinterpret_cast<U*>(data), r, c};
    }
};

static_assert(std::is_trivially_copyable_v<Tensor<float>>);
static_assert(!std::is_polymorphic_v<Tensor<float>>);
static_assert(std::is_trivially_copyable_v<Tensor<Bf16>>);
static_assert(!std::is_polymorphic_v<Tensor<Bf16>>);
static_assert(std::is_trivially_copyable_v<Tensor<F16>>);
static_assert(!std::is_polymorphic_v<Tensor<F16>>);

}  // namespace seppia::nn
