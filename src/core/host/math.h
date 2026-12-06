#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace seppia::math {

inline constexpr uint64_t k_fnv1a64_offset = 14695981039346656037ULL;
inline constexpr uint64_t k_fnv1a64_prime = 1099511628211ULL;

constexpr bool is_pow2(std::size_t x) noexcept { return x != 0 && (x & (x - 1)) == 0; }

template <class T, class U>
constexpr T ceil_div(T value, U divisor) noexcept {
    if (value == 0) return T{0};
    return static_cast<T>((value - 1) / static_cast<T>(divisor) + 1);
}

template <class T, class U>
constexpr T align_up(T value, U alignment) noexcept {
    if (value == 0) return T{0};
    const T a = static_cast<T>(alignment);
    return ceil_div(value, a) * a;
}

constexpr uint64_t fmix64(uint64_t x) noexcept {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

constexpr uint64_t splitmix64(uint64_t x) noexcept {
    return fmix64(x + 0x9e3779b97f4a7c15ULL);
}

constexpr uint64_t fnv1a64(std::string_view text, uint64_t seed = k_fnv1a64_offset) noexcept {
    uint64_t h = seed;
    for (unsigned char c : text) {
        h ^= static_cast<uint64_t>(c);
        h *= k_fnv1a64_prime;
    }
    return h;
}

inline uint64_t fnv1a64(const void* data, std::size_t bytes,
                        uint64_t seed = k_fnv1a64_offset) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (std::size_t i = 0; i < bytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= k_fnv1a64_prime;
    }
    return h;
}

constexpr uint64_t hash_combine(uint64_t h, uint64_t v) noexcept {
    return h ^ (splitmix64(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
}

inline bool overlaps(const void* a, std::size_t a_bytes,
                     const void* b, std::size_t b_bytes) noexcept {
    const auto a0 = reinterpret_cast<std::uintptr_t>(a);
    const auto b0 = reinterpret_cast<std::uintptr_t>(b);
    return a0 < b0 + b_bytes && b0 < a0 + a_bytes;
}

}  // namespace seppia::math
