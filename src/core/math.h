#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string_view>
#include <type_traits>

namespace seppia::math {

inline constexpr uint64_t k_fnv1a64_offset = 14695981039346656037ULL;
inline constexpr uint64_t k_fnv1a64_prime = 1099511628211ULL;
inline constexpr uint64_t k_checksum64_seed = 0x243f6a8885a308d3ULL;

constexpr bool is_pow2(std::size_t x) noexcept { return x != 0 && (x & (x - 1)) == 0; }

constexpr bool is_prime_u64(uint64_t n) noexcept {
    if (n < 2u) return false;
    if ((n & 1u) == 0u) return n == 2u;
    if (n % 3u == 0u) return n == 3u;
    for (uint64_t i = 5u; i <= n / i; i += 6u) {
        if (n % i == 0u || n % (i + 2u) == 0u) return false;
    }
    return true;
}

inline bool is_aligned_16(const void* ptr) noexcept {
    return (reinterpret_cast<std::uintptr_t>(ptr) & 15u) == 0u;
}

inline bool overlaps(const void* a, std::size_t a_bytes, const void* b,
                     std::size_t b_bytes) noexcept {
    if (a == nullptr || b == nullptr || a_bytes == 0 || b_bytes == 0) return false;
    const auto a0 = reinterpret_cast<std::uintptr_t>(a);
    const auto b0 = reinterpret_cast<std::uintptr_t>(b);
    return a0 <= b0 ? (b0 - a0) < a_bytes : (a0 - b0) < b_bytes;
}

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

class Checksum64 {
  public:
    static constexpr uint64_t k_p1 = 0x9e3779b185ebca87ULL, k_p2 = 0xc2b2ae3d27d4eb4fULL;
    static constexpr uint64_t k_p4 = 0x85ebca77c2b2ae63ULL, k_p5 = 0x27d4eb2f165667c5ULL;

    explicit constexpr Checksum64(uint64_t seed = k_checksum64_seed) noexcept
        : v1_(seed + k_p1 + k_p2), v2_(seed + k_p2), v3_(seed), v4_(seed - k_p1) {}

    void update(const void* data, std::size_t bytes) noexcept {
        if (bytes == 0 || data == nullptr) return;
        const auto* p = static_cast<const uint8_t*>(data);
        const uint8_t* const end = p + bytes;
        total_bytes_ += bytes;
        if (tail_len_ > 0) {
            const std::size_t take = std::min(bytes, std::size_t{32} - tail_len_);
            std::memcpy(tail_.data() + tail_len_, p, take);
            p += take;
            if ((tail_len_ += take) == 32) { consume_stripe(tail_.data()); tail_len_ = 0; }
        }
        for (; p + 32 <= end; p += 32) consume_stripe(p);
        if (p < end) { tail_len_ = static_cast<std::size_t>(end - p); std::memcpy(tail_.data(), p, tail_len_); }
    }

    [[nodiscard]] uint64_t finish() const noexcept {
        uint64_t h = v3_ + k_p5;
        if (total_bytes_ >= 32) {
            h = std::rotl(v1_, 1) + std::rotl(v2_, 7) + std::rotl(v3_, 12) + std::rotl(v4_, 18);
            for (uint64_t v : std::array{v1_, v2_, v3_, v4_}) h = (h ^ (std::rotl(v * k_p2, 31) * k_p1)) * k_p1 + k_p4;
        }
        h += total_bytes_;
        const uint8_t* p = tail_.data();
        const uint8_t* const end = p + tail_len_;
        for (; p + 8 <= end; p += 8) h = std::rotl(h ^ (std::rotl(rd64(p) * k_p2, 31) * k_p1), 27) * k_p1 + k_p4;
        for (; p < end; ++p) h = std::rotl(h ^ (static_cast<uint64_t>(*p) * k_p5), 11) * k_p1;
        return fmix64(h);
    }

  private:
    static uint64_t rd64(const uint8_t* p) noexcept {
        uint64_t v = 0;
        if constexpr (std::endian::native == std::endian::little) std::memcpy(&v, p, sizeof(v));
        else for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (i * 8);
        return v;
    }

    void consume_stripe(const uint8_t* p) noexcept {
        v1_ = std::rotl(v1_ + rd64(p + 0) * k_p2, 31) * k_p1;
        v2_ = std::rotl(v2_ + rd64(p + 8) * k_p2, 31) * k_p1;
        v3_ = std::rotl(v3_ + rd64(p + 16) * k_p2, 31) * k_p1;
        v4_ = std::rotl(v4_ + rd64(p + 24) * k_p2, 31) * k_p1;
    }

    uint64_t v1_ = 0, v2_ = 0, v3_ = 0, v4_ = 0, total_bytes_ = 0;
    std::array<uint8_t, 32> tail_{};
    std::size_t tail_len_ = 0;
};

inline uint64_t checksum64(const void* data, std::size_t bytes,
                           uint64_t seed = k_checksum64_seed) noexcept {
    Checksum64 cs(seed);
    cs.update(data, bytes);
    return cs.finish();
}

inline bool is_all_zero(std::span<const std::byte> bytes) noexcept {
    return std::all_of(bytes.begin(), bytes.end(),
                       [](std::byte b) noexcept { return b == std::byte{0}; });
}

template <class T>
T load_le(const std::byte* src) noexcept {
    static_assert(std::is_trivially_copyable_v<T> && sizeof(T) <= 8);
    uint64_t bits = 0;
    for (std::size_t i = 0; i < sizeof(T); ++i) {
        bits |= static_cast<uint64_t>(std::to_integer<uint8_t>(src[i])) << (i * 8u);
    }
    if constexpr (std::is_integral_v<T>) {
        return static_cast<T>(bits);
    } else if constexpr (sizeof(T) == 4) {
        return std::bit_cast<T>(static_cast<uint32_t>(bits));
    } else {
        static_assert(sizeof(T) == 8);
        return std::bit_cast<T>(bits);
    }
}

template <class T>
void store_le(std::byte* dst, T v) noexcept {
    static_assert(std::is_trivially_copyable_v<T> && sizeof(T) <= 8);
    uint64_t bits = 0;
    if constexpr (std::is_integral_v<T>) {
        bits = static_cast<uint64_t>(v);
    } else if constexpr (sizeof(T) == 4) {
        bits = static_cast<uint64_t>(std::bit_cast<uint32_t>(v));
    } else {
        static_assert(sizeof(T) == 8);
        bits = std::bit_cast<uint64_t>(v);
    }
    for (std::size_t i = 0; i < sizeof(T); ++i) {
        dst[i] = static_cast<std::byte>((bits >> (i * 8u)) & 0xFFu);
    }
}

}  // namespace seppia::math
