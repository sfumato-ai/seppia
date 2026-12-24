#pragma once

#include "seppia/weights.h"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifdef __CUDACC__
#define SEPPIA_CONVERT_HD __host__ __device__ __forceinline__
#else
#define SEPPIA_CONVERT_HD constexpr
#endif

namespace seppia {

namespace convert_detail {

SEPPIA_CONVERT_HD float u32_to_f32(uint32_t u) noexcept {
#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    return std::bit_cast<float>(u);
#endif
}

SEPPIA_CONVERT_HD uint32_t f32_to_u32(float v) noexcept {
#ifdef __CUDA_ARCH__
    return __float_as_uint(v);
#else
    return std::bit_cast<uint32_t>(v);
#endif
}

}  // namespace convert_detail

SEPPIA_CONVERT_HD float ue8m0_to_f32(uint8_t bits) noexcept {
    const uint32_t u = (bits == 0xFFu) ? 0x7FC00000u
                     : (bits == 0x00u) ? 0x00400000u
                                       : (static_cast<uint32_t>(bits) << 23);
    return convert_detail::u32_to_f32(u);
}

SEPPIA_CONVERT_HD float ue8m0_to_f32_half(uint8_t bits) noexcept {
    const uint32_t u = (bits == 0xFFu) ? 0x7FC00000u
                     : (bits < 2u)     ? (0x00200000u << bits)
                                       : (static_cast<uint32_t>(bits - 1u) << 23);
    return convert_detail::u32_to_f32(u);
}

SEPPIA_CONVERT_HD float e2m1_nibble_to_f32(uint8_t nib) noexcept {
    const uint32_t mag = static_cast<uint32_t>(nib) & 7u;
    const uint32_t abs_u = (mag == 0u) ? 0u
                         : (mag == 1u) ? 0x3F000000u
                                       : (((126u + (mag >> 1)) << 23) | ((mag & 1u) << 22));
    return convert_detail::u32_to_f32(((static_cast<uint32_t>(nib) & 8u) << 28) | abs_u);
}

SEPPIA_CONVERT_HD float fp8_e5m2_to_f32(uint8_t bits) noexcept {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x80u) << 24;
    const uint32_t exp = (bits >> 2) & 0x1Fu;
    const uint32_t mant = bits & 0x03u;

    if (exp == 0) {
        if (mant == 0) return convert_detail::u32_to_f32(sign);
        uint32_t m = mant;
        uint32_t e = 127u - 14u;
        while ((m & 0x04u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x03u;
        return convert_detail::u32_to_f32(sign | (e << 23) | (m << 21));
    }
    if (exp == 31u) {
        const uint32_t nan_payload = mant != 0u ? (0x00400000u | (mant << 21)) : 0u;
        return convert_detail::u32_to_f32(sign | 0x7F800000u | nan_payload);
    }
    return convert_detail::u32_to_f32(sign | ((exp + (127u - 15u)) << 23) | (mant << 21));
}

inline float bf16_to_f32(uint16_t bits) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16);
}

inline uint16_t f32_to_bf16(float value) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(value);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

inline float f16_to_f32(uint16_t bits) noexcept {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
    const uint32_t exp = (bits >> 10) & 0x1Fu;
    const uint32_t mant = bits & 0x03FFu;

    if (exp == 0) {
        if (mant == 0) return std::bit_cast<float>(sign);
        uint32_t m = mant;
        uint32_t e = 127 - 14;
        while ((m & 0x0400u) == 0) {
            m <<= 1;
            --e;
        }
        m &= 0x03FFu;
        return std::bit_cast<float>(sign | (e << 23) | (m << 13));
    }
    if (exp == 31) {
        const uint32_t nan_payload = mant ? (0x00400000u | (mant << 13)) : 0u;
        return std::bit_cast<float>(sign | 0x7F800000u | nan_payload);
    }
    return std::bit_cast<float>(sign | ((exp + (127 - 15)) << 23) | (mant << 13));
}

inline uint16_t f32_to_f16(float value) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(value);
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;

    if (abs_u >= 0x7F800000u) {
        if (abs_u > 0x7F800000u) {
            return static_cast<uint16_t>(sign | 0x7E00u | ((u >> 13) & 0x03FFu));
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    if (abs_u < 0x38800000u) {
        if (abs_u < 0x33000000u) return sign;
        const uint32_t exp = abs_u >> 23;
        const uint32_t mant = (abs_u & 0x007FFFFFu) | 0x00800000u;
        const uint32_t shift = 126u - exp;
        const uint32_t half = uint32_t{1} << (shift - 1u);
        const uint32_t lsb = (mant >> shift) & 1u;
        const uint32_t rounded = (mant + (half - 1u) + lsb) >> shift;
        return static_cast<uint16_t>(sign | rounded);
    }

    if (abs_u > 0x477FEFFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    const uint32_t exp = (abs_u >> 23) - (127u - 15u);
    const uint32_t mant = abs_u & 0x007FFFFFu;
    const uint32_t bias = 0x0FFFu + ((mant >> 13) & 1u);
    const uint32_t combined = (exp << 23) + mant + bias;
    return static_cast<uint16_t>(sign | (combined >> 13));
}

SEPPIA_CONVERT_HD uint16_t e4m3_to_bf16_bits(uint8_t bits) noexcept {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x80u) << 8;
    const uint32_t mag = static_cast<uint32_t>(bits & 0x7Fu);
    const uint32_t norm = (mag == 0x7Fu) ? 0x7FC0u : ((mag << 4) + 0x3C00u);
    const uint32_t off = (0xBA986400u >> ((mag & 7u) * 4u)) & 0xFu;
    const uint32_t sub = (mag == 0u) ? 0u : (0x3B00u + (off << 5));
    return static_cast<uint16_t>(sign | (mag >= 8u ? norm : sub));
}

SEPPIA_CONVERT_HD uint16_t e4m3_to_f16_bits(uint8_t bits) noexcept {  // dead-wiring-ok: test-hook
    const uint32_t sign = static_cast<uint32_t>(bits & 0x80u) << 8;
    const uint32_t mag = static_cast<uint32_t>(bits & 0x7Fu);
    const uint32_t norm = (mag == 0x7Fu) ? 0x7E00u : ((mag << 7) + 0x2000u);
    const uint32_t off = (0xBA986400u >> ((mag & 7u) * 4u)) & 0xFu;
    const uint32_t sub = (mag == 0u) ? 0u : (0x1800u + (off << 8));
    return static_cast<uint16_t>(sign | (mag >= 8u ? norm : sub));
}

SEPPIA_CONVERT_HD uint32_t e4m3x2_to_bf16x2_bits(uint32_t u) noexcept {  // dead-wiring-ok: test-hook
    const uint32_t lo = e4m3_to_bf16_bits(static_cast<uint8_t>(u & 0xFFu));
    const uint32_t hi = e4m3_to_bf16_bits(static_cast<uint8_t>((u >> 8) & 0xFFu));
    return lo | (hi << 16);
}

SEPPIA_CONVERT_HD uint32_t e4m3x2_to_f16x2_bits(uint32_t u) noexcept {  // dead-wiring-ok: test-hook
    const uint32_t lo = e4m3_to_f16_bits(static_cast<uint8_t>(u & 0xFFu));
    const uint32_t hi = e4m3_to_f16_bits(static_cast<uint8_t>((u >> 8) & 0xFFu));
    return lo | (hi << 16);
}

SEPPIA_CONVERT_HD float fp8_e4m3_to_f32(uint8_t bits) noexcept {
    return convert_detail::u32_to_f32(static_cast<uint32_t>(e4m3_to_bf16_bits(bits)) << 16);
}

SEPPIA_CONVERT_HD float e4m3_pos_to_f32(uint32_t u) noexcept {
    const uint32_t mag = u & 0x7Fu;
    const float norm = convert_detail::u32_to_f32(
        (mag == 0x7Fu) ? 0x7FC00000u : ((mag << 20) + 0x3C000000u));
    const float sub = convert_detail::u32_to_f32(0x3C800000u | (mag << 20)) -
                      convert_detail::u32_to_f32(0x3C800000u);
    return mag >= 8u ? norm : sub;
}

SEPPIA_CONVERT_HD uint8_t f32_to_fp8_e4m3(float value) noexcept {
    const uint32_t u = convert_detail::f32_to_u32(value);
    const uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;

    if (abs_u > 0x7F800000u) return static_cast<uint8_t>(sign | 0x7Fu);
    if (abs_u >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu);

    if (abs_u < 0x3C800000u) {
        if (abs_u < 0x3A800000u) return sign;
        const uint32_t exp = abs_u >> 23;
        const uint32_t mant = (abs_u & 0x007FFFFFu) | 0x00800000u;
        const uint32_t shift = 141u - exp;
        const uint32_t half = uint32_t{1} << (shift - 1u);
        const uint32_t lsb = (mant >> shift) & 1u;
        const uint32_t rounded = (mant + (half - 1u) + lsb) >> shift;
        return static_cast<uint8_t>(sign | rounded);
    }

    const uint32_t exp = abs_u >> 23;
    const uint32_t mant = abs_u & 0x007FFFFFu;
    const uint32_t rounded = mant + 0x0007FFFFu + ((mant >> 20) & 1u);
    const uint32_t e_fp8 = exp - 120u + (rounded >> 23);
    const uint32_t m_fp8 = (rounded >> 20) & 7u;
    if (e_fp8 > 15u || (e_fp8 == 15u && m_fp8 >= 7u)) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    return static_cast<uint8_t>(sign | (e_fp8 << 3) | m_fp8);
}

inline std::vector<float> decode_scalar_f32(weights::Storage storage, const std::byte* data,
                                            std::size_t bytes, std::size_t numel,
                                            std::string_view context, bool allow_fp8 = true) {
    std::vector<float> out(numel);
    switch (storage) {
        case weights::Storage::f32:
            if (bytes != numel * 4) throw std::runtime_error(std::string(context) + ": f32 byte mismatch");
            if (numel > 0) std::memcpy(out.data(), data, bytes);
            return out;
        case weights::Storage::bf16:
            if (bytes != numel * 2) throw std::runtime_error(std::string(context) + ": bf16 byte mismatch");
            for (std::size_t i = 0; i < numel; ++i) {
                uint16_t bits = 0;
                std::memcpy(&bits, data + i * 2, 2);
                out[i] = bf16_to_f32(bits);
            }
            return out;
        case weights::Storage::f16:
            if (bytes != numel * 2) throw std::runtime_error(std::string(context) + ": f16 byte mismatch");
            for (std::size_t i = 0; i < numel; ++i) {
                uint16_t bits = 0;
                std::memcpy(&bits, data + i * 2, 2);
                out[i] = f16_to_f32(bits);
            }
            return out;
        case weights::Storage::fp8_e4m3:
            if (!allow_fp8) break;
            if (bytes != numel) throw std::runtime_error(std::string(context) + ": fp8 byte mismatch");
            for (std::size_t i = 0; i < numel; ++i) {
                out[i] = fp8_e4m3_to_f32(static_cast<uint8_t>(data[i]));
            }
            return out;
        case weights::Storage::fp8_e5m2:
            if (!allow_fp8) break;
            if (bytes != numel) throw std::runtime_error(std::string(context) + ": fp8_e5m2 byte mismatch");
            for (std::size_t i = 0; i < numel; ++i) {
                out[i] = fp8_e5m2_to_f32(static_cast<uint8_t>(data[i]));
            }
            return out;
        case weights::Storage::fp8_e8m0:
            if (!allow_fp8) break;
            if (bytes != numel) throw std::runtime_error(std::string(context) + ": fp8_e8m0 byte mismatch");
            for (std::size_t i = 0; i < numel; ++i) {
                out[i] = ue8m0_to_f32(static_cast<uint8_t>(data[i]));
            }
            return out;
        default:
            break;
    }
    throw std::runtime_error(std::string(context) + ": cannot be decoded as scalar f32");
}

}  // namespace seppia

#undef SEPPIA_CONVERT_HD
