#pragma once

#include "core/convert.h"

#include <array>
#include <cmath>
#include <cstdint>

namespace seppia::test {

inline constexpr std::array<uint16_t, 8> k_tq4_fp16 = {
    0x301Cu, 0x3636u, 0x3941u, 0x3B8Au, 0x3D06u, 0x3E79u, 0x4023u, 0x4177u};
inline constexpr std::array<uint16_t, 4> k_tq3_fp16 = {
    0x33D8u, 0x3A0Cu, 0x3D60u, 0x404Eu};

inline int tq4_mag_of(float ax) noexcept {
    return static_cast<int>(ax > 0.2582f) + static_cast<int>(ax > 0.5224f) +
           static_cast<int>(ax > 0.7996f) + static_cast<int>(ax > 1.0993f) +
           static_cast<int>(ax > 1.4371f) + static_cast<int>(ax > 1.8435f) +
           static_cast<int>(ax > 2.4008f);
}

inline int tq3_mag_of(float ax) noexcept {
    return static_cast<int>(ax > 0.5006f) + static_cast<int>(ax > 1.0500f) +
           static_cast<int>(ax > 1.7480f);
}

inline int tq4_code_of(float x) noexcept {
    return (std::signbit(x) ? 8 : 0) | tq4_mag_of(std::fabs(x));
}

inline int tq3_code_of(float x) noexcept {
    return (std::signbit(x) ? 4 : 0) | tq3_mag_of(std::fabs(x));
}

inline double tq4_val(int code) noexcept {
    return ((code & 8) ? -1.0 : 1.0) * f16_to_f32(k_tq4_fp16[code & 7]);
}

inline double tq3_val(int code) noexcept {
    return ((code & 4) ? -1.0 : 1.0) * f16_to_f32(k_tq3_fp16[code & 3]);
}

}
