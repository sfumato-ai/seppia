#include "core/convert.h"
#include "test_support.h"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using namespace seppia;

void test_ue8m0_exhaustive() {
    for (int i = 0; i < 256; ++i) {
        const auto bits = static_cast<uint8_t>(i);
        const float full = ue8m0_to_f32(bits);
        const float half = ue8m0_to_f32_half(bits);
        if (bits == 0xFFu) {
            SEPPIA_TEST_CHECK(std::isnan(full));
            SEPPIA_TEST_CHECK(std::isnan(half));
            continue;
        }
        const double expected_full =
            (bits == 0u) ? std::ldexp(1.0, -127) : std::ldexp(1.0, i - 127);
        const double expected_half = std::ldexp(1.0, i - 128);
        SEPPIA_TEST_EQ(static_cast<double>(full), expected_full);
        SEPPIA_TEST_EQ(static_cast<double>(half), expected_half);
    }
}

void test_fp8_e5m2_exhaustive() {
    for (int i = 0; i < 256; ++i) {
        const auto bits = static_cast<uint8_t>(i);
        const float v = fp8_e5m2_to_f32(bits);
        const bool neg = (bits & 0x80u) != 0u;
        const int exp = (bits >> 2) & 0x1F;
        const int mant = bits & 0x03;

        if (exp == 31) {
            if (mant == 0) {
                SEPPIA_TEST_CHECK(std::isinf(v) && (std::signbit(v) == neg));
            } else {
                SEPPIA_TEST_CHECK(std::isnan(v));
            }
            continue;
        }
        double expected = 0.0;
        if (exp == 0) {
            expected = std::ldexp(static_cast<double>(mant), -16);
        } else {
            expected = std::ldexp(1.0 + static_cast<double>(mant) / 4.0, exp - 15);
        }
        if (neg) expected = -expected;
        SEPPIA_TEST_EQ(static_cast<double>(v), expected);
        SEPPIA_TEST_EQ(std::signbit(v), neg);
    }
}

void test_fp8_e4m3_exhaustive() {
    for (int i = 0; i < 256; ++i) {
        const auto bits = static_cast<uint8_t>(i);
        const float v = fp8_e4m3_to_f32(bits);
        const bool neg = (bits & 0x80u) != 0u;
        const int exp = (bits >> 3) & 0x0F;
        const int mant = bits & 0x07;

        if (exp == 15 && mant == 7) {
            SEPPIA_TEST_CHECK(std::isnan(v));
            const uint8_t rt = f32_to_fp8_e4m3(v);
            SEPPIA_TEST_EQ(static_cast<uint8_t>(rt & 0x7Fu), uint8_t{0x7Fu});
            continue;
        }
        double expected = 0.0;
        if (exp == 0) {
            expected = std::ldexp(static_cast<double>(mant), -9);
        } else {
            expected = std::ldexp(1.0 + static_cast<double>(mant) / 8.0, exp - 7);
        }
        if (neg) expected = -expected;
        SEPPIA_TEST_EQ(static_cast<double>(v), expected);
        SEPPIA_TEST_EQ(std::signbit(v), neg);
        SEPPIA_TEST_EQ(f32_to_fp8_e4m3(v), bits);
    }

    SEPPIA_TEST_EQ(f32_to_fp8_e4m3(std::numeric_limits<float>::infinity()), uint8_t{0x7Eu});
    SEPPIA_TEST_EQ(f32_to_fp8_e4m3(-std::numeric_limits<float>::infinity()), uint8_t{0xFEu});
    SEPPIA_TEST_EQ(f32_to_fp8_e4m3(1000.0f), uint8_t{0x7Eu});
    SEPPIA_TEST_EQ(f32_to_fp8_e4m3(-1000.0f), uint8_t{0xFEu});
    SEPPIA_TEST_EQ(f32_to_fp8_e4m3(std::numeric_limits<float>::quiet_NaN()) & 0x7Fu, 0x7Fu);

    const float sub_half = std::ldexp(1.0f, -10);
    SEPPIA_TEST_EQ(f32_to_fp8_e4m3(sub_half), uint8_t{0x00u});
    SEPPIA_TEST_EQ(f32_to_fp8_e4m3(sub_half * 1.5f), uint8_t{0x01u});
    SEPPIA_TEST_EQ(f32_to_fp8_e4m3(sub_half * 3.0f), uint8_t{0x02u});
    SEPPIA_TEST_EQ(f32_to_fp8_e4m3(1.0f + 0.0625f), uint8_t{0x38u});
    SEPPIA_TEST_EQ(f32_to_fp8_e4m3(1.125f + 0.0625f), uint8_t{0x3Au});
}

void test_f16_and_bf16_exhaustive() {
    for (uint32_t i = 0; i < 65536u; ++i) {
        const auto bits = static_cast<uint16_t>(i);
        const float fv = f16_to_f32(bits);
        if (std::isnan(fv)) {
            const uint16_t rt = f32_to_f16(fv);
            SEPPIA_TEST_CHECK((rt & 0x7C00u) == 0x7C00u && (rt & 0x03FFu) != 0u);
        } else {
            SEPPIA_TEST_EQ(f32_to_f16(fv), bits);
        }

        const float bv = bf16_to_f32(bits);
        if (std::isnan(bv)) {
            const uint16_t rt = f32_to_bf16(bv);
            SEPPIA_TEST_CHECK((rt & 0x7F80u) == 0x7F80u && (rt & 0x007Fu) != 0u);
        } else {
            SEPPIA_TEST_EQ(f32_to_bf16(bv), bits);
        }
    }

    SEPPIA_TEST_EQ(f32_to_f16(70000.0f), uint16_t{0x7C00u});
    SEPPIA_TEST_EQ(f32_to_f16(-70000.0f), uint16_t{0xFC00u});
    SEPPIA_TEST_EQ(f32_to_f16(std::ldexp(1.0f, -25)), uint16_t{0x0000u});
    SEPPIA_TEST_EQ(f32_to_f16(std::ldexp(1.5f, -24)), uint16_t{0x0002u});

    const uint32_t even_tie = (uint32_t{0x3F80u} << 16) | 0x8000u;
    const uint32_t odd_tie = (uint32_t{0x3F81u} << 16) | 0x8000u;
    SEPPIA_TEST_EQ(f32_to_bf16(std::bit_cast<float>(even_tie)), uint16_t{0x3F80u});
    SEPPIA_TEST_EQ(f32_to_bf16(std::bit_cast<float>(odd_tie)), uint16_t{0x3F82u});
}

void test_decode_scalar_f32_contracts() {
    {
        const float vals[2] = {-1.25f, 3.5f};
        std::byte raw[8];
        std::memcpy(raw, vals, sizeof(raw));
        const auto got = decode_scalar_f32(weights::Storage::f32, raw, sizeof(raw), 2, "f32");
        SEPPIA_TEST_EQ(got.size(), std::size_t{2});
        SEPPIA_TEST_EQ(got[0], -1.25f);
        SEPPIA_TEST_EQ(got[1], 3.5f);
    }
    {
        const uint16_t bf[2] = {f32_to_bf16(-2.0f), f32_to_bf16(0.5f)};
        std::byte raw[4];
        std::memcpy(raw, bf, sizeof(raw));
        const auto got = decode_scalar_f32(weights::Storage::bf16, raw, sizeof(raw), 2, "bf16");
        SEPPIA_TEST_EQ(got[0], -2.0f);
        SEPPIA_TEST_EQ(got[1], 0.5f);
    }
    {
        const uint16_t hf[2] = {f32_to_f16(1.5f), f32_to_f16(-0.25f)};
        std::byte raw[4];
        std::memcpy(raw, hf, sizeof(raw));
        const auto got = decode_scalar_f32(weights::Storage::f16, raw, sizeof(raw), 2, "f16");
        SEPPIA_TEST_EQ(got[0], 1.5f);
        SEPPIA_TEST_EQ(got[1], -0.25f);
    }
    {
        const std::byte raw[2] = {std::byte{0x38u}, std::byte{0xC0u}};
        const auto e4 = decode_scalar_f32(weights::Storage::fp8_e4m3, raw, 2, 2, "e4m3");
        SEPPIA_TEST_EQ(e4[0], 1.0f);
        SEPPIA_TEST_EQ(e4[1], -2.0f);

        const std::byte e5_raw[2] = {std::byte{0x3Cu}, std::byte{0xC0u}};
        const auto e5 = decode_scalar_f32(weights::Storage::fp8_e5m2, e5_raw, 2, 2, "e5m2");
        SEPPIA_TEST_EQ(e5[0], 1.0f);
        SEPPIA_TEST_EQ(e5[1], -2.0f);

        const std::byte u8_raw[2] = {std::byte{127u}, std::byte{129u}};
        const auto u8 = decode_scalar_f32(weights::Storage::fp8_e8m0, u8_raw, 2, 2, "e8m0");
        SEPPIA_TEST_EQ(u8[0], 1.0f);
        SEPPIA_TEST_EQ(u8[1], 4.0f);

        SEPPIA_TEST_THROWS(
            (void)decode_scalar_f32(weights::Storage::fp8_e4m3, raw, 2, 2, "no_fp8", false),
            std::runtime_error);
        SEPPIA_TEST_THROWS(
            (void)decode_scalar_f32(weights::Storage::fp8_e5m2, e5_raw, 2, 2, "no_fp8", false),
            std::runtime_error);
        SEPPIA_TEST_THROWS(
            (void)decode_scalar_f32(weights::Storage::fp8_e8m0, u8_raw, 2, 2, "no_fp8", false),
            std::runtime_error);
        SEPPIA_TEST_THROWS(
            (void)decode_scalar_f32(weights::Storage::f32, raw, 2, 2, "bad_len"),
            std::runtime_error);
        SEPPIA_TEST_THROWS(
            (void)decode_scalar_f32(weights::Storage::q4_0, raw, 2, 2, "bad_fmt"),
            std::runtime_error);
    }
}

}  // namespace

int main() {
    return seppia::test::run("core_convert", [] {
        test_ue8m0_exhaustive();
        test_fp8_e5m2_exhaustive();
        test_fp8_e4m3_exhaustive();
        test_f16_and_bf16_exhaustive();
        test_decode_scalar_f32_contracts();
    });
}
