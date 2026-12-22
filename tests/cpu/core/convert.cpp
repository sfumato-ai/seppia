#include "core/convert.h"
#include "kernels/attn/gqa_qsa.h"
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

double e4m3_ref_f64(uint8_t bits) {
    const int sign = (bits >> 7) & 1;
    const int exp = (bits >> 3) & 0xF;
    const int mant = bits & 0x7;
    if (exp == 0xF && mant == 0x7) return std::numeric_limits<double>::quiet_NaN();
    const double mag = (exp == 0) ? std::ldexp(static_cast<double>(mant) / 8.0, -6)
                                  : std::ldexp(1.0 + static_cast<double>(mant) / 8.0, exp - 7);
    return sign ? -mag : mag;
}

double e5m2_ref_f64(uint8_t bits) {
    const int sign = (bits >> 7) & 1;
    const int exp = (bits >> 2) & 0x1F;
    const int mant = bits & 0x3;
    if (exp == 31) {
        if (mant != 0) return std::numeric_limits<double>::quiet_NaN();
        return sign ? -std::numeric_limits<double>::infinity()
                    : std::numeric_limits<double>::infinity();
    }
    const double mag = (exp == 0) ? std::ldexp(static_cast<double>(mant) / 4.0, -14)
                                  : std::ldexp(1.0 + static_cast<double>(mant) / 4.0, exp - 15);
    return sign ? -mag : mag;
}

void test_e2m1_exhaustive() {
    constexpr float k_expected[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    for (int i = 0; i < 256; ++i) {
        const float got = seppia::e2m1_nibble_to_f32(static_cast<uint8_t>(i));
        const float exp = k_expected[i & 0x0F];
        SEPPIA_TEST_CHECK(std::bit_cast<uint32_t>(got) == std::bit_cast<uint32_t>(exp));
    }
}

void test_fp8_e4m3_and_packed_codecs_exhaustive() {
    for (int i = 0; i < 256; ++i) {
        const auto b = static_cast<uint8_t>(i);
        const float got_f32 = seppia::fp8_e4m3_to_f32(b);
        const double ref_f64 = e4m3_ref_f64(b);
        const uint16_t bf = seppia::e4m3_to_bf16_bits(b);
        const uint16_t f16 = seppia::e4m3_to_f16_bits(b);
        if (b == 0x7Fu || b == 0xFFu) {
            SEPPIA_TEST_CHECK(std::isnan(got_f32));
            SEPPIA_TEST_CHECK(std::isnan(seppia::bf16_to_f32(bf)));
            SEPPIA_TEST_CHECK(std::isnan(seppia::f16_to_f32(f16)));
            SEPPIA_TEST_CHECK(std::signbit(got_f32) == ((b & 0x80u) != 0u));
        } else {
            const float ref_f32 = static_cast<float>(ref_f64);
            SEPPIA_TEST_CHECK(std::bit_cast<uint32_t>(got_f32) == std::bit_cast<uint32_t>(ref_f32));
            SEPPIA_TEST_CHECK(bf == seppia::f32_to_bf16(ref_f32));
            SEPPIA_TEST_CHECK(f16 == seppia::f32_to_f16(ref_f32));
            SEPPIA_TEST_CHECK(std::bit_cast<uint32_t>(seppia::bf16_to_f32(bf)) ==
                  std::bit_cast<uint32_t>(ref_f32));
            SEPPIA_TEST_CHECK(std::bit_cast<uint32_t>(seppia::f16_to_f32(f16)) ==
                  std::bit_cast<uint32_t>(ref_f32));
            SEPPIA_TEST_CHECK(seppia::f32_to_fp8_e4m3(ref_f32) == b);
        }

        const uint32_t pair_lo = static_cast<uint32_t>(b) | (0x38u << 8);
        const uint32_t pair_hi = 0x38u | (static_cast<uint32_t>(b) << 8);
        const uint32_t bf_lo = seppia::e4m3x2_to_bf16x2_bits(pair_lo);
        const uint32_t bf_hi = seppia::e4m3x2_to_bf16x2_bits(pair_hi);
        const uint32_t f16_lo = seppia::e4m3x2_to_f16x2_bits(pair_lo);
        const uint32_t f16_hi = seppia::e4m3x2_to_f16x2_bits(pair_hi);
        SEPPIA_TEST_CHECK((bf_lo & 0xFFFFu) == bf && (bf_lo >> 16) == 0x3F80u);
        SEPPIA_TEST_CHECK((bf_hi & 0xFFFFu) == 0x3F80u && (bf_hi >> 16) == bf);
        SEPPIA_TEST_CHECK((f16_lo & 0xFFFFu) == f16 && (f16_lo >> 16) == 0x3C00u);
        SEPPIA_TEST_CHECK((f16_hi & 0xFFFFu) == 0x3C00u && (f16_hi >> 16) == f16);
    }

    for (uint32_t u = 0; u < 128u; ++u) {
        const float got = seppia::e4m3_pos_to_f32(u);
        if (u == 0x7Fu) {
            SEPPIA_TEST_CHECK(std::isnan(got));
        } else {
            const float exp = seppia::fp8_e4m3_to_f32(static_cast<uint8_t>(u));
            SEPPIA_TEST_CHECK(std::bit_cast<uint32_t>(got) == std::bit_cast<uint32_t>(exp));
        }
    }
}

void test_f32_to_fp8_e4m3_special_floats() {
    SEPPIA_TEST_CHECK(seppia::f32_to_fp8_e4m3(0.0f) == 0x00u);
    SEPPIA_TEST_CHECK(seppia::f32_to_fp8_e4m3(-0.0f) == 0x80u);
    SEPPIA_TEST_CHECK(seppia::f32_to_fp8_e4m3(std::numeric_limits<float>::denorm_min()) == 0x00u);
    SEPPIA_TEST_CHECK(seppia::f32_to_fp8_e4m3(-std::numeric_limits<float>::denorm_min()) == 0x80u);
    SEPPIA_TEST_CHECK(seppia::f32_to_fp8_e4m3(std::ldexp(1.0f, -10)) == 0x00u);
    SEPPIA_TEST_CHECK(seppia::f32_to_fp8_e4m3(std::nextafter(std::ldexp(1.0f, -10), 1.0f)) == 0x01u);
    SEPPIA_TEST_CHECK(seppia::f32_to_fp8_e4m3(std::ldexp(7.5f, -9)) == 0x08u);
    SEPPIA_TEST_CHECK(seppia::f32_to_fp8_e4m3(-std::ldexp(7.5f, -9)) == 0x88u);
    SEPPIA_TEST_CHECK(seppia::f32_to_fp8_e4m3(432.0f) == 0x7Eu);
    SEPPIA_TEST_CHECK(seppia::f32_to_fp8_e4m3(-432.0f) == 0xFEu);
    SEPPIA_TEST_CHECK(seppia::f32_to_fp8_e4m3(448.0f) == 0x7Eu);
    SEPPIA_TEST_CHECK(seppia::f32_to_fp8_e4m3(-448.0f) == 0xFEu);
    SEPPIA_TEST_CHECK(seppia::f32_to_fp8_e4m3(1000.0f) == 0x7Eu);
    SEPPIA_TEST_CHECK(seppia::f32_to_fp8_e4m3(-1000.0f) == 0xFEu);
    SEPPIA_TEST_CHECK(seppia::f32_to_fp8_e4m3(std::numeric_limits<float>::infinity()) == 0x7Eu);
    SEPPIA_TEST_CHECK(seppia::f32_to_fp8_e4m3(-std::numeric_limits<float>::infinity()) == 0xFEu);

    const uint32_t nan_bits[] = {0x7FC00000u, 0xFFC00000u, 0x7F800001u, 0xFF800001u, 0x7FFFFFFFu};
    for (uint32_t nb : nan_bits) {
        const uint8_t code = seppia::f32_to_fp8_e4m3(std::bit_cast<float>(nb));
        SEPPIA_TEST_CHECK((code & 0x7Fu) == 0x7Fu);
        SEPPIA_TEST_CHECK(std::isnan(seppia::fp8_e4m3_to_f32(code)));
    }
}

void test_gqa_decode_paged_dispatch_table() {
    using seppia::kernels::attn::plan_gqa_decode_paged;
    {
        const auto p = plan_gqa_decode_paged(4, 32, 0, false, false);
        SEPPIA_TEST_CHECK(p.max_slot_m == 8 && p.m_groups == 1 && p.use_dense_slot);
    }
    for (int c : {8, 16, 32}) {
        const int max_rows = (c == 32) ? 128 : (c * 8);
        const auto p = plan_gqa_decode_paged(c, max_rows, 0, false, false);
        SEPPIA_TEST_CHECK(p.m_groups == 1 && p.use_dense_slot);
    }
    {
        const auto p = plan_gqa_decode_paged(8, 8, 0, false, false);
        SEPPIA_TEST_CHECK(!p.use_dense_slot);
    }
    {
        const auto p = plan_gqa_decode_paged(8, 64, 0, true, false);
        SEPPIA_TEST_CHECK(!p.use_dense_slot);
    }
    {
        const auto p = plan_gqa_decode_paged(8, 64, 0, false, true);
        SEPPIA_TEST_CHECK(!p.use_dense_slot);
    }
    {
        const auto p = plan_gqa_decode_paged(2, 32, 16, false, false);
        SEPPIA_TEST_CHECK(p.max_slot_m == 16 && p.m_groups == 2 && p.use_dense_slot);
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
        test_e2m1_exhaustive();
        test_fp8_e4m3_and_packed_codecs_exhaustive();
        test_f32_to_fp8_e4m3_special_floats();
        test_gqa_decode_paged_dispatch_table();
    });
}
