#include "seppia/kv.h"
#include "test_support.h"
#include "tq_tables.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

namespace {

using namespace seppia;

uint32_t sim_byte_perm(uint32_t a, uint32_t b, uint32_t sel) noexcept {
    uint8_t src[8];
    for (int i = 0; i < 4; ++i) {
        src[i] = static_cast<uint8_t>((a >> (8 * i)) & 0xFFu);
        src[4 + i] = static_cast<uint8_t>((b >> (8 * i)) & 0xFFu);
    }
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t nib = (sel >> (4 * i)) & 0xFu;
        uint8_t byte = src[nib & 7u];
        if (nib & 8u) byte = (byte & 0x80u) ? 0xFFu : 0x00u;
        out |= static_cast<uint32_t>(byte) << (8 * i);
    }
    return out;
}

void test_specs_and_alignment() {
    static_assert(std::is_trivially_copyable_v<kv::Spec>);
    static_assert(std::is_trivially_copyable_v<kv::CacheView>);
    static_assert(kv::k_format_names.size() == 12);

    for (const auto& [name, fmt] : kv::k_format_names) {
        const kv::Spec s = kv::spec(fmt);
        SEPPIA_TEST_CHECK(s.format == fmt);
        SEPPIA_TEST_CHECK(s.block_tokens > 0);
        SEPPIA_TEST_CHECK(s.k_block_bytes > 0);
        SEPPIA_TEST_CHECK(s.v_block_bytes > 0);
        SEPPIA_TEST_CHECK(s.k_block_bytes % 16 == 0);
        SEPPIA_TEST_CHECK(s.v_block_bytes % 16 == 0);
        SEPPIA_TEST_CHECK(s.aux_block_bytes % 16 == 0);
        SEPPIA_TEST_CHECK(!s.is_hw_fp8_required);
        SEPPIA_TEST_CHECK(kv::is_low_bit(fmt) == s.is_low_bit);
        SEPPIA_TEST_CHECK(kv::name_of(fmt) == name);
        SEPPIA_TEST_CHECK(kv::parse(name) == fmt);
    }

    SEPPIA_TEST_CHECK(!kv::parse("tq2").has_value());
    SEPPIA_TEST_CHECK(!kv::parse("").has_value());
    SEPPIA_TEST_CHECK(kv::name_of(static_cast<kv::Format>(255)) == "unknown");

    SEPPIA_TEST_CHECK(!kv::spec(kv::Format::bf16).is_low_bit);
    SEPPIA_TEST_CHECK(!kv::spec(kv::Format::bf16).has_rotation);
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::bf16).block_tokens == 1);
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::bf16).k_block_bytes == 256);
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::bf16).v_block_bytes == 256);

    SEPPIA_TEST_CHECK(!kv::spec(kv::Format::fp8).is_low_bit);
    SEPPIA_TEST_CHECK(!kv::spec(kv::Format::fp8).has_rotation);
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::fp8).block_tokens == 1);
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::fp8).k_block_bytes == 128);
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::fp8).v_block_bytes == 128);

    for (kv::Format fmt : {kv::Format::int8, kv::Format::k8v4, kv::Format::int4, kv::Format::fp4,
                           kv::Format::tq4, kv::Format::tq3}) {
        SEPPIA_TEST_CHECK(kv::spec(fmt).is_low_bit);
        SEPPIA_TEST_CHECK(kv::spec(fmt).has_rotation);
        SEPPIA_TEST_CHECK(kv::spec(fmt).block_tokens == 16);
    }
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::int8).k_block_bytes == 2080);
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::int8).v_block_bytes == 2080);
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::k8v4).k_block_bytes == 2080);
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::k8v4).v_block_bytes == 1024);
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::int4).k_block_bytes == 1056);
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::int4).v_block_bytes == 1024);
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::fp4).k_block_bytes == 1152);
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::fp4).v_block_bytes == 1152);
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::tq4).k_block_bytes == 1056);
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::tq4).v_block_bytes == 1024);
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::tq3).k_block_bytes == 800);
    SEPPIA_TEST_CHECK(kv::spec(kv::Format::tq3).v_block_bytes == 768);
}

void test_block_boundaries() {
    for (const auto& [name, fmt] : kv::k_format_names) {
        (void)name;
        SEPPIA_TEST_CHECK(kv::blocks(fmt, -16) == 0);
        SEPPIA_TEST_CHECK(kv::blocks(fmt, -1) == 0);
        SEPPIA_TEST_CHECK(kv::blocks(fmt, 0) == 0);
        SEPPIA_TEST_CHECK(kv::total_bytes(fmt, 0) == 0);
        SEPPIA_TEST_CHECK(kv::total_bytes(fmt, -1) == 0);
    }

    for (int n : {1, 2, 15, 16, 17, 31, 32, 33, 1024}) {
        SEPPIA_TEST_CHECK(kv::blocks(kv::Format::bf16, n) == static_cast<std::size_t>(n));
        SEPPIA_TEST_CHECK(kv::blocks(kv::Format::fp8, n) == static_cast<std::size_t>(n));
        const std::size_t want_lb = static_cast<std::size_t>((n + 15) / 16);
        for (kv::Format fmt : {kv::Format::int8, kv::Format::k8v4, kv::Format::int4, kv::Format::fp4,
                               kv::Format::tq4, kv::Format::tq3}) {
            SEPPIA_TEST_CHECK(kv::blocks(fmt, n) == want_lb);
            SEPPIA_TEST_CHECK(kv::k_bytes(fmt, n) % 16 == 0);
            SEPPIA_TEST_CHECK(kv::v_bytes(fmt, n) % 16 == 0);
            SEPPIA_TEST_CHECK(kv::aux_bytes(fmt, n) == 0);
            SEPPIA_TEST_CHECK(kv::visit_bytes(fmt, n) == kv::k_bytes(fmt, n) + kv::v_bytes(fmt, n) + kv::aux_bytes(fmt, n));
            SEPPIA_TEST_CHECK(kv::total_bytes(fmt, n) == static_cast<std::size_t>(ModelConfig::inkling2_mini().full_visits) * kv::visit_bytes(fmt, n));
        }
    }

    SEPPIA_TEST_CHECK(kv::total_bytes(kv::Format::k8v4, 1) == kv::total_bytes(kv::Format::k8v4, 16));
    SEPPIA_TEST_CHECK(kv::total_bytes(kv::Format::k8v4, 17) == 2 * kv::total_bytes(kv::Format::k8v4, 16));
    SEPPIA_TEST_CHECK(kv::total_bytes(kv::Format::k8v4, 32) == 2 * kv::total_bytes(kv::Format::k8v4, 16));
    SEPPIA_TEST_CHECK(kv::total_bytes(kv::Format::k8v4, 33) == 3 * kv::total_bytes(kv::Format::k8v4, 16));
    SEPPIA_TEST_CHECK(kv::total_bytes(kv::Format::tq4, 16) == kv::total_bytes(kv::Format::int4, 16));
    SEPPIA_TEST_CHECK(kv::total_bytes(kv::Format::tq3, 16) == 16ULL * 6272ULL);
}

void test_512k_and_1m_context_sizing() {
    constexpr int k_ctx_512k = 512000;
    constexpr int k_ctx_1m = 1000000;
    constexpr std::size_t k_u32_max = std::numeric_limits<uint32_t>::max();

    const std::size_t bf16_total = kv::total_bytes(kv::Format::bf16, k_ctx_512k);
    const std::size_t fp8_total = kv::total_bytes(kv::Format::fp8, k_ctx_512k);
    const std::size_t int8_total = kv::total_bytes(kv::Format::int8, k_ctx_512k);
    const std::size_t k8v4_total = kv::total_bytes(kv::Format::k8v4, k_ctx_512k);
    const std::size_t fp4_total = kv::total_bytes(kv::Format::fp4, k_ctx_512k);
    const std::size_t int4_total = kv::total_bytes(kv::Format::int4, k_ctx_512k);
    const std::size_t tq4_total = kv::total_bytes(kv::Format::tq4, k_ctx_512k);
    const std::size_t tq3_total = kv::total_bytes(kv::Format::tq3, k_ctx_512k);
    const std::size_t tq3_1m = kv::total_bytes(kv::Format::tq3, k_ctx_1m);

    SEPPIA_TEST_CHECK(bf16_total == 8ULL * 512000ULL * 8ULL * 512ULL);
    SEPPIA_TEST_CHECK(fp8_total == 8ULL * 512000ULL * 8ULL * 256ULL);
    SEPPIA_TEST_CHECK(int8_total == 8ULL * 32000ULL * 8ULL * 4160ULL);
    SEPPIA_TEST_CHECK(k8v4_total == 8ULL * 32000ULL * 8ULL * 3104ULL);
    SEPPIA_TEST_CHECK(fp4_total == 8ULL * 32000ULL * 8ULL * 2304ULL);
    SEPPIA_TEST_CHECK(int4_total == 8ULL * 32000ULL * 8ULL * 2080ULL);
    SEPPIA_TEST_CHECK(tq4_total == int4_total);
    SEPPIA_TEST_CHECK(tq3_total == 8ULL * 32000ULL * 8ULL * 1568ULL);
    SEPPIA_TEST_CHECK(tq3_total == 3211264000ULL);
    SEPPIA_TEST_CHECK(tq3_1m == 6272000000ULL);

    SEPPIA_TEST_CHECK(bf16_total > k_u32_max);
    SEPPIA_TEST_CHECK(fp8_total > k_u32_max);
    SEPPIA_TEST_CHECK(int8_total > k_u32_max);
    SEPPIA_TEST_CHECK(k8v4_total > k_u32_max);
    SEPPIA_TEST_CHECK(fp4_total > k_u32_max);
    SEPPIA_TEST_CHECK(int4_total == 4259840000ULL);
    SEPPIA_TEST_CHECK(bf16_total > int8_total && int8_total > fp8_total);
    SEPPIA_TEST_CHECK(fp8_total > k8v4_total && k8v4_total > fp4_total && fp4_total > int4_total);
    SEPPIA_TEST_CHECK(tq4_total > tq3_total);

    SEPPIA_TEST_CHECK(kv::total_bytes(kv::Format::fp8, 262144) == 8ULL * 262144ULL * 8ULL * 256ULL);
    SEPPIA_TEST_CHECK(kv::total_bytes(kv::Format::int8, 65536) == 8ULL * 4096ULL * 8ULL * 4160ULL);

    kv::CacheView view{};
    SEPPIA_TEST_CHECK(view.capacity_tokens == 0);
    SEPPIA_TEST_CHECK(view.format == kv::Format::int8);
    for (int i = 0; i < ModelConfig::inkling2_mini().full_visits; ++i) {
        SEPPIA_TEST_CHECK(view.k[i] == nullptr);
        SEPPIA_TEST_CHECK(view.v[i] == nullptr);
        SEPPIA_TEST_CHECK(view.aux[i] == nullptr);
    }
}

void test_turboquant_bitplane_and_lut_roundtrip() {
    constexpr uint32_t k_tq4_lo0 = 0x8A41361Cu;
    constexpr uint32_t k_tq4_lo1 = 0x77237906u;
    constexpr uint32_t k_tq4_hi0 = 0x3B393630u;
    constexpr uint32_t k_tq4_hi1 = 0x41403E3Du;
    constexpr std::array<float, 8> k_tq4_ref = {
        0.1284f, 0.3881f, 0.6568f, 0.9424f, 1.2562f, 1.6180f, 2.0690f, 2.7326f};

    constexpr uint32_t k_tq3_lo = 0x4E600CD8u;
    constexpr uint32_t k_tq3_hi = 0x403D3A33u;
    constexpr std::array<float, 4> k_tq3_ref = {0.2451f, 0.7560f, 1.3440f, 2.1520f};

    for (int i = 0; i < 8; ++i) {
        SEPPIA_TEST_CHECK(std::fabs(f16_to_f32(test::k_tq4_fp16[i]) - k_tq4_ref[i]) < 1e-3f);
    }
    for (int i = 0; i < 4; ++i) {
        SEPPIA_TEST_CHECK(std::fabs(f16_to_f32(test::k_tq3_fp16[i]) - k_tq3_ref[i]) < 1e-3f);
    }

    auto exp_tq4 = [&](int code) -> uint16_t {
        return static_cast<uint16_t>(test::k_tq4_fp16[code & 7] | ((code & 8) ? 0x8000u : 0u));
    };
    auto exp_tq3 = [&](int code) -> uint16_t {
        return static_cast<uint16_t>(test::k_tq3_fp16[code & 3] | ((code & 4) ? 0x8000u : 0u));
    };

    for (uint32_t seed = 0; seed < 64; ++seed) {
        uint32_t c[8];
        uint32_t w = 0;
        for (int i = 0; i < 8; ++i) {
            c[i] = (seed * 11u + static_cast<uint32_t>(i) * 5u + 3u) & 15u;
            w |= c[i] << (4 * i);
        }
        const uint32_t sa = sim_byte_perm(w, 0u, 0x0020u) & 0x7777u;
        const uint32_t la = sim_byte_perm(k_tq4_lo0, k_tq4_lo1, sa);
        const uint32_t ha = sim_byte_perm(k_tq4_hi0, k_tq4_hi1, sa);
        const uint32_t sb = sim_byte_perm(w, 0u, 0x0031u) & 0x7777u;
        const uint32_t lb = sim_byte_perm(k_tq4_lo0, k_tq4_lo1, sb);
        const uint32_t hb = sim_byte_perm(k_tq4_hi0, k_tq4_hi1, sb);
        uint32_t h[4] = {
            ((w << 12) & 0x80008000u) | sim_byte_perm(la, ha, 0x6240u),
            ((w << 8) & 0x80008000u) | sim_byte_perm(la, ha, 0x7351u),
            ((w << 4) & 0x80008000u) | sim_byte_perm(lb, hb, 0x6240u),
            (w & 0x80008000u) | sim_byte_perm(lb, hb, 0x7351u),
        };
        for (int q = 0; q < 4; ++q) {
            SEPPIA_TEST_CHECK((h[q] & 0xFFFFu) == exp_tq4(static_cast<int>(c[q])));
            SEPPIA_TEST_CHECK((h[q] >> 16) == exp_tq4(static_cast<int>(c[q + 4])));
        }
    }

    std::vector<uint8_t> kblk(800, 0), vblk(768, 0);
    int kcodes[16][128];
    int vcodes[16][128];
    for (int j = 0; j < 16; ++j) {
        for (int d = 0; d < 128; ++d) {
            kcodes[j][d] = (j * 5 + d * 3 + 1) & 7;
            vcodes[j][d] = (j * 7 + d * 5 + 2) & 7;
        }
    }
    for (int j = 0; j < 16; ++j) {
        for (int t4 = 0; t4 < 4; ++t4) {
            uint32_t s_all = 0;
            for (int kk = 0; kk < 4; ++kk) {
                const int d0 = 32 * kk + 2 * t4;
                const uint32_t c00 = kcodes[j][d0], c01 = kcodes[j][d0 + 1];
                const uint32_t c10 = kcodes[j][d0 + 8], c11 = kcodes[j][d0 + 9];
                const uint32_t c20 = kcodes[j][d0 + 16], c21 = kcodes[j][d0 + 17];
                const uint32_t c30 = kcodes[j][d0 + 24], c31 = kcodes[j][d0 + 25];
                const uint16_t lo16 = static_cast<uint16_t>(
                    (c00 & 3u) | ((c20 & 3u) << 2) | ((c01 & 3u) << 4) | ((c21 & 3u) << 6) |
                    ((c10 & 3u) << 8) | ((c30 & 3u) << 10) | ((c11 & 3u) << 12) | ((c31 & 3u) << 14));
                const uint32_t s_lo = ((c00 >> 2) & 1u) | (((c10 >> 2) & 1u) << 1) |
                                      (((c20 >> 2) & 1u) << 2) | (((c30 >> 2) & 1u) << 3);
                const uint32_t s_hi = ((c01 >> 2) & 1u) | (((c11 >> 2) & 1u) << 1) |
                                      (((c21 >> 2) & 1u) << 2) | (((c31 >> 2) & 1u) << 3);
                s_all |= (s_lo | (s_hi << 16)) << (4 * kk);
                const int lo_off = 16 * ((j & 7) * 4 + t4) + 8 * (j >> 3) + 2 * kk;
                std::memcpy(kblk.data() + lo_off, &lo16, 2);
            }
            const int hi_off = 512 + 8 * ((j & 7) * 4 + t4) + 4 * (j >> 3);
            std::memcpy(kblk.data() + hi_off, &s_all, 4);
        }
        for (int gid = 0; gid < 8; ++gid) {
            uint32_t w_lo = 0;
            uint32_t w_hi = 0;
            for (int q = 0; q < 4; ++q) {
                const uint32_t c00 = vcodes[j][32 * q + gid];
                const uint32_t c01 = vcodes[j][32 * q + gid + 8];
                const uint32_t c10 = vcodes[j][32 * q + 16 + gid];
                const uint32_t c11 = vcodes[j][32 * q + 16 + gid + 8];
                w_lo |= ((c00 & 3u) | ((c01 & 3u) << 2) | ((c10 & 3u) << 4) | ((c11 & 3u) << 6)) << (8 * q);
                w_hi |= (((c00 >> 2) & 1u) | (((c01 >> 2) & 1u) << 1) |
                         (((c10 >> 2) & 1u) << 2) | (((c11 >> 2) & 1u) << 3)) << (4 * q);
            }
            const int lane = gid * 4 + ((j & 7) >> 1);
            const int tok = (j & 1) + 2 * (j >> 3);
            const uint16_t wh16 = static_cast<uint16_t>(w_hi);
            std::memcpy(vblk.data() + 16 * lane + 4 * tok, &w_lo, 4);
            std::memcpy(vblk.data() + 512 + 8 * lane + 2 * tok, &wh16, 2);
        }
    }

    for (int lane = 0; lane < 32; ++lane) {
        const int gid = lane >> 2;
        const int t4 = lane & 3;
        uint32_t klo[4], khi[2], vlo[4], vhi[2];
        std::memcpy(klo, kblk.data() + 16 * lane, 16);
        std::memcpy(khi, kblk.data() + 512 + 8 * lane, 8);
        std::memcpy(vlo, vblk.data() + 16 * lane, 16);
        std::memcpy(vhi, vblk.data() + 512 + 8 * lane, 8);

        for (int kk = 0; kk < 4; ++kk) {
            for (int row_hi = 0; row_hi < 2; ++row_hi) {
                const uint32_t lo_w = klo[2 * row_hi + (kk >> 1)];
                const uint32_t lo16 = (kk & 1) ? (lo_w >> 16) : lo_w;
                const uint32_t sw = khi[row_hi];
                const int p_base = 4 * kk;
                const uint32_t sa = lo16 & 0x3333u;
                const uint32_t sb = (lo16 >> 2) & 0x3333u;
                const uint32_t la = sim_byte_perm(k_tq3_lo, 0u, sa);
                const uint32_t ha = sim_byte_perm(k_tq3_hi, 0u, sa);
                const uint32_t lb = sim_byte_perm(k_tq3_lo, 0u, sb);
                const uint32_t hb = sim_byte_perm(k_tq3_hi, 0u, sb);
                const uint32_t f[4] = {
                    ((sw << (15 - p_base)) & 0x80008000u) | sim_byte_perm(la, ha, 0x5140u),
                    ((sw << (14 - p_base)) & 0x80008000u) | sim_byte_perm(la, ha, 0x7362u),
                    ((sw << (13 - p_base)) & 0x80008000u) | sim_byte_perm(lb, hb, 0x5140u),
                    ((sw << (12 - p_base)) & 0x80008000u) | sim_byte_perm(lb, hb, 0x7362u),
                };
                const int j = gid + 8 * row_hi;
                const int d0 = 32 * kk + 2 * t4;
                SEPPIA_TEST_CHECK((f[0] & 0xFFFFu) == exp_tq3(kcodes[j][d0]));
                SEPPIA_TEST_CHECK((f[0] >> 16) == exp_tq3(kcodes[j][d0 + 1]));
                SEPPIA_TEST_CHECK((f[1] & 0xFFFFu) == exp_tq3(kcodes[j][d0 + 8]));
                SEPPIA_TEST_CHECK((f[1] >> 16) == exp_tq3(kcodes[j][d0 + 9]));
                SEPPIA_TEST_CHECK((f[2] & 0xFFFFu) == exp_tq3(kcodes[j][d0 + 16]));
                SEPPIA_TEST_CHECK((f[2] >> 16) == exp_tq3(kcodes[j][d0 + 17]));
                SEPPIA_TEST_CHECK((f[3] & 0xFFFFu) == exp_tq3(kcodes[j][d0 + 24]));
                SEPPIA_TEST_CHECK((f[3] >> 16) == exp_tq3(kcodes[j][d0 + 25]));
            }
        }

        for (int dt = 0; dt < 8; ++dt) {
            for (int pair_hi = 0; pair_hi < 2; ++pair_hi) {
                const uint32_t b = static_cast<uint32_t>(dt >> 1);
                const uint32_t pr =
                    sim_byte_perm(vlo[2 * pair_hi], vlo[2 * pair_hi + 1], 0x0040u + 0x0011u * b) >>
                    (4 * (dt & 1));
                const uint32_t sel = (pr & 0x0303u) | ((pr << 2) & 0x3030u);
                const uint32_t lo = sim_byte_perm(k_tq3_lo, 0u, sel);
                const uint32_t hi = sim_byte_perm(k_tq3_hi, 0u, sel);
                const uint32_t o0 =
                    ((vhi[pair_hi] << (15 - 2 * dt)) & 0x80008000u) | sim_byte_perm(lo, hi, 0x6240u);
                const uint32_t o1 =
                    ((vhi[pair_hi] << (14 - 2 * dt)) & 0x80008000u) | sim_byte_perm(lo, hi, 0x7351u);
                const int j0 = 2 * t4 + 8 * pair_hi;
                const int j1 = j0 + 1;
                SEPPIA_TEST_CHECK((o0 & 0xFFFFu) == exp_tq3(vcodes[j0][16 * dt + gid]));
                SEPPIA_TEST_CHECK((o0 >> 16) == exp_tq3(vcodes[j1][16 * dt + gid]));
                SEPPIA_TEST_CHECK((o1 & 0xFFFFu) == exp_tq3(vcodes[j0][16 * dt + gid + 8]));
                SEPPIA_TEST_CHECK((o1 >> 16) == exp_tq3(vcodes[j1][16 * dt + gid + 8]));
            }
        }
    }

    uint64_t rng = 0x123456789ABCDEF0ULL;
    auto next_u = [&]() -> double {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return (static_cast<double>(rng >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    };
    double mse_i4 = 0.0, mse_tq4 = 0.0, mse_tq3 = 0.0;
    constexpr int k_samples = 65536;
    for (int i = 0; i < k_samples; i += 2) {
        const double u1 = next_u();
        const double u2 = next_u();
        const double r = std::sqrt(-2.0 * std::log(u1));
        const double th = 6.28318530717958647692 * u2;
        const double zs[2] = {r * std::cos(th), r * std::sin(th)};
        for (double z : zs) {
            const float x = static_cast<float>(z);
            const float t = x * (1.0f / 0.3352f);
            int n = static_cast<int>(t >= 0.0f ? t : t - 1.0f) + 8;
            if (t < 0.0f && static_cast<float>(static_cast<int>(t)) == t) n += 1;
            n = std::clamp(n, 0, 15);
            const double e4 = z - (n - 7.5) * 0.3352;
            mse_i4 += e4 * e4;

            const double q4 = test::tq4_val(test::tq4_code_of(x));
            mse_tq4 += (z - q4) * (z - q4);
            const double q3 = test::tq3_val(test::tq3_code_of(x));
            mse_tq3 += (z - q3) * (z - q3);
        }
    }
    mse_i4 /= k_samples;
    mse_tq4 /= k_samples;
    mse_tq3 /= k_samples;
    SEPPIA_TEST_CHECK(mse_tq4 < mse_i4 * 0.85);
    SEPPIA_TEST_CHECK(mse_tq3 < 0.038);
}

void test_multi_model_config_sizing() {
    ModelConfig llama8b{};
    llama8b.num_layers = 32;
    llama8b.q_heads = 32;
    llama8b.kv_heads = 8;
    llama8b.head_dim = 128;
    SEPPIA_TEST_EQ(kv::visit_bytes(kv::Format::bf16, 1, llama8b), std::size_t{8 * 512});
    SEPPIA_TEST_EQ(kv::total_bytes(kv::Format::bf16, 1, llama8b), std::size_t{32 * 8 * 512});

    ModelConfig small_hd64{};
    small_hd64.num_layers = 12;
    small_hd64.kv_heads = 4;
    small_hd64.head_dim = 64;
    SEPPIA_TEST_EQ(kv::spec(kv::Format::bf16, 64).k_block_bytes, std::size_t{128});
    SEPPIA_TEST_EQ(kv::total_bytes(kv::Format::bf16, 10, small_hd64), std::size_t{12 * 10 * 4 * 256});
}

}  // namespace

int main() {
    return seppia::test::run("kv_math", [] {
        test_specs_and_alignment();
        test_block_boundaries();
        test_512k_and_1m_context_sizing();
        test_turboquant_bitplane_and_lut_roundtrip();
        test_multi_model_config_sizing();
    });
}
