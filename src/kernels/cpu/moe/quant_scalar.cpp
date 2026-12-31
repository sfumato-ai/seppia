#include "kernels/cpu/moe/quant.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace seppia::kernels::cpu::moe {
namespace {

using namespace seppia::weights::iq_tables;

inline void fwht128_inplace(float* v) noexcept {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
}

inline float dot_q4_0_blk(const uint8_t* blk, const BlockQ8_0* xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    const uint8_t* qs = blk + 2;
    int32_t sumi = 0;
    for (int j = 0; j < 16; ++j) {
        const int lo = static_cast<int>(qs[j] & 0x0Fu);
        const int hi = static_cast<int>(qs[j] >> 4);
        sumi += lo * static_cast<int>(xb->qs[j]) + hi * static_cast<int>(xb->qs[j + 16]);
    }
    return d * xb->d * static_cast<float>(sumi - 8 * static_cast<int32_t>(xb->bsum));
}

inline float dot_q4_1_blk(const uint8_t* blk, const BlockQ8_0* xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    const float m = f16_to_f32(load_u16(blk + 2));
    const uint8_t* qs = blk + 4;
    int32_t sumi = 0;
    for (int j = 0; j < 16; ++j) {
        const int lo = static_cast<int>(qs[j] & 0x0Fu);
        const int hi = static_cast<int>(qs[j] >> 4);
        sumi += lo * static_cast<int>(xb->qs[j]) + hi * static_cast<int>(xb->qs[j + 16]);
    }
    return xb->d * (d * static_cast<float>(sumi) + m * static_cast<float>(xb->bsum));
}

inline float dot_q5_0_blk(const uint8_t* blk, const BlockQ8_0* xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    const uint32_t qh = load_u32(blk + 2);
    const uint8_t* qs = blk + 6;
    int32_t sumi = 0;
    for (int j = 0; j < 16; ++j) {
        const int lo = static_cast<int>((qs[j] & 0x0Fu) | (((qh >> j) & 1u) << 4));
        const int hi = static_cast<int>((qs[j] >> 4) | (((qh >> (j + 16)) & 1u) << 4));
        sumi += lo * static_cast<int>(xb->qs[j]) + hi * static_cast<int>(xb->qs[j + 16]);
    }
    return d * xb->d * static_cast<float>(sumi - 16 * static_cast<int32_t>(xb->bsum));
}

inline float dot_q5_1_blk(const uint8_t* blk, const BlockQ8_0* xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    const float m = f16_to_f32(load_u16(blk + 2));
    const uint32_t qh = load_u32(blk + 4);
    const uint8_t* qs = blk + 8;
    int32_t sumi = 0;
    for (int j = 0; j < 16; ++j) {
        const int lo = static_cast<int>((qs[j] & 0x0Fu) | (((qh >> j) & 1u) << 4));
        const int hi = static_cast<int>((qs[j] >> 4) | (((qh >> (j + 16)) & 1u) << 4));
        sumi += lo * static_cast<int>(xb->qs[j]) + hi * static_cast<int>(xb->qs[j + 16]);
    }
    return xb->d * (d * static_cast<float>(sumi) + m * static_cast<float>(xb->bsum));
}

inline float dot_q8_0_blk(const uint8_t* blk, const BlockQ8_0* xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
    int32_t sumi = 0;
    for (int j = 0; j < 32; ++j) sumi += static_cast<int>(qs[j]) * static_cast<int>(xb->qs[j]);
    return d * xb->d * static_cast<float>(sumi);
}

inline float dot_iq4_nl_blk(const uint8_t* blk, const BlockQ8_0* xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    const uint8_t* qs = blk + 2;
    int32_t sumi = 0;
    for (int j = 0; j < 16; ++j) {
        sumi += static_cast<int>(k_iq4nl_values[qs[j] & 0x0Fu]) * static_cast<int>(xb->qs[j]) +
                static_cast<int>(k_iq4nl_values[qs[j] >> 4]) * static_cast<int>(xb->qs[j + 16]);
    }
    return d * xb->d * static_cast<float>(sumi);
}

inline float dot_q2_0_blk(const uint8_t* blk, const BlockQ8_0* xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    const uint8_t* qs = blk + 2;
    int32_t sum0 = 0;
    for (int j = 0; j < 32; ++j) {
        const int q = static_cast<int>((qs[j >> 2] >> ((j & 3) * 2)) & 3u);
        sum0 += q * static_cast<int>(xb[0].qs[j]);
    }
    int32_t sum1 = 0;
    for (int j = 0; j < 32; ++j) {
        const int jj = j + 32;
        const int q = static_cast<int>((qs[jj >> 2] >> ((jj & 3) * 2)) & 3u);
        sum1 += q * static_cast<int>(xb[1].qs[j]);
    }
    return d * (xb[0].d * static_cast<float>(sum0 - static_cast<int32_t>(xb[0].bsum)) +
                xb[1].d * static_cast<float>(sum1 - static_cast<int32_t>(xb[1].bsum)));
}

inline float dot_q2_k_blk(const uint8_t* blk, const BlockQ8_K& xb) noexcept {
    const uint8_t* scales = blk;
    const uint8_t* qs = blk + 16;
    const float d = f16_to_f32(load_u16(blk + 80));
    const float dmin = f16_to_f32(load_u16(blk + 82));
    int32_t sum_d = 0;
    int32_t sum_m = 0;
    int is = 0;
    for (int n = 0; n < 2; ++n) {
        const uint8_t* q = qs + n * 32;
        for (int j = 0; j < 4; ++j) {
            const int shift = 2 * j;
            for (int half = 0; half < 2; ++half) {
                const uint8_t sc_b = scales[is];
                int32_t dp = 0;
                const int8_t* xq = xb.qs + is * 16;
                for (int l = 0; l < 16; ++l) {
                    dp += static_cast<int>((q[half * 16 + l] >> shift) & 3u) * static_cast<int>(xq[l]);
                }
                sum_d += static_cast<int32_t>(sc_b & 0x0Fu) * dp;
                sum_m += static_cast<int32_t>(sc_b >> 4) * static_cast<int32_t>(xb.bsums[is]);
                ++is;
            }
        }
    }
    return xb.d * (d * static_cast<float>(sum_d) - dmin * static_cast<float>(sum_m));
}

inline float dot_q3_k_blk(const uint8_t* blk, const BlockQ8_K& xb) noexcept {
    const uint8_t* hmask = blk;
    const uint8_t* qs = blk + 32;
    const uint8_t* scales = blk + 96;
    const float d = f16_to_f32(load_u16(blk + 108));
    int32_t sumi = 0;
    int is = 0;
    uint8_t m = 1u;
    for (int n = 0; n < 2; ++n) {
        const uint8_t* q = qs + n * 32;
        for (int j = 0; j < 4; ++j) {
            const int shift = 2 * j;
            for (int half = 0; half < 2; ++half) {
                const int sc = q3_k_scale_at(scales, is);
                int32_t dp = 0;
                const int8_t* xq = xb.qs + is * 16;
                for (int l = 0; l < 16; ++l) {
                    const int idx = half * 16 + l;
                    const int u = static_cast<int>((q[idx] >> shift) & 3u) |
                                  ((hmask[idx] & m) ? 4 : 0);
                    dp += u * static_cast<int>(xq[l]);
                }
                sumi += sc * (dp - 4 * static_cast<int32_t>(xb.bsums[is]));
                ++is;
            }
            m = static_cast<uint8_t>(m << 1);
        }
    }
    return d * xb.d * static_cast<float>(sumi);
}

inline float dot_q4_k_blk(const uint8_t* blk, const BlockQ8_K& xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    const float dmin = f16_to_f32(load_u16(blk + 2));
    const uint8_t* scales = blk + 4;
    const uint8_t* qs = blk + 16;
    int32_t sum_d = 0;
    int32_t sum_m = 0;
    for (int sub = 0; sub < 8; ++sub) {
        uint8_t sc = 0;
        uint8_t m = 0;
        decode_k4_scale_min(sub, scales, sc, m);
        const uint8_t* ql = qs + (sub >> 1) * 32;
        const int8_t* xq = xb.qs + sub * 32;
        int32_t dp = 0;
        if ((sub & 1) == 0) {
            for (int l = 0; l < 32; ++l) dp += static_cast<int>(ql[l] & 0x0Fu) * static_cast<int>(xq[l]);
        } else {
            for (int l = 0; l < 32; ++l) dp += static_cast<int>(ql[l] >> 4) * static_cast<int>(xq[l]);
        }
        sum_d += static_cast<int32_t>(sc) * dp;
        sum_m += static_cast<int32_t>(m) *
                 (static_cast<int32_t>(xb.bsums[2 * sub]) + static_cast<int32_t>(xb.bsums[2 * sub + 1]));
    }
    return xb.d * (d * static_cast<float>(sum_d) - dmin * static_cast<float>(sum_m));
}

inline float dot_q5_k_blk(const uint8_t* blk, const BlockQ8_K& xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    const float dmin = f16_to_f32(load_u16(blk + 2));
    const uint8_t* scales = blk + 4;
    const uint8_t* qh = blk + 16;
    const uint8_t* qs = blk + 48;
    int32_t sum_d = 0;
    int32_t sum_m = 0;
    for (int sub = 0; sub < 8; ++sub) {
        uint8_t sc = 0;
        uint8_t m = 0;
        decode_k4_scale_min(sub, scales, sc, m);
        const uint8_t* ql = qs + (sub >> 1) * 32;
        const int8_t* xq = xb.qs + sub * 32;
        const int shift = (sub & 1) ? 4 : 0;
        int32_t dp = 0;
        for (int l = 0; l < 32; ++l) {
            const int u = static_cast<int>((ql[l] >> shift) & 0x0Fu) |
                          static_cast<int>(((qh[l] >> sub) & 1u) << 4);
            dp += u * static_cast<int>(xq[l]);
        }
        sum_d += static_cast<int32_t>(sc) * dp;
        sum_m += static_cast<int32_t>(m) *
                 (static_cast<int32_t>(xb.bsums[2 * sub]) + static_cast<int32_t>(xb.bsums[2 * sub + 1]));
    }
    return xb.d * (d * static_cast<float>(sum_d) - dmin * static_cast<float>(sum_m));
}

inline float dot_q6_k_blk(const uint8_t* blk, const BlockQ8_K& xb) noexcept {
    const uint8_t* ql_base = blk;
    const uint8_t* qh_base = blk + 128;
    const auto* scales = reinterpret_cast<const int8_t*>(blk + 192);
    const float d = f16_to_f32(load_u16(blk + 208));
    int32_t sumi = 0;
    for (int sub = 0; sub < 8; ++sub) {
        const int half = sub >> 2;
        const int q_idx = sub & 3;
        const uint8_t* ql = ql_base + half * 64 + ((q_idx & 1) ? 32 : 0);
        const uint8_t* qh = qh_base + half * 32;
        const int lo_sh = (q_idx >= 2) ? 4 : 0;
        const int hi_sh = q_idx * 2;
        for (int part = 0; part < 2; ++part) {
            const int is = 2 * sub + part;
            const int8_t* xq = xb.qs + is * 16;
            int32_t dp = 0;
            for (int l = 0; l < 16; ++l) {
                const int idx = part * 16 + l;
                const int lo4 = static_cast<int>((ql[idx] >> lo_sh) & 0x0Fu);
                const int hi2 = static_cast<int>((qh[idx] >> hi_sh) & 3u);
                dp += (lo4 | (hi2 << 4)) * static_cast<int>(xq[l]);
            }
            sumi += static_cast<int32_t>(scales[is]) * (dp - 32 * static_cast<int32_t>(xb.bsums[is]));
        }
    }
    return d * xb.d * static_cast<float>(sumi);
}

inline float dot_iq4_xs_blk(const uint8_t* blk, const BlockQ8_K& xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    const uint16_t scales_h = load_u16(blk + 2);
    const uint8_t* scales_l = blk + 4;
    const uint8_t* qs = blk + 8;
    int32_t sumi = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = static_cast<int>(((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                                        (((scales_h >> (2 * ib)) & 3u) << 4));
        const uint8_t* q = qs + ib * 16;
        const int8_t* xq = xb.qs + ib * 32;
        int32_t dp = 0;
        for (int j = 0; j < 16; ++j) {
            dp += static_cast<int>(k_iq4nl_values[q[j] & 0x0Fu]) * static_cast<int>(xq[j]) +
                  static_cast<int>(k_iq4nl_values[q[j] >> 4]) * static_cast<int>(xq[j + 16]);
        }
        sumi += (ls - 32) * dp;
    }
    return d * xb.d * static_cast<float>(sumi);
}

inline int32_t dot8_u8_signed_x(uint64_t grid8, uint8_t signs, const int8_t* xq) noexcept {
    int32_t dp = 0;
    for (int k = 0; k < 8; ++k) {
        const int w = static_cast<int>((grid8 >> (8 * k)) & 0xFFu);
        const int x = static_cast<int>(xq[k]);
        dp += ((signs & k_kmask_iq2xs[k]) != 0u) ? (-w * x) : (w * x);
    }
    return dp;
}

inline float dot_iq2_xxs_blk(const uint8_t* blk, const BlockQ8_K& xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    int32_t sumi = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const uint32_t a0 = load_u32(blk + 2 + ib * 8);
        const uint32_t a1 = load_u32(blk + 6 + ib * 8);
        const int ls = static_cast<int>(2u * (a1 >> 28) + 1u);
        int32_t dp = 0;
        for (int l = 0; l < 4; ++l) {
            const uint64_t g64 = k_iq2xxs_grid[(a0 >> (8 * l)) & 0xFFu];
            const uint8_t signs = k_ksigns_iq2xs[(a1 >> (7 * l)) & 0x7Fu];
            dp += dot8_u8_signed_x(g64, signs, xb.qs + ib * 32 + l * 8);
        }
        sumi += ls * dp;
    }
    return 0.125f * d * xb.d * static_cast<float>(sumi);
}

inline float dot_iq2_xs_blk(const uint8_t* blk, const BlockQ8_K& xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    int32_t sumi = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const uint8_t sc_b = blk[66 + ib];
        const int ls0 = static_cast<int>(2u * (sc_b & 0x0Fu) + 1u);
        const int ls1 = static_cast<int>(2u * (sc_b >> 4) + 1u);
        int32_t dp0 = 0;
        int32_t dp1 = 0;
        for (int l = 0; l < 4; ++l) {
            const uint16_t q16 = load_u16(blk + 2 + (ib * 4 + l) * 2);
            const uint64_t g64 = k_iq2xs_grid[q16 & 511u];
            const uint8_t signs = k_ksigns_iq2xs[q16 >> 9];
            const int32_t dp = dot8_u8_signed_x(g64, signs, xb.qs + ib * 32 + l * 8);
            if (l < 2) dp0 += dp;
            else dp1 += dp;
        }
        sumi += ls0 * dp0 + ls1 * dp1;
    }
    return 0.125f * d * xb.d * static_cast<float>(sumi);
}

inline float dot_iq2_s_blk(const uint8_t* blk, const BlockQ8_K& xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    int32_t sumi = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const uint8_t sc_b = blk[74 + ib];
        const int ls0 = static_cast<int>(2u * (sc_b & 0x0Fu) + 1u);
        const int ls1 = static_cast<int>(2u * (sc_b >> 4) + 1u);
        const uint32_t qh_b = blk[66 + ib];
        int32_t dp0 = 0;
        int32_t dp1 = 0;
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx =
                static_cast<uint32_t>(blk[2 + ib * 4 + l]) | ((qh_b << (8 - 2 * l)) & 0x300u);
            const uint64_t g64 = k_iq2s_grid[idx];
            const uint8_t signs = blk[34 + ib * 4 + l];
            const int32_t dp = dot8_u8_signed_x(g64, signs, xb.qs + ib * 32 + l * 8);
            if (l < 2) dp0 += dp;
            else dp1 += dp;
        }
        sumi += ls0 * dp0 + ls1 * dp1;
    }
    return 0.125f * d * xb.d * static_cast<float>(sumi);
}

inline float dot_iq3_xxs_blk(const uint8_t* blk, const BlockQ8_K& xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    int32_t sumi = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const uint32_t a = load_u32(blk + 66 + ib * 4);
        const int ls = static_cast<int>(2u * (a >> 28) + 1u);
        int32_t dp = 0;
        for (int l = 0; l < 4; ++l) {
            const uint16_t q2 = load_u16(blk + 2 + (ib * 4 + l) * 2);
            const uint64_t g64 = static_cast<uint64_t>(k_iq3xxs_grid[q2 & 0xFFu]) |
                                 (static_cast<uint64_t>(k_iq3xxs_grid[q2 >> 8]) << 32);
            const uint8_t signs = k_ksigns_iq2xs[(a >> (7 * l)) & 0x7Fu];
            dp += dot8_u8_signed_x(g64, signs, xb.qs + ib * 32 + l * 8);
        }
        sumi += ls * dp;
    }
    return 0.25f * d * xb.d * static_cast<float>(sumi);
}

inline float dot_iq3_s_blk(const uint8_t* blk, const BlockQ8_K& xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    int32_t sumi = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const uint8_t sc_b = blk[106 + (ib >> 1)];
        const uint32_t ls_raw = (ib & 1) ? static_cast<uint32_t>(sc_b >> 4)
                                         : static_cast<uint32_t>(sc_b & 0x0Fu);
        const int ls = static_cast<int>(1u + 2u * ls_raw);
        const uint32_t qh_b = blk[66 + ib];
        int32_t dp = 0;
        for (int l = 0; l < 4; ++l) {
            const uint16_t q2 = load_u16(blk + 2 + (ib * 4 + l) * 2);
            const uint32_t i0 = (q2 & 0xFFu) | ((qh_b << (8 - 2 * l)) & 0x100u);
            const uint32_t i1 = (q2 >> 8) | ((qh_b << (7 - 2 * l)) & 0x100u);
            const uint64_t g64 = static_cast<uint64_t>(k_iq3s_grid[i0]) |
                                 (static_cast<uint64_t>(k_iq3s_grid[i1]) << 32);
            const uint8_t signs = blk[74 + ib * 4 + l];
            dp += dot8_u8_signed_x(g64, signs, xb.qs + ib * 32 + l * 8);
        }
        sumi += ls * dp;
    }
    return d * xb.d * static_cast<float>(sumi);
}

inline int32_t dot8_iq1(uint32_t g32, const int8_t* xq) noexcept {
    int32_t dp = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = (g32 >> (8 * i)) & 0xFFu;
        dp += static_cast<int>(b & 0x0Fu) * static_cast<int>(xq[i]) +
              static_cast<int>(b >> 4) * static_cast<int>(xq[i + 4]);
    }
    return dp;
}

inline float dot_iq1_s_blk(const uint8_t* blk, const BlockQ8_K& xb) noexcept {
    const float d = f16_to_f32(load_u16(blk));
    int32_t sumi = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const uint16_t qh_w = load_u16(blk + 34 + ib * 2);
        const int ls = static_cast<int>(2u * ((qh_w >> 12) & 7u) + 1u);
        int32_t dp = 0;
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = static_cast<uint32_t>(blk[2 + ib * 4 + l]) |
                                 ((static_cast<uint32_t>(qh_w >> (3 * l)) & 7u) << 8);
            dp += dot8_iq1(k_iq1s_grid[idx], xb.qs + ib * 32 + l * 8);
        }
        const int32_t sum_x32 =
            static_cast<int32_t>(xb.bsums[2 * ib]) + static_cast<int32_t>(xb.bsums[2 * ib + 1]);
        const int32_t d_term = (qh_w & 0x8000u) ? -sum_x32 : sum_x32;
        sumi += ls * (8 * (dp - sum_x32) + d_term);
    }
    return 0.125f * d * xb.d * static_cast<float>(sumi);
}

inline float dot_iq1_m_blk(const uint8_t* blk, const BlockQ8_K& xb) noexcept {
    const uint16_t s0 = load_u16(blk + 48);
    const uint16_t s1 = load_u16(blk + 50);
    const uint16_t s2 = load_u16(blk + 52);
    const uint16_t s3 = load_u16(blk + 54);
    const uint16_t d_bits = static_cast<uint16_t>(
        (s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
    const float d = f16_to_f32(d_bits);
    int32_t sumi = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const uint16_t sc_w = (ib < 2) ? s0 : (ib < 4) ? s1 : (ib < 6) ? s2 : s3;
        for (int l = 0; l < 4; ++l) {
            const int sc_shift = 6 * (ib & 1) + (l >= 2 ? 3 : 0);
            const int ls = static_cast<int>(2u * ((sc_w >> sc_shift) & 7u) + 1u);
            const uint8_t qhb = blk[32 + 2 * ib + (l >> 1)];
            const uint32_t qhl = (l & 1) ? static_cast<uint32_t>(qhb >> 4)
                                         : static_cast<uint32_t>(qhb & 0x0Fu);
            const uint32_t idx = static_cast<uint32_t>(blk[ib * 4 + l]) | ((qhl & 7u) << 8);
            const int8_t* xq = xb.qs + ib * 32 + l * 8;
            const int32_t dp = dot8_iq1(k_iq1s_grid[idx], xq);
            int32_t sum_x8 = 0;
            for (int k = 0; k < 8; ++k) sum_x8 += static_cast<int32_t>(xq[k]);
            const int32_t d_term = (qhl & 8u) ? -sum_x8 : sum_x8;
            sumi += ls * (8 * (dp - sum_x8) + d_term);
        }
    }
    return 0.125f * d * xb.d * static_cast<float>(sumi);
}

struct Int8ScalarKernel {
    template <int NR, int NT>
    void operator()(int r0, int t0, const QuantMatvecArgs& args) const noexcept {
        const auto* scales = static_cast<const float*>(args.w_scale);
        const int nblocks = args.cols / 32;
        const int rem = args.cols - nblocks * 32;
        const int x_stride = args.act.row_stride_elems;
        float acc[NR][NT]{};
        for (int dr = 0; dr < NR; ++dr) {
            const int r = r0 + dr;
            const auto* w_row =
                reinterpret_cast<const int8_t*>(args.w_data + static_cast<std::size_t>(r) * args.cols);
            const float sc = scales != nullptr ? scales[r] : 1.0f;
            for (int b = 0; b < nblocks; ++b) {
                const int8_t* wq = w_row + b * 32;
                for (int dt = 0; dt < NT; ++dt) {
                    const BlockQ8_0& xb =
                        args.act.q8_0[static_cast<std::size_t>(t0 + dt) * x_stride + b];
                    int32_t dp = 0;
                    for (int j = 0; j < 32; ++j) dp += static_cast<int>(wq[j]) * static_cast<int>(xb.qs[j]);
                    acc[dr][dt] += xb.d * static_cast<float>(dp);
                }
            }
            if (rem > 0) {
                const int8_t* wq = w_row + nblocks * 32;
                for (int dt = 0; dt < NT; ++dt) {
                    const BlockQ8_0& xb =
                        args.act.q8_0[static_cast<std::size_t>(t0 + dt) * x_stride + nblocks];
                    int32_t dp = 0;
                    for (int j = 0; j < rem; ++j) dp += static_cast<int>(wq[j]) * static_cast<int>(xb.qs[j]);
                    acc[dr][dt] += xb.d * static_cast<float>(dp);
                }
            }
            for (int dt = 0; dt < NT; ++dt) acc[dr][dt] *= sc;
        }
        store_tile<NR, NT>(args, r0, t0, acc);
    }
};

struct Bf16ScalarKernel {
    template <int NR, int NT>
    void operator()(int r0, int t0, const QuantMatvecArgs& args) const noexcept {
        const auto* w_u16 = reinterpret_cast<const uint16_t*>(args.w_data);
        const bool is_bf16_x = (args.act.kind == weights::ActMode::a16 && args.act.bf16 != nullptr);
        float acc[NR][NT]{};
        for (int dr = 0; dr < NR; ++dr) {
            const uint16_t* w_row = w_u16 + static_cast<std::size_t>(r0 + dr) * args.cols;
            for (int c = 0; c < args.cols; ++c) {
                const float wv = bf16_to_f32(w_row[c]);
                for (int dt = 0; dt < NT; ++dt) {
                    const std::size_t x_idx =
                        static_cast<std::size_t>(t0 + dt) * args.act.row_stride_elems + c;
                    const float xv = is_bf16_x ? bf16_to_f32(args.act.bf16[x_idx]) : args.act.f32[x_idx];
                    acc[dr][dt] += wv * xv;
                }
            }
        }
        store_tile<NR, NT>(args, r0, t0, acc);
    }
};

struct Fp8ScalarKernel {
    template <int NR, int NT>
    void operator()(int r0, int t0, const QuantMatvecArgs& args) const noexcept {
        const auto* scales = static_cast<const float*>(args.w_scale);
        float acc[NR][NT]{};
        for (int dr = 0; dr < NR; ++dr) {
            const int r = r0 + dr;
            const uint8_t* w_row = args.w_data + static_cast<std::size_t>(r) * args.cols;
            const float sc = scales != nullptr ? scales[r] : 1.0f;
            for (int c = 0; c < args.cols; ++c) {
                const float wv = k_e4m3_f32_lut[w_row[c]];
                for (int dt = 0; dt < NT; ++dt) {
                    const float xv =
                        args.act.f32[static_cast<std::size_t>(t0 + dt) * args.act.row_stride_elems + c];
                    acc[dr][dt] += wv * xv;
                }
            }
            for (int dt = 0; dt < NT; ++dt) acc[dr][dt] *= sc;
        }
        store_tile<NR, NT>(args, r0, t0, acc);
    }
};

struct Fp8BlockScalarKernel {
    template <int NR, int NT>
    void operator()(int r0, int t0, const QuantMatvecArgs& args) const noexcept {
        const auto* scales = static_cast<const float*>(args.w_scale);
        const int col_blocks = args.cols >> 7;
        float acc[NR][NT]{};
        for (int dr = 0; dr < NR; ++dr) {
            const int r = r0 + dr;
            const uint8_t* w_row = args.w_data + static_cast<std::size_t>(r) * args.cols;
            const float* sc_row = scales + static_cast<std::size_t>(r >> 7) * col_blocks;
            for (int cb = 0; cb < col_blocks; ++cb) {
                const float sc = sc_row[cb];
                const int c0 = cb << 7;
                float blk_acc[NT]{};
                for (int k = 0; k < 128; ++k) {
                    const float wv = k_e4m3_f32_lut[w_row[c0 + k]];
                    for (int dt = 0; dt < NT; ++dt) {
                        const float xv =
                            args.act.f32[static_cast<std::size_t>(t0 + dt) *
                                             args.act.row_stride_elems +
                                         c0 + k];
                        blk_acc[dt] += wv * xv;
                    }
                }
                for (int dt = 0; dt < NT; ++dt) acc[dr][dt] += blk_acc[dt] * sc;
            }
        }
        store_tile<NR, NT>(args, r0, t0, acc);
    }
};

template <bool kBlock32>
struct Mxfp8ScalarKernel {
    template <int NR, int NT>
    void operator()(int r0, int t0, const QuantMatvecArgs& args) const noexcept {
        const auto* scales = static_cast<const uint8_t*>(args.w_scale);
        const int nblocks = args.cols >> 5;
        float acc[NR][NT]{};
        for (int dr = 0; dr < NR; ++dr) {
            const int r = r0 + dr;
            const uint8_t* w_row = args.w_data + static_cast<std::size_t>(r) * args.cols;
            const std::size_t sc_row_idx = kBlock32 ? static_cast<std::size_t>(r >> 5)
                                                    : static_cast<std::size_t>(r);
            const uint8_t* sc_row = scales + sc_row_idx * nblocks;
            for (int b = 0; b < nblocks; ++b) {
                const float sc = k_e8m0_lut[sc_row[b]];
                const int c0 = b << 5;
                float blk_acc[NT]{};
                for (int k = 0; k < 32; ++k) {
                    const float wv = k_e4m3_f32_lut[w_row[c0 + k]];
                    for (int dt = 0; dt < NT; ++dt) {
                        const float xv =
                            args.act.f32[static_cast<std::size_t>(t0 + dt) *
                                             args.act.row_stride_elems +
                                         c0 + k];
                        blk_acc[dt] += wv * xv;
                    }
                }
                for (int dt = 0; dt < NT; ++dt) acc[dr][dt] += blk_acc[dt] * sc;
            }
        }
        store_tile<NR, NT>(args, r0, t0, acc);
    }
};

struct Nvfp4ScalarKernel {
    template <int NR, int NT>
    void operator()(int r0, int t0, const QuantMatvecArgs& args) const noexcept {
        const auto* scales = static_cast<const uint8_t*>(args.w_scale);
        const int nblocks = args.cols >> 4;
        const std::size_t row_bytes = static_cast<std::size_t>(nblocks) * 8u;
        float acc[NR][NT]{};
        for (int dr = 0; dr < NR; ++dr) {
            const int r = r0 + dr;
            const uint8_t* w_row = args.w_data + static_cast<std::size_t>(r) * row_bytes;
            const uint8_t* sc_row = scales + static_cast<std::size_t>(r) * nblocks;
            for (int b = 0; b < nblocks; ++b) {
                const float sc = 0.5f * k_e4m3_f32_lut[sc_row[b]];
                const uint8_t* q = w_row + static_cast<std::size_t>(b) * 8u;
                const int c0 = b << 4;
                float blk_acc[NT]{};
                for (int i = 0; i < 8; ++i) {
                    const float w_even = static_cast<float>(k_mxfp4_s8_lut[q[i] & 0x0Fu]);
                    const float w_odd = static_cast<float>(k_mxfp4_s8_lut[q[i] >> 4]);
                    for (int dt = 0; dt < NT; ++dt) {
                        const float* xp =
                            args.act.f32 +
                            static_cast<std::size_t>(t0 + dt) * args.act.row_stride_elems + c0;
                        blk_acc[dt] += w_even * xp[2 * i] + w_odd * xp[2 * i + 1];
                    }
                }
                for (int dt = 0; dt < NT; ++dt) acc[dr][dt] += blk_acc[dt] * sc;
            }
        }
        store_tile<NR, NT>(args, r0, t0, acc);
    }
};

template <int K>
void matvec_exl3_scalar_k(const QuantMatvecArgs& args) noexcept {
    constexpr int k_tw = 8 * K;
    const auto* w_u32 = reinterpret_cast<const uint32_t*>(args.w_data);
    const int kt = args.cols >> 4;
    const std::size_t nb_stride = static_cast<std::size_t>(kt) * 8u * k_tw;
    const int strip_begin = args.row_begin >> 7;
    const int strip_end = args.row_end >> 7;

    for (int t0 = 0; t0 < args.nt; t0 += k_spill_tile_nt) {
        const int sub_nt = std::min(k_spill_tile_nt, args.nt - t0);
        for (int nb = strip_begin; nb < strip_end; ++nb) {
            float y_had[k_spill_tile_nt][128]{};
            const uint32_t* strip_ptr = w_u32 + static_cast<std::size_t>(nb) * nb_stride;
            for (int k = 0; k < kt; ++k) {
                const int k0 = k << 4;
                for (int wn = 0; wn < 8; ++wn) {
                    const uint32_t* tile =
                        strip_ptr + (static_cast<std::size_t>(k) * 8u + wn) * k_tw;
                    for (int lane = 0; lane < 32; ++lane) {
                        uint32_t st[8];
                        exl3_extract_lane_states<K>(tile, lane, st);
                        float wv[8];
                        for (int j = 0; j < 8; ++j) wv[j] = exl3_decode_mcg_state(st[j]);
                        const int n_lo = wn * 16 + (lane >> 2);
                        const int n_hi = n_lo + 8;
                        const int k_lo = k0 + 2 * (lane & 3);
                        const int k_hi = k_lo + 8;
                        for (int dt = 0; dt < sub_nt; ++dt) {
                            const float* xp =
                                args.act.f32 +
                                static_cast<std::size_t>(t0 + dt) * args.act.row_stride_elems;
                            y_had[dt][n_lo] += wv[0] * xp[k_lo] + wv[1] * xp[k_lo + 1] +
                                               wv[2] * xp[k_hi] + wv[3] * xp[k_hi + 1];
                            y_had[dt][n_hi] += wv[4] * xp[k_lo] + wv[5] * xp[k_lo + 1] +
                                               wv[6] * xp[k_hi] + wv[7] * xp[k_hi + 1];
                        }
                    }
                }
            }
            const int row0 = nb << 7;
            const int lr0 = row0 - args.row_begin;
            for (int dt = 0; dt < sub_nt; ++dt) {
                fwht128_inplace(y_had[dt]);
                float* dst = args.y_out + static_cast<std::size_t>(t0 + dt) * args.y_stride + lr0;
                for (int i = 0; i < 128; ++i) {
                    const float sv =
                        args.w_svh != nullptr ? f16_to_f32(args.w_svh[row0 + i]) : 1.0f;
                    dst[i] = y_had[dt][i] * k_exl3_had_scale * sv * args.factor;
                }
            }
        }
    }
}

}  // namespace

void quantize_row_q8_0_scalar(const float* src, int cols, BlockQ8_0* dst) noexcept {
    const int nblocks = (cols + 31) / 32;
    for (int b = 0; b < nblocks; ++b) {
        BlockQ8_0& out = dst[b];
        const int c0 = b * 32;
        const int len = std::min(32, cols - c0);
        float amax = 0.0f;
        bool nonfinite = false;
        for (int j = 0; j < len; ++j) {
            const float v = src[c0 + j];
            if (!std::isfinite(v)) {
                nonfinite = true;
                break;
            }
            const float av = std::fabs(v);
            if (av > amax) amax = av;
        }
        constexpr float k_min_amax = 1e-30f;
        const bool valid = !nonfinite && std::isfinite(amax) && amax >= k_min_amax;
        const float d = valid ? (amax / 127.0f) : 0.0f;
        const float inv_d = valid ? (127.0f / amax) : 0.0f;
        if (nonfinite || inv_d == 0.0f || !std::isfinite(inv_d)) {
            out.d = 0.0f;
            out.bsum = 0;
            out.pad = 0;
            std::memset(out.qs, 0, sizeof(out.qs));
            continue;
        }
        int32_t sum = 0;
        for (int j = 0; j < len; ++j) {
            const float scaled = std::clamp(src[c0 + j] * inv_d, -127.0f, 127.0f);
            const int q = static_cast<int>(std::lrintf(scaled));
            out.qs[j] = static_cast<int8_t>(q);
            sum += q;
        }
        for (int j = len; j < 32; ++j) out.qs[j] = 0;
        out.d = d;
        out.bsum = static_cast<int16_t>(sum);
        out.pad = 0;
    }
}

void quantize_row_q8_k_scalar(const float* src, int cols, BlockQ8_K* dst) noexcept {
    const int nblocks = cols / 256;
    for (int b = 0; b < nblocks; ++b) {
        BlockQ8_K& out = dst[b];
        const float* x = src + static_cast<std::size_t>(b) * 256u;
        float amax = 0.0f;
        bool nonfinite = false;
        for (int j = 0; j < 256; ++j) {
            const float v = x[j];
            if (!std::isfinite(v)) {
                nonfinite = true;
                break;
            }
            const float av = std::fabs(v);
            if (av > amax) amax = av;
        }
        constexpr float k_min_amax = 1e-30f;
        const bool valid = !nonfinite && std::isfinite(amax) && amax >= k_min_amax;
        const float d = valid ? (amax / 127.0f) : 0.0f;
        const float inv_d = valid ? (127.0f / amax) : 0.0f;
        if (nonfinite || inv_d == 0.0f || !std::isfinite(inv_d)) {
            out.d = 0.0f;
            std::memset(out.qs, 0, sizeof(out.qs));
            std::memset(out.bsums, 0, sizeof(out.bsums));
            continue;
        }
        for (int g = 0; g < 16; ++g) {
            int32_t sum = 0;
            for (int l = 0; l < 16; ++l) {
                const int idx = g * 16 + l;
                const float scaled = std::clamp(x[idx] * inv_d, -127.0f, 127.0f);
                const int q = static_cast<int>(std::lrintf(scaled));
                out.qs[idx] = static_cast<int8_t>(q);
                sum += q;
            }
            out.bsums[g] = static_cast<int16_t>(sum);
        }
        out.d = d;
    }
}

void fwht128_row_scalar(const float* src, const uint16_t* suh, int cols, float* dst) noexcept {
    for (int c0 = 0; c0 < cols; c0 += 128) {
        float* out = dst + c0;
        if (suh != nullptr) {
            for (int j = 0; j < 128; ++j) out[j] = src[c0 + j] * f16_to_f32(suh[c0 + j]);
        } else {
            std::memcpy(out, src + c0, 128u * sizeof(float));
        }
        fwht128_inplace(out);
        for (int j = 0; j < 128; ++j) out[j] *= k_exl3_had_scale;
    }
}

void matvec_scalar(const QuantMatvecArgs& args) noexcept {
    using F = weights::QuantFormat;
    switch (args.format) {
        case F::q4_0:          run_matvec_rows<8>(args, BlockQ8_0Driver{18, 32, dot_q4_0_blk}); return;
        case F::q4_1:          run_matvec_rows<8>(args, BlockQ8_0Driver{20, 32, dot_q4_1_blk}); return;
        case F::q5_0:          run_matvec_rows<8>(args, BlockQ8_0Driver{22, 32, dot_q5_0_blk}); return;
        case F::q5_1:          run_matvec_rows<8>(args, BlockQ8_0Driver{24, 32, dot_q5_1_blk}); return;
        case F::q8_0:          run_matvec_rows<8>(args, BlockQ8_0Driver{34, 32, dot_q8_0_blk}); return;
        case F::iq4_nl:        run_matvec_rows<8>(args, BlockQ8_0Driver{18, 32, dot_iq4_nl_blk}); return;
        case F::q2_0:          run_matvec_rows<8>(args, BlockQ8_0Driver{18, 64, dot_q2_0_blk}); return;
        case F::q2_k:          run_matvec_rows<8>(args, BlockQ8_KDriver{84, dot_q2_k_blk}); return;
        case F::q3_k:          run_matvec_rows<8>(args, BlockQ8_KDriver{110, dot_q3_k_blk}); return;
        case F::q4_k:          run_matvec_rows<8>(args, BlockQ8_KDriver{144, dot_q4_k_blk}); return;
        case F::q5_k:          run_matvec_rows<8>(args, BlockQ8_KDriver{176, dot_q5_k_blk}); return;
        case F::q6_k:          run_matvec_rows<8>(args, BlockQ8_KDriver{210, dot_q6_k_blk}); return;
        case F::iq4_xs:        run_matvec_rows<8>(args, BlockQ8_KDriver{136, dot_iq4_xs_blk}); return;
        case F::iq3_s:         run_matvec_rows<8>(args, BlockQ8_KDriver{110, dot_iq3_s_blk}); return;
        case F::iq3_xxs:       run_matvec_rows<8>(args, BlockQ8_KDriver{98, dot_iq3_xxs_blk}); return;
        case F::iq2_s:         run_matvec_rows<8>(args, BlockQ8_KDriver{82, dot_iq2_s_blk}); return;
        case F::iq2_xs:        run_matvec_rows<8>(args, BlockQ8_KDriver{74, dot_iq2_xs_blk}); return;
        case F::iq2_xxs:       run_matvec_rows<8>(args, BlockQ8_KDriver{66, dot_iq2_xxs_blk}); return;
        case F::iq1_s:         run_matvec_rows<8>(args, BlockQ8_KDriver{50, dot_iq1_s_blk}); return;
        case F::iq1_m:         run_matvec_rows<8>(args, BlockQ8_KDriver{56, dot_iq1_m_blk}); return;
        case F::int8:          run_matvec_rows<8>(args, Int8ScalarKernel{}); return;
        case F::bf16:          run_matvec_rows<8>(args, Bf16ScalarKernel{}); return;
        case F::fp8:           run_matvec_rows<8>(args, Fp8ScalarKernel{}); return;
        case F::fp8_block:     run_matvec_rows<8>(args, Fp8BlockScalarKernel{}); return;
        case F::mxfp8:         run_matvec_rows<8>(args, Mxfp8ScalarKernel<false>{}); return;
        case F::mxfp8_block32: run_matvec_rows<8>(args, Mxfp8ScalarKernel<true>{}); return;
        case F::nvfp4:         run_matvec_rows<8>(args, Nvfp4ScalarKernel{}); return;
        case F::exl3:
            if (args.exl3_bits == 2u) matvec_exl3_scalar_k<2>(args);
            else if (args.exl3_bits == 3u) matvec_exl3_scalar_k<3>(args);
            else if (args.exl3_bits == 4u) matvec_exl3_scalar_k<4>(args);
            return;
        case F::mxfp4:
        case F::f32:
        case F::f16:
        case F::fp8_e5m2:
        case F::mxfp6_e3m2:
        case F::mxfp6_e2m3:
        case F::int4:
        case F::aqlm:
        case F::tq1_0:
        case F::tq2_0:
        case F::q8_1:
        case F::q8_k:
            return;
    }
}

namespace {

constexpr std::array<float, 16> k_e2m1_f32 = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

float round_bf16_host(float x) noexcept { return bf16_to_f32(f32_to_bf16(x)); }

template <class MatvecFn>
void fused_sqrelu_mxfp4_col_g32_scalar_impl(const uint8_t* w2_e, int hidden, int g_begin,
                                            int g_end, float act_clamp, int nt,
                                            const FusedColG32Scratch& scratch, float* out_f32,
                                            int out_stride, MatvecFn&& matvec_fn) noexcept {
    const int half_d = hidden / 2;
    const std::size_t group_bytes = static_cast<std::size_t>(hidden) * k_mxfp4_block_bytes;
    float raw_g[k_spill_tile_nt][k_mxfp4_qk];
    float act_g[k_spill_tile_nt][k_mxfp4_qk];
    bool out_init[k_spill_tile_nt]{};

    for (int g = g_begin; g < g_end; ++g) {
        matvec_fn(g * k_mxfp4_qk, (g + 1) * k_mxfp4_qk, &raw_g[0][0]);

        uint32_t nz_mask_t[k_spill_tile_nt]{};
        uint32_t nz_mask_union = 0u;
        for (int t = 0; t < nt; ++t) {
            uint32_t m = 0u;
            for (int k = 0; k < k_mxfp4_qk; ++k) {
                const float a = round_bf16_host(eval_up_act_host(
                    UpActMode::nongated_sqrelu_tanh, raw_g[t][k], 0.0f, 0.0f, act_clamp));
                act_g[t][k] = a;
                if (a != 0.0f || std::isnan(a)) m |= (uint32_t{1} << static_cast<unsigned>(k));
            }
            nz_mask_t[t] = m;
            nz_mask_union |= m;
        }
        if (nz_mask_union == 0u) continue;

        const uint8_t* const grp_base = w2_e + static_cast<std::size_t>(g) * group_bytes;
        const uint8_t* const grp_scales = grp_base;
        const uint8_t* const grp_cols = grp_base + hidden;

        bool grp_init[k_spill_tile_nt]{};
        uint32_t mask = nz_mask_union;
        while (mask != 0u) {
            const int k = std::countr_zero(mask);
            mask &= (mask - 1u);
            const uint8_t* const col_k = grp_cols + static_cast<std::size_t>(k) * half_d;
            const uint32_t k_bit = uint32_t{1} << static_cast<unsigned>(k);
            for (int t = 0; t < nt; ++t) {
                if ((nz_mask_t[t] & k_bit) == 0u) continue;
                const float a = act_g[t][k];
                float* const ge = scratch.grp_even + static_cast<std::size_t>(t) * half_d;
                float* const go = scratch.grp_odd + static_cast<std::size_t>(t) * half_d;
                if (!grp_init[t]) {
                    for (int j = 0; j < half_d; ++j) {
                        const uint8_t byte = col_k[j];
                        ge[j] = a * static_cast<float>(k_mxfp4_s8_lut[byte & 0x0Fu]);
                        go[j] = a * static_cast<float>(k_mxfp4_s8_lut[byte >> 4]);
                    }
                    grp_init[t] = true;
                } else {
                    for (int j = 0; j < half_d; ++j) {
                        const uint8_t byte = col_k[j];
                        ge[j] += a * static_cast<float>(k_mxfp4_s8_lut[byte & 0x0Fu]);
                        go[j] += a * static_cast<float>(k_mxfp4_s8_lut[byte >> 4]);
                    }
                }
            }
        }

        for (int t = 0; t < nt; ++t) {
            if (!grp_init[t]) continue;
            const float* const ge = scratch.grp_even + static_cast<std::size_t>(t) * half_d;
            const float* const go = scratch.grp_odd + static_cast<std::size_t>(t) * half_d;
            float* const oe = scratch.out_even + static_cast<std::size_t>(t) * half_d;
            float* const oo = scratch.out_odd + static_cast<std::size_t>(t) * half_d;
            if (!out_init[t]) {
                for (int j = 0; j < half_d; ++j) {
                    oe[j] = ge[j] * k_e8m0_half_lut[grp_scales[2 * j]];
                    oo[j] = go[j] * k_e8m0_half_lut[grp_scales[2 * j + 1]];
                }
                out_init[t] = true;
            } else {
                for (int j = 0; j < half_d; ++j) {
                    oe[j] += ge[j] * k_e8m0_half_lut[grp_scales[2 * j]];
                    oo[j] += go[j] * k_e8m0_half_lut[grp_scales[2 * j + 1]];
                }
            }
        }
    }

    for (int t = 0; t < nt; ++t) {
        float* const dst = out_f32 + static_cast<std::size_t>(t) * out_stride;
        if (!out_init[t]) {
            std::memset(dst, 0, static_cast<std::size_t>(hidden) * sizeof(float));
            continue;
        }
        const float* const oe = scratch.out_even + static_cast<std::size_t>(t) * half_d;
        const float* const oo = scratch.out_odd + static_cast<std::size_t>(t) * half_d;
        for (int j = 0; j < half_d; ++j) {
            dst[2 * j] = oe[j];
            dst[2 * j + 1] = oo[j];
        }
    }
}

}  // namespace

float eval_up_act_host(UpActMode mode, float gate, float up, float swiglu_limit, float act_clamp,
                       bool is_exl3) noexcept {
    if (mode == UpActMode::nongated_sqrelu_tanh) {
        const float x = is_exl3 ? gate : round_bf16_host(gate);
        if (x <= 0.0f) return 0.0f;
        const float t = act_clamp > 0.0f ? (act_clamp * std::tanh(x / act_clamp)) : x;
        const float r = t > 0.0f ? t : 0.0f;
        return std::isnan(gate) ? gate : (r * r);
    }
    const float g_bf = is_exl3 ? gate : round_bf16_host(gate);
    const float u_bf = is_exl3 ? up : round_bf16_host(up);
    if (mode == UpActMode::gated_interleaved_softcap ||
        mode == UpActMode::gated_split_softcap) {
        const float sig = 1.0f / (1.0f + std::exp(-g_bf));
        if (is_exl3) {
            constexpr float k_exl3_cap = 30.0f;
            return ((k_exl3_cap * std::tanh(g_bf / k_exl3_cap)) * sig) *
                   (k_exl3_cap * std::tanh(u_bf / k_exl3_cap));
        }
        return ((std::tanh(g_bf * 0.25f) * 4.0f) * sig) * (std::tanh(u_bf * 0.04f) * 25.0f);
    }
    const float g = swiglu_limit > 0.0f ? std::min(g_bf, swiglu_limit) : g_bf;
    const float u =
        swiglu_limit > 0.0f ? std::max(-swiglu_limit, std::min(u_bf, swiglu_limit)) : u_bf;
    const float sig = 1.0f / (1.0f + std::exp(-g));
    return (g * sig) * u;
}

void eval_up_act_row_scalar(UpActMode mode, const float* gate, const float* up, int count,
                            float swiglu_limit, float act_clamp, float* dst,
                            bool is_exl3) noexcept {
    if (mode == UpActMode::nongated_sqrelu_tanh) {
        for (int c = 0; c < count; ++c) {
            dst[c] = round_bf16_host(
                eval_up_act_host(mode, gate[c], 0.0f, swiglu_limit, act_clamp, is_exl3));
        }
    } else if (mode == UpActMode::gated_interleaved ||
               mode == UpActMode::gated_interleaved_softcap) {
        for (int c = 0; c < count; ++c) {
            dst[c] = round_bf16_host(eval_up_act_host(mode, gate[2 * c], gate[2 * c + 1],
                                                      swiglu_limit, act_clamp, is_exl3));
        }
    } else {
        for (int c = 0; c < count; ++c) {
            dst[c] = round_bf16_host(
                eval_up_act_host(mode, gate[c], up[c], swiglu_limit, act_clamp, is_exl3));
        }
    }
}

void mxfp4_matvec_scalar_bf16(const uint8_t* w_base, int row_begin, int row_end, int cols,
                              const uint16_t* x_bf16, int nt, float* y_out,
                              int y_stride) noexcept {
    const int nblocks = cols / k_mxfp4_qk;
    const std::size_t row_bytes = static_cast<std::size_t>(nblocks) * k_mxfp4_block_bytes;
    for (int t0 = 0; t0 < nt; t0 += k_spill_tile_nt) {
        const int sub_nt = std::min(k_spill_tile_nt, nt - t0);
        for (int r = row_begin; r < row_end; ++r) {
            const uint8_t* w_row = w_base + static_cast<std::size_t>(r) * row_bytes;
            float acc[k_spill_tile_nt]{};
            for (int b = 0; b < nblocks; ++b) {
                const uint8_t* blk = w_row + static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
                const float sc = k_e8m0_lut[blk[0]];
                const uint8_t* qs = blk + 1;
                const int x_off = b * k_mxfp4_qk;
                for (int dt = 0; dt < sub_nt; ++dt) {
                    const uint16_t* xt =
                        x_bf16 + static_cast<std::size_t>(t0 + dt) * cols + x_off;
                    float dot = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t byte = qs[j];
                        dot += k_e2m1_f32[byte & 0x0Fu] * bf16_to_f32(xt[j]);
                        dot += k_e2m1_f32[byte >> 4] * bf16_to_f32(xt[j + 16]);
                    }
                    acc[dt] += dot * sc;
                }
            }
            const int local_r = r - row_begin;
            for (int dt = 0; dt < sub_nt; ++dt) {
                y_out[static_cast<std::size_t>(t0 + dt) * y_stride + local_r] = acc[dt];
            }
        }
    }
}

void mxfp4_matvec_scalar_f32(const uint8_t* w_base, int row_begin, int row_end, int cols,
                             const float* x_f32, int nt, float* y_out, int y_stride) noexcept {
    const int nblocks = cols / k_mxfp4_qk;
    const std::size_t row_bytes = static_cast<std::size_t>(nblocks) * k_mxfp4_block_bytes;
    for (int t0 = 0; t0 < nt; t0 += k_spill_tile_nt) {
        const int sub_nt = std::min(k_spill_tile_nt, nt - t0);
        for (int r = row_begin; r < row_end; ++r) {
            const uint8_t* w_row = w_base + static_cast<std::size_t>(r) * row_bytes;
            float acc[k_spill_tile_nt]{};
            for (int b = 0; b < nblocks; ++b) {
                const uint8_t* blk = w_row + static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
                const float sc = k_e8m0_lut[blk[0]];
                const uint8_t* qs = blk + 1;
                const int x_off = b * k_mxfp4_qk;
                for (int dt = 0; dt < sub_nt; ++dt) {
                    const float* xt = x_f32 + static_cast<std::size_t>(t0 + dt) * cols + x_off;
                    float dot = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t byte = qs[j];
                        dot += k_e2m1_f32[byte & 0x0Fu] * xt[j];
                        dot += k_e2m1_f32[byte >> 4] * xt[j + 16];
                    }
                    acc[dt] += dot * sc;
                }
            }
            const int local_r = r - row_begin;
            for (int dt = 0; dt < sub_nt; ++dt) {
                y_out[static_cast<std::size_t>(t0 + dt) * y_stride + local_r] = acc[dt];
            }
        }
    }
}

void fused_sqrelu_mxfp4_col_g32_scalar(const uint8_t* w1_e, const uint8_t* w2_e, int hidden,
                                       int g_begin, int g_end, float act_clamp,
                                       const uint16_t* x_bf16, int nt,
                                       const FusedColG32Scratch& scratch, float* out_f32,
                                       int out_stride) noexcept {
    fused_sqrelu_mxfp4_col_g32_scalar_impl(
        w2_e, hidden, g_begin, g_end, act_clamp, nt, scratch, out_f32, out_stride,
        [&](int r0, int r1, float* dst) noexcept {
            mxfp4_matvec_scalar_bf16(w1_e, r0, r1, hidden, x_bf16, nt, dst, k_mxfp4_qk);
        });
}

#if !defined(__x86_64__) && !defined(_M_X64)
void mxfp4_matvec_avx2(const uint8_t* w_base, int row_begin, int row_end, int cols,
                       const float* x_f32, int nt, float* y_out, int y_stride) noexcept {
    mxfp4_matvec_scalar_f32(w_base, row_begin, row_end, cols, x_f32, nt, y_out, y_stride);
}

void mxfp4_matvec_avx512_f32(const uint8_t* w_base, int row_begin, int row_end, int cols,
                             const float* x_f32, int nt, float* y_out, int y_stride) noexcept {
    mxfp4_matvec_scalar_f32(w_base, row_begin, row_end, cols, x_f32, nt, y_out, y_stride);
}

void mxfp4_matvec_avx512_bf16(const uint8_t* w_base, int row_begin, int row_end, int cols,
                              const uint16_t* x_bf16, int nt, float* y_out,
                              int y_stride) noexcept {
    mxfp4_matvec_scalar_bf16(w_base, row_begin, row_end, cols, x_bf16, nt, y_out, y_stride);
}

void eval_up_act_row_avx2(UpActMode mode, const float* gate, const float* up, int count,
                          float swiglu_limit, float act_clamp, float* dst) noexcept {
    eval_up_act_row_scalar(mode, gate, up, count, swiglu_limit, act_clamp, dst);
}

void fused_sqrelu_mxfp4_col_g32_avx2(const uint8_t* w1_e, const uint8_t* w2_e, int hidden,
                                     int g_begin, int g_end, float act_clamp, const float* x_f32,
                                     int nt, const FusedColG32Scratch& scratch, float* out_f32,
                                     int out_stride) noexcept {
    fused_sqrelu_mxfp4_col_g32_scalar_impl(
        w2_e, hidden, g_begin, g_end, act_clamp, nt, scratch, out_f32, out_stride,
        [&](int r0, int r1, float* dst) noexcept {
            mxfp4_matvec_scalar_f32(w1_e, r0, r1, hidden, x_f32, nt, dst, k_mxfp4_qk);
        });
}

void fused_sqrelu_mxfp4_col_g32_avx512_f32(const uint8_t* w1_e, const uint8_t* w2_e, int hidden,
                                           int g_begin, int g_end, float act_clamp,
                                           const float* x_f32, int nt,
                                           const FusedColG32Scratch& scratch, float* out_f32,
                                           int out_stride) noexcept {
    fused_sqrelu_mxfp4_col_g32_avx2(w1_e, w2_e, hidden, g_begin, g_end, act_clamp, x_f32, nt,
                                    scratch, out_f32, out_stride);
}

void fused_sqrelu_mxfp4_col_g32_avx512_bf16(const uint8_t* w1_e, const uint8_t* w2_e, int hidden,
                                            int g_begin, int g_end, float act_clamp,
                                            const uint16_t* x_bf16, int nt,
                                            const FusedColG32Scratch& scratch, float* out_f32,
                                            int out_stride) noexcept {
    fused_sqrelu_mxfp4_col_g32_scalar(w1_e, w2_e, hidden, g_begin, g_end, act_clamp, x_bf16, nt,
                                      scratch, out_f32, out_stride);
}
#endif

}  // namespace seppia::kernels::cpu::moe
