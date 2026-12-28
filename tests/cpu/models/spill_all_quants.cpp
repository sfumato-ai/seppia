#include "core/convert.h"
#include "core/os.h"
#include "kernels/common/iq_grids.h"
#include "models/common/spill/host.h"
#include "models/common/spill/quant.h"
#include "seppia/expert_types.h"
#include "seppia/weights.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::models;
using namespace seppia::models::detail::quant;
using namespace seppia::kernels::iq_tables;
using Fmt = weights::QuantFormat;

static_assert(weights::k_expert_format_count == 29);

constexpr std::array<Fmt, 29> k_all_formats = {
    Fmt::nvfp4, Fmt::mxfp8, Fmt::bf16, Fmt::fp8, Fmt::fp8_block, Fmt::int8,
    Fmt::q4_0, Fmt::q5_0, Fmt::q8_0, Fmt::q2_k, Fmt::q3_k, Fmt::q4_k, Fmt::q5_k, Fmt::q6_k,
    Fmt::iq4_nl, Fmt::iq4_xs, Fmt::mxfp4, Fmt::exl3, Fmt::q4_1, Fmt::q5_1, Fmt::q2_0,
    Fmt::iq1_s, Fmt::iq1_m, Fmt::iq2_xxs, Fmt::iq2_xs, Fmt::iq2_s, Fmt::iq3_xxs, Fmt::iq3_s,
    Fmt::mxfp8_block32,
};

struct SplitMix64 {
    uint64_t s = 0xCAFEBABE12345678ULL;
    uint64_t next() noexcept {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    uint8_t byte() noexcept { return static_cast<uint8_t>(next() & 0xFFu); }
    float uniform(float lo, float hi) noexcept {
        const double u = static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

inline uint16_t rd_u16(const uint8_t* p) noexcept {
    uint16_t v = 0;
    std::memcpy(&v, p, 2);
    return v;
}

inline uint32_t rd_u32(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}

inline void wr_u16(uint8_t* p, uint16_t v) noexcept { std::memcpy(p, &v, 2); }

double rel_l2_f64(std::span<const float> got, std::span<const double> ref) noexcept {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

double rel_l2_f32(std::span<const float> got, std::span<const float> ref) noexcept {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

void ref_fwht128_f64(double* x) noexcept {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const double a = x[i + j];
                const double b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) x[i] *= inv;
}

void ref_decode_exl3_tile_f64(const uint32_t* tile, int bits, double out_16x16[16][16]) noexcept {
    const int total_bits = 256 * bits;
    auto get_bit_be = [&](int pos) -> uint32_t {
        const int m = ((pos % total_bits) + total_bits) % total_bits;
        return (tile[m >> 5] >> (31 - (m & 31))) & 1u;
    };
    for (int lane = 0; lane < 32; ++lane) {
        const int r_lo = 2 * (lane & 3);
        const int c0 = lane >> 2;
        for (int j = 0; j < 8; ++j) {
            const int idx = lane * 8 + j;
            const int end = (idx + 1) * bits - 1;
            uint32_t st = 0u;
            for (int b = 0; b < 16; ++b) st = (st << 1) | get_bit_be(end - 15 + b);
            const uint32_t x = ((st * weights::k_exl3_mcg_mult) & 0x8FFF8FFFu) ^ 0x3B603B60u;
            const float lo = f16_to_f32(static_cast<uint16_t>(x & 0xFFFFu));
            const float hi = f16_to_f32(static_cast<uint16_t>(x >> 16));
            const int r = r_lo + (j & 1) + 8 * ((j >> 1) & 1);
            const int c = c0 + 8 * (j >> 2);
            out_16x16[r][c] = static_cast<double>(f16_to_f32(f32_to_f16(lo + hi)));
        }
    }
}

struct WeightFixture {
    Fmt format = Fmt::q4_0;
    int rows = 0;
    int cols = 0;
    uint8_t exl3_bits = 0;
    float factor = 1.0f;
    std::vector<uint8_t> data;
    std::vector<uint8_t> scale_u8;
    std::vector<float> scale_f32;
    std::vector<uint16_t> suh;
    std::vector<uint16_t> svh;
    bool null_scale = false;

    const void* scale_ptr() const noexcept {
        if (null_scale) return nullptr;
        if (!scale_f32.empty()) return scale_f32.data();
        if (!scale_u8.empty()) return scale_u8.data();
        if (!suh.empty()) return suh.data();
        return nullptr;
    }
};

uint8_t random_finite_e4m3(SplitMix64& rng) noexcept {
    while (true) {
        const uint8_t b = rng.byte();
        if ((b & 0x7Fu) != 0x7Fu) return b;
    }
}

uint16_t random_small_f16(SplitMix64& rng, float lo = 0.02f, float hi = 0.35f) noexcept {
    const float v = rng.uniform(lo, hi);
    return f32_to_f16((rng.next() & 1u) ? v : -v);
}

WeightFixture make_fixture(Fmt fmt, int rows, int cols, SplitMix64& rng, uint8_t exl3_bits = 4,
                           float factor = 1.0f) {
    WeightFixture wf{};
    wf.format = fmt;
    wf.rows = rows;
    wf.cols = cols;
    wf.exl3_bits = exl3_bits;
    wf.factor = factor;

    const auto fill_random_bytes = [&](std::vector<uint8_t>& buf) {
        for (uint8_t& b : buf) b = rng.byte();
    };
    const weights::FormatSpec spec = weights::format_spec(fmt);

    switch (fmt) {
        case Fmt::q4_0:
        case Fmt::iq4_nl:
        case Fmt::q2_0: {
            const int nb = cols / spec.qk;
            wf.data.resize(static_cast<std::size_t>(rows) * nb * spec.block_bytes);
            fill_random_bytes(wf.data);
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    wr_u16(wf.data.data() + (static_cast<std::size_t>(r) * nb + b) * spec.block_bytes,
                           random_small_f16(rng));
                }
            }
            break;
        }
        case Fmt::q4_1:
        case Fmt::q5_1: {
            const int nb = cols / 32;
            wf.data.resize(static_cast<std::size_t>(rows) * nb * spec.block_bytes);
            fill_random_bytes(wf.data);
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    uint8_t* p =
                        wf.data.data() + (static_cast<std::size_t>(r) * nb + b) * spec.block_bytes;
                    wr_u16(p, random_small_f16(rng, 0.02f, 0.25f));
                    wr_u16(p + 2, random_small_f16(rng, 0.01f, 0.2f));
                }
            }
            break;
        }
        case Fmt::q5_0:
        case Fmt::q8_0: {
            const int nb = cols / 32;
            wf.data.resize(static_cast<std::size_t>(rows) * nb * spec.block_bytes);
            fill_random_bytes(wf.data);
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    wr_u16(wf.data.data() + (static_cast<std::size_t>(r) * nb + b) * spec.block_bytes,
                           random_small_f16(rng, 0.01f, 0.12f));
                }
            }
            break;
        }
        case Fmt::q2_k: {
            const int nb = cols / 256;
            wf.data.resize(static_cast<std::size_t>(rows) * nb * 84u);
            fill_random_bytes(wf.data);
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    uint8_t* p = wf.data.data() + (static_cast<std::size_t>(r) * nb + b) * 84u;
                    wr_u16(p + 80, random_small_f16(rng, 0.02f, 0.2f));
                    wr_u16(p + 82, random_small_f16(rng, 0.01f, 0.15f));
                }
            }
            break;
        }
        case Fmt::q3_k: {
            const int nb = cols / 256;
            wf.data.resize(static_cast<std::size_t>(rows) * nb * 110u);
            fill_random_bytes(wf.data);
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    uint8_t* p = wf.data.data() + (static_cast<std::size_t>(r) * nb + b) * 110u;
                    wr_u16(p + 108, random_small_f16(rng, 0.01f, 0.15f));
                }
            }
            break;
        }
        case Fmt::q4_k:
        case Fmt::q5_k: {
            const int nb = cols / 256;
            wf.data.resize(static_cast<std::size_t>(rows) * nb * spec.block_bytes);
            fill_random_bytes(wf.data);
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    uint8_t* p =
                        wf.data.data() + (static_cast<std::size_t>(r) * nb + b) * spec.block_bytes;
                    wr_u16(p, random_small_f16(rng, 0.01f, 0.15f));
                    wr_u16(p + 2, random_small_f16(rng, 0.01f, 0.12f));
                }
            }
            break;
        }
        case Fmt::q6_k: {
            const int nb = cols / 256;
            wf.data.resize(static_cast<std::size_t>(rows) * nb * 210u);
            fill_random_bytes(wf.data);
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    uint8_t* p = wf.data.data() + (static_cast<std::size_t>(r) * nb + b) * 210u;
                    wr_u16(p + 208, random_small_f16(rng, 0.005f, 0.08f));
                }
            }
            break;
        }
        case Fmt::iq4_xs:
        case Fmt::iq3_s:
        case Fmt::iq3_xxs:
        case Fmt::iq2_s:
        case Fmt::iq2_xs:
        case Fmt::iq2_xxs:
        case Fmt::iq1_s: {
            const int nb = cols / 256;
            wf.data.resize(static_cast<std::size_t>(rows) * nb * spec.block_bytes);
            fill_random_bytes(wf.data);
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    wr_u16(wf.data.data() + (static_cast<std::size_t>(r) * nb + b) * spec.block_bytes,
                           random_small_f16(rng, 0.01f, 0.15f));
                }
            }
            break;
        }
        case Fmt::iq1_m: {
            const int nb = cols / 256;
            wf.data.resize(static_cast<std::size_t>(rows) * nb * 56u);
            fill_random_bytes(wf.data);
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    uint8_t* p = wf.data.data() + (static_cast<std::size_t>(r) * nb + b) * 56u;
                    const uint16_t d_bits = random_small_f16(rng, 0.02f, 0.2f);
                    for (int i = 0; i < 4; ++i) {
                        uint16_t sw = rd_u16(p + 48 + i * 2) & 0x0FFFu;
                        sw |= static_cast<uint16_t>(((d_bits >> (4 * i)) & 0x0Fu) << 12);
                        wr_u16(p + 48 + i * 2, sw);
                    }
                }
            }
            break;
        }
        case Fmt::int8: {
            wf.data.resize(static_cast<std::size_t>(rows) * cols);
            fill_random_bytes(wf.data);
            wf.scale_f32.resize(static_cast<std::size_t>(rows));
            for (float& s : wf.scale_f32) s = rng.uniform(0.01f, 0.25f);
            break;
        }
        case Fmt::bf16: {
            wf.data.resize(static_cast<std::size_t>(rows) * cols * 2u);
            for (std::size_t i = 0; i < static_cast<std::size_t>(rows) * cols; ++i) {
                wr_u16(wf.data.data() + i * 2u, f32_to_bf16(rng.uniform(-1.5f, 1.5f)));
            }
            break;
        }
        case Fmt::fp8: {
            wf.data.resize(static_cast<std::size_t>(rows) * cols);
            for (uint8_t& b : wf.data) b = random_finite_e4m3(rng);
            wf.scale_f32.resize(static_cast<std::size_t>(rows));
            for (float& s : wf.scale_f32) s = rng.uniform(0.05f, 0.5f);
            break;
        }
        case Fmt::fp8_block: {
            wf.data.resize(static_cast<std::size_t>(rows) * cols);
            for (uint8_t& b : wf.data) b = random_finite_e4m3(rng);
            wf.scale_f32.resize(static_cast<std::size_t>(rows / 128) * (cols / 128));
            for (float& s : wf.scale_f32) s = rng.uniform(0.05f, 0.5f);
            break;
        }
        case Fmt::mxfp8:
        case Fmt::mxfp8_block32: {
            wf.data.resize(static_cast<std::size_t>(rows) * cols);
            for (uint8_t& b : wf.data) b = random_finite_e4m3(rng);
            const int sc_rows = (fmt == Fmt::mxfp8_block32) ? (rows / 32) : rows;
            wf.scale_u8.resize(static_cast<std::size_t>(sc_rows) * (cols / 32));
            for (uint8_t& s : wf.scale_u8) s = static_cast<uint8_t>(122 + (rng.next() % 11u));
            break;
        }
        case Fmt::nvfp4: {
            wf.data.resize(static_cast<std::size_t>(rows) * (cols / 2));
            fill_random_bytes(wf.data);
            wf.scale_u8.resize(static_cast<std::size_t>(rows) * (cols / 16));
            for (uint8_t& s : wf.scale_u8) s = random_finite_e4m3(rng);
            break;
        }
        case Fmt::mxfp4: {
            const int nb = cols / 32;
            wf.data.resize(static_cast<std::size_t>(rows) * nb * 17u);
            fill_random_bytes(wf.data);
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    wf.data[(static_cast<std::size_t>(r) * nb + b) * 17u] =
                        static_cast<uint8_t>(122 + (rng.next() % 11u));
                }
            }
            break;
        }
        case Fmt::exl3: {
            const int nb = rows / 128;
            const int kt = cols / 16;
            const std::size_t words = static_cast<std::size_t>(nb) * kt * 8u * (8u * exl3_bits);
            wf.data.resize(words * sizeof(uint32_t));
            fill_random_bytes(wf.data);
            wf.suh.resize(static_cast<std::size_t>(cols));
            wf.svh.resize(static_cast<std::size_t>(rows));
            for (uint16_t& h : wf.suh) h = f32_to_f16((rng.next() & 1u) ? 1.0f : -1.0f);
            for (uint16_t& h : wf.svh) h = f32_to_f16(rng.uniform(-1.2f, 1.2f));
            break;
        }
        case Fmt::f32:
        case Fmt::f16:
        case Fmt::fp8_e5m2:
        case Fmt::mxfp6_e3m2:
        case Fmt::mxfp6_e2m3:
        case Fmt::int4:
        case Fmt::aqlm:
        case Fmt::tq1_0:
        case Fmt::tq2_0:
        case Fmt::q8_1:
        case Fmt::q8_k:
            break;
    }
    return wf;
}

std::vector<double> oracle_dequant_f64(const WeightFixture& wf) {
    const int rows = wf.rows;
    const int cols = wf.cols;
    std::vector<double> out(static_cast<std::size_t>(rows) * cols, 0.0);
    const weights::FormatSpec spec = weights::format_spec(wf.format);

    switch (wf.format) {
        case Fmt::q4_0: {
            const int nb = cols / 32;
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* p = wf.data.data() + (static_cast<std::size_t>(r) * nb + b) * 18u;
                    const double d = static_cast<double>(f16_to_f32(rd_u16(p)));
                    for (int j = 0; j < 16; ++j) {
                        out[static_cast<std::size_t>(r) * cols + b * 32 + j] =
                            (static_cast<int>(p[2 + j] & 0x0Fu) - 8) * d;
                        out[static_cast<std::size_t>(r) * cols + b * 32 + 16 + j] =
                            (static_cast<int>(p[2 + j] >> 4) - 8) * d;
                    }
                }
            }
            break;
        }
        case Fmt::q4_1: {
            const int nb = cols / 32;
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* p = wf.data.data() + (static_cast<std::size_t>(r) * nb + b) * 20u;
                    const double d = static_cast<double>(f16_to_f32(rd_u16(p)));
                    const double m = static_cast<double>(f16_to_f32(rd_u16(p + 2)));
                    for (int j = 0; j < 16; ++j) {
                        out[static_cast<std::size_t>(r) * cols + b * 32 + j] =
                            static_cast<double>(p[4 + j] & 0x0Fu) * d + m;
                        out[static_cast<std::size_t>(r) * cols + b * 32 + 16 + j] =
                            static_cast<double>(p[4 + j] >> 4) * d + m;
                    }
                }
            }
            break;
        }
        case Fmt::q5_0: {
            const int nb = cols / 32;
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* p = wf.data.data() + (static_cast<std::size_t>(r) * nb + b) * 22u;
                    const double d = static_cast<double>(f16_to_f32(rd_u16(p)));
                    const uint32_t qh = rd_u32(p + 2);
                    for (int j = 0; j < 16; ++j) {
                        const int v0 = static_cast<int>((p[6 + j] & 0x0Fu) | (((qh >> j) & 1u) << 4)) - 16;
                        const int v1 =
                            static_cast<int>((p[6 + j] >> 4) | (((qh >> (j + 16)) & 1u) << 4)) - 16;
                        out[static_cast<std::size_t>(r) * cols + b * 32 + j] = v0 * d;
                        out[static_cast<std::size_t>(r) * cols + b * 32 + 16 + j] = v1 * d;
                    }
                }
            }
            break;
        }
        case Fmt::q5_1: {
            const int nb = cols / 32;
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* p = wf.data.data() + (static_cast<std::size_t>(r) * nb + b) * 24u;
                    const double d = static_cast<double>(f16_to_f32(rd_u16(p)));
                    const double m = static_cast<double>(f16_to_f32(rd_u16(p + 2)));
                    const uint32_t qh = rd_u32(p + 4);
                    for (int j = 0; j < 16; ++j) {
                        const int v0 = static_cast<int>((p[8 + j] & 0x0Fu) | (((qh >> j) & 1u) << 4));
                        const int v1 =
                            static_cast<int>((p[8 + j] >> 4) | (((qh >> (j + 16)) & 1u) << 4));
                        out[static_cast<std::size_t>(r) * cols + b * 32 + j] = v0 * d + m;
                        out[static_cast<std::size_t>(r) * cols + b * 32 + 16 + j] = v1 * d + m;
                    }
                }
            }
            break;
        }
        case Fmt::q8_0: {
            const int nb = cols / 32;
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* p = wf.data.data() + (static_cast<std::size_t>(r) * nb + b) * 34u;
                    const double d = static_cast<double>(f16_to_f32(rd_u16(p)));
                    const auto* qs = reinterpret_cast<const int8_t*>(p + 2);
                    for (int j = 0; j < 32; ++j) {
                        out[static_cast<std::size_t>(r) * cols + b * 32 + j] =
                            static_cast<double>(qs[j]) * d;
                    }
                }
            }
            break;
        }
        case Fmt::iq4_nl: {
            const int nb = cols / 32;
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* p = wf.data.data() + (static_cast<std::size_t>(r) * nb + b) * 18u;
                    const double d = static_cast<double>(f16_to_f32(rd_u16(p)));
                    for (int j = 0; j < 16; ++j) {
                        out[static_cast<std::size_t>(r) * cols + b * 32 + j] =
                            static_cast<double>(k_iq4nl_values[p[2 + j] & 0x0Fu]) * d;
                        out[static_cast<std::size_t>(r) * cols + b * 32 + 16 + j] =
                            static_cast<double>(k_iq4nl_values[p[2 + j] >> 4]) * d;
                    }
                }
            }
            break;
        }
        case Fmt::q2_0: {
            const int nb = cols / 64;
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* p = wf.data.data() + (static_cast<std::size_t>(r) * nb + b) * 18u;
                    const double d = static_cast<double>(f16_to_f32(rd_u16(p)));
                    for (int j = 0; j < 64; ++j) {
                        const int q = static_cast<int>((p[2 + (j >> 2)] >> ((j & 3) * 2)) & 3u);
                        out[static_cast<std::size_t>(r) * cols + b * 64 + j] = (q - 1) * d;
                    }
                }
            }
            break;
        }
        case Fmt::q2_k: {
            const int nb = cols / 256;
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* p = wf.data.data() + (static_cast<std::size_t>(r) * nb + b) * 84u;
                    const double d = static_cast<double>(f16_to_f32(rd_u16(p + 80)));
                    const double dmin = static_cast<double>(f16_to_f32(rd_u16(p + 82)));
                    double* dst = out.data() + static_cast<std::size_t>(r) * cols + b * 256;
                    int is = 0;
                    for (int n = 0; n < 2; ++n) {
                        const uint8_t* q = p + 16 + n * 32;
                        for (int j = 0; j < 4; ++j) {
                            const int sh = 2 * j;
                            for (int h = 0; h < 2; ++h) {
                                const uint8_t sc = p[is++];
                                const double dl = d * static_cast<double>(sc & 0x0Fu);
                                const double ml = dmin * static_cast<double>(sc >> 4);
                                for (int l = 0; l < 16; ++l) {
                                    *dst++ = dl * static_cast<double>((q[h * 16 + l] >> sh) & 3u) - ml;
                                }
                            }
                        }
                    }
                }
            }
            break;
        }
        case Fmt::q3_k: {
            const int nb = cols / 256;
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* p = wf.data.data() + (static_cast<std::size_t>(r) * nb + b) * 110u;
                    const double d = static_cast<double>(f16_to_f32(rd_u16(p + 108)));
                    double* dst = out.data() + static_cast<std::size_t>(r) * cols + b * 256;
                    int is = 0;
                    uint8_t m = 1u;
                    for (int n = 0; n < 2; ++n) {
                        const uint8_t* q = p + 32 + n * 32;
                        for (int j = 0; j < 4; ++j) {
                            const int sh = 2 * j;
                            for (int h = 0; h < 2; ++h) {
                                const double dl = d * static_cast<double>(q3_k_scale_at(p + 96, is++));
                                for (int l = 0; l < 16; ++l) {
                                    const int idx = h * 16 + l;
                                    const int v = static_cast<int>((q[idx] >> sh) & 3u) -
                                                  ((p[idx] & m) ? 0 : 4);
                                    *dst++ = dl * static_cast<double>(v);
                                }
                            }
                            m = static_cast<uint8_t>(m << 1);
                        }
                    }
                }
            }
            break;
        }
        case Fmt::q4_k:
        case Fmt::q5_k: {
            const bool is_q5 = (wf.format == Fmt::q5_k);
            const int nb = cols / 256;
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* p =
                        wf.data.data() + (static_cast<std::size_t>(r) * nb + b) * spec.block_bytes;
                    const double d = static_cast<double>(f16_to_f32(rd_u16(p)));
                    const double dmin = static_cast<double>(f16_to_f32(rd_u16(p + 2)));
                    double* dst = out.data() + static_cast<std::size_t>(r) * cols + b * 256;
                    for (int sub = 0; sub < 8; ++sub) {
                        uint8_t sc = 0, mn = 0;
                        decode_k4_scale_min(sub, p + 4, sc, mn);
                        const double dl = d * static_cast<double>(sc);
                        const double ml = dmin * static_cast<double>(mn);
                        const uint8_t* ql = p + (is_q5 ? 48 : 16) + (sub >> 1) * 32;
                        const int sh = (sub & 1) ? 4 : 0;
                        for (int l = 0; l < 32; ++l) {
                            int q = static_cast<int>((ql[l] >> sh) & 0x0Fu);
                            if (is_q5 && (((p[16 + l] >> sub) & 1u) != 0u)) q += 16;
                            dst[sub * 32 + l] = dl * static_cast<double>(q) - ml;
                        }
                    }
                }
            }
            break;
        }
        case Fmt::q6_k: {
            const int nb = cols / 256;
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* p = wf.data.data() + (static_cast<std::size_t>(r) * nb + b) * 210u;
                    const auto* sc = reinterpret_cast<const int8_t*>(p + 192);
                    const double d = static_cast<double>(f16_to_f32(rd_u16(p + 208)));
                    double* dst = out.data() + static_cast<std::size_t>(r) * cols + b * 256;
                    for (int sub = 0; sub < 8; ++sub) {
                        const int half = sub >> 2;
                        const int qi = sub & 3;
                        const uint8_t* ql = p + half * 64 + ((qi & 1) ? 32 : 0);
                        const uint8_t* qh = p + 128 + half * 32;
                        const int lsh = (qi >= 2) ? 4 : 0;
                        const int hsh = qi * 2;
                        for (int l = 0; l < 32; ++l) {
                            const int q = static_cast<int>(((ql[l] >> lsh) & 0x0Fu) |
                                                           (((qh[l] >> hsh) & 3u) << 4)) -
                                          32;
                            dst[sub * 32 + l] = d * static_cast<double>(sc[2 * sub + (l >= 16)]) * q;
                        }
                    }
                }
            }
            break;
        }
        case Fmt::iq4_xs: {
            const int nb = cols / 256;
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* p = wf.data.data() + (static_cast<std::size_t>(r) * nb + b) * 136u;
                    const double d = static_cast<double>(f16_to_f32(rd_u16(p)));
                    const uint16_t sh = rd_u16(p + 2);
                    double* dst = out.data() + static_cast<std::size_t>(r) * cols + b * 256;
                    for (int ib = 0; ib < 8; ++ib) {
                        const int ls = static_cast<int>(((p[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0Fu) |
                                                        (((sh >> (2 * ib)) & 3u) << 4));
                        const double dl = d * static_cast<double>(ls - 32);
                        const uint8_t* q = p + 8 + ib * 16;
                        for (int j = 0; j < 16; ++j) {
                            dst[ib * 32 + j] = dl * static_cast<double>(k_iq4nl_values[q[j] & 0x0Fu]);
                            dst[ib * 32 + 16 + j] = dl * static_cast<double>(k_iq4nl_values[q[j] >> 4]);
                        }
                    }
                }
            }
            break;
        }
        case Fmt::iq1_s: {
            const int nb = cols / 256;
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* p = wf.data.data() + (static_cast<std::size_t>(r) * nb + b) * 50u;
                    const double d = static_cast<double>(f16_to_f32(rd_u16(p)));
                    double* dst = out.data() + static_cast<std::size_t>(r) * cols + b * 256;
                    for (int ib = 0; ib < 8; ++ib) {
                        const uint16_t qh = rd_u16(p + 34 + ib * 2);
                        const double dl = d * static_cast<double>(2u * ((qh >> 12) & 7u) + 1u);
                        const double delta = (qh & 0x8000u) ? -0.125 : 0.125;
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t idx = static_cast<uint32_t>(p[2 + ib * 4 + l]) |
                                                 ((static_cast<uint32_t>(qh >> (3 * l)) & 7u) << 8);
                            const uint32_t g = k_iq1s_grid[idx];
                            for (int i = 0; i < 4; ++i) {
                                const uint32_t gb = (g >> (8 * i)) & 0xFFu;
                                dst[ib * 32 + l * 8 + i] =
                                    dl * (static_cast<double>(gb & 0x0Fu) - 1.0 + delta);
                                dst[ib * 32 + l * 8 + 4 + i] =
                                    dl * (static_cast<double>(gb >> 4) - 1.0 + delta);
                            }
                        }
                    }
                }
            }
            break;
        }
        case Fmt::iq1_m: {
            const int nb = cols / 256;
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* p = wf.data.data() + (static_cast<std::size_t>(r) * nb + b) * 56u;
                    const uint16_t s0 = rd_u16(p + 48);
                    const uint16_t s1 = rd_u16(p + 50);
                    const uint16_t s2 = rd_u16(p + 52);
                    const uint16_t s3 = rd_u16(p + 54);
                    const uint16_t d_bits = static_cast<uint16_t>(
                        (s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
                    const double d = static_cast<double>(f16_to_f32(d_bits));
                    double* dst = out.data() + static_cast<std::size_t>(r) * cols + b * 256;
                    for (int ib = 0; ib < 8; ++ib) {
                        const uint16_t sc_w = (ib < 2) ? s0 : (ib < 4) ? s1 : (ib < 6) ? s2 : s3;
                        for (int l = 0; l < 4; ++l) {
                            const int sc_sh = 6 * (ib & 1) + (l >= 2 ? 3 : 0);
                            const double dl = d * static_cast<double>(2u * ((sc_w >> sc_sh) & 7u) + 1u);
                            const uint8_t qhb = p[32 + 2 * ib + (l >> 1)];
                            const uint32_t qhl = (l & 1) ? static_cast<uint32_t>(qhb >> 4)
                                                         : static_cast<uint32_t>(qhb & 0x0Fu);
                            const uint32_t idx =
                                static_cast<uint32_t>(p[ib * 4 + l]) | ((qhl & 7u) << 8);
                            const double delta = (qhl & 8u) ? -0.125 : 0.125;
                            const uint32_t g = k_iq1s_grid[idx];
                            for (int i = 0; i < 4; ++i) {
                                const uint32_t gb = (g >> (8 * i)) & 0xFFu;
                                dst[ib * 32 + l * 8 + i] =
                                    dl * (static_cast<double>(gb & 0x0Fu) - 1.0 + delta);
                                dst[ib * 32 + l * 8 + 4 + i] =
                                    dl * (static_cast<double>(gb >> 4) - 1.0 + delta);
                            }
                        }
                    }
                }
            }
            break;
        }
        case Fmt::iq2_xxs: {
            const int nb = cols / 256;
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* p = wf.data.data() + (static_cast<std::size_t>(r) * nb + b) * 66u;
                    const double d = static_cast<double>(f16_to_f32(rd_u16(p)));
                    double* dst = out.data() + static_cast<std::size_t>(r) * cols + b * 256;
                    for (int ib = 0; ib < 8; ++ib) {
                        const uint32_t a0 = rd_u32(p + 2 + ib * 8);
                        const uint32_t a1 = rd_u32(p + 6 + ib * 8);
                        const double db = d * (0.5 + static_cast<double>(a1 >> 28)) * 0.25;
                        for (int l = 0; l < 4; ++l) {
                            const uint64_t g64 = k_iq2xxs_grid[(a0 >> (8 * l)) & 0xFFu];
                            const uint8_t s = k_ksigns_iq2xs[(a1 >> (7 * l)) & 0x7Fu];
                            for (int k = 0; k < 8; ++k) {
                                const double w = static_cast<double>((g64 >> (8 * k)) & 0xFFu);
                                dst[ib * 32 + l * 8 + k] =
                                    ((s & k_kmask_iq2xs[k]) ? -db : db) * w;
                            }
                        }
                    }
                }
            }
            break;
        }
        case Fmt::iq2_xs: {
            const int nb = cols / 256;
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* p = wf.data.data() + (static_cast<std::size_t>(r) * nb + b) * 74u;
                    const double d = static_cast<double>(f16_to_f32(rd_u16(p)));
                    double* dst = out.data() + static_cast<std::size_t>(r) * cols + b * 256;
                    for (int ib = 0; ib < 8; ++ib) {
                        const uint8_t sc_b = p[66 + ib];
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t ls = (l < 2) ? (sc_b & 0x0Fu) : (sc_b >> 4);
                            const double db = d * (0.5 + static_cast<double>(ls)) * 0.25;
                            const uint16_t q16 = rd_u16(p + 2 + (ib * 4 + l) * 2);
                            const uint64_t g64 = k_iq2xs_grid[q16 & 511u];
                            const uint8_t s = k_ksigns_iq2xs[q16 >> 9];
                            for (int k = 0; k < 8; ++k) {
                                const double w = static_cast<double>((g64 >> (8 * k)) & 0xFFu);
                                dst[ib * 32 + l * 8 + k] =
                                    ((s & k_kmask_iq2xs[k]) ? -db : db) * w;
                            }
                        }
                    }
                }
            }
            break;
        }
        case Fmt::iq2_s: {
            const int nb = cols / 256;
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* p = wf.data.data() + (static_cast<std::size_t>(r) * nb + b) * 82u;
                    const double d = static_cast<double>(f16_to_f32(rd_u16(p)));
                    double* dst = out.data() + static_cast<std::size_t>(r) * cols + b * 256;
                    for (int ib = 0; ib < 8; ++ib) {
                        const uint8_t sc_b = p[74 + ib];
                        const uint32_t qh = p[66 + ib];
                        for (int l = 0; l < 4; ++l) {
                            const uint32_t ls = (l < 2) ? (sc_b & 0x0Fu) : (sc_b >> 4);
                            const double db = d * (0.5 + static_cast<double>(ls)) * 0.25;
                            const uint32_t idx =
                                static_cast<uint32_t>(p[2 + ib * 4 + l]) | ((qh << (8 - 2 * l)) & 0x300u);
                            const uint64_t g64 = k_iq2s_grid[idx];
                            const uint8_t s = p[34 + ib * 4 + l];
                            for (int k = 0; k < 8; ++k) {
                                const double w = static_cast<double>((g64 >> (8 * k)) & 0xFFu);
                                dst[ib * 32 + l * 8 + k] =
                                    ((s & k_kmask_iq2xs[k]) ? -db : db) * w;
                            }
                        }
                    }
                }
            }
            break;
        }
        case Fmt::iq3_xxs: {
            const int nb = cols / 256;
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* p = wf.data.data() + (static_cast<std::size_t>(r) * nb + b) * 98u;
                    const double d = static_cast<double>(f16_to_f32(rd_u16(p)));
                    double* dst = out.data() + static_cast<std::size_t>(r) * cols + b * 256;
                    for (int ib = 0; ib < 8; ++ib) {
                        const uint32_t a = rd_u32(p + 66 + ib * 4);
                        const double db = d * (0.5 + static_cast<double>(a >> 28)) * 0.5;
                        for (int l = 0; l < 4; ++l) {
                            const uint16_t q2 = rd_u16(p + 2 + (ib * 4 + l) * 2);
                            const uint64_t g64 = static_cast<uint64_t>(k_iq3xxs_grid[q2 & 0xFFu]) |
                                                 (static_cast<uint64_t>(k_iq3xxs_grid[q2 >> 8]) << 32);
                            const uint8_t s = k_ksigns_iq2xs[(a >> (7 * l)) & 0x7Fu];
                            for (int k = 0; k < 8; ++k) {
                                const double w = static_cast<double>((g64 >> (8 * k)) & 0xFFu);
                                dst[ib * 32 + l * 8 + k] =
                                    ((s & k_kmask_iq2xs[k]) ? -db : db) * w;
                            }
                        }
                    }
                }
            }
            break;
        }
        case Fmt::iq3_s: {
            const int nb = cols / 256;
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* p = wf.data.data() + (static_cast<std::size_t>(r) * nb + b) * 110u;
                    const double d = static_cast<double>(f16_to_f32(rd_u16(p)));
                    double* dst = out.data() + static_cast<std::size_t>(r) * cols + b * 256;
                    for (int ib = 0; ib < 8; ++ib) {
                        const uint8_t sc_b = p[106 + (ib >> 1)];
                        const uint32_t ls = (ib & 1) ? (sc_b >> 4) : (sc_b & 0x0Fu);
                        const double db = d * static_cast<double>(1u + 2u * ls);
                        const uint32_t qh = p[66 + ib];
                        for (int l = 0; l < 4; ++l) {
                            const uint16_t q2 = rd_u16(p + 2 + (ib * 4 + l) * 2);
                            const uint32_t i0 = (q2 & 0xFFu) | ((qh << (8 - 2 * l)) & 0x100u);
                            const uint32_t i1 = (q2 >> 8) | ((qh << (7 - 2 * l)) & 0x100u);
                            const uint64_t g64 = static_cast<uint64_t>(k_iq3s_grid[i0]) |
                                                 (static_cast<uint64_t>(k_iq3s_grid[i1]) << 32);
                            const uint8_t s = p[74 + ib * 4 + l];
                            for (int k = 0; k < 8; ++k) {
                                const double w = static_cast<double>((g64 >> (8 * k)) & 0xFFu);
                                dst[ib * 32 + l * 8 + k] =
                                    ((s & k_kmask_iq2xs[k]) ? -db : db) * w;
                            }
                        }
                    }
                }
            }
            break;
        }
        case Fmt::int8: {
            const auto* w = reinterpret_cast<const int8_t*>(wf.data.data());
            for (int r = 0; r < rows; ++r) {
                const double sc = wf.null_scale ? 1.0 : static_cast<double>(wf.scale_f32[r]);
                for (int c = 0; c < cols; ++c) {
                    out[static_cast<std::size_t>(r) * cols + c] =
                        static_cast<double>(w[static_cast<std::size_t>(r) * cols + c]) * sc;
                }
            }
            break;
        }
        case Fmt::bf16: {
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < cols; ++c) {
                    const std::size_t idx = static_cast<std::size_t>(r) * cols + c;
                    out[idx] = static_cast<double>(bf16_to_f32(rd_u16(wf.data.data() + idx * 2u)));
                }
            }
            break;
        }
        case Fmt::fp8: {
            for (int r = 0; r < rows; ++r) {
                const double sc = wf.null_scale ? 1.0 : static_cast<double>(wf.scale_f32[r]);
                for (int c = 0; c < cols; ++c) {
                    const std::size_t idx = static_cast<std::size_t>(r) * cols + c;
                    out[idx] = static_cast<double>(fp8_e4m3_to_f32(wf.data[idx])) * sc;
                }
            }
            break;
        }
        case Fmt::fp8_block: {
            const int cblks = cols / 128;
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < cols; ++c) {
                    const std::size_t idx = static_cast<std::size_t>(r) * cols + c;
                    const double sc =
                        static_cast<double>(wf.scale_f32[static_cast<std::size_t>(r / 128) * cblks +
                                                         (c / 128)]);
                    out[idx] = static_cast<double>(fp8_e4m3_to_f32(wf.data[idx])) * sc;
                }
            }
            break;
        }
        case Fmt::mxfp8:
        case Fmt::mxfp8_block32: {
            const int nb = cols / 32;
            for (int r = 0; r < rows; ++r) {
                const int sc_r = (wf.format == Fmt::mxfp8_block32) ? (r / 32) : r;
                for (int c = 0; c < cols; ++c) {
                    const std::size_t idx = static_cast<std::size_t>(r) * cols + c;
                    const double sc = static_cast<double>(
                        ue8m0_to_f32(wf.scale_u8[static_cast<std::size_t>(sc_r) * nb + (c / 32)]));
                    out[idx] = static_cast<double>(fp8_e4m3_to_f32(wf.data[idx])) * sc;
                }
            }
            break;
        }
        case Fmt::nvfp4: {
            const int nb = cols / 16;
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    const double sc = static_cast<double>(
                        fp8_e4m3_to_f32(wf.scale_u8[static_cast<std::size_t>(r) * nb + b]));
                    const uint8_t* q =
                        wf.data.data() + (static_cast<std::size_t>(r) * nb + b) * 8u;
                    for (int i = 0; i < 8; ++i) {
                        out[static_cast<std::size_t>(r) * cols + b * 16 + 2 * i] =
                            static_cast<double>(e2m1_nibble_to_f32(q[i] & 0x0Fu)) * sc;
                        out[static_cast<std::size_t>(r) * cols + b * 16 + 2 * i + 1] =
                            static_cast<double>(e2m1_nibble_to_f32(q[i] >> 4)) * sc;
                    }
                }
            }
            break;
        }
        case Fmt::mxfp4: {
            const int nb = cols / 32;
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* p = wf.data.data() + (static_cast<std::size_t>(r) * nb + b) * 17u;
                    const double sc = static_cast<double>(ue8m0_to_f32(p[0]));
                    for (int j = 0; j < 16; ++j) {
                        out[static_cast<std::size_t>(r) * cols + b * 32 + j] =
                            static_cast<double>(e2m1_nibble_to_f32(p[1 + j] & 0x0Fu)) * sc;
                        out[static_cast<std::size_t>(r) * cols + b * 32 + 16 + j] =
                            static_cast<double>(e2m1_nibble_to_f32(p[1 + j] >> 4)) * sc;
                    }
                }
            }
            break;
        }
        case Fmt::exl3: {
            const int nb = rows / 128;
            const int kt = cols / 16;
            const int tw = 8 * wf.exl3_bits;
            const auto* w_u32 = reinterpret_cast<const uint32_t*>(wf.data.data());
            std::vector<double> w_kn(static_cast<std::size_t>(cols) * rows, 0.0);
            double t16[16][16];
            for (int b = 0; b < nb; ++b) {
                for (int k = 0; k < kt; ++k) {
                    for (int wn = 0; wn < 8; ++wn) {
                        const std::size_t off =
                            ((static_cast<std::size_t>(b) * kt + k) * 8u + wn) * tw;
                        ref_decode_exl3_tile_f64(w_u32 + off, wf.exl3_bits, t16);
                        for (int r = 0; r < 16; ++r) {
                            for (int c = 0; c < 16; ++c) {
                                w_kn[static_cast<std::size_t>(k * 16 + r) * rows +
                                     (b * 128 + wn * 16 + c)] = t16[r][c];
                            }
                        }
                    }
                }
            }
            for (int r = 0; r < cols; ++r) {
                for (int n0 = 0; n0 < rows; n0 += 128) {
                    double* row = w_kn.data() + static_cast<std::size_t>(r) * rows + n0;
                    ref_fwht128_f64(row);
                    for (int j = 0; j < 128; ++j) {
                        row[j] *= static_cast<double>(f16_to_f32(wf.svh[n0 + j]));
                    }
                }
            }
            std::vector<double> col_tmp(128);
            for (int c = 0; c < rows; ++c) {
                for (int k0 = 0; k0 < cols; k0 += 128) {
                    for (int j = 0; j < 128; ++j) {
                        col_tmp[j] = w_kn[static_cast<std::size_t>(k0 + j) * rows + c];
                    }
                    ref_fwht128_f64(col_tmp.data());
                    for (int j = 0; j < 128; ++j) {
                        out[static_cast<std::size_t>(c) * cols + k0 + j] =
                            col_tmp[j] * static_cast<double>(f16_to_f32(wf.suh[k0 + j]));
                    }
                }
            }
            break;
        }
        case Fmt::f32:
        case Fmt::f16:
        case Fmt::fp8_e5m2:
        case Fmt::mxfp6_e3m2:
        case Fmt::mxfp6_e2m3:
        case Fmt::int4:
        case Fmt::aqlm:
        case Fmt::tq1_0:
        case Fmt::tq2_0:
        case Fmt::q8_1:
        case Fmt::q8_k:
            break;
    }
    if (wf.factor != 1.0f) {
        const double f = static_cast<double>(wf.factor);
        for (double& v : out) v *= f;
    }
    return out;
}

std::vector<double> oracle_matvec_f64(const std::vector<double>& w_f64, int rows, int cols,
                                      const std::vector<double>& x_f64, int nt) {
    std::vector<double> y(static_cast<std::size_t>(nt) * rows, 0.0);
    for (int t = 0; t < nt; ++t) {
        for (int r = 0; r < rows; ++r) {
            double acc = 0.0;
            for (int c = 0; c < cols; ++c) {
                acc += w_f64[static_cast<std::size_t>(r) * cols + c] *
                       x_f64[static_cast<std::size_t>(t) * cols + c];
            }
            y[static_cast<std::size_t>(t) * rows + r] = acc;
        }
    }
    return y;
}

std::vector<double> dequant_q8_0_to_f64(const std::vector<BlockQ8_0>& q8, int nt, int cols) {
    const int nb = (cols + 31) / 32;
    std::vector<double> out(static_cast<std::size_t>(nt) * cols, 0.0);
    for (int t = 0; t < nt; ++t) {
        for (int b = 0; b < nb; ++b) {
            const BlockQ8_0& blk = q8[static_cast<std::size_t>(t) * nb + b];
            const int len = std::min(32, cols - b * 32);
            for (int j = 0; j < len; ++j) {
                out[static_cast<std::size_t>(t) * cols + b * 32 + j] =
                    static_cast<double>(blk.d) * static_cast<double>(blk.qs[j]);
            }
        }
    }
    return out;
}

std::vector<double> dequant_q8_k_to_f64(const std::vector<BlockQ8_K>& q8, int nt, int cols) {
    const int nb = cols / 256;
    std::vector<double> out(static_cast<std::size_t>(nt) * cols, 0.0);
    for (int t = 0; t < nt; ++t) {
        for (int b = 0; b < nb; ++b) {
            const BlockQ8_K& blk = q8[static_cast<std::size_t>(t) * nb + b];
            for (int j = 0; j < 256; ++j) {
                out[static_cast<std::size_t>(t) * cols + b * 256 + j] =
                    static_cast<double>(blk.d) * static_cast<double>(blk.qs[j]);
            }
        }
    }
    return out;
}

enum class TestIsa : uint8_t {
    scalar = 0,
    avx2 = 1,
    avx2_vnni = 2,
    avx512_vnni = 3,
    avx512_bf16 = 4,
};

const char* isa_name(TestIsa isa) noexcept {
    switch (isa) {
        case TestIsa::scalar:      return "scalar";
        case TestIsa::avx2:        return "avx2";
        case TestIsa::avx2_vnni:   return "avx2_vnni";
        case TestIsa::avx512_vnni: return "avx512_vnni";
        case TestIsa::avx512_bf16: return "avx512_bf16";
    }
    return "?";
}

std::vector<TestIsa> supported_host_isas() {
    std::vector<TestIsa> isas{TestIsa::scalar};
#if defined(__x86_64__) || defined(_M_X64)
    const os::CpuFeatures f = os::probe_cpu_features();
    if (f.has_avx2 && f.has_fma && f.has_f16c) {
        isas.push_back(TestIsa::avx2);
        if (f.has_avx_vnni) isas.push_back(TestIsa::avx2_vnni);
    }
    if (f.has_avx512f && f.has_avx512bw && f.has_avx512vl && f.has_avx512dq &&
        f.has_avx512_vnni && f.has_fma && f.has_f16c) {
        isas.push_back(TestIsa::avx512_vnni);
        if (f.has_avx512_bf16 && f.has_avx512_vbmi) {
            isas.push_back(TestIsa::avx512_bf16);
        }
    }
#endif
    return isas;
}

struct PreparedAct {
    std::vector<float> f32;
    std::vector<uint16_t> bf16;
    std::vector<BlockQ8_0> q8_0;
    std::vector<BlockQ8_K> q8_k;
    ActivationView view{};
};

PreparedAct prepare_act(Fmt fmt, TestIsa isa, const std::vector<float>& x_f32, int nt, int cols,
                        const uint16_t* exl3_suh) {
    PreparedAct p{};
    const bool use_bf16 = (isa == TestIsa::avx512_bf16);
    const weights::ActMode kind = act_kind_for(fmt, use_bf16);
    p.view.kind = kind;
    if (kind == weights::ActMode::f32) {
        p.f32 = x_f32;
        p.view.f32 = p.f32.data();
        p.view.row_stride_elems = cols;
    } else if (kind == weights::ActMode::a16) {
        p.bf16.resize(static_cast<std::size_t>(nt) * cols);
        for (int t = 0; t < nt; ++t) {
            convert_row_bf16(x_f32.data() + static_cast<std::size_t>(t) * cols, cols,
                             p.bf16.data() + static_cast<std::size_t>(t) * cols);
        }
        p.view.bf16 = p.bf16.data();
        p.view.f32 = x_f32.data();
        p.view.row_stride_elems = cols;
    } else if (kind == weights::ActMode::q8_0) {
        const int nb = (cols + 31) / 32;
        p.q8_0.resize(static_cast<std::size_t>(nt) * nb);
        for (int t = 0; t < nt; ++t) {
            const float* src = x_f32.data() + static_cast<std::size_t>(t) * cols;
            BlockQ8_0* dst = p.q8_0.data() + static_cast<std::size_t>(t) * nb;
            if (isa == TestIsa::scalar) {
                quantize_row_q8_0_scalar(src, cols, dst);
            }
#if defined(__x86_64__) || defined(_M_X64)
            else if (isa == TestIsa::avx2 || isa == TestIsa::avx2_vnni) {
                quantize_row_q8_0_avx2(src, cols, dst);
            } else {
                quantize_row_q8_0_avx512(src, cols, dst);
            }
#endif
        }
        p.view.q8_0 = p.q8_0.data();
        p.view.row_stride_elems = nb;
    } else if (kind == weights::ActMode::q8_k) {
        const int nb = cols / 256;
        p.q8_k.resize(static_cast<std::size_t>(nt) * nb);
        for (int t = 0; t < nt; ++t) {
            const float* src = x_f32.data() + static_cast<std::size_t>(t) * cols;
            BlockQ8_K* dst = p.q8_k.data() + static_cast<std::size_t>(t) * nb;
            if (isa == TestIsa::scalar) {
                quantize_row_q8_k_scalar(src, cols, dst);
            }
#if defined(__x86_64__) || defined(_M_X64)
            else if (isa == TestIsa::avx2 || isa == TestIsa::avx2_vnni) {
                quantize_row_q8_k_avx2(src, cols, dst);
            } else {
                quantize_row_q8_k_avx512(src, cols, dst);
            }
#endif
        }
        p.view.q8_k = p.q8_k.data();
        p.view.row_stride_elems = nb;
    } else {
        p.f32.resize(static_cast<std::size_t>(nt) * cols);
        for (int t = 0; t < nt; ++t) {
            const float* src = x_f32.data() + static_cast<std::size_t>(t) * cols;
            float* dst = p.f32.data() + static_cast<std::size_t>(t) * cols;
            if (isa == TestIsa::scalar) {
                fwht128_row_scalar(src, exl3_suh, cols, dst);
            }
#if defined(__x86_64__) || defined(_M_X64)
            else if (isa == TestIsa::avx2 || isa == TestIsa::avx2_vnni) {
                fwht128_row_avx2(src, exl3_suh, cols, dst);
            } else {
                fwht128_row_avx512(src, exl3_suh, cols, dst);
            }
#endif
        }
        p.view.f32 = p.f32.data();
        p.view.row_stride_elems = cols;
    }
    return p;
}

std::vector<float> run_matvec_isa(const WeightFixture& wf, TestIsa isa, const PreparedAct& act,
                                  int nt) {
    std::vector<float> y(static_cast<std::size_t>(nt) * wf.rows, 0.0f);
    if (wf.format == Fmt::mxfp4) {
        if (isa == TestIsa::scalar) {
            detail::mxfp4_matvec_scalar_f32(wf.data.data(), 0, wf.rows, wf.cols, act.view.f32, nt,
                                            y.data(), wf.rows);
        }
#if defined(__x86_64__) || defined(_M_X64)
        else if (isa == TestIsa::avx2 || isa == TestIsa::avx2_vnni) {
            detail::mxfp4_matvec_avx2(wf.data.data(), 0, wf.rows, wf.cols, act.view.f32, nt,
                                      y.data(), wf.rows);
        } else if (isa == TestIsa::avx512_vnni) {
            detail::mxfp4_matvec_avx512_f32(wf.data.data(), 0, wf.rows, wf.cols, act.view.f32, nt,
                                            y.data(), wf.rows);
        } else {
            detail::mxfp4_matvec_avx512_bf16(wf.data.data(), 0, wf.rows, wf.cols, act.view.bf16, nt,
                                             y.data(), wf.rows);
        }
#endif
        if (wf.factor != 1.0f) {
            for (float& v : y) v *= wf.factor;
        }
        return y;
    }

    QuantMatvecArgs args{};
    args.format = wf.format;
    args.w_data = wf.data.data();
    args.w_scale = wf.scale_ptr();
    args.w_svh = wf.svh.empty() ? nullptr : wf.svh.data();
    args.factor = wf.factor;
    args.row_begin = 0;
    args.row_end = wf.rows;
    args.total_rows = wf.rows;
    args.cols = wf.cols;
    args.exl3_bits = wf.exl3_bits;
    args.act = act.view;
    args.nt = nt;
    args.y_out = y.data();
    args.y_stride = wf.rows;

    if (isa == TestIsa::scalar) {
        matvec_scalar(args);
    }
#if defined(__x86_64__) || defined(_M_X64)
    else if (isa == TestIsa::avx2) {
        matvec_avx2(args);
    } else if (isa == TestIsa::avx2_vnni) {
        if (is_int_vnni_format(wf.format)) matvec_vnni(args);
        else matvec_avx2(args);
    } else if (isa == TestIsa::avx512_vnni) {
        matvec_avx512(args, false);
    } else {
        matvec_avx512(args, true);
    }
#endif
    return y;
}

void test_all29_two_stage_oracle_and_isa_parity() {
    const auto isas = supported_host_isas();
    SplitMix64 rng{0x13572468AABBCCDDULL};
    int cells_tested = 0;

    for (const Fmt fmt : k_all_formats) {
        const std::vector<uint8_t> bit_list =
            (fmt == Fmt::exl3) ? std::vector<uint8_t>{2, 3, 4} : std::vector<uint8_t>{0};
        for (uint8_t bits : bit_list) {
            const int rows = (fmt == Fmt::fp8_block || fmt == Fmt::exl3) ? 128
                           : (fmt == Fmt::mxfp8_block32)                 ? 64
                                                                         : 37;
            const int cols = 256;
            const WeightFixture wf = make_fixture(fmt, rows, cols, rng, bits, 1.0f);
            const std::vector<double> w_f64 = oracle_dequant_f64(wf);

            const int nt = 5;
            std::vector<float> x_f32(static_cast<std::size_t>(nt) * cols);
            std::vector<double> x_f64(static_cast<std::size_t>(nt) * cols);
            for (std::size_t i = 0; i < x_f32.size(); ++i) {
                x_f32[i] = bf16_to_f32(f32_to_bf16(rng.uniform(-1.5f, 1.5f)));
                x_f64[i] = static_cast<double>(x_f32[i]);
            }
            const std::vector<double> ref_stage_b = oracle_matvec_f64(w_f64, rows, cols, x_f64, nt);
            std::vector<float> y_scalar;

            for (const TestIsa isa : isas) {
                const PreparedAct act =
                    prepare_act(fmt, isa, x_f32, nt, cols, wf.suh.empty() ? nullptr : wf.suh.data());
                const std::vector<float> y = run_matvec_isa(wf, isa, act, nt);
                const weights::ActMode kind = act_kind_for(fmt, isa == TestIsa::avx512_bf16);

                double err_a = 0.0;
                double err_b = rel_l2_f64(y, ref_stage_b);
                if (kind == weights::ActMode::q8_0) {
                    const auto xq_f64 = dequant_q8_0_to_f64(act.q8_0, nt, cols);
                    const auto ref_a = oracle_matvec_f64(w_f64, rows, cols, xq_f64, nt);
                    err_a = rel_l2_f64(y, ref_a);
                    SEPPIA_TEST_CHECK(err_a <= 1e-5);
                    SEPPIA_TEST_CHECK(err_b <= 8e-3);
                } else if (kind == weights::ActMode::q8_k) {
                    const auto xq_f64 = dequant_q8_k_to_f64(act.q8_k, nt, cols);
                    const auto ref_a = oracle_matvec_f64(w_f64, rows, cols, xq_f64, nt);
                    err_a = rel_l2_f64(y, ref_a);
                    SEPPIA_TEST_CHECK(err_a <= 1e-5);
                    SEPPIA_TEST_CHECK(err_b <= 1.2e-2);
                } else if (isa == TestIsa::avx512_bf16 &&
                           (fmt == Fmt::bf16 || fmt == Fmt::mxfp4)) {
                    err_a = err_b;
                    SEPPIA_TEST_CHECK(err_a <= 2e-3);
                } else {
                    err_a = err_b;
                    SEPPIA_TEST_CHECK(err_a <= 5e-5);
                }

                if (isa == TestIsa::scalar) {
                    y_scalar = y;
                } else {
                    const double parity = rel_l2_f32(y, y_scalar);
                    const double tol =
                        (isa == TestIsa::avx512_bf16 && (fmt == Fmt::bf16 || fmt == Fmt::mxfp4))
                            ? 2e-3
                            : 1e-5;
                    SEPPIA_TEST_CHECK(parity <= tol);
                }

                std::printf("  [cell] fmt=%-13s bits=%u isa=%-11s stageA=%.2e stageB=%.2e\n",
                            std::string(weights::name_of(fmt)).c_str(),
                            static_cast<unsigned>(bits), isa_name(isa), err_a, err_b);
                ++cells_tested;
            }
        }
    }
    SEPPIA_TEST_CHECK(cells_tested >= static_cast<int>((k_all_formats.size() + 2u) * isas.size()));

    const std::array<int, 9> nts{1, 2, 3, 5, 7, 8, 9, 16, 32};
    const std::array<Fmt, 6> nt_fmts{Fmt::q4_0, Fmt::q4_k, Fmt::iq1_m, Fmt::nvfp4, Fmt::bf16, Fmt::exl3};
    for (const Fmt fmt : nt_fmts) {
        const int rows = (fmt == Fmt::exl3) ? 128 : 19;
        const int cols = 256;
        const WeightFixture wf = make_fixture(fmt, rows, cols, rng, 3, -0.73f);
        const auto w_f64 = oracle_dequant_f64(wf);
        for (int nt : nts) {
            std::vector<float> x_f32(static_cast<std::size_t>(nt) * cols);
            std::vector<double> x_f64(static_cast<std::size_t>(nt) * cols);
            for (std::size_t i = 0; i < x_f32.size(); ++i) {
                x_f32[i] = bf16_to_f32(f32_to_bf16(rng.uniform(-1.0f, 1.0f)));
                x_f64[i] = static_cast<double>(x_f32[i]);
            }
            const auto ref_b = oracle_matvec_f64(w_f64, rows, cols, x_f64, nt);
            std::vector<float> y_sc;
            for (const TestIsa isa : isas) {
                const auto act = prepare_act(fmt, isa, x_f32, nt, cols,
                                             wf.suh.empty() ? nullptr : wf.suh.data());
                const auto y = run_matvec_isa(wf, isa, act, nt);
                if (isa == TestIsa::scalar) {
                    y_sc = y;
                    const double lim = is_int_vnni_format(fmt) ? 1.2e-2 : 5e-5;
                    SEPPIA_TEST_CHECK(rel_l2_f64(y, ref_b) <= lim);
                } else {
                    const double lim = (isa == TestIsa::avx512_bf16 && fmt == Fmt::bf16) ? 2e-3 : 1e-5;
                    SEPPIA_TEST_CHECK(rel_l2_f32(y, y_sc) <= lim);
                }
            }
        }
    }
}

void test_format_bit_traps_and_ubsan_edges() {
    const auto isas = supported_host_isas();
    SplitMix64 rng{0xFEEDFACE01020304ULL};

    for (const Fmt fmt : k_all_formats) {
        if (fmt == Fmt::mxfp4) continue;
        const int rows = (fmt == Fmt::fp8_block || fmt == Fmt::exl3) ? 128
                       : (fmt == Fmt::mxfp8_block32)                 ? 64
                                                                     : 4;
        const int cols = 256;
        const WeightFixture wf = make_fixture(fmt, rows, cols, rng, 4, 1.0f);
        const auto w_f64 = oracle_dequant_f64(wf);

        for (int pos : {0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 191, 255}) {
            for (float sign : {1.0f, -1.0f}) {
                std::vector<float> x_f32(static_cast<std::size_t>(cols), 0.0f);
                x_f32[static_cast<std::size_t>(pos)] = sign;
                std::vector<double> x_f64(static_cast<std::size_t>(cols), 0.0);
                x_f64[static_cast<std::size_t>(pos)] = static_cast<double>(sign);
                const auto ref = oracle_matvec_f64(w_f64, rows, cols, x_f64, 1);
                for (const TestIsa isa : isas) {
                    const auto act = prepare_act(fmt, isa, x_f32, 1, cols,
                                                 wf.suh.empty() ? nullptr : wf.suh.data());
                    const auto y = run_matvec_isa(wf, isa, act, 1);
                    const double lim = (isa == TestIsa::avx512_bf16 && fmt == Fmt::bf16) ? 2e-3 : 5e-5;
                    SEPPIA_TEST_CHECK(rel_l2_f64(y, ref) <= lim);
                }
            }
        }
    }

    for (float dir : {1.0f, -1.0f}) {
        std::vector<float> x_signed(256);
        for (int i = 0; i < 256; ++i) x_signed[static_cast<std::size_t>(i)] = dir * (0.25f + 0.005f * i);
        for (const Fmt fmt : {Fmt::q4_0, Fmt::q4_1, Fmt::q5_0, Fmt::q5_1, Fmt::q8_0, Fmt::q2_0,
                              Fmt::q2_k, Fmt::q3_k, Fmt::q4_k, Fmt::q5_k, Fmt::q6_k, Fmt::iq1_s,
                              Fmt::iq1_m, Fmt::int8}) {
            const WeightFixture wf = make_fixture(fmt, 8, 256, rng, 0, 1.0f);
            const auto w_f64 = oracle_dequant_f64(wf);
            for (const TestIsa isa : isas) {
                const auto act = prepare_act(fmt, isa, x_signed, 1, 256, nullptr);
                const auto y = run_matvec_isa(wf, isa, act, 1);
                const auto xq_f64 = (act.view.kind == weights::ActMode::q8_0)
                                        ? dequant_q8_0_to_f64(act.q8_0, 1, 256)
                                        : dequant_q8_k_to_f64(act.q8_k, 1, 256);
                const auto ref_a = oracle_matvec_f64(w_f64, 8, 256, xq_f64, 1);
                SEPPIA_TEST_CHECK(rel_l2_f64(y, ref_a) <= 1e-5);
            }
        }
    }

    {
        WeightFixture wf{};
        wf.format = Fmt::q2_0;
        wf.rows = 1;
        wf.cols = 64;
        wf.data.assign(18, 0);
        wr_u16(wf.data.data(), f32_to_f16(0.5f));
        for (int i = 0; i < 16; ++i) wf.data[2 + i] = static_cast<uint8_t>((0u) | (1u << 2) | (2u << 4) | (3u << 6));
        const auto w_f64 = oracle_dequant_f64(wf);
        SEPPIA_TEST_NEAR(w_f64[0], -0.5, 1e-12);
        SEPPIA_TEST_NEAR(w_f64[1], 0.0, 1e-12);
        SEPPIA_TEST_NEAR(w_f64[2], 0.5, 1e-12);
        SEPPIA_TEST_NEAR(w_f64[3], 1.0, 1e-12);
        std::vector<float> x64(64);
        for (int i = 0; i < 64; ++i) x64[static_cast<std::size_t>(i)] = 0.2f * static_cast<float>((i % 7) - 3);
        for (const TestIsa isa : isas) {
            const auto act = prepare_act(Fmt::q2_0, isa, x64, 1, 64, nullptr);
            const auto y = run_matvec_isa(wf, isa, act, 1);
            const auto xq_f64 = dequant_q8_0_to_f64(act.q8_0, 1, 64);
            const auto ref_a = oracle_matvec_f64(w_f64, 1, 64, xq_f64, 1);
            SEPPIA_TEST_CHECK(rel_l2_f64(y, ref_a) <= 1e-5);
        }
    }

    {
        WeightFixture wf = make_fixture(Fmt::iq1_m, 2, 256, rng);
        for (int r = 0; r < 2; ++r) {
            uint8_t* p = wf.data.data() + static_cast<std::size_t>(r) * 56u;
            for (int i = 0; i < 16; ++i) p[32 + i] = 0x80u;
        }
        const auto w_f64 = oracle_dequant_f64(wf);
        std::vector<float> x_alt(256);
        for (int i = 0; i < 256; ++i) x_alt[static_cast<std::size_t>(i)] = ((i / 8) & 1) ? -1.0f : 1.0f;
        for (const TestIsa isa : isas) {
            const auto act = prepare_act(Fmt::iq1_m, isa, x_alt, 1, 256, nullptr);
            const auto y = run_matvec_isa(wf, isa, act, 1);
            const auto xq_f64 = dequant_q8_k_to_f64(act.q8_k, 1, 256);
            const auto ref_a = oracle_matvec_f64(w_f64, 2, 256, xq_f64, 1);
            SEPPIA_TEST_CHECK(rel_l2_f64(y, ref_a) <= 1e-5);
        }
    }

    {
        WeightFixture wf = make_fixture(Fmt::mxfp8_block32, 96, 128, rng);
        for (int cb = 0; cb < 4; ++cb) {
            wf.scale_u8[0 * 4 + cb] = 125;
            wf.scale_u8[1 * 4 + cb] = 131;
            wf.scale_u8[2 * 4 + cb] = 121;
        }
        std::memcpy(wf.data.data() + 32u * 128u, wf.data.data() + 31u * 128u, 128u);
        const auto w_f64 = oracle_dequant_f64(wf);
        std::vector<float> x128(128, 0.5f);
        std::vector<double> x128_f64(128, 0.5);
        const auto ref = oracle_matvec_f64(w_f64, 96, 128, x128_f64, 1);
        for (const TestIsa isa : isas) {
            const auto act = prepare_act(Fmt::mxfp8_block32, isa, x128, 1, 128, nullptr);
            const auto y = run_matvec_isa(wf, isa, act, 1);
            SEPPIA_TEST_CHECK(rel_l2_f64(y, ref) <= 5e-5);
            SEPPIA_TEST_CHECK(std::fabs(y[31] - y[32]) > 1e-3f);
        }
    }

    {
        WeightFixture wf = make_fixture(Fmt::fp8_block, 256, 256, rng);
        for (int cb = 0; cb < 2; ++cb) {
            wf.scale_f32[0 * 2 + cb] = 0.25f;
            wf.scale_f32[1 * 2 + cb] = 4.0f;
        }
        std::memcpy(wf.data.data() + 128u * 256u, wf.data.data() + 127u * 256u, 256u);
        const auto w_f64 = oracle_dequant_f64(wf);
        std::vector<float> x256(256, 0.5f);
        std::vector<double> x256_f64(256, 0.5);
        const auto ref = oracle_matvec_f64(w_f64, 256, 256, x256_f64, 1);
        for (const TestIsa isa : isas) {
            const auto act = prepare_act(Fmt::fp8_block, isa, x256, 1, 256, nullptr);
            const auto y = run_matvec_isa(wf, isa, act, 1);
            SEPPIA_TEST_CHECK(rel_l2_f64(y, ref) <= 5e-5);
            SEPPIA_TEST_CHECK(std::fabs(y[127] - y[128]) > 1e-3f);
        }
    }

    {
        WeightFixture wf = make_fixture(Fmt::nvfp4, 4, 64, rng, 0, -2.5f);
        for (uint8_t& b : wf.data) b = 0x97u;
        const auto w_f64 = oracle_dequant_f64(wf);
        std::vector<float> x64(64);
        std::vector<double> x64_f64(64);
        for (int i = 0; i < 64; ++i) {
            x64[static_cast<std::size_t>(i)] = (i & 1) ? -0.3f : 1.7f;
            x64_f64[static_cast<std::size_t>(i)] = static_cast<double>(x64[static_cast<std::size_t>(i)]);
        }
        const auto ref = oracle_matvec_f64(w_f64, 4, 64, x64_f64, 1);
        for (const TestIsa isa : isas) {
            const auto act = prepare_act(Fmt::nvfp4, isa, x64, 1, 64, nullptr);
            const auto y = run_matvec_isa(wf, isa, act, 1);
            SEPPIA_TEST_CHECK(rel_l2_f64(y, ref) <= 5e-5);
        }
    }

    {
        WeightFixture wf = make_fixture(Fmt::fp8, 4, 64, rng);
        wf.null_scale = true;
        const auto w_f64 = oracle_dequant_f64(wf);
        std::vector<float> x64(64, 0.75f);
        std::vector<double> x64_f64(64, 0.75);
        const auto ref = oracle_matvec_f64(w_f64, 4, 64, x64_f64, 1);
        for (const TestIsa isa : isas) {
            const auto act = prepare_act(Fmt::fp8, isa, x64, 1, 64, nullptr);
            const auto y = run_matvec_isa(wf, isa, act, 1);
            SEPPIA_TEST_CHECK(rel_l2_f64(y, ref) <= 5e-5);
        }
    }

    {
        WeightFixture wf_q5 = make_fixture(Fmt::q5_0, 1, 32, rng);
        wr_u16(wf_q5.data.data(), f32_to_f16(1.0f));
        std::memset(wf_q5.data.data() + 6, 0x00, 16);
        const uint32_t qh_pattern = 0x80010001u;
        std::memcpy(wf_q5.data.data() + 2, &qh_pattern, 4);
        const auto w_f64 = oracle_dequant_f64(wf_q5);
        SEPPIA_TEST_NEAR(w_f64[0], 0.0, 1e-12);
        SEPPIA_TEST_NEAR(w_f64[1], -16.0, 1e-12);
        SEPPIA_TEST_NEAR(w_f64[16], 0.0, 1e-12);
        SEPPIA_TEST_NEAR(w_f64[31], 0.0, 1e-12);
        std::vector<float> x32(32);
        for (int i = 0; i < 32; ++i) x32[static_cast<std::size_t>(i)] = 0.1f * static_cast<float>(i + 1);
        for (const TestIsa isa : isas) {
            const auto act = prepare_act(Fmt::q5_0, isa, x32, 1, 32, nullptr);
            const auto y = run_matvec_isa(wf_q5, isa, act, 1);
            const auto xq_f64 = dequant_q8_0_to_f64(act.q8_0, 1, 32);
            const auto ref_a = oracle_matvec_f64(w_f64, 1, 32, xq_f64, 1);
            SEPPIA_TEST_CHECK(rel_l2_f64(y, ref_a) <= 1e-5);
        }
    }

    {
        WeightFixture wf_a = make_fixture(Fmt::exl3, 128, 256, rng, 3, 1.0f);
        WeightFixture wf_b = wf_a;
        for (int i = 0; i < 256; ++i) {
            wf_b.suh[static_cast<std::size_t>(i)] =
                f32_to_f16((i % 3 == 0) ? -1.0f : 1.0f);
        }
        const auto wa_f64 = oracle_dequant_f64(wf_a);
        const auto wb_f64 = oracle_dequant_f64(wf_b);
        std::vector<float> x256(256);
        std::vector<double> x256_f64(256);
        for (int i = 0; i < 256; ++i) {
            x256[static_cast<std::size_t>(i)] = rng.uniform(-1.0f, 1.0f);
            x256_f64[static_cast<std::size_t>(i)] = static_cast<double>(x256[static_cast<std::size_t>(i)]);
        }
        const auto ref_a = oracle_matvec_f64(wa_f64, 128, 256, x256_f64, 1);
        const auto ref_b = oracle_matvec_f64(wb_f64, 128, 256, x256_f64, 1);
        for (const TestIsa isa : isas) {
            const auto act_a = prepare_act(Fmt::exl3, isa, x256, 1, 256, wf_a.suh.data());
            const auto act_b = prepare_act(Fmt::exl3, isa, x256, 1, 256, wf_b.suh.data());
            const auto ya = run_matvec_isa(wf_a, isa, act_a, 1);
            const auto yb = run_matvec_isa(wf_b, isa, act_b, 1);
            SEPPIA_TEST_CHECK(rel_l2_f64(ya, ref_a) <= 5e-5);
            SEPPIA_TEST_CHECK(rel_l2_f64(yb, ref_b) <= 5e-5);
            SEPPIA_TEST_CHECK(rel_l2_f32(ya, yb) > 1e-2);
        }
    }

    {
        WeightFixture wf_q8 = make_fixture(Fmt::q8_0, 2, 64, rng);
        for (int r = 0; r < 2; ++r) {
            for (int b = 0; b < 2; ++b) {
                uint8_t* p = wf_q8.data.data() + (static_cast<std::size_t>(r) * 2u + b) * 34u;
                wr_u16(p, f32_to_f16(0.5f));
                std::memset(p + 2, 0x80, 32);
            }
        }
        WeightFixture wf_i8 = make_fixture(Fmt::int8, 2, 64, rng);
        std::fill(wf_i8.data.begin(), wf_i8.data.end(), uint8_t{0x80u});
        std::fill(wf_i8.scale_f32.begin(), wf_i8.scale_f32.end(), 0.5f);

        std::vector<float> x_neg(64, -1.0f);
        x_neg[0] = -1000.0f;
        for (const WeightFixture* wf_ptr : {&wf_q8, &wf_i8}) {
            const auto w_f64 = oracle_dequant_f64(*wf_ptr);
            for (const TestIsa isa : isas) {
                const auto act = prepare_act(wf_ptr->format, isa, x_neg, 1, 64, nullptr);
                for (const BlockQ8_0& blk : act.q8_0) {
                    for (int8_t q : blk.qs) SEPPIA_TEST_CHECK(q >= -127 && q <= 127);
                }
                const auto y = run_matvec_isa(*wf_ptr, isa, act, 1);
                const auto xq_f64 = dequant_q8_0_to_f64(act.q8_0, 1, 64);
                const auto ref_a = oracle_matvec_f64(w_f64, 2, 64, xq_f64, 1);
                SEPPIA_TEST_CHECK(rel_l2_f64(y, ref_a) <= 1e-5);
                SEPPIA_TEST_CHECK(y[0] > 0.0f);
            }
        }
    }

    {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float pinf = std::numeric_limits<float>::infinity();
        const float ninf = -std::numeric_limits<float>::infinity();
        const std::array<std::vector<float>, 6> bad_inputs = {{
            std::vector<float>(256, qnan),
            std::vector<float>(256, pinf),
            std::vector<float>(256, ninf),
            std::vector<float>(256, -0.0f),
            std::vector<float>(256, 1e-44f),
            [&]() {
                std::vector<float> v(256, 1.0f);
                v[17] = qnan;
                v[200] = pinf;
                return v;
            }(),
        }};
        for (const auto& xv : bad_inputs) {
            for (const TestIsa isa : isas) {
                const auto a0 = prepare_act(Fmt::q4_0, isa, xv, 1, 256, nullptr);
                const auto ak = prepare_act(Fmt::q4_k, isa, xv, 1, 256, nullptr);
                for (const BlockQ8_0& blk : a0.q8_0) {
                    SEPPIA_TEST_CHECK(std::isfinite(blk.d));
                    for (int8_t q : blk.qs) SEPPIA_TEST_CHECK(q >= -127 && q <= 127);
                }
                for (const BlockQ8_K& blk : ak.q8_k) {
                    SEPPIA_TEST_CHECK(std::isfinite(blk.d));
                    for (int8_t q : blk.qs) SEPPIA_TEST_CHECK(q >= -127 && q <= 127);
                }
            }
        }

        WeightFixture wf_mxfp8 = make_fixture(Fmt::mxfp8, 2, 32, rng);
        wf_mxfp8.scale_u8.assign(2, 0xFFu);
        wf_mxfp8.data[0] = 0x7Fu;
        wf_mxfp8.data[1] = 0xFFu;
        std::vector<float> x32(32, 1.0f);
        for (const TestIsa isa : isas) {
            const auto act = prepare_act(Fmt::mxfp8, isa, x32, 1, 32, nullptr);
            const auto y = run_matvec_isa(wf_mxfp8, isa, act, 1);
            SEPPIA_TEST_CHECK(std::isnan(y[0]));
        }

        WeightFixture wf_q4 = make_fixture(Fmt::q4_0, 2, 32, rng);
        wr_u16(wf_q4.data.data(), 0x7E00u);
        wf_q4.factor = qnan;
        for (const TestIsa isa : isas) {
            const auto act = prepare_act(Fmt::q4_0, isa, x32, 1, 32, nullptr);
            const auto y = run_matvec_isa(wf_q4, isa, act, 1);
            SEPPIA_TEST_CHECK(std::isnan(y[0]));
        }
        wf_q4.factor = 0.0f;
        wr_u16(wf_q4.data.data(), f32_to_f16(0.5f));
        for (const TestIsa isa : isas) {
            const auto act = prepare_act(Fmt::q4_0, isa, x32, 1, 32, nullptr);
            const auto y = run_matvec_isa(wf_q4, isa, act, 1);
            SEPPIA_TEST_EQ(y[0], 0.0f);
        }
    }
}

void test_supports_predicates_and_cpuid_matrix() {
    for (const Fmt fmt : k_all_formats) {
        SEPPIA_TEST_CHECK(supports_cpu_miss_compute_format(fmt, weights::ExpertLayout::row_major));
        SEPPIA_TEST_CHECK(!supports_cpu_miss_compute_format(fmt, weights::ExpertLayout::s8tc_16x256));
        SEPPIA_TEST_EQ(supports_cpu_miss_compute_format(fmt, weights::ExpertLayout::mxfp4_col_g32),
                       fmt == Fmt::mxfp4);
    }
    SEPPIA_TEST_CHECK(supports_cpu_miss_compute_layer(
        Fmt::fp8_block, weights::ExpertLayout::row_major, Fmt::fp8_block,
        weights::ExpertLayout::row_major, weights::GateUpLayout::split, 256, 256));
    SEPPIA_TEST_CHECK(!supports_cpu_miss_compute_layer(
        Fmt::fp8_block, weights::ExpertLayout::row_major, Fmt::fp8_block,
        weights::ExpertLayout::row_major, weights::GateUpLayout::interleaved, 256, 256));
    SEPPIA_TEST_CHECK(!supports_cpu_miss_compute_layer(
        Fmt::fp8_block, weights::ExpertLayout::row_major, Fmt::fp8_block,
        weights::ExpertLayout::row_major, weights::GateUpLayout::split, 300, 256));
    SEPPIA_TEST_CHECK(supports_cpu_miss_compute_layer(
        Fmt::mxfp8_block32, weights::ExpertLayout::row_major, Fmt::mxfp8_block32,
        weights::ExpertLayout::row_major, weights::GateUpLayout::split, 128, 96));
    SEPPIA_TEST_CHECK(!supports_cpu_miss_compute_layer(
        Fmt::mxfp8_block32, weights::ExpertLayout::row_major, Fmt::mxfp8_block32,
        weights::ExpertLayout::row_major, weights::GateUpLayout::split, 48, 64));

    const uint8_t exl3_ok_flags =
        weights::k_exl3_flag_moe_strips | weights::k_exl3_flag_shared_w13_suh;
    const uint8_t mcg = static_cast<uint8_t>(weights::Exl3Codebook::mcg);
    SEPPIA_TEST_CHECK(supports_cpu_miss_compute_layer(
        Fmt::exl3, weights::ExpertLayout::row_major, Fmt::exl3, weights::ExpertLayout::row_major,
        weights::GateUpLayout::split, 256, 256, 4, 3, mcg, exl3_ok_flags));
    SEPPIA_TEST_CHECK(supports_cpu_miss_compute_layer(
        Fmt::exl3, weights::ExpertLayout::row_major, Fmt::exl3, weights::ExpertLayout::row_major,
        weights::GateUpLayout::nongated, 256, 256, 4, 4, mcg, exl3_ok_flags));
    SEPPIA_TEST_CHECK(!supports_cpu_miss_compute_layer(
        Fmt::exl3, weights::ExpertLayout::row_major, Fmt::exl3, weights::ExpertLayout::row_major,
        weights::GateUpLayout::split, 256, 256, 4, 3, mcg, weights::k_exl3_flag_moe_strips));
    SEPPIA_TEST_CHECK(!supports_cpu_miss_compute_layer(
        Fmt::exl3, weights::ExpertLayout::row_major, Fmt::exl3, weights::ExpertLayout::row_major,
        weights::GateUpLayout::split, 256, 256, 6, 3, mcg, exl3_ok_flags));
    SEPPIA_TEST_CHECK(!supports_cpu_miss_compute_layer(
        Fmt::exl3, weights::ExpertLayout::row_major, Fmt::exl3, weights::ExpertLayout::row_major,
        weights::GateUpLayout::split, 64, 128, 4, 4, mcg, exl3_ok_flags));

    for (const Fmt fmt : {Fmt::q4_k, Fmt::q6_k, Fmt::q8_0, Fmt::iq4_xs, Fmt::nvfp4, Fmt::fp8,
                          Fmt::bf16, Fmt::q5_k, Fmt::q3_k, Fmt::q2_k}) {
        SEPPIA_TEST_CHECK(supports_cpu_miss_compute_layer(
            fmt, weights::ExpertLayout::row_major, fmt, weights::ExpertLayout::row_major,
            weights::GateUpLayout::split, 256, 256));
        SEPPIA_TEST_CHECK(supports_cpu_miss_compute_layer(
            fmt, weights::ExpertLayout::row_major, fmt, weights::ExpertLayout::row_major,
            weights::GateUpLayout::nongated, 256, 256));
        SEPPIA_TEST_CHECK(!supports_cpu_miss_compute_layer(
            fmt, weights::ExpertLayout::s8tc_16x256, fmt, weights::ExpertLayout::row_major,
            weights::GateUpLayout::split, 256, 256));

        kernels::MoeShape shape{};
        shape.hidden = 256;
        shape.inter = 256;
        shape.experts = 4;
        shape.top_k = 2;

        kernels::Expert dev_ex{};
        dev_ex.w13_format = fmt;
        dev_ex.w2_format = fmt;
        dev_ex.gate_up = weights::GateUpLayout::split;
        const std::size_t w13_req = required_expert_plane_bytes(dev_ex, shape, 0u);
        const std::size_t w2_req = required_expert_plane_bytes(dev_ex, shape, 3u);
        SEPPIA_TEST_CHECK(w13_req > 0u && w2_req > 0u);

        std::vector<uint8_t> h_w13(static_cast<std::size_t>(shape.experts) * w13_req, 0u);
        std::vector<uint8_t> h_w2(static_cast<std::size_t>(shape.experts) * w2_req, 0u);
        std::vector<uint8_t> h_s13;
        std::vector<uint8_t> h_s2;
        std::vector<float> h_f13;
        std::vector<float> h_f2;
        std::vector<HostSpanMapping> maps;
        const auto dev_ptr = [](std::uintptr_t slot) noexcept {
            return reinterpret_cast<const void*>(std::uintptr_t{0x70000000u} +
                                                 slot * std::uintptr_t{0x04000000u});
        };
        dev_ex.w13 = dev_ptr(0u);
        dev_ex.w2 = dev_ptr(1u);
        maps.push_back({dev_ex.w13, h_w13.data(), h_w13.size()});
        maps.push_back({dev_ex.w2, h_w2.data(), h_w2.size()});
        if (fmt == Fmt::nvfp4) {
            const std::size_t s13_req = required_expert_plane_bytes(dev_ex, shape, 1u);
            const std::size_t s2_req = required_expert_plane_bytes(dev_ex, shape, 4u);
            h_s13.assign(static_cast<std::size_t>(shape.experts) * s13_req, 0u);
            h_s2.assign(static_cast<std::size_t>(shape.experts) * s2_req, 0u);
            h_f13.assign(static_cast<std::size_t>(shape.experts), 1.0f);
            h_f2.assign(static_cast<std::size_t>(shape.experts), 1.0f);
            dev_ex.w13_scale = dev_ptr(2u);
            dev_ex.w2_scale = dev_ptr(3u);
            dev_ex.w13_factor = static_cast<const float*>(dev_ptr(4u));
            dev_ex.w2_factor = static_cast<const float*>(dev_ptr(5u));
            maps.push_back({dev_ex.w13_scale, h_s13.data(), h_s13.size()});
            maps.push_back({dev_ex.w2_scale, h_s2.data(), h_s2.size()});
            maps.push_back({dev_ex.w13_factor, h_f13.data(), h_f13.size() * sizeof(float)});
            maps.push_back({dev_ex.w2_factor, h_f2.data(), h_f2.size() * sizeof(float)});
        }

        kernels::Expert resolved{};
        std::array<std::size_t, k_spill_planes> strides{};
        SEPPIA_TEST_CHECK(resolve_host_expert_planes(maps, dev_ex, shape, resolved, strides));
        SEPPIA_TEST_EQ(resolved.w13, static_cast<const void*>(h_w13.data()));
        SEPPIA_TEST_EQ(resolved.w2, static_cast<const void*>(h_w2.data()));
        SEPPIA_TEST_EQ(strides[0u], w13_req);
        SEPPIA_TEST_EQ(strides[3u], w2_req);
        if (fmt == Fmt::nvfp4) {
            SEPPIA_TEST_EQ(resolved.w13_scale, static_cast<const void*>(h_s13.data()));
            SEPPIA_TEST_EQ(resolved.w2_scale, static_cast<const void*>(h_s2.data()));
            SEPPIA_TEST_EQ(resolved.w13_factor, h_f13.data());
            SEPPIA_TEST_EQ(resolved.w2_factor, h_f2.data());
            SEPPIA_TEST_EQ(strides[2u], sizeof(float));
            SEPPIA_TEST_EQ(strides[5u], sizeof(float));
        }
    }

    constexpr uint32_t k_r1_base = (1u << 27) | (1u << 28) | (1u << 12) | (1u << 29);
    constexpr uint32_t k_avx2_ebx = (1u << 5);
    constexpr uint32_t k_avx512_ebx =
        k_avx2_ebx | (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31);
    constexpr uint32_t k_avx512_ecx = (1u << 1) | (1u << 11);

    {
        const auto f = os::detail::decode_cpu_features(
            7u, {0, 0, k_r1_base, 0}, 0x6ULL, {1u, k_avx2_ebx, 0u, 0u}, {1u << 4, 0, 0, 0});
        SEPPIA_TEST_CHECK(f.has_avx2 && f.has_fma && f.has_f16c && f.has_avx_vnni);
        SEPPIA_TEST_CHECK(!f.has_avx512f && !f.has_avx512_vnni && !f.has_avx512_bf16);
    }
    {
        const auto f = os::detail::decode_cpu_features(
            7u, {0, 0, k_r1_base, 0}, 0x6ULL, {1u, k_avx512_ebx, k_avx512_ecx, 0u},
            {(1u << 4) | (1u << 5), 0, 0, 0});
        SEPPIA_TEST_CHECK(f.has_avx2 && f.has_avx_vnni);
        SEPPIA_TEST_CHECK(!f.has_avx512f && !f.has_avx512_vnni && !f.has_avx512_bf16);
    }
    {
        const auto f = os::detail::decode_cpu_features(
            7u, {0, 0, k_r1_base, 0}, 0x6ULL, {0u, k_avx2_ebx, 0u, 0u}, {0xFFFFFFFFu, 0, 0, 0});
        SEPPIA_TEST_CHECK(f.has_avx2 && f.has_fma && f.has_f16c);
        SEPPIA_TEST_CHECK(!f.has_avx_vnni && !f.has_avx512f);
    }
    {
        const auto f = os::detail::decode_cpu_features(
            7u, {0, 0, k_r1_base, 0}, 0xE6ULL, {1u, k_avx512_ebx, k_avx512_ecx, 0u}, {0u, 0, 0, 0});
        SEPPIA_TEST_CHECK(f.has_avx512f && f.has_avx512bw && f.has_avx512vl && f.has_avx512dq &&
                          f.has_avx512_vnni && f.has_avx512_vbmi);
        SEPPIA_TEST_CHECK(!f.has_avx512_bf16 && !f.has_avx_vnni);
    }
    {
        const auto f = os::detail::decode_cpu_features(
            7u, {0, 0, k_r1_base, 0}, 0xE6ULL, {1u, k_avx512_ebx, k_avx512_ecx, 0u},
            {1u << 5, 0, 0, 0});
        SEPPIA_TEST_CHECK(f.has_avx512_bf16 && f.has_avx512_vbmi && f.has_avx512_vnni);
        SEPPIA_TEST_CHECK(!f.has_avx_vnni);
    }
    {
        const auto f = os::detail::decode_cpu_features(
            7u, {0, 0, k_r1_base, 0}, 0x2ULL, {1u, k_avx512_ebx, k_avx512_ecx, 0u},
            {(1u << 4) | (1u << 5), 0, 0, 0});
        SEPPIA_TEST_CHECK(!f.has_avx2 && !f.has_avx_vnni && !f.has_avx512f && !f.has_fma &&
                          !f.has_f16c);
    }
    {
        const auto f_no_f16c = os::detail::decode_cpu_features(
            7u, {0, 0, k_r1_base & ~(1u << 29), 0}, 0xE6ULL, {1u, k_avx512_ebx, k_avx512_ecx, 0u},
            {(1u << 4) | (1u << 5), 0, 0, 0});
        SEPPIA_TEST_CHECK(!f_no_f16c.has_f16c && f_no_f16c.has_fma);
        const auto f_no_fma = os::detail::decode_cpu_features(
            7u, {0, 0, k_r1_base & ~(1u << 12), 0}, 0xE6ULL, {1u, k_avx512_ebx, k_avx512_ecx, 0u},
            {(1u << 4) | (1u << 5), 0, 0, 0});
        SEPPIA_TEST_CHECK(!f_no_fma.has_fma && f_no_fma.has_f16c);
    }
    {
        const auto f0 = os::detail::decode_cpu_features(
            0u, {0, 0, k_r1_base, 0}, 0xE6ULL, {1u, k_avx512_ebx, k_avx512_ecx, 0u},
            {(1u << 4) | (1u << 5), 0, 0, 0});
        SEPPIA_TEST_CHECK(!f0.has_avx2 && !f0.has_avx_vnni);
        const auto f1 = os::detail::decode_cpu_features(
            1u, {0, 0, k_r1_base, 0}, 0xE6ULL, {1u, k_avx512_ebx, k_avx512_ecx, 0u},
            {(1u << 4) | (1u << 5), 0, 0, 0});
        SEPPIA_TEST_CHECK(f1.has_fma && f1.has_f16c && !f1.has_avx2 && !f1.has_avx_vnni);
    }
}

void test_concurrent_8thread_hammer() {
    const auto isas = supported_host_isas();
    constexpr int k_threads = 8;
    const std::array<Fmt, 8> fmts{
        Fmt::q4_0, Fmt::q4_k, Fmt::iq1_m, Fmt::fp8_block,
        Fmt::mxfp8_block32, Fmt::nvfp4, Fmt::bf16, Fmt::exl3,
    };

    SplitMix64 seed_rng{0x777788889999AAAAULL};
    std::vector<WeightFixture> fixtures;
    std::vector<std::vector<double>> w_oracles;
    fixtures.reserve(fmts.size());
    w_oracles.reserve(fmts.size());
    for (const Fmt fmt : fmts) {
        const int rows = (fmt == Fmt::fp8_block || fmt == Fmt::exl3) ? 128
                       : (fmt == Fmt::mxfp8_block32)                 ? 64
                                                                     : 16;
        fixtures.push_back(make_fixture(fmt, rows, 256, seed_rng, 4, 1.0f));
        w_oracles.push_back(oracle_dequant_f64(fixtures.back()));
    }

    std::barrier sync_point(k_threads);
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    for (int tid = 0; tid < k_threads; ++tid) {
        workers.emplace_back([&, tid]() {
            try {
                SplitMix64 lrng{0x1000000ULL + static_cast<uint64_t>(tid) * 0x9E3779B9ULL};
                sync_point.arrive_and_wait();
                for (int iter = 0; iter < 16; ++iter) {
                    const os::CpuFeatures feats = os::probe_cpu_features();
                    (void)feats;
                    const std::size_t fi = static_cast<std::size_t>((tid + iter) % fmts.size());
                    const WeightFixture& wf = fixtures[fi];
                    const TestIsa isa = isas[static_cast<std::size_t>((tid + iter) % isas.size())];
                    std::vector<float> x_f32(256);
                    std::vector<double> x_f64(256);
                    for (int c = 0; c < 256; ++c) {
                        x_f32[static_cast<std::size_t>(c)] =
                            bf16_to_f32(f32_to_bf16(lrng.uniform(-1.0f, 1.0f)));
                        x_f64[static_cast<std::size_t>(c)] =
                            static_cast<double>(x_f32[static_cast<std::size_t>(c)]);
                    }
                    const auto act = prepare_act(wf.format, isa, x_f32, 1, 256,
                                                 wf.suh.empty() ? nullptr : wf.suh.data());
                    const auto y = run_matvec_isa(wf, isa, act, 1);
                    const auto ref = oracle_matvec_f64(w_oracles[fi], wf.rows, 256, x_f64, 1);
                    const double lim = is_int_vnni_format(wf.format) ? 1.5e-2
                                     : (isa == TestIsa::avx512_bf16 && wf.format == Fmt::bf16)
                                           ? 2e-3
                                           : 5e-5;
                    if (!(rel_l2_f64(y, ref) <= lim)) failures.fetch_add(1);
                }
            } catch (...) {
                failures.fetch_add(1);
            }
        });
    }
    for (std::thread& t : workers) t.join();
    SEPPIA_TEST_EQ(failures.load(), 0);
}

void test_expert_pool_all29_and_heterogeneous_e2e() {
    const os::CpuFeatures host_f = os::probe_cpu_features();
    std::vector<CpuMoeIsa> host_isas = {CpuMoeIsa::scalar};
    for (CpuMoeIsa cand : {CpuMoeIsa::avx2, CpuMoeIsa::avx2_vnni, CpuMoeIsa::avx512_vnni,
                           CpuMoeIsa::avx512_bf16}) {
        if (is_cpu_moe_isa_supported(host_f, cand)) host_isas.push_back(cand);
    }

    constexpr int k_hidden = 256;
    constexpr int k_inter = 256;
    constexpr int k_experts = 4;
    constexpr int k_top_k = 2;
    SplitMix64 rng{0x1122334455667788ULL};

    struct ExpertBundle {
        weights::QuantFormat w13_fmt;
        weights::QuantFormat w2_fmt;
        weights::GateUpLayout gate_up;
        uint8_t w13_bits = 0;
        uint8_t w2_bits = 0;
        bool shared_suh = true;
        bool softcap = false;
        bool force_factors = false;
        bool fp8_null_scale = false;

        std::vector<uint8_t> w13_data;
        std::vector<uint8_t> w13_scale_u8;
        std::vector<float> w13_scale_f32;
        std::vector<uint16_t> w13_suh_f16;
        std::vector<uint16_t> w13_svh_f16;
        std::vector<float> w13_factor;

        std::vector<uint8_t> w2_data;
        std::vector<uint8_t> w2_scale_u8;
        std::vector<float> w2_scale_f32;
        std::vector<uint16_t> w2_suh_f16;
        std::vector<uint16_t> w2_svh_f16;
        std::vector<float> w2_factor;

        std::vector<std::vector<double>> w13_ref;
        std::vector<std::vector<double>> w2_ref;
        kernels::Expert ex{};
        std::array<std::size_t, k_spill_planes> strides{};
    };

    auto build_bundle = [&](Fmt w13_fmt, Fmt w2_fmt, weights::GateUpLayout gate_up,
                            uint8_t w13_bits, uint8_t w2_bits, bool shared_suh, bool softcap,
                            bool force_factors, bool fp8_null_scale) -> ExpertBundle {
        ExpertBundle b{};
        b.w13_fmt = w13_fmt;
        b.w2_fmt = w2_fmt;
        b.gate_up = gate_up;
        b.w13_bits = w13_bits;
        b.w2_bits = w2_bits;
        b.shared_suh = shared_suh;
        b.softcap = softcap;
        b.force_factors = force_factors;
        b.fp8_null_scale = fp8_null_scale;

        const int w13_r = kernels::w13_rows(gate_up, k_inter);
        std::vector<uint16_t> shared_suh_vec;
        if (w13_fmt == Fmt::exl3 && shared_suh) {
            shared_suh_vec.resize(k_hidden);
            for (int c = 0; c < k_hidden; ++c) {
                shared_suh_vec[static_cast<std::size_t>(c)] =
                    f32_to_f16((rng.next() & 1u) ? 1.0f : -1.0f);
            }
        }

        const bool use_w13_factor = (w13_fmt == Fmt::nvfp4) || force_factors;
        const bool use_w2_factor = (w2_fmt == Fmt::nvfp4) || force_factors;
        if (use_w13_factor) b.w13_factor.resize(k_experts);
        if (use_w2_factor) b.w2_factor.resize(k_experts);

        std::size_t w13_data_stride = 0;
        std::size_t w13_scale_stride = 0;
        std::size_t w13_svh_stride = 0;
        std::size_t w2_data_stride = 0;
        std::size_t w2_scale_stride = 0;
        std::size_t w2_svh_stride = 0;

        b.w13_ref.resize(k_experts);
        b.w2_ref.resize(k_experts);
        for (int e = 0; e < k_experts; ++e) {
            const float f13 = use_w13_factor ? rng.uniform(0.3f, 1.4f) : 1.0f;
            const float f2 = use_w2_factor ? rng.uniform(0.3f, 1.4f) : 1.0f;
            if (use_w13_factor) b.w13_factor[static_cast<std::size_t>(e)] = f13;
            if (use_w2_factor) b.w2_factor[static_cast<std::size_t>(e)] = f2;

            WeightFixture wf13 = make_fixture(w13_fmt, w13_r, k_hidden, rng, w13_bits, f13);
            if (w13_fmt == Fmt::fp8 && fp8_null_scale) {
                wf13.scale_f32.clear();
                wf13.null_scale = true;
            }
            if (w13_fmt == Fmt::exl3 && shared_suh) wf13.suh = shared_suh_vec;
            b.w13_ref[static_cast<std::size_t>(e)] = oracle_dequant_f64(wf13);
            w13_data_stride = wf13.data.size();
            b.w13_data.insert(b.w13_data.end(), wf13.data.begin(), wf13.data.end());
            if (!wf13.scale_u8.empty()) {
                w13_scale_stride = wf13.scale_u8.size();
                b.w13_scale_u8.insert(b.w13_scale_u8.end(), wf13.scale_u8.begin(),
                                      wf13.scale_u8.end());
            } else if (!wf13.scale_f32.empty()) {
                w13_scale_stride = wf13.scale_f32.size() * sizeof(float);
                b.w13_scale_f32.insert(b.w13_scale_f32.end(), wf13.scale_f32.begin(),
                                       wf13.scale_f32.end());
            } else if (!wf13.suh.empty() && !shared_suh) {
                w13_scale_stride = wf13.suh.size() * sizeof(uint16_t);
                b.w13_suh_f16.insert(b.w13_suh_f16.end(), wf13.suh.begin(), wf13.suh.end());
            }
            if (!wf13.svh.empty()) {
                w13_svh_stride = wf13.svh.size() * sizeof(uint16_t);
                b.w13_svh_f16.insert(b.w13_svh_f16.end(), wf13.svh.begin(), wf13.svh.end());
            }

            WeightFixture wf2 = make_fixture(w2_fmt, k_hidden, k_inter, rng, w2_bits, f2);
            if (w2_fmt == Fmt::fp8 && fp8_null_scale) {
                wf2.scale_f32.clear();
                wf2.null_scale = true;
            }
            b.w2_ref[static_cast<std::size_t>(e)] = oracle_dequant_f64(wf2);
            w2_data_stride = wf2.data.size();
            b.w2_data.insert(b.w2_data.end(), wf2.data.begin(), wf2.data.end());
            if (!wf2.scale_u8.empty()) {
                w2_scale_stride = wf2.scale_u8.size();
                b.w2_scale_u8.insert(b.w2_scale_u8.end(), wf2.scale_u8.begin(),
                                     wf2.scale_u8.end());
            } else if (!wf2.scale_f32.empty()) {
                w2_scale_stride = wf2.scale_f32.size() * sizeof(float);
                b.w2_scale_f32.insert(b.w2_scale_f32.end(), wf2.scale_f32.begin(),
                                      wf2.scale_f32.end());
            } else if (!wf2.suh.empty()) {
                w2_scale_stride = wf2.suh.size() * sizeof(uint16_t);
                b.w2_suh_f16.insert(b.w2_suh_f16.end(), wf2.suh.begin(), wf2.suh.end());
            }
            if (!wf2.svh.empty()) {
                w2_svh_stride = wf2.svh.size() * sizeof(uint16_t);
                b.w2_svh_f16.insert(b.w2_svh_f16.end(), wf2.svh.begin(), wf2.svh.end());
            }
        }
        if (w13_fmt == Fmt::exl3 && shared_suh) {
            b.w13_suh_f16 = shared_suh_vec;
            w13_scale_stride = 0;
        }

        b.ex.w13 = b.w13_data.data();
        b.ex.w13_scale = !b.w13_scale_u8.empty()   ? static_cast<const void*>(b.w13_scale_u8.data())
                       : !b.w13_scale_f32.empty()  ? static_cast<const void*>(b.w13_scale_f32.data())
                       : !b.w13_suh_f16.empty()    ? static_cast<const void*>(b.w13_suh_f16.data())
                                                   : nullptr;
        b.ex.w13_factor = use_w13_factor ? b.w13_factor.data() : nullptr;
        b.ex.w2 = b.w2_data.data();
        b.ex.w2_scale = !b.w2_scale_u8.empty()   ? static_cast<const void*>(b.w2_scale_u8.data())
                      : !b.w2_scale_f32.empty()  ? static_cast<const void*>(b.w2_scale_f32.data())
                      : !b.w2_suh_f16.empty()    ? static_cast<const void*>(b.w2_suh_f16.data())
                                                 : nullptr;
        b.ex.w2_factor = use_w2_factor ? b.w2_factor.data() : nullptr;
        b.ex.w13_svh = !b.w13_svh_f16.empty() ? b.w13_svh_f16.data() : nullptr;
        b.ex.w2_svh = !b.w2_svh_f16.empty() ? b.w2_svh_f16.data() : nullptr;
        b.ex.w13_format = w13_fmt;
        b.ex.w2_format = w2_fmt;
        b.ex.gate_up = gate_up;
        b.ex.w13_layout = weights::ExpertLayout::row_major;
        b.ex.w2_layout = weights::ExpertLayout::row_major;
        b.ex.exl3_w13_bits = w13_bits;
        b.ex.exl3_w2_bits = w2_bits;
        b.ex.exl3_codebook = (w13_fmt == Fmt::exl3 || w2_fmt == Fmt::exl3)
                                 ? static_cast<uint8_t>(weights::Exl3Codebook::mcg)
                                 : uint8_t{0};
        b.ex.exl3_flags =
            (w13_fmt == Fmt::exl3 || w2_fmt == Fmt::exl3)
                ? static_cast<uint8_t>(weights::k_exl3_flag_moe_strips |
                                       (shared_suh ? weights::k_exl3_flag_shared_w13_suh : 0u))
                : uint8_t{0};

        b.strides = {w13_data_stride, w13_scale_stride, use_w13_factor ? sizeof(float) : 0u,
                     w2_data_stride,  w2_scale_stride,  use_w2_factor ? sizeof(float) : 0u,
                     w13_svh_stride,  w2_svh_stride};
        return b;
    };

    auto verify_bundle = [&](const ExpertBundle& b, int rows, CpuMoeIsa isa) {
        ExpertPoolPlan plan{};
        plan.worker_count = 4;
        ExpertPool pool(plan, k_hidden, k_inter, 16, k_top_k, isa);
        SEPPIA_TEST_EQ(pool.active_isa(rows), isa);

        kernels::MoeShape shape{};
        shape.hidden = k_hidden;
        shape.inter = k_inter;
        shape.experts = k_experts;
        shape.top_k = k_top_k;
        shape.softcap_act = b.softcap;
        shape.act = (b.gate_up == weights::GateUpLayout::nongated)
                        ? Activation::squared_relu_tanh
                        : Activation::swiglu;

        std::vector<float> x_host(static_cast<std::size_t>(rows) * k_hidden);
        for (float& v : x_host) v = bf16_to_f32(f32_to_bf16(rng.uniform(-0.08f, 0.08f)));
        std::vector<int32_t> ids_host(static_cast<std::size_t>(rows) * k_top_k, -1);
        for (int r = 0; r < rows; ++r) {
            ids_host[static_cast<std::size_t>(r) * k_top_k + 0] = r % k_experts;
            ids_host[static_cast<std::size_t>(r) * k_top_k + 1] =
                (r % 2 == 0) ? ((r + 1) % k_experts) : -1;
        }
        std::vector<float> out_host(static_cast<std::size_t>(rows) * k_top_k * k_hidden, -777.0f);
        pool.run_layer(b.ex, shape, b.strides, rows, ids_host, x_host, out_host);

        const models::UpActMode act_mode = models::resolve_up_act_mode(b.gate_up, shape);
        const bool is_exl3_w13 = (b.w13_fmt == Fmt::exl3);
        const bool has_q8_w13 = is_int_vnni_format(b.w13_fmt);
        const bool has_q8_w2 = is_int_vnni_format(b.w2_fmt);
        const double max_stage_a =
            (isa == CpuMoeIsa::avx512_bf16 && (b.w13_fmt == Fmt::bf16 || b.w2_fmt == Fmt::bf16))
                ? 3e-3
                : 4e-3;
        const auto dequant_x_q8 = [&](const float* src, int cols, Fmt fmt) -> std::vector<double> {
            std::vector<double> res(static_cast<std::size_t>(cols), 0.0);
            const weights::ActMode kind = act_kind_for(fmt, false);
            if (kind == weights::ActMode::q8_0) {
                std::vector<BlockQ8_0> q(static_cast<std::size_t>((cols + 31) / 32));
                quantize_row_q8_0_scalar(src, cols, q.data());
                for (int c = 0; c < cols; ++c) {
                    const BlockQ8_0& blk = q[static_cast<std::size_t>(c / 32)];
                    res[static_cast<std::size_t>(c)] =
                        static_cast<double>(blk.d) * static_cast<double>(blk.qs[c % 32]);
                }
            } else if (kind == weights::ActMode::q8_k) {
                std::vector<BlockQ8_K> q(static_cast<std::size_t>(cols / 256));
                quantize_row_q8_k_scalar(src, cols, q.data());
                for (int c = 0; c < cols; ++c) {
                    const BlockQ8_K& blk = q[static_cast<std::size_t>(c / 256)];
                    res[static_cast<std::size_t>(c)] =
                        static_cast<double>(blk.d) * static_cast<double>(blk.qs[c % 256]);
                }
            } else {
                for (int c = 0; c < cols; ++c) res[static_cast<std::size_t>(c)] = src[c];
            }
            return res;
        };

        for (int r = 0; r < rows; ++r) {
            const std::vector<double> x_eff =
                has_q8_w13 ? dequant_x_q8(x_host.data() + static_cast<std::size_t>(r) * k_hidden,
                                          k_hidden, b.w13_fmt)
                           : std::vector<double>(x_host.begin() + static_cast<std::ptrdiff_t>(r) * k_hidden,
                                                 x_host.begin() + static_cast<std::ptrdiff_t>(r + 1) * k_hidden);
            for (int k = 0; k < k_top_k; ++k) {
                const int pid = r * k_top_k + k;
                const int e = ids_host[static_cast<std::size_t>(pid)];
                float* got_p = out_host.data() + static_cast<std::size_t>(pid) * k_hidden;
                if (e < 0) {
                    SEPPIA_TEST_EQ(got_p[0], -777.0f);
                    continue;
                }
                const auto& w13_e = b.w13_ref[static_cast<std::size_t>(e)];
                const auto& w2_e = b.w2_ref[static_cast<std::size_t>(e)];
                std::vector<float> act_f32(k_inter, 0.0f);
                for (int c = 0; c < k_inter; ++c) {
                    const int rg = (b.gate_up == weights::GateUpLayout::interleaved) ? (2 * c) : c;
                    double g = 0.0;
                    for (int h = 0; h < k_hidden; ++h) {
                        g += w13_e[static_cast<std::size_t>(rg) * k_hidden + h] *
                             x_eff[static_cast<std::size_t>(h)];
                    }
                    double u = 0.0;
                    if (b.gate_up != weights::GateUpLayout::nongated) {
                        const int ru = (b.gate_up == weights::GateUpLayout::interleaved)
                                           ? (2 * c + 1)
                                           : (k_inter + c);
                        for (int h = 0; h < k_hidden; ++h) {
                            u += w13_e[static_cast<std::size_t>(ru) * k_hidden + h] *
                                 x_eff[static_cast<std::size_t>(h)];
                        }
                    }
                    const float av = eval_up_act_host(act_mode, static_cast<float>(g),
                                                      static_cast<float>(u), 0.0f, 0.0f,
                                                      is_exl3_w13);
                    act_f32[static_cast<std::size_t>(c)] = bf16_to_f32(f32_to_bf16(av));
                }
                const std::vector<double> act_eff =
                    has_q8_w2 ? dequant_x_q8(act_f32.data(), k_inter, b.w2_fmt)
                              : std::vector<double>(act_f32.begin(), act_f32.end());
                std::vector<double> out_ref(k_hidden, 0.0);
                for (int h = 0; h < k_hidden; ++h) {
                    double acc = 0.0;
                    for (int c = 0; c < k_inter; ++c) {
                        acc += w2_e[static_cast<std::size_t>(h) * k_inter + c] *
                               act_eff[static_cast<std::size_t>(c)];
                    }
                    out_ref[static_cast<std::size_t>(h)] = acc;
                }
                const double err = rel_l2_f64(std::span<const float>(got_p, k_hidden), out_ref);
                if (!(err <= max_stage_a)) {
                    std::fprintf(stderr,
                                 "FAIL ExpertPool E2E: w13=%.*s w2=%.*s isa=%d rows=%d err=%.4e > %.4e\n",
                                 static_cast<int>(weights::name_of(b.w13_fmt).size()),
                                 weights::name_of(b.w13_fmt).data(),
                                 static_cast<int>(weights::name_of(b.w2_fmt).size()),
                                 weights::name_of(b.w2_fmt).data(), static_cast<int>(isa), rows,
                                 err, max_stage_a);
                }
                SEPPIA_TEST_CHECK(err <= max_stage_a);
            }
        }
    };

    for (const Fmt fmt : k_all_formats) {
        const bool is_exl3 = (fmt == Fmt::exl3);
        const std::vector<uint8_t> bits_list = is_exl3 ? std::vector<uint8_t>{2, 3, 4}
                                                       : std::vector<uint8_t>{0};
        for (uint8_t bits : bits_list) {
            const ExpertBundle bundle =
                build_bundle(fmt, fmt, weights::GateUpLayout::split, bits, bits, true, false, false,
                             false);
            for (const CpuMoeIsa isa : host_isas) {
                verify_bundle(bundle, 1, isa);
                verify_bundle(bundle, 3, isa);
            }
        }
    }

    {
        const ExpertBundle exl3_per_exp = build_bundle(
            Fmt::exl3, Fmt::exl3, weights::GateUpLayout::split, 4, 3, false, true, true, false);
        for (const CpuMoeIsa isa : host_isas) verify_bundle(exl3_per_exp, 4, isa);
    }

    {
        const ExpertBundle fp8_unscaled = build_bundle(
            Fmt::fp8, Fmt::fp8, weights::GateUpLayout::split, 0, 0, true, false, true, true);
        for (const CpuMoeIsa isa : host_isas) verify_bundle(fp8_unscaled, 2, isa);
    }

    const std::array<std::pair<Fmt, Fmt>, 6> hetero_pairs{{
        {Fmt::q4_0, Fmt::q4_k},
        {Fmt::q2_k, Fmt::iq4_xs},
        {Fmt::nvfp4, Fmt::fp8_block},
        {Fmt::mxfp4, Fmt::q5_k},
        {Fmt::bf16, Fmt::iq1_m},
        {Fmt::int8, Fmt::mxfp8_block32},
    }};
    for (const auto& [f13, f2] : hetero_pairs) {
        const bool can_factor = (f13 == Fmt::mxfp4 || f13 == Fmt::bf16);
        const ExpertBundle b =
            build_bundle(f13, f2, weights::GateUpLayout::split, 0, 0, true, false, can_factor,
                         false);
        for (const CpuMoeIsa isa : host_isas) {
            verify_bundle(b, 1, isa);
            verify_bundle(b, 9, isa);
        }
    }
}

void test_isa_selection_sigill_guard_and_host_va_resolution() {
    constexpr uint32_t k_r1_base = (1u << 27) | (1u << 28) | (1u << 12) | (1u << 29);
    constexpr uint32_t k_avx2_ebx = (1u << 5);
    constexpr uint32_t k_avx512_ebx =
        k_avx2_ebx | (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31);
    constexpr uint32_t k_avx512_ecx = (1u << 1) | (1u << 11);

#if defined(__x86_64__) || defined(_M_X64)
    const auto f_alder = os::detail::decode_cpu_features(
        7u, {0, 0, k_r1_base, 0}, 0x6ULL, {1u, k_avx2_ebx, 0u, 0u}, {1u << 4, 0, 0, 0});
    SEPPIA_TEST_EQ(select_cpu_moe_isa(f_alder), CpuMoeIsa::avx2_vnni);

    const auto f_zmm_off = os::detail::decode_cpu_features(
        7u, {0, 0, k_r1_base, 0}, 0x6ULL, {1u, k_avx512_ebx, k_avx512_ecx, 0u},
        {(1u << 4) | (1u << 5), 0, 0, 0});
    SEPPIA_TEST_EQ(select_cpu_moe_isa(f_zmm_off), CpuMoeIsa::avx2_vnni);

    const auto f_zen3 = os::detail::decode_cpu_features(
        7u, {0, 0, k_r1_base, 0}, 0x6ULL, {0u, k_avx2_ebx, 0u, 0u}, {0xFFFFFFFFu, 0, 0, 0});
    SEPPIA_TEST_EQ(select_cpu_moe_isa(f_zen3), CpuMoeIsa::avx2);

    const auto f_icelake = os::detail::decode_cpu_features(
        7u, {0, 0, k_r1_base, 0}, 0xE6ULL, {1u, k_avx512_ebx, k_avx512_ecx, 0u}, {0u, 0, 0, 0});
    SEPPIA_TEST_EQ(select_cpu_moe_isa(f_icelake), CpuMoeIsa::avx512_vnni);

    const auto f_spr = os::detail::decode_cpu_features(
        7u, {0, 0, k_r1_base, 0}, 0xE6ULL, {1u, k_avx512_ebx, k_avx512_ecx, 0u},
        {1u << 5, 0, 0, 0});
    SEPPIA_TEST_EQ(select_cpu_moe_isa(f_spr), CpuMoeIsa::avx512_bf16);

    const auto f_no_f16c = os::detail::decode_cpu_features(
        7u, {0, 0, k_r1_base & ~(1u << 29), 0}, 0xE6ULL, {1u, k_avx512_ebx, k_avx512_ecx, 0u},
        {(1u << 4) | (1u << 5), 0, 0, 0});
    SEPPIA_TEST_EQ(select_cpu_moe_isa(f_no_f16c), CpuMoeIsa::scalar);

    const auto f_no_fma = os::detail::decode_cpu_features(
        7u, {0, 0, k_r1_base & ~(1u << 12), 0}, 0xE6ULL, {1u, k_avx512_ebx, k_avx512_ecx, 0u},
        {(1u << 4) | (1u << 5), 0, 0, 0});
    SEPPIA_TEST_EQ(select_cpu_moe_isa(f_no_fma), CpuMoeIsa::scalar);
#endif

    const os::CpuFeatures host_f = os::probe_cpu_features();
    ExpertPoolPlan plan{};
    plan.worker_count = 1;
    for (CpuMoeIsa isa : {CpuMoeIsa::avx2, CpuMoeIsa::avx2_vnni, CpuMoeIsa::avx512_vnni,
                          CpuMoeIsa::avx512_bf16}) {
        if (!is_cpu_moe_isa_supported(host_f, isa)) {
            SEPPIA_TEST_THROWS(ExpertPool(plan, 128, 128, 4, 2, isa), std::runtime_error);
        }
    }

    kernels::MoeShape shape{};
    shape.hidden = 256;
    shape.inter = 128;
    shape.experts = 4;
    shape.top_k = 2;

    std::vector<uint8_t> h_w13(4u * 256u * 128u);
    std::vector<uint8_t> h_w13_sc(4u * 256u * 16u);
    std::vector<float> h_w13_fac(4u, 1.0f);
    std::vector<uint8_t> h_w2(4u * 256u * 64u);
    std::vector<uint8_t> h_w2_sc(4u * 256u * 8u);
    std::vector<float> h_w2_fac(4u, 1.0f);
    auto fake_dev = [](std::size_t idx) noexcept -> const void* {
        return reinterpret_cast<const void*>(std::uintptr_t{0x10000000u} + idx * std::uintptr_t{0x01000000u});
    };

    const std::array<HostSpanMapping, 6> nv_maps{{
        {fake_dev(0), h_w13.data(), h_w13.size()},
        {fake_dev(1), h_w13_sc.data(), h_w13_sc.size()},
        {fake_dev(2), h_w13_fac.data(), h_w13_fac.size() * sizeof(float)},
        {fake_dev(3), h_w2.data(), h_w2.size()},
        {fake_dev(4), h_w2_sc.data(), h_w2_sc.size()},
        {fake_dev(5), h_w2_fac.data(), h_w2_fac.size() * sizeof(float)},
    }};
    kernels::Expert dev_nv{};
    dev_nv.w13 = fake_dev(0);
    dev_nv.w13_scale = fake_dev(1);
    dev_nv.w13_factor = static_cast<const float*>(fake_dev(2));
    dev_nv.w2 = fake_dev(3);
    dev_nv.w2_scale = fake_dev(4);
    dev_nv.w2_factor = static_cast<const float*>(fake_dev(5));
    dev_nv.w13_format = Fmt::nvfp4;
    dev_nv.w2_format = Fmt::nvfp4;
    dev_nv.gate_up = weights::GateUpLayout::split;

    kernels::Expert resolved{};
    std::array<std::size_t, k_spill_planes> strides{};
    SEPPIA_TEST_CHECK(resolve_host_expert_planes(nv_maps, dev_nv, shape, resolved, strides));
    SEPPIA_TEST_EQ(resolved.w13, h_w13.data());
    SEPPIA_TEST_EQ(resolved.w13_factor, h_w13_fac.data());
    SEPPIA_TEST_EQ(resolved.w2_factor, h_w2_fac.data());
    SEPPIA_TEST_EQ(strides[2], sizeof(float));
    SEPPIA_TEST_EQ(strides[5], sizeof(float));

    const void* foreign_vram_sentinel = fake_dev(99);
    for (std::size_t p = 0; p < 6u; ++p) {
        kernels::Expert bad_nv = dev_nv;
        set_expert_plane_ptr(bad_nv, p, foreign_vram_sentinel);
        SEPPIA_TEST_CHECK(!resolve_host_expert_planes(nv_maps, bad_nv, shape, resolved, strides));
    }

    std::vector<uint8_t> ex_w13(4u * 256u * 256u * 4u / 8u);
    std::vector<uint16_t> ex_w13_suh(256u);
    std::vector<uint16_t> ex_w13_svh(4u * 256u);
    std::vector<uint8_t> ex_w2(4u * 256u * 128u * 3u / 8u);
    std::vector<uint16_t> ex_w2_suh(4u * 128u);
    std::vector<uint16_t> ex_w2_svh(4u * 256u);
    const std::array<HostSpanMapping, 6> ex_maps{{
        {fake_dev(10), ex_w13.data(), ex_w13.size()},
        {fake_dev(11), ex_w13_suh.data(), ex_w13_suh.size() * sizeof(uint16_t)},
        {fake_dev(12), ex_w13_svh.data(), ex_w13_svh.size() * sizeof(uint16_t)},
        {fake_dev(13), ex_w2.data(), ex_w2.size()},
        {fake_dev(14), ex_w2_suh.data(), ex_w2_suh.size() * sizeof(uint16_t)},
        {fake_dev(15), ex_w2_svh.data(), ex_w2_svh.size() * sizeof(uint16_t)},
    }};
    kernels::Expert dev_ex{};
    dev_ex.w13 = fake_dev(10);
    dev_ex.w13_scale = fake_dev(11);
    dev_ex.w13_svh = fake_dev(12);
    dev_ex.w2 = fake_dev(13);
    dev_ex.w2_scale = fake_dev(14);
    dev_ex.w2_svh = fake_dev(15);
    dev_ex.w13_format = Fmt::exl3;
    dev_ex.w2_format = Fmt::exl3;
    dev_ex.gate_up = weights::GateUpLayout::split;
    dev_ex.exl3_w13_bits = 4;
    dev_ex.exl3_w2_bits = 3;
    dev_ex.exl3_codebook = static_cast<uint8_t>(weights::Exl3Codebook::mcg);
    dev_ex.exl3_flags = weights::k_exl3_flag_moe_strips | weights::k_exl3_flag_shared_w13_suh;
    SEPPIA_TEST_CHECK(resolve_host_expert_planes(ex_maps, dev_ex, shape, resolved, strides));
    SEPPIA_TEST_EQ(resolved.w13_scale, ex_w13_suh.data());
    SEPPIA_TEST_EQ(strides[1], std::size_t{0});
    SEPPIA_TEST_EQ(resolved.w13_svh, ex_w13_svh.data());
    SEPPIA_TEST_EQ(resolved.w2_svh, ex_w2_svh.data());

    const auto align_up_256 = [](std::size_t v) noexcept -> std::size_t {
        return (v + 255u) & ~std::size_t{255u};
    };
    const std::array<std::size_t, 6> nv_req{
        256u * 128u,
        256u * 16u,
        sizeof(float),
        256u * 64u,
        256u * 8u,
        sizeof(float),
    };
    std::array<std::size_t, 6> nv_off{};
    std::size_t slab_cursor = 0;
    for (std::size_t p = 0; p < 6u; ++p) {
        nv_off[p] = slab_cursor;
        slab_cursor = align_up_256(slab_cursor + static_cast<std::size_t>(shape.experts) * nv_req[p]);
    }
    for (std::size_t trail_pad : {std::size_t{256u}, std::size_t{73u}}) {
        std::vector<uint8_t> shared_slab(slab_cursor + trail_pad, 0u);
        const auto slab_dev_base = reinterpret_cast<std::uintptr_t>(fake_dev(20));
        const std::array<HostSpanMapping, 1> single_slab_map{{
            {fake_dev(20), shared_slab.data(), shared_slab.size()},
        }};
        kernels::Expert slab_nv{};
        slab_nv.w13_format = Fmt::nvfp4;
        slab_nv.w2_format = Fmt::nvfp4;
        slab_nv.gate_up = weights::GateUpLayout::split;
        for (std::size_t p = 0; p < 6u; ++p) {
            set_expert_plane_ptr(slab_nv, p, reinterpret_cast<const void*>(slab_dev_base + nv_off[p]));
        }
        SEPPIA_TEST_CHECK(
            resolve_host_expert_planes(single_slab_map, slab_nv, shape, resolved, strides));
        for (std::size_t p = 0; p < 6u; ++p) {
            SEPPIA_TEST_EQ(expert_plane_ptr(resolved, p),
                           static_cast<const void*>(shared_slab.data() + nv_off[p]));
            SEPPIA_TEST_EQ(strides[p], nv_req[p]);
        }
    }
    {
        const std::size_t truncated_bytes =
            nv_off[5] + static_cast<std::size_t>(shape.experts) * nv_req[5] - 1u;
        std::vector<uint8_t> trunc_slab(truncated_bytes, 0u);
        const auto slab_dev_base = reinterpret_cast<std::uintptr_t>(fake_dev(21));
        const std::array<HostSpanMapping, 1> trunc_map{{
            {fake_dev(21), trunc_slab.data(), trunc_slab.size()},
        }};
        kernels::Expert slab_nv{};
        slab_nv.w13_format = Fmt::nvfp4;
        slab_nv.w2_format = Fmt::nvfp4;
        slab_nv.gate_up = weights::GateUpLayout::split;
        for (std::size_t p = 0; p < 6u; ++p) {
            set_expert_plane_ptr(slab_nv, p, reinterpret_cast<const void*>(slab_dev_base + nv_off[p]));
        }
        SEPPIA_TEST_CHECK(
            !resolve_host_expert_planes(trunc_map, slab_nv, shape, resolved, strides));
    }
    {
        const std::array<std::size_t, 6> ex_planes{0u, 1u, 6u, 3u, 4u, 7u};
        const std::array<std::size_t, 6> ex_req{
            256u * 256u * 4u / 8u,
            256u * sizeof(uint16_t),
            256u * sizeof(uint16_t),
            256u * 128u * 3u / 8u,
            128u * sizeof(uint16_t),
            256u * sizeof(uint16_t),
        };
        std::array<std::size_t, 6> ex_off{};
        std::size_t ex_cursor = 0;
        for (std::size_t i = 0; i < 6u; ++i) {
            ex_off[i] = ex_cursor;
            const std::size_t mul =
                (ex_planes[i] == 1u) ? std::size_t{1u} : static_cast<std::size_t>(shape.experts);
            ex_cursor = align_up_256(ex_cursor + mul * ex_req[i]);
        }
        std::vector<uint8_t> ex_slab(ex_cursor + 73u, 0u);
        const auto ex_dev_base = reinterpret_cast<std::uintptr_t>(fake_dev(22));
        const std::array<HostSpanMapping, 1> ex_slab_map{{
            {fake_dev(22), ex_slab.data(), ex_slab.size()},
        }};
        kernels::Expert slab_ex = dev_ex;
        for (std::size_t i = 0; i < 6u; ++i) {
            set_expert_plane_ptr(slab_ex, ex_planes[i],
                                 reinterpret_cast<const void*>(ex_dev_base + ex_off[i]));
        }
        SEPPIA_TEST_CHECK(
            resolve_host_expert_planes(ex_slab_map, slab_ex, shape, resolved, strides));
        for (std::size_t i = 0; i < 6u; ++i) {
            const std::size_t p = ex_planes[i];
            SEPPIA_TEST_EQ(expert_plane_ptr(resolved, p),
                           static_cast<const void*>(ex_slab.data() + ex_off[i]));
            SEPPIA_TEST_EQ(strides[p], (p == 1u) ? std::size_t{0u} : ex_req[i]);
        }
    }
}

void test_exact_w2_warm_and_unhappy_mid_epoch_abort() {
    ExpertPoolPlan plan{};
    plan.worker_count = 4;
    ExpertPool pool(plan, 256, 256, 8, 2);

    SplitMix64 rng{0xF00DCAFE1234ULL};
    for (Fmt fmt : {Fmt::iq1_s, Fmt::q2_0, Fmt::nvfp4, Fmt::bf16}) {
        const int hidden = 256;
        const int inter = 256;
        const int experts = 2;
        const WeightFixture wf13_0 = make_fixture(fmt, 2 * inter, hidden, rng);
        const WeightFixture wf13_1 = make_fixture(fmt, 2 * inter, hidden, rng);
        const WeightFixture wf2_0 = make_fixture(fmt, hidden, inter, rng);
        const WeightFixture wf2_1 = make_fixture(fmt, hidden, inter, rng);

        std::vector<uint8_t> w13(wf13_0.data.size() * 2u);
        std::memcpy(w13.data(), wf13_0.data.data(), wf13_0.data.size());
        std::memcpy(w13.data() + wf13_0.data.size(), wf13_1.data.data(), wf13_1.data.size());
        std::vector<uint8_t> w2(wf2_0.data.size() * 2u);
        std::memcpy(w2.data(), wf2_0.data.data(), wf2_0.data.size());
        std::memcpy(w2.data() + wf2_0.data.size(), wf2_1.data.data(), wf2_1.data.size());

        std::vector<uint8_t> w13_sc, w2_sc;
        std::vector<float> w13_fac(2, 1.0f), w2_fac(2, 1.0f);
        if (fmt == Fmt::nvfp4) {
            w13_sc.insert(w13_sc.end(), wf13_0.scale_u8.begin(), wf13_0.scale_u8.end());
            w13_sc.insert(w13_sc.end(), wf13_1.scale_u8.begin(), wf13_1.scale_u8.end());
            w2_sc.insert(w2_sc.end(), wf2_0.scale_u8.begin(), wf2_0.scale_u8.end());
            w2_sc.insert(w2_sc.end(), wf2_1.scale_u8.begin(), wf2_1.scale_u8.end());
        }

        kernels::Expert ex{};
        ex.w13 = w13.data();
        ex.w2 = w2.data();
        ex.w13_format = fmt;
        ex.w2_format = fmt;
        ex.gate_up = weights::GateUpLayout::split;
        if (fmt == Fmt::nvfp4) {
            ex.w13_scale = w13_sc.data();
            ex.w2_scale = w2_sc.data();
            ex.w13_factor = w13_fac.data();
            ex.w2_factor = w2_fac.data();
        }
        const std::array<std::size_t, k_spill_planes> strides{
            wf13_0.data.size(),
            fmt == Fmt::nvfp4 ? wf13_0.scale_u8.size() : 0u,
            fmt == Fmt::nvfp4 ? sizeof(float) : 0u,
            wf2_0.data.size(),
            fmt == Fmt::nvfp4 ? wf2_0.scale_u8.size() : 0u,
            fmt == Fmt::nvfp4 ? sizeof(float) : 0u,
            0u,
            0u,
        };

        kernels::MoeShape shape{};
        shape.hidden = hidden;
        shape.inter = inter;
        shape.experts = experts;
        shape.top_k = 2;
        shape.softcap_act = false;

        std::vector<float> x(2u * hidden, 0.25f);
        std::vector<float> out(4u * hidden, 0.0f);
        const std::array<int32_t, 4> ids{0, 1, 1, -1};
        pool.run_layer(ex, shape, strides, 0, ids, x, out);
        pool.run_layer(ex, shape, strides, 2, ids, x, out);
        for (float v : out) SEPPIA_TEST_CHECK(std::isfinite(v));

        const std::array<int32_t, 4> bad_abort{experts, 1, 0, -1};
        SEPPIA_TEST_THROWS(pool.run_layer(ex, shape, strides, 2, bad_abort, x, out),
                           std::runtime_error);
        pool.run_layer(ex, shape, strides, 2, ids, x, out);
        SEPPIA_TEST_CHECK(std::isfinite(out[0]));

        auto trunc = strides;
        trunc[3] = strides[3] - 1u;
        SEPPIA_TEST_THROWS(pool.run_layer(ex, shape, trunc, 1, ids, x, out), std::runtime_error);
    }
}

}  // namespace

int main() {
    return seppia::test::run("models_spill_all_quants", [] {
        test_all29_two_stage_oracle_and_isa_parity();
        test_format_bit_traps_and_ubsan_edges();
        test_supports_predicates_and_cpuid_matrix();
        test_concurrent_8thread_hammer();
        test_expert_pool_all29_and_heterogeneous_e2e();
        test_isa_selection_sigill_guard_and_host_va_resolution();
        test_exact_w2_warm_and_unhappy_mid_epoch_abort();
    });
}
