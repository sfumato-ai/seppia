#include "l0_harness.h"

#include "core/convert.h"
#include "cuda/arena.h"
#include "cuda/buffer.h"
#include "core/os.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/moe.h"
#include "moe/spill.h"
#include "nn/moe.h"
#include "seppia/weights.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <string_view>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::moe;
using namespace seppia::test::l0;
namespace kdense = seppia::kernels::dense;
namespace kmoe = seppia::kernels::moe;
using Fmt = weights::QuantFormat;

static_assert(weights::k_expert_format_count == 29);

constexpr std::array<Fmt, 29> k_all_formats = {
    Fmt::nvfp4, Fmt::mxfp8, Fmt::bf16, Fmt::fp8, Fmt::fp8_block, Fmt::int8,
    Fmt::q4_0, Fmt::q5_0, Fmt::q8_0, Fmt::q2_k, Fmt::q3_k, Fmt::q4_k, Fmt::q5_k, Fmt::q6_k,
    Fmt::iq4_nl, Fmt::iq4_xs, Fmt::mxfp4, Fmt::exl3, Fmt::q4_1, Fmt::q5_1, Fmt::q2_0,
    Fmt::iq1_s, Fmt::iq1_m, Fmt::iq2_xxs, Fmt::iq2_xs, Fmt::iq2_s, Fmt::iq3_xxs, Fmt::iq3_s,
    Fmt::mxfp8_block32,
};

inline void wr_u16(uint8_t* p, uint16_t v) noexcept { std::memcpy(p, &v, 2); }
inline void wr_u32(uint8_t* p, uint32_t v) noexcept { std::memcpy(p, &v, 4); }

inline float uniform_f32(LockGen& gen, float lo, float hi) noexcept {
    const double u = static_cast<double>(gen.next() >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>(lo + (hi - lo) * u);
}

double rel_l2(std::span<const float> got, std::span<const float> ref) noexcept {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

bool is_q8_format(Fmt fmt) noexcept {
    switch (fmt) {
        case Fmt::q4_0:
        case Fmt::q4_1:
        case Fmt::q5_0:
        case Fmt::q5_1:
        case Fmt::q8_0:
        case Fmt::iq4_nl:
        case Fmt::q2_0:
        case Fmt::q2_k:
        case Fmt::q3_k:
        case Fmt::q4_k:
        case Fmt::q5_k:
        case Fmt::q6_k:
        case Fmt::iq4_xs:
        case Fmt::iq3_s:
        case Fmt::iq3_xxs:
        case Fmt::iq2_s:
        case Fmt::iq2_xs:
        case Fmt::iq2_xxs:
        case Fmt::iq1_s:
        case Fmt::iq1_m:
        case Fmt::int8:
            return true;
        case Fmt::nvfp4:
        case Fmt::mxfp8:
        case Fmt::bf16:
        case Fmt::fp8:
        case Fmt::fp8_block:
        case Fmt::mxfp4:
        case Fmt::exl3:
        case Fmt::mxfp8_block32:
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
            return false;
    }
    return false;
}

uint8_t rand_e4m3(LockGen& gen) noexcept {
    static constexpr uint8_t k_vals[16] = {
        0x20, 0x24, 0x28, 0x2C, 0x30, 0x34, 0x38, 0x3C,
        0xA0, 0xA4, 0xA8, 0xAC, 0xB0, 0xB4, 0xB8, 0xBC,
    };
    return k_vals[gen.next() & 15u];
}

uint8_t rand_e4m3_pos(LockGen& gen) noexcept {
    static constexpr uint8_t k_vals[8] = {0x28, 0x2C, 0x30, 0x34, 0x38, 0x3A, 0x3C, 0x3E};
    return k_vals[gen.next() & 7u];
}

struct MatrixRaw {
    std::vector<uint8_t> data;
    std::vector<uint8_t> scale_u8;
    std::vector<float> scale_f32;
    std::vector<uint16_t> suh;
    std::vector<uint16_t> svh;
};

MatrixRaw build_matrix_raw(Fmt fmt, int rows, int cols, uint8_t exl3_bits, LockGen& gen,
                           Stream stream) {
    MatrixRaw m{};
    auto rand_byte = [&]() noexcept { return static_cast<uint8_t>(gen.next() & 0xFFu); };
    auto rand_scale_f16 = [&](float lo, float hi) noexcept {
        return f32_to_f16(uniform_f32(gen, lo, hi));
    };

    switch (fmt) {
        case Fmt::q4_0:
        case Fmt::iq4_nl: {
            const int nb = cols / 32;
            m.data.resize(static_cast<std::size_t>(rows) * nb * 18u);
            for (int i = 0; i < rows * nb; ++i) {
                uint8_t* p = m.data.data() + static_cast<std::size_t>(i) * 18u;
                wr_u16(p, rand_scale_f16(0.02f, 0.12f));
                for (int j = 2; j < 18; ++j) p[j] = rand_byte();
            }
            break;
        }
        case Fmt::q4_1: {
            const int nb = cols / 32;
            m.data.resize(static_cast<std::size_t>(rows) * nb * 20u);
            for (int i = 0; i < rows * nb; ++i) {
                uint8_t* p = m.data.data() + static_cast<std::size_t>(i) * 20u;
                const float d = uniform_f32(gen, 0.02f, 0.08f);
                wr_u16(p, f32_to_f16(d));
                wr_u16(p + 2, f32_to_f16(-7.5f * d));
                for (int j = 4; j < 20; ++j) p[j] = rand_byte();
            }
            break;
        }
        case Fmt::q5_0: {
            const int nb = cols / 32;
            m.data.resize(static_cast<std::size_t>(rows) * nb * 22u);
            for (int i = 0; i < rows * nb; ++i) {
                uint8_t* p = m.data.data() + static_cast<std::size_t>(i) * 22u;
                wr_u16(p, rand_scale_f16(0.01f, 0.08f));
                for (int j = 2; j < 22; ++j) p[j] = rand_byte();
            }
            break;
        }
        case Fmt::q5_1: {
            const int nb = cols / 32;
            m.data.resize(static_cast<std::size_t>(rows) * nb * 24u);
            for (int i = 0; i < rows * nb; ++i) {
                uint8_t* p = m.data.data() + static_cast<std::size_t>(i) * 24u;
                const float d = uniform_f32(gen, 0.01f, 0.05f);
                wr_u16(p, f32_to_f16(d));
                wr_u16(p + 2, f32_to_f16(-15.5f * d));
                for (int j = 4; j < 24; ++j) p[j] = rand_byte();
            }
            break;
        }
        case Fmt::q8_0: {
            const int nb = cols / 32;
            m.data.resize(static_cast<std::size_t>(rows) * nb * 34u);
            for (int i = 0; i < rows * nb; ++i) {
                uint8_t* p = m.data.data() + static_cast<std::size_t>(i) * 34u;
                wr_u16(p, rand_scale_f16(0.004f, 0.02f));
                for (int j = 2; j < 34; ++j) p[j] = rand_byte();
            }
            break;
        }
        case Fmt::q2_0: {
            const int nb = cols / 64;
            m.data.resize(static_cast<std::size_t>(rows) * nb * 18u);
            for (int i = 0; i < rows * nb; ++i) {
                uint8_t* p = m.data.data() + static_cast<std::size_t>(i) * 18u;
                wr_u16(p, rand_scale_f16(0.04f, 0.20f));
                for (int j = 2; j < 18; ++j) p[j] = rand_byte();
            }
            break;
        }
        case Fmt::q2_k: {
            const int nb = cols / 256;
            m.data.resize(static_cast<std::size_t>(rows) * nb * 84u);
            for (int i = 0; i < rows * nb; ++i) {
                uint8_t* p = m.data.data() + static_cast<std::size_t>(i) * 84u;
                for (int j = 0; j < 80; ++j) p[j] = rand_byte();
                wr_u16(p + 80, rand_scale_f16(0.01f, 0.05f));
                wr_u16(p + 82, rand_scale_f16(0.005f, 0.03f));
            }
            break;
        }
        case Fmt::q3_k: {
            const int nb = cols / 256;
            m.data.resize(static_cast<std::size_t>(rows) * nb * 110u);
            for (int i = 0; i < rows * nb; ++i) {
                uint8_t* p = m.data.data() + static_cast<std::size_t>(i) * 110u;
                for (int j = 0; j < 108; ++j) p[j] = rand_byte();
                wr_u16(p + 108, rand_scale_f16(0.005f, 0.025f));
            }
            break;
        }
        case Fmt::q4_k: {
            const int nb = cols / 256;
            m.data.resize(static_cast<std::size_t>(rows) * nb * 144u);
            for (int i = 0; i < rows * nb; ++i) {
                uint8_t* p = m.data.data() + static_cast<std::size_t>(i) * 144u;
                wr_u16(p, rand_scale_f16(0.003f, 0.012f));
                wr_u16(p + 2, rand_scale_f16(0.002f, 0.008f));
                for (int j = 4; j < 144; ++j) p[j] = rand_byte();
            }
            break;
        }
        case Fmt::q5_k: {
            const int nb = cols / 256;
            m.data.resize(static_cast<std::size_t>(rows) * nb * 176u);
            for (int i = 0; i < rows * nb; ++i) {
                uint8_t* p = m.data.data() + static_cast<std::size_t>(i) * 176u;
                wr_u16(p, rand_scale_f16(0.002f, 0.008f));
                wr_u16(p + 2, rand_scale_f16(0.001f, 0.005f));
                for (int j = 4; j < 176; ++j) p[j] = rand_byte();
            }
            break;
        }
        case Fmt::q6_k: {
            const int nb = cols / 256;
            m.data.resize(static_cast<std::size_t>(rows) * nb * 210u);
            for (int i = 0; i < rows * nb; ++i) {
                uint8_t* p = m.data.data() + static_cast<std::size_t>(i) * 210u;
                for (int j = 0; j < 208; ++j) p[j] = rand_byte();
                wr_u16(p + 208, rand_scale_f16(0.001f, 0.004f));
            }
            break;
        }
        case Fmt::iq4_xs: {
            const int nb = cols / 256;
            m.data.resize(static_cast<std::size_t>(rows) * nb * 136u);
            for (int i = 0; i < rows * nb; ++i) {
                uint8_t* p = m.data.data() + static_cast<std::size_t>(i) * 136u;
                wr_u16(p, rand_scale_f16(0.002f, 0.008f));
                for (int j = 2; j < 136; ++j) p[j] = rand_byte();
            }
            break;
        }
        case Fmt::iq3_s: {
            const int nb = cols / 256;
            m.data.resize(static_cast<std::size_t>(rows) * nb * 110u);
            for (int i = 0; i < rows * nb; ++i) {
                uint8_t* p = m.data.data() + static_cast<std::size_t>(i) * 110u;
                wr_u16(p, rand_scale_f16(0.004f, 0.015f));
                for (int j = 2; j < 110; ++j) p[j] = rand_byte();
            }
            break;
        }
        case Fmt::iq3_xxs: {
            const int nb = cols / 256;
            m.data.resize(static_cast<std::size_t>(rows) * nb * 98u);
            for (int i = 0; i < rows * nb; ++i) {
                uint8_t* p = m.data.data() + static_cast<std::size_t>(i) * 98u;
                wr_u16(p, rand_scale_f16(0.005f, 0.02f));
                for (int j = 2; j < 98; ++j) p[j] = rand_byte();
            }
            break;
        }
        case Fmt::iq2_s: {
            const int nb = cols / 256;
            m.data.resize(static_cast<std::size_t>(rows) * nb * 82u);
            for (int i = 0; i < rows * nb; ++i) {
                uint8_t* p = m.data.data() + static_cast<std::size_t>(i) * 82u;
                wr_u16(p, rand_scale_f16(0.005f, 0.02f));
                for (int j = 2; j < 82; ++j) p[j] = rand_byte();
            }
            break;
        }
        case Fmt::iq2_xs: {
            const int nb = cols / 256;
            m.data.resize(static_cast<std::size_t>(rows) * nb * 74u);
            for (int i = 0; i < rows * nb; ++i) {
                uint8_t* p = m.data.data() + static_cast<std::size_t>(i) * 74u;
                wr_u16(p, rand_scale_f16(0.005f, 0.02f));
                for (int j = 2; j < 74; ++j) p[j] = rand_byte();
            }
            break;
        }
        case Fmt::iq2_xxs: {
            const int nb = cols / 256;
            m.data.resize(static_cast<std::size_t>(rows) * nb * 66u);
            for (int i = 0; i < rows * nb; ++i) {
                uint8_t* p = m.data.data() + static_cast<std::size_t>(i) * 66u;
                wr_u16(p, rand_scale_f16(0.005f, 0.02f));
                for (int j = 2; j < 66; ++j) p[j] = rand_byte();
            }
            break;
        }
        case Fmt::iq1_s: {
            const int nb = cols / 256;
            m.data.resize(static_cast<std::size_t>(rows) * nb * 50u);
            for (int i = 0; i < rows * nb; ++i) {
                uint8_t* p = m.data.data() + static_cast<std::size_t>(i) * 50u;
                wr_u16(p, rand_scale_f16(0.01f, 0.04f));
                for (int j = 2; j < 50; ++j) p[j] = rand_byte();
            }
            break;
        }
        case Fmt::iq1_m: {
            const int nb = cols / 256;
            m.data.resize(static_cast<std::size_t>(rows) * nb * 56u);
            for (int i = 0; i < rows * nb; ++i) {
                uint8_t* p = m.data.data() + static_cast<std::size_t>(i) * 56u;
                for (int j = 0; j < 48; ++j) p[j] = rand_byte();
                const uint16_t db = rand_scale_f16(0.01f, 0.04f);
                uint16_t sc[4];
                for (int s = 0; s < 4; ++s) {
                    sc[s] = static_cast<uint16_t>(gen.next() & 0x0FFFu);
                }
                sc[0] |= static_cast<uint16_t>((db & 0x000Fu) << 12);
                sc[1] |= static_cast<uint16_t>((db & 0x00F0u) << 8);
                sc[2] |= static_cast<uint16_t>((db & 0x0F00u) << 4);
                sc[3] |= static_cast<uint16_t>(db & 0xF000u);
                for (int s = 0; s < 4; ++s) wr_u16(p + 48 + 2 * s, sc[s]);
            }
            break;
        }
        case Fmt::int8: {
            m.data.resize(static_cast<std::size_t>(rows) * cols);
            for (uint8_t& b : m.data) b = rand_byte();
            m.scale_f32.resize(static_cast<std::size_t>(rows));
            for (float& s : m.scale_f32) s = uniform_f32(gen, 0.002f, 0.01f);
            break;
        }
        case Fmt::bf16: {
            m.data.resize(static_cast<std::size_t>(rows) * cols * 2u);
            for (std::size_t i = 0; i < static_cast<std::size_t>(rows) * cols; ++i) {
                wr_u16(m.data.data() + i * 2u, f32_to_bf16(uniform_f32(gen, -0.35f, 0.35f)));
            }
            break;
        }
        case Fmt::fp8: {
            m.data.resize(static_cast<std::size_t>(rows) * cols);
            for (uint8_t& b : m.data) b = rand_e4m3(gen);
            m.scale_f32.resize(static_cast<std::size_t>(rows));
            for (float& s : m.scale_f32) s = uniform_f32(gen, 0.05f, 0.30f);
            break;
        }
        case Fmt::fp8_block: {
            m.data.resize(static_cast<std::size_t>(rows) * cols);
            for (uint8_t& b : m.data) b = rand_e4m3(gen);
            m.scale_f32.resize(static_cast<std::size_t>(rows / 128) * (cols / 128));
            for (float& s : m.scale_f32) s = uniform_f32(gen, 0.05f, 0.30f);
            break;
        }
        case Fmt::mxfp8: {
            m.data.resize(static_cast<std::size_t>(rows) * cols);
            for (uint8_t& b : m.data) b = rand_e4m3(gen);
            m.scale_u8.resize(static_cast<std::size_t>(rows) * (cols / 32));
            for (uint8_t& s : m.scale_u8) s = static_cast<uint8_t>(124 + (gen.next() % 5u));
            break;
        }
        case Fmt::mxfp8_block32: {
            m.data.resize(static_cast<std::size_t>(rows) * cols);
            for (uint8_t& b : m.data) b = rand_e4m3(gen);
            m.scale_u8.resize(static_cast<std::size_t>(rows / 32) * (cols / 32));
            for (uint8_t& s : m.scale_u8) s = static_cast<uint8_t>(124 + (gen.next() % 5u));
            break;
        }
        case Fmt::nvfp4: {
            m.data.resize(static_cast<std::size_t>(rows) * (cols / 2));
            for (uint8_t& b : m.data) b = rand_byte();
            m.scale_u8.resize(static_cast<std::size_t>(rows) * (cols / 16));
            for (uint8_t& s : m.scale_u8) s = rand_e4m3_pos(gen);
            break;
        }
        case Fmt::mxfp4: {
            const int nb = cols / 32;
            m.data.resize(static_cast<std::size_t>(rows) * nb * 17u);
            for (int i = 0; i < rows * nb; ++i) {
                uint8_t* p = m.data.data() + static_cast<std::size_t>(i) * 17u;
                p[0] = static_cast<uint8_t>(123 + (gen.next() % 5u));
                for (int j = 1; j < 17; ++j) p[j] = rand_byte();
            }
            break;
        }
        case Fmt::exl3: {
            const std::size_t n_words =
                (static_cast<std::size_t>(rows) * cols * exl3_bits) / 32u;
            std::vector<uint32_t> raw_tiles(n_words);
            for (uint32_t& w : raw_tiles) {
                w = static_cast<uint32_t>(gen.next()) ^ (static_cast<uint32_t>(gen.next()) << 16);
            }
            DeviceArray<uint32_t> d_raw(raw_tiles);
            DeviceArray<uint32_t> d_strips(n_words);
            kdense::exl3_repack_strips_batched(d_raw.get(), d_strips.get(), 1, rows, cols,
                                               exl3_bits, stream);
            cuda::sync_setup(stream);
            m.data.resize(n_words * sizeof(uint32_t));
            CUDA_CHECK(
                cudaMemcpy(m.data.data(), d_strips.get(), m.data.size(), cudaMemcpyDeviceToHost));
            m.suh.resize(static_cast<std::size_t>(cols));
            for (uint16_t& s : m.suh) s = f32_to_f16((gen.next() & 1u) ? 1.0f : -1.0f);
            m.svh.resize(static_cast<std::size_t>(rows));
            for (uint16_t& s : m.svh) s = f32_to_f16(uniform_f32(gen, -0.12f, 0.12f));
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
            throw std::invalid_argument("unsupported expert spill parity format");
    }
    return m;
}

struct DualExpertSet {
    int hidden = 256;
    int inter = 128;
    int experts = 4;
    int top_k = 2;
    Fmt w13_fmt = Fmt::q4_0;
    Fmt w2_fmt = Fmt::q4_0;
    uint8_t w13_bits = 0;
    uint8_t w2_bits = 0;
    bool softcap = false;

    std::array<std::vector<std::byte>, k_spill_planes> host_planes;
    std::array<cuda::DeviceBuffer, k_spill_planes> dev_planes;
    std::array<std::size_t, k_spill_planes> strides{};
    weights::Expert host_ex{};
    weights::Expert dev_ex{};
    weights::MoeShape shape{};

    void build(Fmt f13, Fmt f2, int h, int i, int e_cnt, int k_cnt, uint8_t b13, uint8_t b2,
               bool sc, LockGen& gen, Stream stream) {
        hidden = h;
        inter = i;
        experts = e_cnt;
        top_k = k_cnt;
        w13_fmt = f13;
        w2_fmt = f2;
        w13_bits = b13;
        w2_bits = b2;
        softcap = sc;

        shape.hidden = hidden;
        shape.inter = inter;
        shape.experts = experts;
        shape.top_k = top_k;
        shape.softcap_act = softcap;
        shape.act = Activation::swiglu;

        auto append_bytes = [](std::vector<std::byte>& dst, const void* src, std::size_t n) {
            const auto* b = static_cast<const std::byte*>(src);
            dst.insert(dst.end(), b, b + n);
        };

        std::vector<uint16_t> shared_suh;
        if (f13 == Fmt::exl3) {
            shared_suh.resize(static_cast<std::size_t>(hidden));
            for (uint16_t& s : shared_suh) s = f32_to_f16((gen.next() & 1u) ? 1.0f : -1.0f);
            append_bytes(host_planes[1], shared_suh.data(), shared_suh.size() * sizeof(uint16_t));
        }

        const int w13_r = 2 * inter;
        for (int e = 0; e < experts; ++e) {
            MatrixRaw m13 = build_matrix_raw(f13, w13_r, hidden, b13, gen, stream);
            strides[0] = m13.data.size();
            append_bytes(host_planes[0], m13.data.data(), m13.data.size());
            if (f13 != Fmt::exl3) {
                if (!m13.scale_u8.empty()) {
                    strides[1] = m13.scale_u8.size();
                    append_bytes(host_planes[1], m13.scale_u8.data(), m13.scale_u8.size());
                } else if (!m13.scale_f32.empty()) {
                    strides[1] = m13.scale_f32.size() * sizeof(float);
                    append_bytes(host_planes[1], m13.scale_f32.data(), strides[1]);
                }
            }
            if (f13 == Fmt::nvfp4) {
                const float fac = uniform_f32(gen, 0.05f, 0.25f);
                strides[2] = sizeof(float);
                append_bytes(host_planes[2], &fac, sizeof(float));
            }
            if (!m13.svh.empty()) {
                strides[6] = m13.svh.size() * sizeof(uint16_t);
                append_bytes(host_planes[6], m13.svh.data(), strides[6]);
            }

            MatrixRaw m2 = build_matrix_raw(f2, hidden, inter, b2, gen, stream);
            strides[3] = m2.data.size();
            append_bytes(host_planes[3], m2.data.data(), m2.data.size());
            if (!m2.scale_u8.empty()) {
                strides[4] = m2.scale_u8.size();
                append_bytes(host_planes[4], m2.scale_u8.data(), m2.scale_u8.size());
            } else if (!m2.scale_f32.empty()) {
                strides[4] = m2.scale_f32.size() * sizeof(float);
                append_bytes(host_planes[4], m2.scale_f32.data(), strides[4]);
            } else if (!m2.suh.empty()) {
                strides[4] = m2.suh.size() * sizeof(uint16_t);
                append_bytes(host_planes[4], m2.suh.data(), strides[4]);
            }
            if (f2 == Fmt::nvfp4) {
                const float fac = uniform_f32(gen, 0.05f, 0.25f);
                strides[5] = sizeof(float);
                append_bytes(host_planes[5], &fac, sizeof(float));
            }
            if (!m2.svh.empty()) {
                strides[7] = m2.svh.size() * sizeof(uint16_t);
                append_bytes(host_planes[7], m2.svh.data(), strides[7]);
            }
        }

        host_ex = {};
        host_ex.w13_format = f13;
        host_ex.w2_format = f2;
        host_ex.gate_up = weights::GateUpLayout::split;
        host_ex.w13_layout = weights::ExpertLayout::row_major;
        host_ex.w2_layout = weights::ExpertLayout::row_major;
        host_ex.exl3_w13_bits = b13;
        host_ex.exl3_w2_bits = b2;
        host_ex.exl3_codebook = (f13 == Fmt::exl3 || f2 == Fmt::exl3)
                                    ? static_cast<uint8_t>(weights::Exl3Codebook::mcg)
                                    : uint8_t{0};
        host_ex.exl3_flags = (f13 == Fmt::exl3 || f2 == Fmt::exl3)
                                 ? static_cast<uint8_t>(weights::k_exl3_flag_moe_strips |
                                                        weights::k_exl3_flag_shared_w13_suh)
                                 : uint8_t{0};
        dev_ex = host_ex;

        for (std::size_t p = 0; p < k_spill_planes; ++p) {
            if (host_planes[p].empty()) continue;
            set_expert_plane_ptr(host_ex, p, host_planes[p].data());
            dev_planes[p] = cuda::DeviceBuffer(host_planes[p].size());
            dev_planes[p].copy_from_host_async(host_planes[p].data(), host_planes[p].size(),
                                               stream);
            set_expert_plane_ptr(dev_ex, p, dev_planes[p].data());
        }
        cuda::sync_setup(stream);
    }
};

std::vector<float> run_gpu_moe_ref(const GpuContext& ctx, const DualExpertSet& ds, int rows,
                                   std::span<const uint16_t> h_x_bf16,
                                   std::span<const int32_t> h_idx,
                                   std::span<const float> h_wts) {
    const int p_count = rows * ds.top_k;
    DeviceArray<uint16_t> d_x(std::vector<uint16_t>(h_x_bf16.begin(), h_x_bf16.end()));
    DeviceArray<int32_t> d_idx(std::vector<int32_t>(h_idx.begin(), h_idx.end()));
    DeviceArray<float> d_wts(std::vector<float>(h_wts.begin(), h_wts.end()));
    DeviceArray<float> d_out(static_cast<std::size_t>(rows) * ds.hidden);
    d_out.zero(ctx.stream.get());

    const kmoe::LaunchConfig pol = nn::moe_launch_config(ctx.facts, ctx.paths);
    if (ds.w13_fmt == Fmt::exl3 && ds.w2_fmt == Fmt::exl3) {
        const std::size_t ws_b = kmoe::exl3_v2_scratch_bytes(rows, ds.shape);
        DeviceArray<uint8_t> d_ws(ws_b);
        const float* d_slots = kmoe::exl3_up_down_slots(
            d_x.get(), rows, d_idx.get(), d_wts.get(), ds.dev_ex, d_ws.get(), ws_b, pol,
            ctx.stream.get(), ds.shape);
        kmoe::exl3_reduce_slots_f32(d_slots, rows, ds.top_k, ds.hidden, d_out.get(),
                                    ctx.stream.get());
    } else {
        const auto wb = kmoe::workspace_bytes(pol, rows, 0, ds.shape);
        DeviceArray<uint8_t> d_scratch(std::max<std::size_t>(wb.scratch_bytes, 256u));
        DeviceArray<uint32_t> d_counters(
            std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64u));
        d_counters.zero(ctx.stream.get());
        kmoe::Workspace ws{d_scratch.get(), d_scratch.bytes(), d_counters.get(),
                           d_counters.bytes()};
        DeviceArray<uint16_t> d_act(static_cast<std::size_t>(p_count) * ds.inter);
        kmoe::up(d_x.get(), rows, d_idx.get(), ds.dev_ex, d_act.get(), pol, ctx.stream.get(),
                 ds.shape, nullptr, &ws);
        kmoe::down(d_act.get(), rows, d_idx.get(), d_wts.get(), ds.dev_ex, nullptr, nullptr,
                   d_out.get(), nullptr, ws, pol, ctx.stream.get(), ds.shape);
    }
    cuda::sync_download(ctx.stream.get());
    std::vector<float> out(static_cast<std::size_t>(rows) * ds.hidden);
    CUDA_CHECK(cudaMemcpy(out.data(), d_out.get(), out.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    return out;
}

std::vector<float> run_cpu_pool_combined(ExpertPool& pool, const DualExpertSet& ds, int rows,
                                         std::span<const float> h_x_f32,
                                         std::span<const int32_t> h_idx,
                                         std::span<const float> h_wts) {
    const std::size_t pairs = static_cast<std::size_t>(rows) * ds.top_k;
    std::vector<float> out_slots(pairs * ds.hidden, 0.0f);
    pool.run_layer(ds.host_ex, ds.shape, ds.strides, rows, h_idx, h_x_f32, out_slots);
    std::vector<float> combined(static_cast<std::size_t>(rows) * ds.hidden, 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < ds.top_k; ++k) {
            const int p = r * ds.top_k + k;
            const float wt = h_wts[static_cast<std::size_t>(p)];
            const float* src = out_slots.data() + static_cast<std::size_t>(p) * ds.hidden;
            float* dst = combined.data() + static_cast<std::size_t>(r) * ds.hidden;
            for (int h = 0; h < ds.hidden; ++h) dst[h] += wt * src[h];
        }
    }
    return combined;
}

void check_pair_parity(const GpuContext& ctx, ExpertPool& pool, Fmt f13, Fmt f2, uint8_t b13,
                       uint8_t b2, bool softcap, std::span<const int> row_counts, LockGen& gen) {
    DualExpertSet ds{};
    ds.build(f13, f2, 256, 256, 4, 2, b13, b2, softcap, gen, ctx.stream.get());

    const bool any_q8 = is_q8_format(f13) || is_q8_format(f2);
    const double max_err = any_q8 ? 2.5e-2 : 8e-3;

    for (int rows : row_counts) {
        const std::size_t x_elems = static_cast<std::size_t>(rows) * ds.hidden;
        std::vector<float> h_xf(x_elems);
        std::vector<uint16_t> h_xb(x_elems);
        for (std::size_t i = 0; i < x_elems; ++i) {
            const float v = bf16_to_f32(f32_to_bf16(uniform_f32(gen, -0.75f, 0.75f)));
            h_xf[i] = v;
            h_xb[i] = f32_to_bf16(v);
        }
        const std::size_t pairs = static_cast<std::size_t>(rows) * ds.top_k;
        std::vector<int32_t> h_idx(pairs);
        std::vector<float> h_wts(pairs);
        for (int r = 0; r < rows; ++r) {
            h_idx[static_cast<std::size_t>(r) * ds.top_k + 0] = r % ds.experts;
            h_idx[static_cast<std::size_t>(r) * ds.top_k + 1] = (r + 1) % ds.experts;
            h_wts[static_cast<std::size_t>(r) * ds.top_k + 0] = 0.6f;
            h_wts[static_cast<std::size_t>(r) * ds.top_k + 1] = 0.4f;
        }

        const std::vector<float> gpu_out = run_gpu_moe_ref(ctx, ds, rows, h_xb, h_idx, h_wts);
        const std::vector<float> cpu_out = run_cpu_pool_combined(pool, ds, rows, h_xf, h_idx, h_wts);
        const double err = rel_l2(cpu_out, gpu_out);
        const std::string_view n13 = weights::name_of(f13);
        const std::string_view n2 = weights::name_of(f2);
        std::printf("  [gpu-vs-cpu] w13=%-13.*s w2=%-13.*s bits=%u/%u sc=%d M=%d rel_l2=%.3e\n",
                    static_cast<int>(n13.size()), n13.data(), static_cast<int>(n2.size()),
                    n2.data(), static_cast<unsigned>(b13), static_cast<unsigned>(b2),
                    softcap ? 1 : 0, rows, err);
        if (!(err <= max_err)) {
            std::fprintf(stderr, "FAIL GPU-vs-CPU parity: %.4e > %.4e\n", err, max_err);
        }
        SEPPIA_TEST_CHECK(err <= max_err);
    }
}

void test_all29_and_heterogeneous_gpu_vs_cpu(const GpuContext& ctx, bool fast_mode) {
    ExpertPoolPlan plan{};
    plan.worker_count = 4;
    ExpertPool pool(plan, 256, 256, 16, 2);

    LockGen gen(0xCAFE2026u);
    const std::vector<int> rows = fast_mode ? std::vector<int>{1, 4} : std::vector<int>{1, 4, 8};

    for (const Fmt fmt : k_all_formats) {
        if (fmt == Fmt::exl3) {
            const std::vector<uint8_t> bits_list =
                fast_mode ? std::vector<uint8_t>{4} : std::vector<uint8_t>{2, 3, 4};
            for (uint8_t b : bits_list) {
                check_pair_parity(ctx, pool, fmt, fmt, b, b, false, rows, gen);
            }
            check_pair_parity(ctx, pool, fmt, fmt, 4, 4, true, std::array<int, 2>{1, 4}, gen);
        } else {
            check_pair_parity(ctx, pool, fmt, fmt, 0, 0, false, rows, gen);
        }
    }

    const std::array<std::pair<Fmt, Fmt>, 6> hetero{{
        {Fmt::q4_0, Fmt::q4_k},
        {Fmt::q2_k, Fmt::iq4_xs},
        {Fmt::nvfp4, Fmt::fp8_block},
        {Fmt::mxfp4, Fmt::q5_k},
        {Fmt::bf16, Fmt::q8_0},
        {Fmt::int8, Fmt::mxfp8_block32},
    }};
    for (const auto& [f13, f2] : hetero) {
        check_pair_parity(ctx, pool, f13, f2, 0, 0, false, rows, gen);
    }
    check_pair_parity(ctx, pool, Fmt::exl3, Fmt::exl3, 4, 3, true, std::array<int, 2>{1, 4}, gen);
}

void test_pinned_host_va_resolution_and_vram_rejection(const GpuContext& ctx) {
    LockGen gen(0xBEEF4444u);
    DualExpertSet nv{};
    nv.build(Fmt::nvfp4, Fmt::nvfp4, 256, 128, 4, 2, 0, 0, false, gen, ctx.stream.get());

    std::vector<cuda::PinnedHost> pinned;
    weights::Expert dev_ex = nv.host_ex;
    for (std::size_t p = 0; p < k_spill_planes; ++p) {
        if (nv.host_planes[p].empty()) continue;
        cuda::PinnedHost buf(nv.host_planes[p].size());
        std::memcpy(buf.data(), nv.host_planes[p].data(), nv.host_planes[p].size());
        set_expert_plane_ptr(dev_ex, p, buf.device_ptr());
        pinned.push_back(std::move(buf));
    }

    weights::Expert resolved{};
    std::array<std::size_t, k_spill_planes> strides{};
    SEPPIA_TEST_CHECK(resolve_pinned_host_experts(pinned, dev_ex, nv.shape, resolved, strides));
    SEPPIA_TEST_EQ(strides[2], sizeof(float));
    SEPPIA_TEST_EQ(strides[5], sizeof(float));

    ExpertPoolPlan plan{};
    plan.worker_count = 2;
    ExpertPool pool(plan, 256, 128, 4, 2);
    const std::vector<float> x(256u, 0.25f);
    const std::array<int32_t, 2> ids{0, 2};
    std::vector<float> out(512u, 0.0f);
    pool.run_layer(resolved, nv.shape, strides, 1, ids, x, out);
    for (float v : out) SEPPIA_TEST_CHECK(std::isfinite(v));

    cuda::DeviceBuffer vram_sentinel(4096u);
    for (std::size_t p = 0; p < 6u; ++p) {
        weights::Expert bad_ex = dev_ex;
        set_expert_plane_ptr(bad_ex, p, vram_sentinel.data());
        SEPPIA_TEST_CHECK(!resolve_pinned_host_experts(pinned, bad_ex, nv.shape, resolved, strides));
    }

    DualExpertSet exl{};
    exl.build(Fmt::exl3, Fmt::exl3, 256, 128, 4, 2, 4, 3, false, gen, ctx.stream.get());
    std::vector<cuda::PinnedHost> exl_pin;
    weights::Expert exl_dev = exl.host_ex;
    for (std::size_t p = 0; p < k_spill_planes; ++p) {
        if (exl.host_planes[p].empty()) continue;
        cuda::PinnedHost buf(exl.host_planes[p].size());
        std::memcpy(buf.data(), exl.host_planes[p].data(), exl.host_planes[p].size());
        set_expert_plane_ptr(exl_dev, p, buf.device_ptr());
        exl_pin.push_back(std::move(buf));
    }
    SEPPIA_TEST_CHECK(resolve_pinned_host_experts(exl_pin, exl_dev, exl.shape, resolved, strides));
    SEPPIA_TEST_EQ(strides[1], std::size_t{0});
    SEPPIA_TEST_CHECK(resolved.w13_scale != nullptr && resolved.w13_svh != nullptr &&
                      resolved.w2_svh != nullptr);
    pool.run_layer(resolved, exl.shape, strides, 1, ids, x, out);
    for (float v : out) SEPPIA_TEST_CHECK(std::isfinite(v));
}

void test_multiplane_spill_moe_lifecycle(const GpuContext& ctx) {
    LockGen gen(0x77779999u);
    struct Case {
        Fmt f13;
        Fmt f2;
        uint8_t b13;
        uint8_t b2;
        bool unpinned;
    };
    const std::array<Case, 6> cases{{
        {Fmt::q4_k, Fmt::q4_k, 0, 0, true},
        {Fmt::fp8_block, Fmt::fp8_block, 0, 0, false},
        {Fmt::mxfp8_block32, Fmt::mxfp8_block32, 0, 0, false},
        {Fmt::nvfp4, Fmt::nvfp4, 0, 0, true},
        {Fmt::q4_k, Fmt::iq4_xs, 0, 0, false},
        {Fmt::exl3, Fmt::exl3, 4, 3, false},
    }};

    for (const Case& tc : cases) {
        DualExpertSet ds{};
        ds.build(tc.f13, tc.f2, 256, 256, 6, 2, tc.b13, tc.b2, false, gen, ctx.stream.get());

        SpillConfig scfg{};
        scfg.device_id = 0;
        scfg.max_decode_rows = 8;
        scfg.use_vmm = true;
        SpillLayerSpec ld{};
        ld.layer = 0;
        ld.vram_slots = 3;
        ld.plane_strides = ds.strides;
        ld.host_experts = ds.host_ex;
        ld.shape = ds.shape;
        ld.is_host_unpinned = tc.unpinned;
        scfg.layers.push_back(ld);

        auto spill = Spill::create(scfg, ctx.facts, ctx.stream.get());
        SEPPIA_TEST_CHECK(spill != nullptr);
        const weights::Expert gpu_view = spill->layer_gpu_view(0);
        SEPPIA_TEST_CHECK(gpu_view.w13 != nullptr && gpu_view.w2 != nullptr);
        if (tc.f13 == Fmt::nvfp4) {
            SEPPIA_TEST_CHECK(gpu_view.w13_scale != nullptr && gpu_view.w13_factor != nullptr &&
                              gpu_view.w2_scale != nullptr && gpu_view.w2_factor != nullptr);
        }
        if (tc.f13 == Fmt::exl3) {
            SEPPIA_TEST_CHECK(gpu_view.w13_scale != nullptr && gpu_view.w13_svh != nullptr &&
                              gpu_view.w2_scale != nullptr && gpu_view.w2_svh != nullptr);
        }

        const int rows = 2;
        const std::size_t x_elems = static_cast<std::size_t>(rows) * ds.hidden;
        std::vector<float> h_xf(x_elems);
        std::vector<uint16_t> h_xb(x_elems);
        for (std::size_t i = 0; i < x_elems; ++i) {
            const float v = bf16_to_f32(f32_to_bf16(uniform_f32(gen, -0.7f, 0.7f)));
            h_xf[i] = v;
            h_xb[i] = f32_to_bf16(v);
        }
        const std::vector<int32_t> h_idx =
            (tc.f13 == Fmt::exl3) ? std::vector<int32_t>{3, 4, 4, 5}
                                  : std::vector<int32_t>{0, 3, 2, 5};
        const std::vector<float> h_wts{0.55f, 0.45f, 0.60f, 0.40f};
        const std::vector<float> ref = run_gpu_moe_ref(ctx, ds, rows, h_xb, h_idx, h_wts);

        DeviceArray<uint16_t> d_x(h_xb);
        DeviceArray<int32_t> d_idx(h_idx);
        DeviceArray<int32_t> d_remapped(h_idx.size());
        DeviceArray<float> d_wts(h_wts);
        DeviceArray<float> d_out(x_elems);
        d_out.zero(ctx.stream.get());

        spill->start_window(ctx.stream.get());
        spill->record_layer_ring(0, rows, d_idx.get(), d_remapped.get(), d_x.get(),
                                 ctx.stream.get(), false);

        if (tc.f13 != Fmt::exl3) {
            const kmoe::LaunchConfig pol = nn::moe_launch_config(ctx.facts, ctx.paths);
            const auto wb = kmoe::workspace_bytes(pol, rows, 0, ds.shape);
            DeviceArray<uint8_t> d_scratch(std::max<std::size_t>(wb.scratch_bytes, 256u));
            DeviceArray<uint32_t> d_counters(
                std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64u));
            d_counters.zero(ctx.stream.get());
            kmoe::Workspace ws{d_scratch.get(), d_scratch.bytes(), d_counters.get(),
                               d_counters.bytes()};
            DeviceArray<uint16_t> d_act(static_cast<std::size_t>(rows) * ds.top_k * ds.inter);
            kmoe::up(d_x.get(), rows, d_remapped.get(), gpu_view, d_act.get(), pol,
                     ctx.stream.get(), ds.shape, nullptr, &ws);
            kmoe::down(d_act.get(), rows, d_remapped.get(), d_wts.get(), gpu_view, nullptr, nullptr,
                       d_out.get(), nullptr, ws, pol, ctx.stream.get(), ds.shape);
        }

        spill->record_layer_merge(0, rows, d_idx.get(), d_wts.get(), d_out.get(), false, nullptr, 0,
                                  ctx.stream.get(), false);
        spill->after_graph_launch(ctx.stream.get());
        spill->settle_accepted(rows);
        cuda::sync_download(ctx.stream.get());

        std::vector<float> got(x_elems);
        CUDA_CHECK(cudaMemcpy(got.data(), d_out.get(), got.size() * sizeof(float),
                              cudaMemcpyDeviceToHost));
        const double err = rel_l2(got, ref);
        const double max_err = (is_q8_format(tc.f13) || is_q8_format(tc.f2)) ? 2.5e-2 : 8e-3;
        const std::string_view n13 = weights::name_of(tc.f13);
        const std::string_view n2 = weights::name_of(tc.f2);
        std::printf("  [spill-moe] w13=%-13.*s w2=%-13.*s unpinned=%d rel_l2=%.3e\n",
                    static_cast<int>(n13.size()), n13.data(), static_cast<int>(n2.size()),
                    n2.data(), tc.unpinned ? 1 : 0, err);
        SEPPIA_TEST_CHECK(err <= max_err);
        SEPPIA_TEST_CHECK(spill->stats().cpu_misses > 0u);

        {
            auto guard =
                spill->start_prefill(spill->crossover_tokens() + 32, 0, ctx.stream.get());
            SEPPIA_TEST_CHECK(guard.is_staged());
            const auto stage = guard.stage_layer(0, ctx.stream.get());
            SEPPIA_TEST_CHECK(stage.staged_experts.w13 != nullptr &&
                              stage.staged_experts.w2 != nullptr);
            if (tc.f13 == Fmt::nvfp4) {
                SEPPIA_TEST_CHECK(stage.staged_experts.w13_scale != nullptr &&
                                  stage.staged_experts.w13_factor != nullptr);
            }
            if (tc.f13 == Fmt::exl3) {
                SEPPIA_TEST_CHECK(stage.staged_experts.w13_scale == gpu_view.w13_scale &&
                                  stage.staged_experts.w13_svh != nullptr &&
                                  stage.staged_experts.w2_svh != nullptr);
            }
        }
    }
}

void test_zero_padding_measure_runtime_parity(GpuContext& ctx) {
    LockGen gen(0x740740740ULL);
    const Stream stream = ctx.stream.get();
    constexpr int k_hidden = 256;
    constexpr int k_inter = 128;
    constexpr int k_experts = 64;
    constexpr int k_top_k = 2;
    constexpr int k_vram_slots = 8;

    {
        nn::Ctx m = nn::Ctx::measure();
        const auto r_dec = nn::route_spill_moe(m, false, 16, nullptr);
        SEPPIA_TEST_CHECK(r_dec.run_decode && !r_dec.run_prefill);
        const auto r_pf_small = nn::route_spill_moe(m, true, 16, nullptr);
        SEPPIA_TEST_CHECK(r_pf_small.run_decode && r_pf_small.run_prefill);
        const auto r_pf_large = nn::route_spill_moe(m, true, 48, nullptr);
        SEPPIA_TEST_CHECK(!r_pf_large.run_decode && r_pf_large.run_prefill);

        const auto sp = nn::stage_spill_prefill(m, nullptr, 0, 16, k_top_k);
        SEPPIA_TEST_CHECK(!sp.top_idx.empty());
        SEPPIA_TEST_CHECK(sp.stage_ptr() != nullptr);
    }

    struct FormatCase {
        Fmt fmt;
        const char* label;
    };
    std::vector<FormatCase> cases = {
        {Fmt::q4_k, "q4_k"},
        {Fmt::bf16, "bf16"},
    };
    if (ctx.facts.has_fp8) cases.push_back({Fmt::fp8, "fp8"});

    constexpr int k_lora_rank = 8;
    DeviceArray<uint16_t> d_lora_a(static_cast<std::size_t>(k_experts) * k_lora_rank * k_hidden);
    DeviceArray<uint16_t> d_lora_b(static_cast<std::size_t>(k_experts) * k_inter * k_lora_rank);
    d_lora_a.zero(stream);
    d_lora_b.zero(stream);
    kmoe::ExpertLora lora_up{};
    lora_up.n_w1 = 1;
    lora_up.w1[0] = kmoe::LoraProj{
        .a = d_lora_a.get(),
        .b = d_lora_b.get(),
        .a_experts = k_experts,
        .b_experts = k_experts,
        .rank = k_lora_rank,
        .scale = 0.05f,
    };

    std::vector<uint16_t> h_router_w(static_cast<std::size_t>(k_experts) * k_hidden);
    for (uint16_t& w : h_router_w) w = f32_to_bf16(uniform_f32(gen, -0.05f, 0.05f));
    DeviceArray<uint16_t> d_router_w(h_router_w);

    for (const FormatCase& fc : cases) {
        DualExpertSet ds{};
        ds.build(fc.fmt, fc.fmt, k_hidden, k_inter, k_experts, k_top_k, 0, 0, false, gen, stream);

        SpillConfig scfg{};
        scfg.device_id = 0;
        scfg.max_decode_rows = moe::k_spill_max_decode_rows;
        scfg.use_vmm = false;
        scfg.layers.push_back(SpillLayerSpec{
            .layer = 0,
            .vram_slots = k_vram_slots,
            .plane_strides = ds.strides,
            .host_experts = ds.host_ex,
            .shape = ds.shape,
        });
        auto spill = Spill::create(scfg, ctx.facts, stream);
        const weights::Expert gpu_view = spill->layer_gpu_view(0);

        for (int tokens : {16, 48}) {
            std::vector<uint16_t> h_x(static_cast<std::size_t>(tokens) * k_hidden);
            for (uint16_t& v : h_x) v = f32_to_bf16(uniform_f32(gen, -0.5f, 0.5f));
            std::vector<float> h_logits(static_cast<std::size_t>(tokens) * k_experts, -5.0f);
            for (int t = 0; t < tokens; ++t) {
                h_logits[static_cast<std::size_t>(t) * k_experts + ((t * 7 + 1) % k_experts)] =
                    3.0f;
                h_logits[static_cast<std::size_t>(t) * k_experts + ((t * 11 + 52) % k_experts)] =
                    2.5f;
            }
            DeviceArray<uint16_t> d_x(h_x);
            DeviceArray<float> d_logits(h_logits);
            DeviceArray<uint16_t> d_out(static_cast<std::size_t>(tokens) * k_hidden);
            DeviceArray<uint16_t> d_down(static_cast<std::size_t>(tokens) * k_top_k * k_hidden);
            DeviceArray<float> d_wts(static_cast<std::size_t>(tokens) * k_top_k);
            DeviceArray<int32_t> d_top_idx(static_cast<std::size_t>(tokens) * k_top_k);

            auto guard = spill->start_prefill(spill->crossover_tokens() + 64, 0, stream);
            SEPPIA_TEST_CHECK(guard.is_staged());
            const auto stage = guard.stage_layer(0, stream);
            SEPPIA_TEST_CHECK(stage.wave_count >= 2);

            for (bool with_lora_up : {false, true}) {
                for (bool precomputed_logits : {false, true}) {
                    for (bool provide_top_idx : {false, true}) {
                        nn::MoE moe{gpu_view,
                                    reinterpret_cast<const Bf16*>(d_router_w.get()),
                                    nullptr,
                                    &ctx.facts,
                                    &ctx.paths,
                                    ds.shape};
                        moe.lora = with_lora_up ? &lora_up : nullptr;

                        weights::PrefillMissStage dummy_stage{};
                        nn::Ctx m = nn::Ctx::measure();
                        auto m_logits = precomputed_logits ? m.alloc<float>(tokens, k_experts)
                                                           : nn::Tensor<float>{};
                        auto m_top_idx = provide_top_idx ? m.alloc<int32_t>(tokens, k_top_k)
                                                         : nn::Tensor<int32_t>{};
                        moe.prefill(m, nn::MoePrefillArgs{
                                           .x = {nullptr, tokens, k_hidden},
                                           .router_logits = m_logits,
                                           .out = {nullptr, tokens, k_hidden},
                                           .score = RouterScore::softmax,
                                           .prefill_miss_stage = &dummy_stage,
                                           .top_idx_out = m_top_idx,
                                       });
                        const std::size_t exact_bytes = m.total_bytes();
                        SEPPIA_TEST_CHECK(exact_bytes > 0u);
                        cuda::Arena arena(exact_bytes);
                        nn::Ctx r = nn::Ctx::over(arena.data(), exact_bytes, stream);
                        auto r_logits = precomputed_logits ? r.alloc<float>(tokens, k_experts)
                                                           : nn::Tensor<float>{};
                        if (precomputed_logits) {
                            CUDA_CHECK(cudaMemcpyAsync(r_logits.data, d_logits.get(),
                                                       d_logits.bytes(), cudaMemcpyDeviceToDevice,
                                                       stream));
                        }
                        auto r_top_idx = provide_top_idx ? r.alloc<int32_t>(tokens, k_top_k)
                                                         : nn::Tensor<int32_t>{};
                        moe.prefill(r, nn::MoePrefillArgs{
                                           .x = {reinterpret_cast<const Bf16*>(d_x.get()), tokens,
                                                 k_hidden},
                                           .router_logits = r_logits,
                                           .out = {reinterpret_cast<Bf16*>(d_out.get()), tokens,
                                                   k_hidden},
                                           .score = RouterScore::softmax,
                                           .prefill_miss_stage = &stage,
                                           .top_idx_out = r_top_idx,
                                       });
                        SEPPIA_TEST_CHECK(r.total_bytes() <= exact_bytes);

                        nn::Ctx mr = nn::Ctx::measure();
                        auto mr_logits = precomputed_logits ? mr.alloc<float>(tokens, k_experts)
                                                            : nn::Tensor<float>{};
                        auto mr_top_idx = provide_top_idx ? mr.alloc<int32_t>(tokens, k_top_k)
                                                          : nn::Tensor<int32_t>{};
                        moe.prefill_routed(mr, nn::MoePrefillArgs{
                                                   .x = {nullptr, tokens, k_hidden},
                                                   .router_logits = mr_logits,
                                                   .down_out = {nullptr, tokens * k_top_k,
                                                                k_hidden},
                                                   .wts_out = {nullptr, tokens, k_top_k},
                                                   .score = RouterScore::softmax,
                                                   .prefill_miss_stage = &dummy_stage,
                                                   .top_idx_out = mr_top_idx,
                                               });
                        const std::size_t exact_routed = mr.total_bytes();
                        cuda::Arena arena_r(exact_routed);
                        nn::Ctx rr = nn::Ctx::over(arena_r.data(), exact_routed, stream);
                        auto rr_logits = precomputed_logits ? rr.alloc<float>(tokens, k_experts)
                                                            : nn::Tensor<float>{};
                        if (precomputed_logits) {
                            CUDA_CHECK(cudaMemcpyAsync(rr_logits.data, d_logits.get(),
                                                       d_logits.bytes(), cudaMemcpyDeviceToDevice,
                                                       stream));
                        }
                        auto rr_top_idx = provide_top_idx ? rr.alloc<int32_t>(tokens, k_top_k)
                                                          : nn::Tensor<int32_t>{};
                        moe.prefill_routed(
                            rr, nn::MoePrefillArgs{
                                    .x = {reinterpret_cast<const Bf16*>(d_x.get()), tokens,
                                          k_hidden},
                                    .router_logits = rr_logits,
                                    .down_out = {reinterpret_cast<Bf16*>(d_down.get()),
                                                 tokens * k_top_k, k_hidden},
                                    .wts_out = {d_wts.get(), tokens, k_top_k},
                                    .score = RouterScore::softmax,
                                    .prefill_miss_stage = &stage,
                                    .top_idx_out = rr_top_idx,
                                });
                        SEPPIA_TEST_CHECK(rr.total_bytes() <= exact_routed);
                    }
                }
            }
            cuda::sync_setup(stream);

            if (fc.fmt == Fmt::q4_k) {
                nn::MoE moe{gpu_view,
                            reinterpret_cast<const Bf16*>(d_router_w.get()),
                            nullptr,
                            &ctx.facts,
                            &ctx.paths,
                            ds.shape};
                nn::Ctx m_ok = nn::Ctx::measure();
                moe.prefill(m_ok, nn::MoePrefillArgs{
                                      .x = {nullptr, tokens, k_hidden},
                                      .router_logits = {nullptr, tokens, k_experts},
                                      .out = {nullptr, tokens, k_hidden},
                                      .top_idx_out = {nullptr, tokens, k_top_k},
                                  });
                nn::Ctx mr_ok = nn::Ctx::measure();
                moe.prefill_routed(mr_ok, nn::MoePrefillArgs{
                                              .x = {nullptr, tokens, k_hidden},
                                              .router_logits = {nullptr, tokens, k_experts},
                                              .down_out = {nullptr, tokens * k_top_k, k_hidden},
                                              .wts_out = {nullptr, tokens, k_top_k},
                                              .top_idx_out = {nullptr, tokens, k_top_k},
                                          });
                cuda::Arena scratch_chk(std::max(m_ok.total_bytes(), mr_ok.total_bytes()));
                {
                    nn::Ctx rt = nn::Ctx::over(scratch_chk.data(), scratch_chk.capacity_bytes(),
                                               stream);
                    SEPPIA_TEST_THROWS(
                        moe.prefill(rt, nn::MoePrefillArgs{
                                            .x = {reinterpret_cast<const Bf16*>(d_x.get()), tokens,
                                                  k_hidden},
                                            .router_logits = {nullptr, tokens, k_experts},
                                            .out = {reinterpret_cast<Bf16*>(d_out.get()), tokens,
                                                    k_hidden},
                                        }),
                        std::invalid_argument);
                    SEPPIA_TEST_THROWS(
                        moe.prefill(rt, nn::MoePrefillArgs{
                                            .x = {reinterpret_cast<const Bf16*>(d_x.get()), tokens,
                                                  k_hidden},
                                            .router_logits = {d_logits.get(), tokens, k_experts},
                                            .out = {reinterpret_cast<Bf16*>(d_out.get()), tokens,
                                                    k_hidden},
                                            .top_idx_out = {nullptr, tokens, k_top_k},
                                        }),
                        std::invalid_argument);
                    SEPPIA_TEST_THROWS(
                        moe.prefill_routed(rt, nn::MoePrefillArgs{
                                                   .x = {reinterpret_cast<const Bf16*>(d_x.get()),
                                                         tokens, k_hidden},
                                                   .router_logits = {nullptr, tokens, k_experts},
                                                   .down_out = {reinterpret_cast<Bf16*>(d_down.get()),
                                                                tokens * k_top_k, k_hidden},
                                                   .wts_out = {d_wts.get(), tokens, k_top_k},
                                               }),
                        std::invalid_argument);
                    SEPPIA_TEST_THROWS(
                        moe.prefill_routed(rt, nn::MoePrefillArgs{
                                                   .x = {reinterpret_cast<const Bf16*>(d_x.get()),
                                                         tokens, k_hidden},
                                                   .router_logits = {d_logits.get(), tokens,
                                                                     k_experts},
                                                   .down_out = {reinterpret_cast<Bf16*>(d_down.get()),
                                                                tokens * k_top_k, k_hidden},
                                                   .wts_out = {d_wts.get(), tokens, k_top_k},
                                                   .top_idx_out = {nullptr, tokens, k_top_k},
                                               }),
                        std::invalid_argument);
                }
                {
                    nn::Ctx bm = nn::Ctx::measure();
                    SEPPIA_TEST_THROWS(
                        moe.prefill(bm, nn::MoePrefillArgs{
                                            .x = {nullptr, tokens, k_hidden},
                                            .router_logits = {nullptr, tokens + 1, k_experts},
                                            .out = {nullptr, tokens, k_hidden},
                                        }),
                        std::invalid_argument);
                    SEPPIA_TEST_THROWS(
                        moe.prefill(bm, nn::MoePrefillArgs{
                                            .x = {nullptr, tokens, k_hidden},
                                            .out = {nullptr, tokens, k_hidden},
                                            .top_idx_out = {nullptr, tokens, k_top_k + 1},
                                        }),
                        std::invalid_argument);
                    nn::Ctx br = nn::Ctx::over(scratch_chk.data(), scratch_chk.capacity_bytes(),
                                               stream);
                    SEPPIA_TEST_THROWS(
                        moe.prefill_routed(br, nn::MoePrefillArgs{
                                                   .x = {reinterpret_cast<const Bf16*>(d_x.get()),
                                                         tokens, k_hidden},
                                                   .router_logits = {d_logits.get(), tokens,
                                                                     k_experts - 1},
                                                   .down_out = {reinterpret_cast<Bf16*>(d_down.get()),
                                                                tokens * k_top_k, k_hidden},
                                                   .wts_out = {d_wts.get(), tokens, k_top_k},
                                               }),
                        std::invalid_argument);
                    SEPPIA_TEST_THROWS(
                        moe.prefill_routed(br, nn::MoePrefillArgs{
                                                   .x = {reinterpret_cast<const Bf16*>(d_x.get()),
                                                         tokens, k_hidden},
                                                   .router_logits = {d_logits.get(), tokens,
                                                                     k_experts},
                                                   .down_out = {reinterpret_cast<Bf16*>(d_down.get()),
                                                                tokens * k_top_k, k_hidden},
                                                   .wts_out = {d_wts.get(), tokens, k_top_k},
                                                   .top_idx_out = {d_top_idx.get(), tokens - 1,
                                                                   k_top_k},
                                               }),
                        std::invalid_argument);
                }
            }
        }

        const auto wb = kmoe::workspace_bytes(nn::moe_launch_config(ctx.facts, ctx.paths),
                                              moe::k_spill_max_decode_rows, 48, ds.shape);
        DeviceArray<uint8_t> d_mws_sc(std::max<std::size_t>(wb.scratch_bytes, 4096u));
        auto d_mws_cnt = DeviceArray<uint32_t>::zeroed(
            std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64u));
        const kmoe::Workspace mws{d_mws_sc.get(), d_mws_sc.bytes(), d_mws_cnt.get(),
                                  d_mws_cnt.bytes()};
        const auto rwb = kdense::router_workspace_bytes(moe::k_spill_max_decode_rows, k_experts);
        DeviceArray<uint8_t> d_rws_sc(std::max<std::size_t>(rwb.scratch_bytes, 4096u));
        auto d_rws_cnt = DeviceArray<uint32_t>::zeroed(
            std::max<std::size_t>(rwb.counter_bytes / sizeof(uint32_t), 64u));
        const kdense::Workspace rws{d_rws_sc.get(), d_rws_sc.bytes(), d_rws_cnt.get(),
                                    d_rws_cnt.bytes()};

        nn::MoeLayerWeights mw{};
        mw.router_w = reinterpret_cast<const Bf16*>(d_router_w.get());
        mw.experts = gpu_view;
        mw.spill_index = 0;

        for (int tokens : {16, 48}) {
            DeviceArray<uint16_t> d_x(static_cast<std::size_t>(tokens) * k_hidden);
            DeviceArray<uint16_t> d_h(static_cast<std::size_t>(tokens) * k_hidden);
            d_x.zero(stream);
            d_h.zero(stream);

            nn::MoeLayerArgs m_args{};
            m_args.facts = &ctx.facts;
            m_args.paths = &ctx.paths;
            m_args.shape = ds.shape;
            m_args.x = {nullptr, tokens, k_hidden};
            m_args.h = {nullptr, tokens, k_hidden};
            m_args.is_prefill = true;
            m_args.router_ws = rws;
            m_args.moe_ws = mws;
            m_args.spill_moe = spill.get();
            m_args.active_spill_prefill = nullptr;

            nn::Ctx m = nn::Ctx::measure();
            nn::run_moe_layer(m, mw, m_args);
            const std::size_t exact_layer_bytes = m.total_bytes();
            SEPPIA_TEST_CHECK(exact_layer_bytes > 0u);
            cuda::Arena layer_arena(exact_layer_bytes);

            for (bool staged_mode : {false, true}) {
                auto pf_scope =
                    spill->start_prefill(staged_mode ? (spill->crossover_tokens() + 64) : 1, 0,
                                         stream);
                SEPPIA_TEST_EQ(pf_scope.is_staged(), staged_mode);
                nn::MoeLayerArgs r_args = m_args;
                r_args.x = {reinterpret_cast<const Bf16*>(d_x.get()), tokens, k_hidden};
                r_args.h = {reinterpret_cast<Bf16*>(d_h.get()), tokens, k_hidden};
                r_args.active_spill_prefill = &pf_scope;
                if (!staged_mode && tokens <= moe::k_spill_max_decode_rows) {
                    spill->start_window(stream);
                }
                nn::Ctx r = nn::Ctx::over(layer_arena.data(), exact_layer_bytes, stream);
                nn::run_moe_layer(r, mw, r_args);
                SEPPIA_TEST_CHECK(r.total_bytes() <= exact_layer_bytes);
                if (!staged_mode && tokens <= moe::k_spill_max_decode_rows) {
                    spill->after_graph_launch(stream);
                    spill->settle_accepted(tokens);
                }
                cuda::sync_setup(stream);
            }
        }
        std::printf("  [zero-pad-parity] fmt=%s PASS\n", fc.label);
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool fast_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") fast_mode = true;
    }
    if (!require_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_moe_spill_parity", [&] {
        GpuContext ctx{};
        test_all29_and_heterogeneous_gpu_vs_cpu(ctx, fast_mode);
        test_pinned_host_va_resolution_and_vram_rejection(ctx);
        test_multiplane_spill_moe_lifecycle(ctx);
        test_zero_padding_measure_runtime_parity(ctx);
    });
}
