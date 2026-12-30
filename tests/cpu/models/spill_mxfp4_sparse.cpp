#include "core/convert.h"
#include "core/os.h"
#include "core/perf.h"
#include "models/common/footprint.h"
#include "moe/cpu_pool.h"
#include "models/nemochonk/names.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::moe;
namespace nemochonk = seppia::models::nemochonk;

constexpr std::size_t k_mxfp4_block_bytes = 17;
constexpr std::array<double, 16> k_e2m1_f64 = {
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

struct SplitMix64 {
    uint64_t s = 0x51A7BEEF12345678ULL;
    uint64_t next() noexcept {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) noexcept {
        const double u = static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

std::vector<uint8_t> make_mxfp4_matrix(SplitMix64& rng, int rows, int cols,
                                       bool extreme_scales = false) {
    const int nblocks = cols / 32;
    std::vector<uint8_t> out(static_cast<std::size_t>(rows) * nblocks * k_mxfp4_block_bytes);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nblocks; ++b) {
            uint8_t* const p =
                out.data() + (static_cast<std::size_t>(r) * nblocks + b) * k_mxfp4_block_bytes;
            uint8_t e = static_cast<uint8_t>(123 + (rng.next() % 7u));
            if (extreme_scales && ((r + b) % 7 == 0)) {
                constexpr uint8_t k_edge[4] = {0x00, 0x01, 0x7E, 0x80};
                e = k_edge[(r + b) & 3];
            }
            p[0] = e;
            for (int j = 0; j < 16; ++j) p[1 + j] = static_cast<uint8_t>(rng.next() & 0xFFu);
        }
    }
    return out;
}

std::vector<uint8_t> make_biased_w1_mxfp4(SplitMix64& rng, int inter, int hidden,
                                          double target_zero_frac) {
    const int nblocks = hidden / 32;
    std::vector<uint8_t> out(static_cast<std::size_t>(inter) * nblocks * k_mxfp4_block_bytes);
    for (int r = 0; r < inter; ++r) {
        const bool force_neg =
            target_zero_frac >= 1.0
                ? true
                : (target_zero_frac <= 0.0
                       ? false
                       : (static_cast<double>(((static_cast<uint32_t>(r) * 2654435761u) >> 16) %
                                              1000u) /
                              1000.0 <
                          target_zero_frac));
        for (int b = 0; b < nblocks; ++b) {
            uint8_t* const p =
                out.data() + (static_cast<std::size_t>(r) * nblocks + b) * k_mxfp4_block_bytes;
            p[0] = static_cast<uint8_t>(124 + (rng.next() % 4u));
            for (int j = 0; j < 16; ++j) {
                const uint8_t mag_lo = static_cast<uint8_t>(1u + (rng.next() % 5u));
                const uint8_t mag_hi = static_cast<uint8_t>(1u + (rng.next() % 5u));
                const uint8_t sgn = force_neg ? uint8_t{0x08} : uint8_t{0x00};
                p[1 + j] = static_cast<uint8_t>((sgn | mag_lo) | ((sgn | mag_hi) << 4));
            }
        }
    }
    return out;
}

std::vector<double> dequant_mxfp4_row_major_f64(const uint8_t* raw, int rows, int cols) {
    const int nblocks = cols / 32;
    std::vector<double> out(static_cast<std::size_t>(rows) * cols, 0.0);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nblocks; ++b) {
            const uint8_t* const p =
                raw + (static_cast<std::size_t>(r) * nblocks + b) * k_mxfp4_block_bytes;
            const double sc = static_cast<double>(ue8m0_to_f32(p[0]));
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = p[1 + j];
                out[static_cast<std::size_t>(r) * cols + b * 32 + j] =
                    k_e2m1_f64[byte & 0x0Fu] * sc;
                out[static_cast<std::size_t>(r) * cols + b * 32 + 16 + j] =
                    k_e2m1_f64[byte >> 4] * sc;
            }
        }
    }
    return out;
}

std::vector<double> dequant_mxfp4_col_g32_f64(const uint8_t* col_g32, int hidden, int inter) {
    const int n_groups = inter / 32;
    const int half_d = hidden / 2;
    const std::size_t group_bytes = static_cast<std::size_t>(hidden) * k_mxfp4_block_bytes;
    std::vector<double> out(static_cast<std::size_t>(hidden) * inter, 0.0);
    for (int g = 0; g < n_groups; ++g) {
        const uint8_t* const sc_ptr = col_g32 + static_cast<std::size_t>(g) * group_bytes;
        const uint8_t* const cols_ptr = sc_ptr + hidden;
        for (int k = 0; k < 32; ++k) {
            const uint8_t* const col_k = cols_ptr + static_cast<std::size_t>(k) * half_d;
            const int c = g * 32 + k;
            for (int j = 0; j < half_d; ++j) {
                const uint8_t byte = col_k[j];
                const int d0 = 2 * j;
                const int d1 = d0 + 1;
                out[static_cast<std::size_t>(d0) * inter + c] =
                    k_e2m1_f64[byte & 0x0Fu] * static_cast<double>(ue8m0_to_f32(sc_ptr[d0]));
                out[static_cast<std::size_t>(d1) * inter + c] =
                    k_e2m1_f64[byte >> 4] * static_cast<double>(ue8m0_to_f32(sc_ptr[d1]));
            }
        }
    }
    return out;
}

std::vector<double> reference_expert_sqrelu_f64(const uint8_t* w1_row, const uint8_t* w2_row,
                                                const float* x_f32, int hidden, int inter,
                                                float act_clamp, bool round_x_bf16) {
    const std::vector<double> w1 = dequant_mxfp4_row_major_f64(w1_row, inter, hidden);
    const std::vector<double> w2 = dequant_mxfp4_row_major_f64(w2_row, hidden, inter);
    std::vector<double> act(static_cast<std::size_t>(inter), 0.0);
    for (int i = 0; i < inter; ++i) {
        double dot = 0.0;
        for (int d = 0; d < hidden; ++d) {
            const double xv = round_x_bf16 ? static_cast<double>(bf16_to_f32(f32_to_bf16(x_f32[d])))
                                           : static_cast<double>(x_f32[d]);
            dot += w1[static_cast<std::size_t>(i) * hidden + d] * xv;
        }
        const float a = bf16_to_f32(f32_to_bf16(kernels::cpu::moe::eval_up_act_host(
            kernels::cpu::moe::UpActMode::nongated_sqrelu_tanh, static_cast<float>(dot), 0.0f, 0.0f,
            act_clamp)));
        act[static_cast<std::size_t>(i)] = static_cast<double>(a);
    }
    std::vector<double> y(static_cast<std::size_t>(hidden), 0.0);
    for (int d = 0; d < hidden; ++d) {
        double acc = 0.0;
        for (int i = 0; i < inter; ++i) {
            acc += w2[static_cast<std::size_t>(d) * inter + i] * act[static_cast<std::size_t>(i)];
        }
        y[static_cast<std::size_t>(d)] = acc;
    }
    return y;
}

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

std::vector<CpuMoeIsa> supported_isas_on_host() {
    const os::CpuFeatures f = os::probe_cpu_features();
    std::vector<CpuMoeIsa> isas = {CpuMoeIsa::scalar};
#if defined(__x86_64__) || defined(_M_X64)
    if (f.has_avx2 && f.has_fma) isas.push_back(CpuMoeIsa::avx2);
    if (f.has_avx512f && f.has_avx512bw && f.has_avx512vl && f.has_avx512dq) {
        if (f.has_avx512_vnni) isas.push_back(CpuMoeIsa::avx512_vnni);
        if (f.has_avx512_bf16 && f.has_avx512_vbmi) isas.push_back(CpuMoeIsa::avx512_bf16);
    }
#else
    (void)f;
#endif
    return isas;
}

void test_repack_bijection_and_validation() {
    SplitMix64 rng{0x1111222233334444ULL};
    constexpr int k_hidden = 256;
    constexpr int k_inter = 128;
    constexpr int k_experts = 5;
    const std::size_t exp_bytes =
        static_cast<std::size_t>(k_hidden) * (k_inter / 32) * k_mxfp4_block_bytes;

    std::vector<uint8_t> raw_u8(static_cast<std::size_t>(k_hidden) * (k_inter / 32) * 16u);
    std::vector<uint8_t> raw_sc(static_cast<std::size_t>(k_hidden) * (k_inter / 32));
    for (uint8_t& b : raw_u8) b = static_cast<uint8_t>(rng.next() & 0xFFu);
    for (std::size_t i = 0; i < raw_sc.size(); ++i) {
        raw_sc[i] = (i % 13 == 0) ? uint8_t{0x00}
                  : (i % 13 == 1) ? uint8_t{0x01}
                                  : static_cast<uint8_t>(120 + (rng.next() % 16u));
    }

    std::vector<uint8_t> row_major(exp_bytes);
    weights::repack_mxfp4_even_odd_to_split_half(raw_u8.data(), raw_sc.data(), row_major.data(),
                                                   k_hidden, k_inter);

    std::vector<uint8_t> col_via_row(exp_bytes);
    weights::repack_mxfp4_row_to_col_g32(row_major.data(), col_via_row.data(), k_hidden, k_inter);

    std::vector<uint8_t> col_direct(exp_bytes);
    weights::repack_mxfp4_even_odd_to_col_g32(raw_u8.data(), raw_sc.data(), col_direct.data(), k_hidden,
                                     k_inter);
    SEPPIA_TEST_CHECK(col_via_row == col_direct);

    const std::vector<double> ref_dq =
        dequant_mxfp4_row_major_f64(row_major.data(), k_hidden, k_inter);
    const std::vector<double> col_dq =
        dequant_mxfp4_col_g32_f64(col_direct.data(), k_hidden, k_inter);
    SEPPIA_TEST_EQ(ref_dq.size(), col_dq.size());
    for (std::size_t i = 0; i < ref_dq.size(); ++i) {
        SEPPIA_TEST_EQ(col_dq[i], ref_dq[i]);
    }

    std::vector<uint8_t> multi_row(static_cast<std::size_t>(k_experts) * exp_bytes);
    std::vector<uint8_t> multi_expected(multi_row.size());
    for (int e = 0; e < k_experts; ++e) {
        const auto m = make_mxfp4_matrix(rng, k_hidden, k_inter, true);
        std::memcpy(multi_row.data() + static_cast<std::size_t>(e) * exp_bytes, m.data(),
                    exp_bytes);
        weights::repack_mxfp4_row_to_col_g32(
            multi_row.data() + static_cast<std::size_t>(e) * exp_bytes,
            multi_expected.data() + static_cast<std::size_t>(e) * exp_bytes, k_hidden, k_inter);
    }

    std::vector<uint8_t> inplace_1t = multi_row;
    weights::repack_mxfp4_experts_col_g32_inplace(inplace_1t.data(), k_experts, k_hidden, k_inter, 1);
    SEPPIA_TEST_CHECK(inplace_1t == multi_expected);

    std::vector<uint8_t> inplace_4t = multi_row;
    weights::repack_mxfp4_experts_col_g32_inplace(inplace_4t.data(), k_experts, k_hidden, k_inter, 4);
    SEPPIA_TEST_CHECK(inplace_4t == multi_expected);

    SEPPIA_TEST_THROWS(weights::repack_mxfp4_row_to_col_g32(nullptr, col_direct.data(), k_hidden, k_inter),
                       std::runtime_error);
    SEPPIA_TEST_THROWS(
        weights::repack_mxfp4_row_to_col_g32(row_major.data(), col_direct.data(), 64, k_inter),
        std::runtime_error);
    SEPPIA_TEST_THROWS(
        weights::repack_mxfp4_row_to_col_g32(row_major.data(), col_direct.data(), k_hidden, 48),
        std::runtime_error);
    SEPPIA_TEST_CHECK(supports_cpu_miss_compute_format(weights::QuantFormat::mxfp4,
                                                       weights::ExpertLayout::mxfp4_col_g32));
}

void test_fused_parity_sparsity_and_slices() {
    SplitMix64 rng{0xABCD0123456789EFULL};
    constexpr int k_hidden = 256;
    constexpr int k_inter = 256;
    constexpr int k_experts = 8;
    constexpr int k_top_k = 4;
    const std::size_t w1_stride =
        static_cast<std::size_t>(k_inter) * (k_hidden / 32) * k_mxfp4_block_bytes;
    const std::size_t w2_stride =
        static_cast<std::size_t>(k_hidden) * (k_inter / 32) * k_mxfp4_block_bytes;

    const std::vector<CpuMoeIsa> isas = supported_isas_on_host();
    const std::array<double, 4> sparsities = {0.0, 0.50, 0.85, 1.0};
    const std::array<float, 2> clamps = {0.0f, 7.0f};
    const std::array<int, 4> row_counts = {1, 2, 4, 8};

    for (double sp : sparsities) {
        std::vector<uint8_t> w1_all(static_cast<std::size_t>(k_experts) * w1_stride);
        std::vector<uint8_t> w2_row_all(static_cast<std::size_t>(k_experts) * w2_stride);
        for (int e = 0; e < k_experts; ++e) {
            const auto w1_e = make_biased_w1_mxfp4(rng, k_inter, k_hidden, sp);
            const auto w2_e = make_mxfp4_matrix(rng, k_hidden, k_inter, e == 0);
            std::memcpy(w1_all.data() + static_cast<std::size_t>(e) * w1_stride, w1_e.data(),
                        w1_stride);
            std::memcpy(w2_row_all.data() + static_cast<std::size_t>(e) * w2_stride, w2_e.data(),
                        w2_stride);
        }
        std::vector<uint8_t> w2_col_all = w2_row_all;
        weights::repack_mxfp4_experts_col_g32_inplace(w2_col_all.data(), k_experts, k_hidden, k_inter, 4);

        std::vector<float> x_all(static_cast<std::size_t>(8) * k_hidden);
        for (float& v : x_all) v = rng.uniform(0.05f, 0.35f);

        for (float clamp_v : clamps) {
            weights::MoeShape shape{};
            shape.hidden = k_hidden;
            shape.inter = k_inter;
            shape.experts = k_experts;
            shape.top_k = k_top_k;
            shape.softcap_act = false;
            shape.act = Activation::squared_relu_tanh;
            shape.act_clamp = clamp_v;

            weights::Expert ex_row{};
            ex_row.w13 = w1_all.data();
            ex_row.w2 = w2_row_all.data();
            ex_row.w13_format = weights::QuantFormat::mxfp4;
            ex_row.w2_format = weights::QuantFormat::mxfp4;
            ex_row.gate_up = weights::GateUpLayout::nongated;
            ex_row.w13_layout = weights::ExpertLayout::row_major;
            ex_row.w2_layout = weights::ExpertLayout::row_major;

            weights::Expert ex_col = ex_row;
            ex_col.w2 = w2_col_all.data();
            ex_col.w2_layout = weights::ExpertLayout::mxfp4_col_g32;

            for (CpuMoeIsa isa : isas) {
                ExpertPoolPlan plan1{};
                plan1.worker_count = 1;
                ExpertPoolPlan plan4{};
                plan4.worker_count = 4;
                ExpertPool pool_pf1(plan1, k_hidden, k_inter, 8, k_top_k, isa);
                ExpertPool pool_pf4(plan4, k_hidden, k_inter, 8, k_top_k, isa);

                const bool bf16_in = (isa == CpuMoeIsa::scalar || isa == CpuMoeIsa::avx512_bf16);

                for (int rows : row_counts) {
                    std::vector<int32_t> ids(static_cast<std::size_t>(rows) * k_top_k, -1);
                    for (int r = 0; r < rows; ++r) {
                        if (rows == 1) {
                            ids[0] = 0;
                        } else {
                            ids[static_cast<std::size_t>(r) * k_top_k + 0] = 0;
                            ids[static_cast<std::size_t>(r) * k_top_k + 1] = (r & 1) ? 1 : 2;
                        }
                    }

                    std::vector<float> out_row(
                        static_cast<std::size_t>(rows) * k_top_k * k_hidden, -999.0f);
                    std::vector<float> out_col_pf1(out_row.size(), -999.0f);
                    std::vector<float> out_col_pf4(out_row.size(), -999.0f);

                    pool_pf4.run_layer(ex_row, shape, w1_stride, w2_stride, rows, ids,
                                       std::span<const float>(x_all.data(),
                                                              static_cast<std::size_t>(rows) *
                                                                  k_hidden),
                                       out_row);
                    pool_pf1.run_layer(ex_col, shape, w1_stride, w2_stride, rows, ids,
                                       std::span<const float>(x_all.data(),
                                                              static_cast<std::size_t>(rows) *
                                                                  k_hidden),
                                       out_col_pf1);
                    pool_pf4.run_layer(ex_col, shape, w1_stride, w2_stride, rows, ids,
                                       std::span<const float>(x_all.data(),
                                                              static_cast<std::size_t>(rows) *
                                                                  k_hidden),
                                       out_col_pf4);

                    for (int r = 0; r < rows; ++r) {
                        for (int k = 0; k < k_top_k; ++k) {
                            const int pid = r * k_top_k + k;
                            const int32_t e = ids[static_cast<std::size_t>(pid)];
                            const std::size_t off = static_cast<std::size_t>(pid) * k_hidden;
                            if (e < 0) {
                                SEPPIA_TEST_EQ(out_col_pf1[off], -999.0f);
                                SEPPIA_TEST_EQ(out_col_pf4[off], -999.0f);
                                continue;
                            }
                            const std::span<const float> got1(out_col_pf1.data() + off, k_hidden);
                            const std::span<const float> got4(out_col_pf4.data() + off, k_hidden);
                            const std::span<const float> ref_row(out_row.data() + off, k_hidden);

                            if (sp == 1.0) {
                                for (float v : got1) SEPPIA_TEST_EQ(v, 0.0f);
                                for (float v : got4) SEPPIA_TEST_EQ(v, 0.0f);
                            } else {
                                const std::vector<double> oracle = reference_expert_sqrelu_f64(
                                    w1_all.data() + static_cast<std::size_t>(e) * w1_stride,
                                    w2_row_all.data() + static_cast<std::size_t>(e) * w2_stride,
                                    x_all.data() + static_cast<std::size_t>(r) * k_hidden, k_hidden,
                                    k_inter, clamp_v, bf16_in);
                                SEPPIA_TEST_CHECK(rel_l2_f64(got1, oracle) <= 5e-4);
                                SEPPIA_TEST_CHECK(rel_l2_f64(got4, oracle) <= 5e-4);
                                for (int d = 0; d < k_hidden; ++d) {
                                    const float diff_split = std::fabs(got1[d] - got4[d]);
                                    const float tol =
                                        1e-4f + 1e-4f * std::fabs(ref_row[d]);
                                    SEPPIA_TEST_CHECK(diff_split <= tol);
                                    const float diff_row = std::fabs(got1[d] - ref_row[d]);
                                    SEPPIA_TEST_CHECK(diff_row <= (bf16_in ? 5e-3f : 1e-3f) *
                                                                      (1.0f + std::fabs(ref_row[d])));
                                }
                            }
                        }
                    }
                }

                std::vector<float> x_dup(static_cast<std::size_t>(4) * k_hidden);
                for (int r = 0; r < 4; ++r) {
                    std::memcpy(x_dup.data() + static_cast<std::size_t>(r) * k_hidden, x_all.data(),
                                static_cast<std::size_t>(k_hidden) * sizeof(float));
                }
                std::vector<int32_t> ids_solo(k_top_k, -1);
                ids_solo[0] = 0;
                std::vector<int32_t> ids_batch(4u * k_top_k, -1);
                for (int r = 0; r < 4; ++r) ids_batch[static_cast<std::size_t>(r) * k_top_k] = 0;
                std::vector<float> out_solo(static_cast<std::size_t>(k_top_k) * k_hidden, 0.0f);
                std::vector<float> out_batch(static_cast<std::size_t>(4) * k_top_k * k_hidden, 0.0f);
                pool_pf1.run_layer(ex_col, shape, w1_stride, w2_stride, 1, ids_solo,
                                   std::span<const float>(x_dup.data(), k_hidden), out_solo);
                pool_pf1.run_layer(ex_col, shape, w1_stride, w2_stride, 4, ids_batch, x_dup,
                                   out_batch);
                for (int r = 0; r < 4; ++r) {
                    for (int d = 0; d < k_hidden; ++d) {
                        const float a = out_solo[static_cast<std::size_t>(d)];
                        const float b =
                            out_batch[static_cast<std::size_t>(r) * k_top_k * k_hidden + d];
                        SEPPIA_TEST_CHECK(std::fabs(a - b) <= 1e-5f * (1.0f + std::fabs(a)));
                    }
                }
            }
        }
    }
}

void test_v2_header_and_ro_gguf_mmap_fallback_guard() {
    seppia::perf::state().reset();
    bool noted = false;
    SEPPIA_TEST_EQ(
        nemochonk::resolve_spilled_mxfp4_w2_layout(true, false, weights::QuantFormat::mxfp4,
                                                   weights::QuantFormat::mxfp4, 768, 4096, noted),
        weights::ExpertLayout::mxfp4_col_g32);
    SEPPIA_TEST_CHECK(!noted);

    SEPPIA_TEST_EQ(
        nemochonk::resolve_spilled_mxfp4_w2_layout(false, true, weights::QuantFormat::mxfp4,
                                                   weights::QuantFormat::mxfp4, 768, 4096, noted),
        weights::ExpertLayout::mxfp4_col_g32);
    SEPPIA_TEST_CHECK(!noted);

    SEPPIA_TEST_EQ(
        nemochonk::resolve_spilled_mxfp4_w2_layout(true, true, weights::QuantFormat::mxfp4,
                                                   weights::QuantFormat::mxfp4, 768, 4096, noted),
        weights::ExpertLayout::row_major);
    SEPPIA_TEST_CHECK(noted);
    SEPPIA_TEST_EQ(
        nemochonk::resolve_spilled_mxfp4_w2_layout(true, true, weights::QuantFormat::mxfp4,
                                                   weights::QuantFormat::mxfp4, 768, 4096, noted),
        weights::ExpertLayout::row_major);

    std::size_t note_hits = 0;
    {
        auto& ps = seppia::perf::state();
        std::lock_guard<std::mutex> lk(ps.notes_mu);
        if (const auto it = ps.notes.find("spill_gguf_mmap_row_major_w2"); it != ps.notes.end()) {
            note_hits = it->second.count;
        }
    }
    SEPPIA_TEST_EQ(note_hits, std::size_t{1});

    seppia::test::TempDir tmp("seppia_v2_mxfp4_hdr");
    nemochonk::RepackedMxfp4Header hdr{};
    SEPPIA_TEST_EQ(hdr.version, uint32_t{2});
    SEPPIA_TEST_EQ(hdr.w2_layout, static_cast<uint32_t>(weights::ExpertLayout::mxfp4_col_g32));
    hdr.num_layers = 2;
    hdr.experts = 4;
    hdr.fingerprint = 0xCAFEBABE12345678ULL;
    hdr.blocks_hash = 0x1122334455667788ULL;
    hdr.w1_stride_bytes = 4096;
    hdr.w2_stride_bytes = 4096;
    hdr.w2_plane_offset_bytes = 16384;
    hdr.layer_stride_bytes = 32768;
    hdr.total_file_bytes = sizeof(nemochonk::RepackedMxfp4Header) + 65536;

    const auto p_v2 = tmp.child("v2.bin");
    const auto p_v1 = tmp.child("v1.bin");
    const auto p_row = tmp.child("v2_row.bin");
    auto write_hdr = [&](const std::filesystem::path& p, const nemochonk::RepackedMxfp4Header& h) {
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(&h), sizeof(h));
        std::vector<char> pad(65536, 0);
        ofs.write(pad.data(), static_cast<std::streamsize>(pad.size()));
    };
    write_hdr(p_v2, hdr);

    nemochonk::RepackedMxfp4Header h_v1 = hdr;
    h_v1.version = 1;
    write_hdr(p_v1, h_v1);

    nemochonk::RepackedMxfp4Header h_row = hdr;
    h_row.w2_layout = static_cast<uint32_t>(weights::ExpertLayout::row_major);
    write_hdr(p_row, h_row);

    os::MappedFile mf_v2(p_v2);
    os::MappedFile mf_v1(p_v1);
    os::MappedFile mf_row(p_row);
    SEPPIA_TEST_CHECK(nemochonk::validate_repacked_mxfp4_header(mf_v2, hdr));
    SEPPIA_TEST_CHECK(!nemochonk::validate_repacked_mxfp4_header(mf_v1, hdr));
    SEPPIA_TEST_CHECK(!nemochonk::validate_repacked_mxfp4_header(mf_row, hdr));
    seppia::perf::state().reset();
}

void test_8thread_tsan_stress_and_speedup_bench() {
    SplitMix64 rng{0xFEEDFACECAFE1234ULL};
    constexpr int k_hidden = 768;
    constexpr int k_inter = 4096;
    constexpr int k_experts = 10;
    constexpr int k_top_k = 10;
    const std::size_t w1_stride =
        static_cast<std::size_t>(k_inter) * (k_hidden / 32) * k_mxfp4_block_bytes;
    const std::size_t w2_stride =
        static_cast<std::size_t>(k_hidden) * (k_inter / 32) * k_mxfp4_block_bytes;

    std::vector<uint8_t> w1_all(static_cast<std::size_t>(k_experts) * w1_stride);
    std::vector<uint8_t> w2_row_all(static_cast<std::size_t>(k_experts) * w2_stride);
    for (int e = 0; e < k_experts; ++e) {
        const auto w1_e = make_biased_w1_mxfp4(rng, k_inter, k_hidden, 0.82);
        const auto w2_e = make_mxfp4_matrix(rng, k_hidden, k_inter, false);
        std::memcpy(w1_all.data() + static_cast<std::size_t>(e) * w1_stride, w1_e.data(),
                    w1_stride);
        std::memcpy(w2_row_all.data() + static_cast<std::size_t>(e) * w2_stride, w2_e.data(),
                    w2_stride);
    }
    std::vector<uint8_t> w2_col_all = w2_row_all;
    weights::repack_mxfp4_experts_col_g32_inplace(w2_col_all.data(), k_experts, k_hidden, k_inter, 8);

    std::vector<float> x_host(static_cast<std::size_t>(4) * k_hidden);
    for (float& v : x_host) v = rng.uniform(0.05f, 0.30f);

    weights::MoeShape shape{};
    shape.hidden = k_hidden;
    shape.inter = k_inter;
    shape.experts = k_experts;
    shape.top_k = k_top_k;
    shape.softcap_act = false;
    shape.act = Activation::squared_relu_tanh;
    shape.act_clamp = 7.0f;

    weights::Expert ex_row{};
    ex_row.w13 = w1_all.data();
    ex_row.w2 = w2_row_all.data();
    ex_row.w13_format = weights::QuantFormat::mxfp4;
    ex_row.w2_format = weights::QuantFormat::mxfp4;
    ex_row.gate_up = weights::GateUpLayout::nongated;
    ex_row.w13_layout = weights::ExpertLayout::row_major;
    ex_row.w2_layout = weights::ExpertLayout::row_major;

    weights::Expert ex_col = ex_row;
    ex_col.w2 = w2_col_all.data();
    ex_col.w2_layout = weights::ExpertLayout::mxfp4_col_g32;

    ExpertPoolPlan plan8{};
    plan8.worker_count = 8;
    ExpertPool pool(plan8, k_hidden, k_inter, 4, k_top_k);

    std::vector<float> out_col(static_cast<std::size_t>(4) * k_top_k * k_hidden, 0.0f);
    std::vector<float> out_row(out_col.size(), 0.0f);

    for (int iter = 0; iter < 6; ++iter) {
        const int rows = (iter % 2 == 0) ? 1 : 4;
        std::vector<int32_t> ids(static_cast<std::size_t>(rows) * k_top_k, -1);
        const int active_misses = (iter % 3 == 0) ? 1 : (iter % 3 == 1 ? 2 : 8);
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < active_misses; ++k) {
                ids[static_cast<std::size_t>(r) * k_top_k + k] = k;
            }
        }
        pool.run_layer(ex_col, shape, w1_stride, w2_stride, rows, ids,
                       std::span<const float>(x_host.data(),
                                              static_cast<std::size_t>(rows) * k_hidden),
                       out_col);
        SEPPIA_TEST_CHECK(std::isfinite(out_col[0]));
    }

    std::vector<int32_t> bench_ids(k_top_k, -1);
    for (int k = 0; k < k_top_k; ++k) bench_ids[static_cast<std::size_t>(k)] = k;
    const std::span<const float> x1(x_host.data(), k_hidden);

    pool.run_layer(ex_row, shape, w1_stride, w2_stride, 1, bench_ids, x1, out_row);
    pool.run_layer(ex_col, shape, w1_stride, w2_stride, 1, bench_ids, x1, out_col);

    for (int k = 0; k < k_top_k; ++k) {
        const std::size_t off = static_cast<std::size_t>(k) * k_hidden;
        for (int d = 0; d < k_hidden; ++d) {
            const float a = out_row[off + d];
            const float b = out_col[off + d];
            SEPPIA_TEST_CHECK(std::fabs(a - b) <= 5e-3f * (1.0f + std::fabs(a)));
        }
    }

#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
    auto best_us = [](int trials, auto&& fn) {
        double best = std::numeric_limits<double>::infinity();
        for (int t = 0; t < trials; ++t) {
            const auto s0 = std::chrono::steady_clock::now();
            fn();
            const auto s1 = std::chrono::steady_clock::now();
            best = std::min(best, std::chrono::duration<double, std::micro>(s1 - s0).count());
        }
        return best;
    };

    double row_us = std::numeric_limits<double>::infinity();
    double col_us = std::numeric_limits<double>::infinity();
    for (int r = 0; r < 6; ++r) {
        row_us = std::min(row_us, best_us(3, [&] {
                              pool.run_layer(ex_row, shape, w1_stride, w2_stride, 1, bench_ids, x1,
                                             out_row);
                          }));
        col_us = std::min(col_us, best_us(3, [&] {
                              pool.run_layer(ex_col, shape, w1_stride, w2_stride, 1, bench_ids, x1,
                                             out_col);
                          }));
    }
    const double e2e_speedup = row_us / std::max(1e-3, col_us);

    const os::CpuFeatures cpu_feat = os::probe_cpu_features();
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu_feat.has_avx2 && cpu_feat.has_fma) {
        struct AlignedFree {
            void operator()(void* p) const noexcept { os::free_aligned(p); }
        };
        const std::size_t fused_bytes =
            static_cast<std::size_t>(kernels::cpu::moe::k_spill_tile_nt) * 2u * k_hidden * sizeof(float);
        std::unique_ptr<void, AlignedFree> fused_mem(os::alloc_aligned(fused_bytes, 64));
        auto* const fused_buf = static_cast<float*>(fused_mem.get());
        const std::size_t plane = static_cast<std::size_t>(kernels::cpu::moe::k_spill_tile_nt) * (k_hidden / 2);
        kernels::cpu::moe::FusedColG32Scratch fsc{fused_buf, fused_buf + plane, fused_buf + 2u * plane,
                                               fused_buf + 3u * plane};

        std::vector<float> y_w1(static_cast<std::size_t>(k_inter), 0.0f);
        std::vector<float> act_f32(static_cast<std::size_t>(k_inter), 0.0f);
        std::vector<float> y_w2(static_cast<std::size_t>(k_hidden), 0.0f);

        double w1_act_1t_us = std::numeric_limits<double>::infinity();
        double w2_row_1t_us = std::numeric_limits<double>::infinity();
        double fused_1t_us = std::numeric_limits<double>::infinity();
        for (int r = 0; r < 6; ++r) {
            w1_act_1t_us = std::min(w1_act_1t_us, best_us(2, [&] {
                                        for (int e = 0; e < k_experts; ++e) {
                                            const uint8_t* w1_e =
                                                w1_all.data() + static_cast<std::size_t>(e) * w1_stride;
                                            kernels::cpu::moe::mxfp4_matvec_avx2(
                                                w1_e, 0, k_inter, k_hidden, x_host.data(), 1,
                                                y_w1.data(), k_inter);
                                            kernels::cpu::moe::eval_up_act_row_avx2(
                                                kernels::cpu::moe::UpActMode::nongated_sqrelu_tanh, y_w1.data(),
                                                nullptr, k_inter, 0.0f, 7.0f, act_f32.data());
                                        }
                                    }));
            w2_row_1t_us = std::min(w2_row_1t_us, best_us(2, [&] {
                                        for (int e = 0; e < k_experts; ++e) {
                                            const uint8_t* w2_e =
                                                w2_row_all.data() +
                                                static_cast<std::size_t>(e) * w2_stride;
                                            kernels::cpu::moe::mxfp4_matvec_avx2(
                                                w2_e, 0, k_hidden, k_inter, act_f32.data(), 1,
                                                y_w2.data(), k_hidden);
                                        }
                                    }));
            fused_1t_us = std::min(fused_1t_us, best_us(2, [&] {
                                       for (int e = 0; e < k_experts; ++e) {
                                           const uint8_t* w1_e =
                                               w1_all.data() + static_cast<std::size_t>(e) * w1_stride;
                                           const uint8_t* w2_e =
                                               w2_col_all.data() +
                                               static_cast<std::size_t>(e) * w2_stride;
                                           kernels::cpu::moe::fused_sqrelu_mxfp4_col_g32_avx2(
                                               w1_e, w2_e, k_hidden, 0, k_inter / 32, 7.0f,
                                               x_host.data(), 1, fsc, y_w2.data(), k_hidden);
                                       }
                                   }));
        }
        const double w2_col_implied_us = std::max(1.0, fused_1t_us - w1_act_1t_us);
        const double w2_speedup = w2_row_1t_us / w2_col_implied_us;

        std::fprintf(stderr,
                     "[spill_mxfp4_sparse] 8t E2E row=%.1fus col=%.1fus (%.2fx) | 1t avx2 "
                     "w1+act=%.1fus w2_row=%.1fus fused=%.1fus w2_implied=%.1fus (w2 %.2fx)\n",
                     row_us, col_us, e2e_speedup, w1_act_1t_us, w2_row_1t_us, fused_1t_us,
                     w2_col_implied_us, w2_speedup);

        if (cpu_feat.has_avx512f && cpu_feat.has_avx512bw && cpu_feat.has_avx512vl &&
            cpu_feat.has_avx512dq && cpu_feat.has_avx512_vnni) {
            double w1_512_us = std::numeric_limits<double>::infinity();
            double w2_row_512_us = std::numeric_limits<double>::infinity();
            double fused_512_us = std::numeric_limits<double>::infinity();
            for (int r = 0; r < 6; ++r) {
                w1_512_us = std::min(w1_512_us, best_us(2, [&] {
                                         for (int e = 0; e < k_experts; ++e) {
                                             const uint8_t* w1_e =
                                                 w1_all.data() +
                                                 static_cast<std::size_t>(e) * w1_stride;
                                             kernels::cpu::moe::mxfp4_matvec_avx512_f32(
                                                 w1_e, 0, k_inter, k_hidden, x_host.data(), 1,
                                                 y_w1.data(), k_inter);
                                             kernels::cpu::moe::eval_up_act_row_avx2(
                                                 kernels::cpu::moe::UpActMode::nongated_sqrelu_tanh,
                                                 y_w1.data(), nullptr, k_inter, 0.0f, 7.0f,
                                                 act_f32.data());
                                         }
                                     }));
                w2_row_512_us = std::min(w2_row_512_us, best_us(2, [&] {
                                             for (int e = 0; e < k_experts; ++e) {
                                                 const uint8_t* w2_e =
                                                     w2_row_all.data() +
                                                     static_cast<std::size_t>(e) * w2_stride;
                                                 kernels::cpu::moe::mxfp4_matvec_avx512_f32(
                                                     w2_e, 0, k_hidden, k_inter, act_f32.data(), 1,
                                                     y_w2.data(), k_hidden);
                                             }
                                         }));
                fused_512_us = std::min(fused_512_us, best_us(2, [&] {
                                            for (int e = 0; e < k_experts; ++e) {
                                                const uint8_t* w1_e =
                                                    w1_all.data() +
                                                    static_cast<std::size_t>(e) * w1_stride;
                                                const uint8_t* w2_e =
                                                    w2_col_all.data() +
                                                    static_cast<std::size_t>(e) * w2_stride;
                                                kernels::cpu::moe::fused_sqrelu_mxfp4_col_g32_avx512_f32(
                                                    w1_e, w2_e, k_hidden, 0, k_inter / 32, 7.0f,
                                                    x_host.data(), 1, fsc, y_w2.data(), k_hidden);
                                            }
                                        }));
            }
            const double w2_col_512_us = std::max(1.0, fused_512_us - w1_512_us);
            std::fprintf(stderr,
                         "[spill_mxfp4_sparse] 1t avx512_f32 w1+act=%.1fus w2_row=%.1fus "
                         "fused=%.1fus w2_implied=%.1fus (w2 %.2fx)\n",
                         w1_512_us, w2_row_512_us, fused_512_us, w2_col_512_us,
                         w2_row_512_us / w2_col_512_us);
        }
    }
#else
    (void)cpu_feat;
    (void)e2e_speedup;
#endif
#endif
}

void test_heterogeneous_w13_mxfp4_w2_layout_stays_row_major() {
    seppia::perf::state().reset();
    bool noted = false;
    const weights::ExpertLayout resolved = nemochonk::resolve_spilled_mxfp4_w2_layout(
        true, false, weights::QuantFormat::iq3_xxs, weights::QuantFormat::mxfp4, 768, 4096,
        noted);
    SEPPIA_TEST_EQ(resolved, weights::ExpertLayout::row_major);
    SEPPIA_TEST_CHECK(!noted);

    SEPPIA_TEST_EQ(
        nemochonk::resolve_spilled_mxfp4_w2_layout(true, true, weights::QuantFormat::iq3_xxs,
                                                   weights::QuantFormat::mxfp4, 768, 4096, noted),
        weights::ExpertLayout::row_major);
    SEPPIA_TEST_CHECK(!noted);

    SEPPIA_TEST_EQ(
        nemochonk::resolve_spilled_mxfp4_w2_layout(false, false, weights::QuantFormat::q4_k,
                                                   weights::QuantFormat::mxfp4, 768, 4096, noted),
        weights::ExpertLayout::row_major);
    SEPPIA_TEST_CHECK(!noted);

    const weights::MoeShape shape{
        .hidden = 768,
        .inter = 4096,
        .experts = 2,
        .top_k = 2,
        .softcap_act = false,
        .swiglu_limit = 0.0f,
        .act = Activation::squared_relu_tanh,
        .act_clamp = 7.0f,
    };
    weights::Expert ex{};
    ex.w13_format = weights::QuantFormat::iq3_xxs;
    ex.w13_layout = weights::ExpertLayout::row_major;
    ex.w2_format = weights::QuantFormat::mxfp4;
    ex.w2_layout = resolved;
    ex.gate_up = weights::GateUpLayout::nongated;

    const std::size_t w13_bytes = required_expert_plane_bytes(ex, shape, 0u);
    const std::size_t w2_bytes = required_expert_plane_bytes(ex, shape, 3u);
    SEPPIA_TEST_CHECK(w13_bytes > 0u);
    SEPPIA_TEST_CHECK(w2_bytes > 0u);

    std::vector<uint8_t> w13_buf(w13_bytes, 0);
    std::vector<uint8_t> w2_buf(w2_bytes, 0);
    ex.w13 = w13_buf.data();
    ex.w2 = w2_buf.data();

    std::array<std::size_t, k_spill_planes> plane_strides{};
    plane_strides[0] = w13_bytes;
    plane_strides[3] = w2_bytes;

    validate_expert_planes(ex, shape, plane_strides, true);

    weights::Expert bad_ex = ex;
    bad_ex.w2_layout = weights::ExpertLayout::mxfp4_col_g32;
    SEPPIA_TEST_THROWS(validate_expert_planes(bad_ex, shape, plane_strides, true),
                       std::runtime_error);
}

void test_validate_expert_planes_rejects_swiglu7() {
    weights::MoeShape shape{};
    shape.hidden = 256;
    shape.inter = 256;
    shape.experts = 4;
    shape.top_k = 2;
    shape.act = Activation::swiglu;

    for (const weights::GateUpLayout layout :
         {weights::GateUpLayout::split, weights::GateUpLayout::interleaved}) {
        weights::Expert ex{};
        ex.w13_format = weights::QuantFormat::q4_k;
        ex.w13_layout = weights::ExpertLayout::row_major;
        ex.w2_format = weights::QuantFormat::q4_k;
        ex.w2_layout = weights::ExpertLayout::row_major;
        ex.gate_up = layout;

        const std::size_t w13_bytes = required_expert_plane_bytes(ex, shape, 0u);
        const std::size_t w2_bytes = required_expert_plane_bytes(ex, shape, 3u);
        std::vector<uint8_t> w13_buf(w13_bytes, 0);
        std::vector<uint8_t> w2_buf(w2_bytes, 0);
        ex.w13 = w13_buf.data();
        ex.w2 = w2_buf.data();

        std::array<std::size_t, k_spill_planes> plane_strides{};
        plane_strides[0] = w13_bytes;
        plane_strides[3] = w2_bytes;

        validate_expert_planes(ex, shape, plane_strides, true);

        weights::MoeShape s7 = shape;
        s7.act = Activation::swiglu7;
        SEPPIA_TEST_THROWS(validate_expert_planes(ex, s7, plane_strides, true), std::runtime_error);
        SEPPIA_TEST_THROWS(validate_expert_planes(ex, s7, plane_strides, false),
                           std::runtime_error);
    }
}

}  // namespace

int main() {
    return seppia::test::run("spill_mxfp4_sparse", [] {
        test_repack_bijection_and_validation();
        test_fused_parity_sparsity_and_slices();
        test_v2_header_and_ro_gguf_mmap_fallback_guard();
        test_heterogeneous_w13_mxfp4_w2_layout_stays_row_major();
        test_validate_expert_planes_rejects_swiglu7();
        test_8thread_tsan_stress_and_speedup_bench();
    });
}
