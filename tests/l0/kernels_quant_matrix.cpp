#include "l0_q8.h"
#include "l0_quant_helpers.h"

#include "core/arena.h"
#include "core/perf.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/moe.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/moe.h"
#include "seppia/gpu_facts.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <barrier>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;

float bf16_round(float v) { return bf16_to_f32(f32_to_bf16(v)); }

std::vector<float> from_bf16(const std::vector<uint16_t>& v) {
    std::vector<float> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = bf16_to_f32(v[i]);
    return out;
}

struct MxDenseHolder {
    int rows = 0;
    int cols = 0;
    weights::DenseFormat fmt = weights::DenseFormat::mxfp8;
    float global_scale = 1.0f;
    std::vector<double> ref_vals;
    std::optional<DeviceArray<uint8_t>> data;
    std::optional<DeviceArray<uint8_t>> scales;

    weights::Dense desc() const {
        weights::Dense w{};
        w.data = data->get();
        w.scales = scales ? scales->get() : nullptr;
        w.rows = rows;
        w.cols = cols;
        w.format = fmt;
        w.global_scale = global_scale;
        return w;
    }
};

MxDenseHolder make_mx_dense(Rng& rng, int rows, int cols, weights::DenseFormat fmt) {
    MxDenseHolder h{};
    h.rows = rows;
    h.cols = cols;
    h.fmt = fmt;
    h.ref_vals.resize(sz(rows, cols));
    if (fmt == weights::DenseFormat::mxfp8 || fmt == weights::DenseFormat::mxfp8_block32) {
        const bool blk32 = (fmt == weights::DenseFormat::mxfp8_block32);
        const int sc_rows = blk32 ? ((rows + 31) / 32) : rows;
        const int sc_cols = (cols + 31) / 32;
        std::vector<uint8_t> codes(sz(rows, cols));
        std::vector<uint8_t> sc(sz(sc_rows, sc_cols));
        for (int sr = 0; sr < sc_rows; ++sr) {
            for (int sc_c = 0; sc_c < sc_cols; ++sc_c) {
                sc[sz(sr, sc_cols) + sz(sc_c)] = static_cast<uint8_t>(124 + (rng.next() % 5));
            }
        }
        for (int r = 0; r < rows; ++r) {
            const int sr = blk32 ? (r >> 5) : r;
            for (int c = 0; c < cols; ++c) {
                const uint8_t code = f32_to_e4m3(static_cast<float>(rng.normal() * 1.5));
                codes[sz(r, cols) + sz(c)] = code;
                const float s = ue8m0_to_f32(sc[sz(sr, sc_cols) + sz(c >> 5)]);
                h.ref_vals[sz(r, cols) + sz(c)] =
                    static_cast<double>(fp8_e4m3_to_f32(code)) * static_cast<double>(s);
            }
        }
        h.data.emplace(codes);
        h.scales.emplace(sc);
    } else if (fmt == weights::DenseFormat::fp8_block) {
        const int sc_rows = (rows + 127) / 128;
        const int sc_cols = (cols + 127) / 128;
        std::vector<uint8_t> codes(sz(rows, cols));
        std::vector<float> sc(sz(sc_rows, sc_cols));
        for (float& v : sc) v = static_cast<float>(rng.uniform(0.05, 0.25));
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const uint8_t code = f32_to_e4m3(static_cast<float>(rng.normal() * 1.5));
                codes[sz(r, cols) + sz(c)] = code;
                const float s = sc[sz(r >> 7, sc_cols) + sz(c >> 7)];
                h.ref_vals[sz(r, cols) + sz(c)] =
                    static_cast<double>(fp8_e4m3_to_f32(code)) * static_cast<double>(s);
            }
        }
        h.data.emplace(codes);
        h.scales.emplace(as_bytes_vec(sc));
    } else {
        h.global_scale = 0.25f;
        const int sc_cols = cols / 16;
        std::vector<uint8_t> codes(sz(rows, cols / 2));
        std::vector<uint8_t> sc(sz(rows, sc_cols));
        for (int r = 0; r < rows; ++r) {
            for (int sb = 0; sb < sc_cols; ++sb) {
                const uint8_t s_byte = f32_to_e4m3(static_cast<float>(rng.uniform(0.25, 2.0))) & 0x7Fu;
                sc[sz(r, sc_cols) + sz(sb)] = s_byte;
                const double s = static_cast<double>(fp8_e4m3_to_f32(s_byte)) *
                                 static_cast<double>(h.global_scale) * 0.5;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t lo = static_cast<uint8_t>(rng.next() & 0xFu);
                    const uint8_t hi = static_cast<uint8_t>(rng.next() & 0xFu);
                    codes[sz(r, cols / 2) + sz(sb * 8 + j)] = static_cast<uint8_t>(lo | (hi << 4));
                    h.ref_vals[sz(r, cols) + sz(sb * 16 + 2 * j + 0)] =
                        static_cast<double>(kernels::mxfp4_value(lo)) * s;
                    h.ref_vals[sz(r, cols) + sz(sb * 16 + 2 * j + 1)] =
                        static_cast<double>(kernels::mxfp4_value(hi)) * s;
                }
            }
        }
        h.data.emplace(codes);
        h.scales.emplace(sc);
    }
    return h;
}

std::vector<double> matmul_ref_f64(const std::vector<float>& x, int m, int k,
                                   const std::vector<double>& w, int n) {
    std::vector<double> out(sz(m, n), 0.0);
    for (int mi = 0; mi < m; ++mi) {
        for (int r = 0; r < n; ++r) {
            double s = 0.0;
            for (int c = 0; c < k; ++c) {
                s += static_cast<double>(x[sz(mi, k) + sz(c)]) * w[sz(r, k) + sz(c)];
            }
            out[sz(mi, n) + sz(r)] = s;
        }
    }
    return out;
}

double swiglu_ref_f64(double gate, double up, bool softcap) {
    const double g = static_cast<double>(bf16_round(static_cast<float>(gate)));
    const double u = static_cast<double>(bf16_round(static_cast<float>(up)));
    const double sig = 1.0 / (1.0 + std::exp(-g));
    if (softcap) return (std::tanh(g * 0.25) * 4.0 * sig) * (std::tanh(u * 0.04) * 25.0);
    return (g * sig) * u;
}

void test_dense_gguf_and_s8tc(Rng& rng, const gpu::Facts& facts, const gpu::Paths& paths,
                              Stream stream, bool fast) {
    using F = weights::DenseFormat;
    const std::vector<F> fmts = {
        F::q4_1, F::q5_1, F::q2_0, F::iq1_s, F::iq1_m, F::iq2_xxs, F::iq2_xs, F::iq2_s,
        F::iq3_xxs, F::iq3_s, F::mxfp4, F::q2_k, F::q3_k,
    };
    const int rows = fast ? 32 : 64;
    const int cols = fast ? 256 : 512;

    for (F fmt : fmts) {
        const DenseMat dm = make_dense(rng, rows, cols, fmt, 0.2);
        const weights::Dense w = dm.desc();

        DeviceArray<uint16_t> dq_dev(sz(rows, cols));
        kernels::dense::dequant_rows(w, dq_dev.get(), stream);
        cuda::sync_download(stream);
        const auto dq_f = from_bf16(download_vec<uint16_t>(dq_dev.get(), sz(rows, cols)));
        SEPPIA_TEST_CHECK(check_rel_l2(("dequant_" + std::string(weights::name_of(fmt))).c_str(),
                                       dq_f, dm.ref_vals, 5e-3));

        DeviceArray<int8_t> i8_dev(sz(rows, cols));
        DeviceArray<float> i8_sc_dev(sz(rows));
        kernels::dense::dequant_int8_rows(w, i8_dev.get(), i8_sc_dev.get(), stream);
        cuda::sync_download(stream);
        const auto i8_h = download_vec<int8_t>(i8_dev.get(), sz(rows, cols));
        const auto sc_h = download_vec<float>(i8_sc_dev.get(), sz(rows));
        std::vector<float> i8_f(sz(rows, cols));
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                i8_f[sz(r, cols) + sz(c)] = static_cast<float>(i8_h[sz(r, cols) + sz(c)]) * sc_h[sz(r)];
            }
        }
        SEPPIA_TEST_CHECK(check_rel_l2(("dequant_i8_" + std::string(weights::name_of(fmt))).c_str(),
                                       i8_f, dm.ref_vals, 2e-2));

        for (int m : {1, 4}) {
            const auto x_f = randn_bf16(rng, sz(m, cols), 0.5);
            DeviceArray<uint16_t> x_dev(to_bf16(x_f));
            DeviceArray<float> y_dev(sz(m, rows));
            kernels::dense::gemv(x_dev.get(), m, cols, w, y_dev.get(), facts, paths, stream);
            cuda::sync_download(stream);
            const auto got = download_vec<float>(y_dev.get(), sz(m, rows));
            const auto ref = matmul_ref_f64(x_f, m, cols, dm.ref_vals, rows);
            SEPPIA_TEST_CHECK(
                check_dp4a_parity(("gemv_" + std::string(weights::name_of(fmt))).c_str(), got, ref));
        }

        if (fmt == F::iq3_xxs || fmt == F::iq3_s) {
            const std::size_t sb = kernels::dense::s8tc_matrix_bytes(fmt, rows, cols);
            SEPPIA_TEST_CHECK(sb > 0);
            DeviceArray<uint8_t> s8_dev(sb);
            kernels::dense::repack_to_s8tc(w.data, fmt, rows, cols, s8_dev.get(), stream);
            weights::Dense ws = w;
            ws.data = s8_dev.get();
            ws.layout = weights::DenseLayout::s8tc_16x32;
            kernels::dense::dequant_rows(ws, dq_dev.get(), stream);
            cuda::sync_download(stream);
            const auto s8_dq = from_bf16(download_vec<uint16_t>(dq_dev.get(), sz(rows, cols)));
            SEPPIA_TEST_CHECK(check_rel_l2(
                ("s8tc_dequant_" + std::string(weights::name_of(fmt))).c_str(), s8_dq, dm.ref_vals, 5e-3));

            for (int m : {1, 4}) {
                const auto x_f = randn_bf16(rng, sz(m, cols), 0.5);
                DeviceArray<uint16_t> x_dev(to_bf16(x_f));
                DeviceArray<float> y_dev(sz(m, rows));
                kernels::dense::gemv(x_dev.get(), m, cols, ws, y_dev.get(), facts, paths, stream);
                cuda::sync_download(stream);
                const auto got = download_vec<float>(y_dev.get(), sz(m, rows));
                const auto ref = matmul_ref_f64(x_f, m, cols, dm.ref_vals, rows);
                SEPPIA_TEST_CHECK(check_dp4a_parity(
                    ("s8tc_gemv_" + std::string(weights::name_of(fmt))).c_str(), got, ref));
            }
        }
    }

    {
        const DenseMat dm_slice = make_dense(rng, 5, 256, F::iq1_s, 0.2);
        const auto sl_opt = weights::slice_rows(dm_slice.desc(), 1, 3);
        SEPPIA_TEST_CHECK(sl_opt.has_value());
        const weights::Dense sl = *sl_opt;
        const auto x_f = randn_bf16(rng, 256, 0.5);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        DeviceArray<float> y_dev(3);
        kernels::dense::gemv(x_dev.get(), 1, 256, sl, y_dev.get(), facts, paths, stream);
        cuda::sync_download(stream);
        const auto got = download_vec<float>(y_dev.get(), 3);
        std::vector<double> ref(3);
        for (int r = 0; r < 3; ++r) ref[sz(r)] = dm_slice.dot(r + 1, x_f.data());
        SEPPIA_TEST_CHECK(check_dp4a_parity("slice_odd_iq1_s", got, ref));
    }
}

void test_tail_safe_and_edge_cases(Rng& rng, const gpu::Facts& facts, const gpu::Paths& paths,
                                   Stream stream) {
    using F = weights::DenseFormat;
    struct ShapeCase {
        F fmt;
        int rows;
        int cols;
    };
    const ShapeCase k_shapes[] = {
        {F::mxfp4, 1, 32},
        {F::mxfp4, 1, 288},
        {F::mxfp4, 3, 288},
        {F::iq1_s, 1, 256},
        {F::iq3_s, 3, 768},
        {F::q2_0, 17, 512},
        {F::q4_1, 3, 288},
        {F::q5_1, 3, 288},
    };
    for (const ShapeCase& sc : k_shapes) {
        const DenseMat dm = make_dense(rng, sc.rows, sc.cols, sc.fmt, 0.2);
        const weights::Dense w = dm.desc();
        DeviceArray<uint16_t> dq_dev(sz(sc.rows, sc.cols));
        kernels::dense::dequant_rows(w, dq_dev.get(), stream);
        const auto x_f = randn_bf16(rng, sz(sc.cols), 0.5);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        DeviceArray<float> y_dev(sz(sc.rows));
        kernels::dense::gemv(x_dev.get(), 1, sc.cols, w, y_dev.get(), facts, paths, stream);
        cuda::sync_download(stream);
        const auto dq_f = from_bf16(download_vec<uint16_t>(dq_dev.get(), sz(sc.rows, sc.cols)));
        SEPPIA_TEST_CHECK(check_rel_l2("tail_dequant", dq_f, dm.ref_vals, 5e-3));
        const auto got = download_vec<float>(y_dev.get(), sz(sc.rows));
        const auto ref = matmul_ref_f64(x_f, 1, sc.cols, dm.ref_vals, sc.rows);
        SEPPIA_TEST_CHECK(check_dp4a_parity("tail_gemv", got, ref));
    }

    for (auto [fmt, r, c] : std::array<std::tuple<F, int, int>, 2>{
             {{F::mxfp8_block32, 33, 288}, {F::fp8_block, 129, 160}}}) {
        const MxDenseHolder mh = make_mx_dense(rng, r, c, fmt);
        DeviceArray<uint16_t> dq_dev(sz(r, c));
        kernels::dense::dequant_rows(mh.desc(), dq_dev.get(), stream);
        cuda::sync_download(stream);
        const auto dq_f = from_bf16(download_vec<uint16_t>(dq_dev.get(), sz(r, c)));
        SEPPIA_TEST_CHECK(check_rel_l2("tail_mx_dequant", dq_f, mh.ref_vals, 5e-3));
    }

    {
        std::vector<uint8_t> raw(sizeof(kernels::BlockQ2_0), 0xFFu);
        const uint16_t d = f32_to_f16(0.5f);
        std::memcpy(raw.data(), &d, 2);
        DeviceArray<uint8_t> w_dev(raw);
        DeviceArray<uint16_t> dq_dev(64);
        weights::Dense w{};
        w.data = w_dev.get();
        w.rows = 1;
        w.cols = 64;
        w.format = F::q2_0;
        kernels::dense::dequant_rows(w, dq_dev.get(), stream);
        cuda::sync_download(stream);
        const auto got = from_bf16(download_vec<uint16_t>(dq_dev.get(), 64));
        for (float v : got) SEPPIA_TEST_EQ(v, 1.0f);
    }

    {
        std::vector<uint8_t> raw(sizeof(kernels::BlockIQ1_M), 0u);
        raw[32] = 0x80u;
        const uint16_t d = f32_to_f16(1.0f);
        for (int k = 0; k < 4; ++k) {
            const uint16_t word = static_cast<uint16_t>(((d >> (4 * k)) & 0x0Fu) << 12);
            raw[48 + 2 * k] = static_cast<uint8_t>(word & 0xFFu);
            raw[48 + 2 * k + 1] = static_cast<uint8_t>(word >> 8);
        }
        DeviceArray<uint8_t> w_dev(raw);
        DeviceArray<uint16_t> dq_dev(256);
        weights::Dense w{};
        w.data = w_dev.get();
        w.rows = 1;
        w.cols = 256;
        w.format = F::iq1_m;
        kernels::dense::dequant_rows(w, dq_dev.get(), stream);
        cuda::sync_download(stream);
        const auto got = from_bf16(download_vec<uint16_t>(dq_dev.get(), 256));
        for (int j = 0; j < 8; ++j) SEPPIA_TEST_EQ(got[sz(j)], -0.875f);
        for (int j = 8; j < 16; ++j) SEPPIA_TEST_EQ(got[sz(j)], -1.125f);
    }

    {
        const DenseMat dm = make_dense(rng, 4, 256, F::iq2_s, 0.2);
        DeviceArray<uint16_t> x_zero(std::vector<uint16_t>(256, 0u));
        DeviceArray<float> y_dev(4);
        kernels::dense::gemv(x_zero.get(), 1, 256, dm.desc(), y_dev.get(), facts, paths, stream);
        cuda::sync_download(stream);
        for (float v : download_vec<float>(y_dev.get(), 4)) SEPPIA_TEST_EQ(v, 0.0f);
    }

    {
        std::vector<uint8_t> codes(64, 0x38u);
        std::vector<uint8_t> sc = {0x00u, 0xFFu};
        DeviceArray<uint8_t> c_dev(codes);
        DeviceArray<uint8_t> s_dev(sc);
        DeviceArray<uint16_t> dq_dev(64);
        weights::Dense w{};
        w.data = c_dev.get();
        w.scales = s_dev.get();
        w.rows = 1;
        w.cols = 64;
        w.format = F::mxfp8;
        kernels::dense::dequant_rows(w, dq_dev.get(), stream);
        cuda::sync_download(stream);
        const auto got = from_bf16(download_vec<uint16_t>(dq_dev.get(), 64));
        SEPPIA_TEST_CHECK(std::isfinite(got[0]));
        SEPPIA_TEST_CHECK(std::isfinite(got[32]));
        SEPPIA_TEST_EQ(got[32], 0.0f);
    }
}

void test_mx_decode_and_paired_gate_up(Rng& rng, const gpu::Facts& facts, const gpu::Paths& paths,
                                       Stream stream) {
    using F = weights::DenseFormat;
    for (F fmt : {F::mxfp8, F::mxfp8_block32, F::nvfp4, F::fp8_block}) {
        const int rows = 128;
        const int cols = 256;
        const MxDenseHolder wg = make_mx_dense(rng, rows, cols, fmt);
        const MxDenseHolder wu = make_mx_dense(rng, rows, cols, fmt);
        const auto x_f = randn_bf16(rng, sz(2, cols), 0.5);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        DeviceArray<uint16_t> y_dev(sz(2, rows));

        const bool expect_supported =
            facts.cc() >= 80 && paths.dense_m1 != gpu::DenseM1Path::cuda_core;
        SEPPIA_TEST_EQ(kernels::dense::supports_mx_mma(wg.desc(), 2, facts, paths),
                       expect_supported);
        SEPPIA_TEST_EQ(kernels::dense::supports_mx_mma_pair(wg.desc(), wu.desc(), 2, facts, paths),
                       expect_supported);
        if (expect_supported) {
            kernels::dense::mx_mma_bf16(x_dev.get(), 2, wg.desc(), y_dev.get(), facts, paths, stream);
            cuda::sync_download(stream);
            const auto got = from_bf16(download_vec<uint16_t>(y_dev.get(), sz(2, rows)));
            const auto ref = matmul_ref_f64(x_f, 2, cols, wg.ref_vals, rows);
            SEPPIA_TEST_CHECK(check_rel_l2(("mx_mma_" + std::string(weights::name_of(fmt))).c_str(),
                                           got, ref, 1.5e-2));

            DeviceArray<uint16_t> gu_dev(sz(2, rows));
            kernels::dense::mx_mma_gate_up_bf16(x_dev.get(), 2, wg.desc(), wu.desc(), gu_dev.get(),
                                                facts, paths, stream);
            cuda::sync_download(stream);
            const auto got_gu = from_bf16(download_vec<uint16_t>(gu_dev.get(), sz(2, rows)));
            const auto rg = matmul_ref_f64(x_f, 2, cols, wg.ref_vals, rows);
            const auto ru = matmul_ref_f64(x_f, 2, cols, wu.ref_vals, rows);
            std::vector<double> ref_gu(sz(2, rows));
            for (std::size_t i = 0; i < ref_gu.size(); ++i) {
                ref_gu[i] = swiglu_ref_f64(rg[i], ru[i], false);
            }
            SEPPIA_TEST_CHECK(
                check_rel_l2(("mx_gate_up_" + std::string(weights::name_of(fmt))).c_str(), got_gu,
                             ref_gu, 2e-2));
        }
    }
}

void test_block_gemm_120a_nvfp4(const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    Rng rng(0x5E991A12ULL);
    using F = weights::DenseFormat;
    using EK = kernels::dense::DenseEpilogueKind;
    struct Case {
        int m;
        int n;
        int k;
        bool expect_supported;
    };
    const bool has_120a_mma =
        facts.has_block_scaled_mma && paths.dense_mma == gpu::DenseMmaPath::block_scaled_120a;
    const Case k_cases[] = {
        {4, 16, 128, false},
        {9, 16, 128, false},
        {16, 128, 384, false},
        {32, 128, 512, false},
        {33, 64, 256, has_120a_mma},
        {48, 64, 256, has_120a_mma},
        {56, 48, 256, has_120a_mma},
        {57, 48, 256, has_120a_mma},
        {64, 128, 256, has_120a_mma},
        {128, 128, 256, has_120a_mma},
    };
    for (const Case& tc : k_cases) {
        const MxDenseHolder mh = make_mx_dense(rng, tc.n, tc.k, F::nvfp4);
        const weights::Dense w = mh.desc();
        const bool supported = kernels::dense::supports_block_gemm_120a(w, tc.m, facts, paths);
        SEPPIA_TEST_EQ(supported, tc.expect_supported);
        if (!tc.expect_supported) continue;

        const auto x_f = randn_bf16(rng, sz(tc.m, tc.k), 0.5);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        DeviceArray<uint16_t> y_dev(sz(tc.m, tc.n));
        const std::size_t ws_bytes = kernels::dense::block_gemm_120a_scratch_bytes(w, tc.m);
        SEPPIA_TEST_CHECK(ws_bytes > 0);
        cuda::Arena ws(ws_bytes);

        kernels::dense::block_gemm_120a(x_dev.get(), tc.m, w, y_dev.get(), ws.at(0), ws_bytes,
                                        facts, paths, stream);
        cuda::sync_download(stream);
        const auto got = from_bf16(download_vec<uint16_t>(y_dev.get(), sz(tc.m, tc.n)));
        const auto ref = matmul_ref_f64(x_f, tc.m, tc.k, mh.ref_vals, tc.n);
        SEPPIA_TEST_CHECK(
            check_rel_l2(("nvfp4_bg120a_m" + std::to_string(tc.m)).c_str(), got, ref, 0.15));

        if (tc.m == 33 || tc.m == 56 || tc.m == 64 || tc.m == 128) {
            constexpr float k_exact_e2m1[8] = {-2.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 2.0f, 0.0f};
            std::vector<float> xe_f(sz(tc.m, tc.k));
            for (std::size_t i = 0; i < xe_f.size(); ++i) {
                xe_f[i] = ((i & 15u) == 0u) ? 2.0f : k_exact_e2m1[rng.next() & 7u];
            }
            DeviceArray<uint16_t> xe_dev(to_bf16(xe_f));
            DeviceArray<uint16_t> ye_dev(sz(tc.m, tc.n));
            kernels::dense::block_gemm_120a(xe_dev.get(), tc.m, w, ye_dev.get(), ws.at(0), ws_bytes,
                                            facts, paths, stream);
            cuda::sync_download(stream);
            const auto gote = from_bf16(download_vec<uint16_t>(ye_dev.get(), sz(tc.m, tc.n)));
            const auto refe = matmul_ref_f64(xe_f, tc.m, tc.k, mh.ref_vals, tc.n);
            SEPPIA_TEST_CHECK(check_rel_l2(
                ("nvfp4_bg120a_exact_m" + std::to_string(tc.m)).c_str(), gote, refe, 5e-3));

            const auto res_f = randn_bf16(rng, sz(tc.m, tc.n), 0.3);
            DeviceArray<uint16_t> y_res(to_bf16(res_f));
            kernels::dense::block_gemm_120a(x_dev.get(), tc.m, w, y_res.get(), ws.at(0), ws_bytes,
                                            facts, paths, stream,
                                            kernels::dense::DenseEpilogue{EK::add_residual, 0.0f});
            cuda::sync_download(stream);
            const auto got_res = from_bf16(download_vec<uint16_t>(y_res.get(), sz(tc.m, tc.n)));
            std::vector<double> ref_res(sz(tc.m, tc.n));
            for (std::size_t i = 0; i < ref_res.size(); ++i) {
                ref_res[i] = static_cast<double>(res_f[i]) + ref[i];
            }
            SEPPIA_TEST_CHECK(check_rel_l2(
                ("nvfp4_bg120a_res_m" + std::to_string(tc.m)).c_str(), got_res, ref_res, 0.15));

            DeviceArray<uint16_t> y_sq(sz(tc.m, tc.n));
            const float clamp = (tc.m == 64) ? 0.0f : 10.0f;
            kernels::dense::block_gemm_120a(
                x_dev.get(), tc.m, w, y_sq.get(), ws.at(0), ws_bytes, facts, paths, stream,
                kernels::dense::DenseEpilogue{EK::squared_relu_tanh, clamp});
            cuda::sync_download(stream);
            const auto got_sq = from_bf16(download_vec<uint16_t>(y_sq.get(), sz(tc.m, tc.n)));
            for (std::size_t i = 0; i < got_sq.size(); ++i) {
                float v = bf16_round(got[i]);
                if (!(v > 0.0f)) {
                    v = 0.0f;
                } else {
                    if (clamp > 0.0f) v = clamp * std::tanh(v / clamp);
                    v = v * v;
                }
                const float exp_v = bf16_round(v);
                SEPPIA_TEST_CHECK(std::fabs(got_sq[i] - exp_v) <= 1e-2f * std::max(1.0f, exp_v));
            }
        }
    }

    const MxDenseHolder mh = make_mx_dense(rng, 32, 256, F::nvfp4);
    const weights::Dense w = mh.desc();
    const bool zero_supported = kernels::dense::supports_block_gemm_120a(w, 48, facts, paths);
    SEPPIA_TEST_EQ(zero_supported, has_120a_mma);
    if (has_120a_mma) {
        DeviceArray<uint16_t> x_zero(std::vector<uint16_t>(sz(48, 256), 0u));
        DeviceArray<uint16_t> y_dev(sz(48, 32));
        const std::size_t ws_bytes = kernels::dense::block_gemm_120a_scratch_bytes(w, 48);
        cuda::Arena ws(ws_bytes);
        kernels::dense::block_gemm_120a(x_zero.get(), 48, w, y_dev.get(), ws.at(0), ws_bytes,
                                        facts, paths, stream);
        cuda::sync_download(stream);
        for (float v : from_bf16(download_vec<uint16_t>(y_dev.get(), sz(48, 32)))) {
            SEPPIA_TEST_EQ(v, 0.0f);
        }

        const MxDenseHolder inv_mh = make_mx_dense(rng, 256, 256, F::nvfp4);
        const weights::Dense inv_w = inv_mh.desc();
        constexpr int k_big_m = 197;
        const auto x_big_f = randn_bf16(rng, sz(k_big_m, 256), 0.5);
        DeviceArray<uint16_t> x_big_dev(to_bf16(x_big_f));
        DeviceArray<uint16_t> y_big_dev(sz(k_big_m, 256));
        const std::size_t big_ws_b = kernels::dense::block_gemm_120a_scratch_bytes(inv_w, k_big_m);
        cuda::Arena big_ws(big_ws_b);
        kernels::dense::block_gemm_120a(x_big_dev.get(), k_big_m, inv_w, y_big_dev.get(),
                                        big_ws.at(0), big_ws_b, facts, paths, stream);
        cuda::sync_download(stream);
        const auto y_big_bits = download_vec<uint16_t>(y_big_dev.get(), sz(k_big_m, 256));
        for (int sm : {40, 45, 64}) {
            DeviceArray<uint16_t> y_sm_dev(sz(sm, 256));
            const std::size_t sm_ws_b = kernels::dense::block_gemm_120a_scratch_bytes(inv_w, sm);
            cuda::Arena sm_ws(sm_ws_b);
            kernels::dense::block_gemm_120a(x_big_dev.get(), sm, inv_w, y_sm_dev.get(),
                                            sm_ws.at(0), sm_ws_b, facts, paths, stream);
            cuda::sync_download(stream);
            const auto y_sm_bits = download_vec<uint16_t>(y_sm_dev.get(), sz(sm, 256));
            for (std::size_t idx = 0; idx < y_sm_bits.size(); ++idx) {
                SEPPIA_TEST_EQ(y_sm_bits[idx], y_big_bits[idx]);
            }
        }
    }
}

void test_moe_quant_matrix(Rng& rng, const gpu::Facts& facts, const gpu::Paths& paths,
                           Stream stream, bool fast) {
    using EF = weights::ExpertFormat;
    const kernels::moe::LaunchConfig pol = nn::moe_policy(facts, paths);
    const int E = 4;
    const int H = 256;
    const int I = 256;
    const int top_k = 2;
    const kernels::moe::Shape shape{.hidden = H, .inter = I, .experts = E, .top_k = top_k, .softcap_act = false};
    const int m_dec = 2;
    const int tok_pre = fast ? 12 : 24;

    std::vector<int32_t> idx_dec = {0, 2, 1, 3};
    std::vector<float> wts_dec = {0.6f, 0.4f, 0.3f, 0.7f};
    DeviceArray<int32_t> idx_dec_dev(idx_dec);
    DeviceArray<float> wts_dec_dev(wts_dec);

    auto run_pair = [&](EF f13, EF f2, weights::GateUpLayout gu_layout, bool test_delta) {
        const std::size_t rb13 =
            (f13 == EF::mxfp8_block32) ? sz(H) : weights::storage_bytes(gguf_storage_of(f13), sz(H)).value();
        const std::size_t rb2 =
            (f2 == EF::mxfp8_block32) ? sz(I) : weights::storage_bytes(gguf_storage_of(f2), sz(I)).value();
        std::vector<uint8_t> raw13(sz(E, 2 * I) * rb13);
        std::vector<uint8_t> raw2(sz(E, H) * rb2);
        std::vector<uint8_t> sc13, sc2;
        std::vector<double> ref13(sz(E, 2 * I, H));
        std::vector<double> ref2(sz(E, H, I));

        auto fill_exp = [&](EF fmt, int rows_e, int cols_e, std::size_t rb, std::vector<uint8_t>& raw,
                            std::vector<uint8_t>& sc, std::vector<double>& ref) {
            if (fmt == EF::mxfp8_block32) {
                const int sc_r = (E * rows_e) / 32;
                const int sc_c = cols_e / 32;
                sc.resize(sz(sc_r, sc_c));
                for (uint8_t& b : sc) b = static_cast<uint8_t>(124 + (rng.next() % 5));
                for (int r = 0; r < E * rows_e; ++r) {
                    for (int c = 0; c < cols_e; ++c) {
                        const uint8_t code = f32_to_e4m3(static_cast<float>(rng.normal() * 1.2));
                        raw[sz(r, cols_e) + sz(c)] = code;
                        ref[sz(r, cols_e) + sz(c)] =
                            static_cast<double>(fp8_e4m3_to_f32(code)) *
                            static_cast<double>(ue8m0_to_f32(sc[sz(r >> 5, sc_c) + sz(c >> 5)]));
                    }
                }
            } else {
                const weights::Storage st = gguf_storage_of(fmt);
                std::vector<float> tmp(sz(cols_e));
                for (int r = 0; r < E * rows_e; ++r) {
                    uint8_t* rp = raw.data() + sz(r) * rb;
                    fill_gguf_row(rng, st, rp, cols_e, 0.2, GgufProfile::moe);
                    model::dequant_row_f32(st, rp, cols_e, tmp.data());
                    for (int c = 0; c < cols_e; ++c) ref[sz(r, cols_e) + sz(c)] = tmp[sz(c)];
                }
            }
        };
        fill_exp(f13, 2 * I, H, rb13, raw13, sc13, ref13);
        fill_exp(f2, H, I, rb2, raw2, sc2, ref2);

        DeviceArray<uint8_t> w13_dev(raw13);
        DeviceArray<uint8_t> w2_dev(raw2);
        std::optional<DeviceArray<uint8_t>> s13_dev, s2_dev;
        if (!sc13.empty()) s13_dev.emplace(sc13);
        if (!sc2.empty()) s2_dev.emplace(sc2);

        weights::Expert ex{};
        ex.w13 = w13_dev.get();
        ex.w13_scale = s13_dev ? s13_dev->get() : nullptr;
        ex.w2 = w2_dev.get();
        ex.w2_scale = s2_dev ? s2_dev->get() : nullptr;
        ex.w13_format = f13;
        ex.w2_format = f2;
        ex.gate_up = gu_layout;

        DeviceArray<int32_t> eids_dev(std::vector<int32_t>{0, 3});
        DeviceArray<uint16_t> dq_dev(sz(2, 2 * I, H));
        kernels::moe::dequant_experts(ex.w13, ex.w13_scale, nullptr, eids_dev.get(), 2, 2 * I, H,
                                      f13, dq_dev.get(), stream);
        cuda::sync_download(stream);
        const auto dq_f = from_bf16(download_vec<uint16_t>(dq_dev.get(), sz(2, 2 * I, H)));
        std::vector<double> dq_ref(sz(2, 2 * I, H));
        std::memcpy(dq_ref.data(), ref13.data(), sz(2 * I, H) * sizeof(double));
        std::memcpy(dq_ref.data() + sz(2 * I, H), ref13.data() + sz(3, 2 * I, H),
                    sz(2 * I, H) * sizeof(double));
        SEPPIA_TEST_CHECK(check_rel_l2(("moe_dq_" + std::string(weights::name_of(f13))).c_str(),
                                       dq_f, dq_ref, 5e-3));

        const auto x_f = randn_bf16(rng, sz(m_dec, H), 0.5);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        DeviceArray<uint16_t> act_dev(sz(m_dec * top_k, I));
        DeviceArray<float> out_dev(sz(m_dec, H));
        std::vector<float2> dgu_h(sz(m_dec * top_k, I));
        for (float2& d : dgu_h) {
            d.x = static_cast<float>(rng.normal() * 0.05);
            d.y = static_cast<float>(rng.normal() * 0.05);
        }
        DeviceArray<float2> dgu_dev(dgu_h);
        const float2* dgu_ptr = test_delta ? dgu_dev.get() : nullptr;

        const auto wb = kernels::moe::workspace_bytes(pol, m_dec, tok_pre, shape);
        DeviceArray<uint8_t> ws_buf(std::max<std::size_t>(wb.scratch_bytes, 256));
        DeviceArray<uint32_t> ws_cnt(std::max<std::size_t>(wb.counter_bytes / 4, 64));
        CUDA_CHECK(cudaMemsetAsync(ws_cnt.get(), 0, ws_cnt.bytes(), stream));
        kernels::moe::Workspace mws{ws_buf.get(), ws_buf.bytes(), ws_cnt.get(), ws_cnt.bytes()};

        kernels::moe::up(x_dev.get(), m_dec, idx_dec_dev.get(), ex, act_dev.get(), pol, stream,
                         shape, dgu_ptr, &mws);
        kernels::moe::down(act_dev.get(), m_dec, idx_dec_dev.get(), wts_dec_dev.get(), ex, nullptr,
                           nullptr, out_dev.get(), nullptr, mws, pol, stream, shape);
        cuda::sync_download(stream);

        std::vector<double> act_ref(sz(m_dec * top_k, I));
        for (int s = 0; s < m_dec * top_k; ++s) {
            const int tok = s / top_k;
            const int e = idx_dec[sz(s)];
            for (int j = 0; j < I; ++j) {
                const int rg = (gu_layout == weights::GateUpLayout::split) ? j : (2 * j);
                const int ru = (gu_layout == weights::GateUpLayout::split) ? (I + j) : (2 * j + 1);
                double g = 0.0, u = 0.0;
                for (int c = 0; c < H; ++c) {
                    const double xv = static_cast<double>(x_f[sz(tok, H) + sz(c)]);
                    g += xv * ref13[sz(e, 2 * I, H) + sz(rg, H) + sz(c)];
                    u += xv * ref13[sz(e, 2 * I, H) + sz(ru, H) + sz(c)];
                }
                if (test_delta) {
                    g += static_cast<double>(dgu_h[sz(s, I) + sz(j)].x);
                    u += static_cast<double>(dgu_h[sz(s, I) + sz(j)].y);
                }
                act_ref[sz(s, I) + sz(j)] =
                    static_cast<double>(bf16_round(static_cast<float>(swiglu_ref_f64(g, u, false))));
            }
        }
        std::vector<double> down_ref(sz(m_dec, H), 0.0);
        for (int tok = 0; tok < m_dec; ++tok) {
            for (int r = 0; r < H; ++r) {
                double sum = 0.0;
                for (int k = 0; k < top_k; ++k) {
                    const int s = tok * top_k + k;
                    const int e = idx_dec[sz(s)];
                    double dot = 0.0;
                    for (int j = 0; j < I; ++j) {
                        dot += act_ref[sz(s, I) + sz(j)] * ref2[sz(e, H, I) + sz(r, I) + sz(j)];
                    }
                    sum += static_cast<double>(wts_dec[sz(s)]) * dot;
                }
                down_ref[sz(tok, H) + sz(r)] = sum;
            }
        }
        const auto act_got = from_bf16(download_vec<uint16_t>(act_dev.get(), sz(m_dec * top_k, I)));
        const auto down_got = download_vec<float>(out_dev.get(), sz(m_dec, H));
        SEPPIA_TEST_CHECK(check_rel_l2(("moe_up_" + std::string(weights::name_of(f13))).c_str(),
                                       act_got, act_ref, 2.5e-2));
        SEPPIA_TEST_CHECK(check_rel_l2(("moe_down_" + std::string(weights::name_of(f2))).c_str(),
                                       down_got, down_ref, 2.5e-2));

        const auto xp_f = randn_bf16(rng, sz(tok_pre, H), 0.4);
        std::vector<int32_t> idx_p(sz(tok_pre, top_k));
        std::vector<float> wts_p(sz(tok_pre, top_k), 0.5f);
        for (int t = 0; t < tok_pre; ++t) {
            idx_p[sz(t, top_k) + 0] = t % E;
            idx_p[sz(t, top_k) + 1] = (t + 1) % E;
        }
        DeviceArray<uint16_t> xp_dev(to_bf16(xp_f));
        DeviceArray<int32_t> idxp_dev(idx_p);
        DeviceArray<float> wtsp_dev(wts_p);
        DeviceArray<uint16_t> actp_dev(sz(tok_pre * top_k, I));
        DeviceArray<uint16_t> dnp_dev(sz(tok_pre * top_k, H));
        DeviceArray<uint16_t> outp_dev(sz(tok_pre, H));
        const auto rw = kernels::moe::bind_route_work(mws, tok_pre, shape);
        kernels::moe::route(idxp_dev.get(), tok_pre, rw, stream);
        kernels::moe::wgemm_gate_up(ex, xp_dev.get(), tok_pre, rw, actp_dev.get(), pol, stream);
        kernels::moe::wgemm_down(ex, actp_dev.get(), tok_pre, rw, dnp_dev.get(), pol, stream);
        kernels::moe::combine(dnp_dev.get(), wtsp_dev.get(), tok_pre, outp_dev.get(), stream, shape);
        cuda::sync_download(stream);
        const auto outp_got = from_bf16(download_vec<uint16_t>(outp_dev.get(), sz(tok_pre, H)));
        std::vector<double> outp_ref(sz(tok_pre, H), 0.0);
        for (int t = 0; t < tok_pre; ++t) {
            for (int k = 0; k < top_k; ++k) {
                const int e = idx_p[sz(t, top_k) + sz(k)];
                std::vector<double> a(sz(I));
                for (int j = 0; j < I; ++j) {
                    const int rg = (gu_layout == weights::GateUpLayout::split) ? j : (2 * j);
                    const int ru = (gu_layout == weights::GateUpLayout::split) ? (I + j) : (2 * j + 1);
                    double g = 0.0, u = 0.0;
                    for (int c = 0; c < H; ++c) {
                        const double xv = static_cast<double>(xp_f[sz(t, H) + sz(c)]);
                        g += xv * ref13[sz(e, 2 * I, H) + sz(rg, H) + sz(c)];
                        u += xv * ref13[sz(e, 2 * I, H) + sz(ru, H) + sz(c)];
                    }
                    a[sz(j)] = static_cast<double>(bf16_round(static_cast<float>(swiglu_ref_f64(g, u, false))));
                }
                for (int r = 0; r < H; ++r) {
                    double d = 0.0;
                    for (int j = 0; j < I; ++j) d += a[sz(j)] * ref2[sz(e, H, I) + sz(r, I) + sz(j)];
                    outp_ref[sz(t, H) + sz(r)] += 0.5 * d;
                }
            }
        }
        SEPPIA_TEST_CHECK(check_rel_l2(("wgemm_" + std::string(weights::name_of(f13))).c_str(),
                                       outp_got, outp_ref, 3e-2));
    };

    run_pair(EF::q4_1, EF::q5_1, weights::GateUpLayout::split, true);
    run_pair(EF::q2_0, EF::mxfp4, weights::GateUpLayout::interleaved, false);
    run_pair(EF::iq1_s, EF::iq2_xs, weights::GateUpLayout::split, true);
    run_pair(EF::iq1_m, EF::iq2_xxs, weights::GateUpLayout::split, false);
    run_pair(EF::iq2_s, EF::iq3_xxs, weights::GateUpLayout::interleaved, false);
    run_pair(EF::iq3_s, EF::iq3_s, weights::GateUpLayout::split, false);
    run_pair(EF::mxfp8_block32, EF::mxfp8_block32, weights::GateUpLayout::split, true);

    {
        weights::Expert bad{};
        DeviceArray<uint8_t> d(64);
        DeviceArray<uint16_t> x(sz(H));
        DeviceArray<uint16_t> act(sz(top_k, I));
        bad.w13 = d.get();
        bad.w13_scale = d.get();
        bad.w13_format = EF::mxfp8_block32;
        bad.gate_up = weights::GateUpLayout::interleaved;
        SEPPIA_TEST_THROWS(kernels::moe::up(x.get(), 1, idx_dec_dev.get(), bad, act.get(), pol,
                                            stream, shape),
                           std::runtime_error);
        bad.gate_up = weights::GateUpLayout::split;
        bad.w13_scale = nullptr;
        SEPPIA_TEST_THROWS(kernels::moe::up(x.get(), 1, idx_dec_dev.get(), bad, act.get(), pol,
                                            stream, shape),
                           std::runtime_error);
    }
}

void test_graph_nn_and_vram_leak(Rng& rng, const gpu::Facts& facts, const gpu::Paths& paths,
                                 Stream stream) {
    using F = weights::DenseFormat;
    const DenseMat dm = make_dense(rng, 64, 256, F::iq3_s, 0.2);
    const std::size_t sb = kernels::dense::s8tc_matrix_bytes(F::iq3_s, 64, 256);
    DeviceArray<uint8_t> s8_dev(sb);
    kernels::dense::repack_to_s8tc(dm.desc().data, F::iq3_s, 64, 256, s8_dev.get(), stream);
    weights::Dense ws = dm.desc();
    ws.data = s8_dev.get();
    ws.layout = weights::DenseLayout::s8tc_16x32;

    const auto x_f = randn_bf16(rng, sz(2, 256), 0.5);
    DeviceArray<uint16_t> x_dev(to_bf16(x_f));
    DeviceArray<float> y_eager(sz(2, 64));
    DeviceArray<float> y_graph(sz(2, 64));
    kernels::dense::gemv(x_dev.get(), 2, 256, ws, y_eager.get(), facts, paths, stream);
    cuda::sync_download(stream);
    capture_and_run_once(stream, [&] {
        kernels::dense::gemv(x_dev.get(), 2, 256, ws, y_graph.get(), facts, paths, stream);
    });
    const auto ve = download_vec<float>(y_eager.get(), sz(2, 64));
    const auto vg = download_vec<float>(y_graph.get(), sz(2, 64));
    SEPPIA_TEST_CHECK(std::memcmp(ve.data(), vg.data(), ve.size() * sizeof(float)) == 0);

    {
        const MxDenseHolder mh = make_mx_dense(rng, 128, 256, F::mxfp8_block32);
        nn::LmHead head{};
        head.w = mh.desc();
        head.facts = &facts;
        head.paths = &paths;
        const auto hx = randn_bf16(rng, sz(16, 256), 0.5);
        DeviceArray<uint16_t> hx_dev(to_bf16(hx));
        DeviceArray<float> logits_dev(sz(16, 128));
        nn::Ctx mc = nn::Ctx::measure();
        head.forward(mc, nn::Tensor<const __nv_bfloat16>{reinterpret_cast<const __nv_bfloat16*>(hx_dev.get()), 16, 256},
                     nn::Tensor<float>{logits_dev.get(), 16, 128});
        cuda::Arena scratch(std::max<std::size_t>(mc.total_bytes(), 256));
        nn::Ctx live = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), stream);
        perf::set_console_echo(false);
        perf::state().reset_request();
        head.forward(live, nn::Tensor<const __nv_bfloat16>{reinterpret_cast<const __nv_bfloat16*>(hx_dev.get()), 16, 256},
                     nn::Tensor<float>{logits_dev.get(), 16, 128});
        cuda::sync_download(stream);
        const auto got = download_vec<float>(logits_dev.get(), sz(16, 128));
        const auto ref = matmul_ref_f64(hx, 16, 256, mh.ref_vals, 128);
        const double bar =
            kernels::dense::supports_block_gemm_120a(head.w, 16, facts, paths) ? 3.5e-2 : 1.5e-2;
        SEPPIA_TEST_CHECK(check_rel_l2("nn_lm_head_mxfp8_blk32", got, ref, bar));
        if (!kernels::dense::supports_block_gemm_120a(head.w, 16, facts, paths) &&
            !kernels::dense::supports_mx_mma(head.w, 16, facts, paths)) {
            SEPPIA_TEST_CHECK(perf::state().format_warnings().find("head_dequant_fallback") !=
                              std::string::npos);
        }
        perf::state().reset_request();
        perf::set_console_echo(true);
    }

    {
        const DenseMat dm_lin = make_dense(rng, 64, 256, F::iq2_xs, 0.2);
        nn::Linear lin{};
        lin.w = dm_lin.desc();
        lin.facts = &facts;
        lin.paths = &paths;
        const auto lx = randn_bf16(rng, sz(2, 256), 0.5);
        DeviceArray<uint16_t> lx_dev(to_bf16(lx));
        DeviceArray<uint16_t> ly_dev(sz(2, 64));
        nn::Ctx mc = nn::Ctx::measure();
        lin.forward(mc, nn::Tensor<const __nv_bfloat16>{reinterpret_cast<const __nv_bfloat16*>(lx_dev.get()), 2, 256},
                    nn::Tensor<__nv_bfloat16>{reinterpret_cast<__nv_bfloat16*>(ly_dev.get()), 2, 64});
        cuda::Arena scratch(std::max<std::size_t>(mc.total_bytes(), 256));
        nn::Ctx live = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), stream);
        lin.forward(live, nn::Tensor<const __nv_bfloat16>{reinterpret_cast<const __nv_bfloat16*>(lx_dev.get()), 2, 256},
                    nn::Tensor<__nv_bfloat16>{reinterpret_cast<__nv_bfloat16*>(ly_dev.get()), 2, 64});
        cuda::sync_download(stream);
        const auto got = from_bf16(download_vec<uint16_t>(ly_dev.get(), sz(2, 64)));
        const auto ref = matmul_ref_f64(lx, 2, 256, dm_lin.ref_vals, 64);
        SEPPIA_TEST_CHECK(check_dp4a_parity("nn_linear_iq2_xs", got, ref));
    }

    cuda::sync_download(stream);
    std::size_t free0 = 0, total0 = 0, free1 = 0, total1 = 0;
    CUDA_CHECK(cudaMemGetInfo(&free0, &total0));
    for (int iter = 0; iter < 3; ++iter) {
        kernels::dense::gemv(x_dev.get(), 2, 256, ws, y_eager.get(), facts, paths, stream);
    }
    cuda::sync_download(stream);
    CUDA_CHECK(cudaMemGetInfo(&free1, &total1));
    SEPPIA_TEST_EQ(free0, free1);
}

std::size_t host_sf_128x4_swizzle_idx(int r, int k_blk, int k_sf_tiles) noexcept {
    const int r_tile = r >> 7;
    const int r_in = r & 127;
    const int k_tile = k_blk >> 2;
    const int k_in = k_blk & 3;
    const int sub_r = r_in & 31;
    const int grp4 = r_in >> 5;
    return (static_cast<std::size_t>(r_tile) * static_cast<std::size_t>(k_sf_tiles) +
            static_cast<std::size_t>(k_tile)) *
               512u +
           static_cast<std::size_t>(sub_r * 16 + grp4 * 4 + k_in);
}

void test_nvfp4_quant_and_swizzle_oracle(const gpu::Facts& facts, Stream stream) {
    Rng rng(0x5E991A77ULL);
    for (int rows : {64, 144, 528}) {
        for (int k : {32, 64, 288, 1024}) {
            const int n_blks = k / 16;
            const int k_sf_tiles = (n_blks + 3) / 4;
            const int rows_pad = (rows + 127) & ~127;
            const std::size_t swz_bytes = kernels::dense::nvfp4_swizzled_scale_bytes(rows, k);
            SEPPIA_TEST_EQ(swz_bytes, static_cast<std::size_t>(rows_pad) *
                                          static_cast<std::size_t>(k_sf_tiles * 4));
            std::vector<uint8_t> flat(sz(rows, n_blks));
            for (std::size_t i = 0; i < flat.size(); ++i) {
                flat[i] = static_cast<uint8_t>((rng.next() % 125u) + 1u);
            }
            DeviceArray<uint8_t> flat_dev(flat);
            DeviceArray<uint8_t> swz_dev(swz_bytes);
            CUDA_CHECK(cudaMemsetAsync(swz_dev.get(), 0xA5, swz_bytes, stream));
            kernels::dense::swizzle_nvfp4_scales_128x4(flat_dev.get(), rows, k, swz_dev.get(),
                                                       stream);
            cuda::sync_download(stream);
            const auto got = download_vec<uint8_t>(swz_dev.get(), swz_bytes);
            for (int r = 0; r < rows_pad; ++r) {
                for (int kb = 0; kb < k_sf_tiles * 4; ++kb) {
                    const uint8_t exp_b =
                        (r < rows && kb < n_blks) ? flat[sz(r, n_blks) + sz(kb)] : 0u;
                    SEPPIA_TEST_EQ(got[host_sf_128x4_swizzle_idx(r, kb, k_sf_tiles)], exp_b);
                }
            }
        }
    }

    const bool expect_supported = facts.has_block_scaled_mma && facts.cc() >= 120;
    if (!expect_supported) {
#ifndef SEPPIA_HAS_SM120A
        DeviceArray<uint16_t> x_dev(sz(16, 32));
        DeviceArray<uint8_t> fp4_dev(sz(16, 16));
        DeviceArray<uint8_t> swz_dev(kernels::dense::nvfp4_swizzled_scale_bytes(16, 32));
        SEPPIA_TEST_THROWS(kernels::dense::quantize_bf16_to_nvfp4_swz(
                               x_dev.get(), 16, 32, 0.5f, fp4_dev.get(), swz_dev.get(), stream),
                           std::runtime_error);
#endif
        return;
    }

    for (int m : {1, 15, 16, 17, 65, 131}) {
        for (int k : {32, 64, 288, 1024}) {
            const int m_pad16 = (m + 15) & ~15;
            const int m_pad128 = (m + 127) & ~127;
            const int n_blks = k / 16;
            const int k_sf_tiles = (n_blks + 3) / 4;
            const std::size_t fp4_bytes = sz(m_pad16, k / 2);
            const std::size_t swz_bytes = kernels::dense::nvfp4_swizzled_scale_bytes(m_pad16, k);

            std::vector<uint16_t> x_bf16(sz(m, k), 0u);
            std::vector<float> x_clean(sz(m, k), 0.0f);
            for (int r = 0; r < m; ++r) {
                for (int c = 0; c < k; ++c) {
                    const std::size_t idx = sz(r, k) + sz(c);
                    if (r == 0 && c < 16) {
                        x_bf16[idx] = 0u;
                        x_clean[idx] = 0.0f;
                    } else if (r == m - 1 && c == 0) {
                        x_bf16[idx] = 0x7FC0u;
                        x_clean[idx] = 0.0f;
                    } else if (r == m - 1 && c == 1) {
                        x_bf16[idx] = 0x7F80u;
                        x_clean[idx] = 0.0f;
                    } else if (r == m - 1 && c == 2) {
                        x_bf16[idx] = 0xFF80u;
                        x_clean[idx] = 0.0f;
                    } else if (r == m - 1 && c == 3) {
                        x_bf16[idx] = 0x0001u;
                        x_clean[idx] = bf16_to_f32(0x0001u);
                    } else {
                        const float v = static_cast<float>(rng.normal() * 1.5);
                        x_bf16[idx] = f32_to_bf16(v);
                        x_clean[idx] = bf16_to_f32(x_bf16[idx]);
                    }
                }
            }

            constexpr float k_act_scale = 2.0f;
            DeviceArray<uint16_t> x_dev(x_bf16);
            DeviceArray<uint8_t> fp4_dev(fp4_bytes);
            DeviceArray<uint8_t> swz_dev(swz_bytes);
            CUDA_CHECK(cudaMemsetAsync(fp4_dev.get(), 0xA5, fp4_bytes, stream));
            CUDA_CHECK(cudaMemsetAsync(swz_dev.get(), 0xA5, swz_bytes, stream));
            kernels::dense::quantize_bf16_to_nvfp4_swz(
                x_dev.get(), m, k, 1.0f / k_act_scale, fp4_dev.get(), swz_dev.get(), stream);
            cuda::sync_download(stream);

            const auto fp4_h = download_vec<uint8_t>(fp4_dev.get(), fp4_bytes);
            const auto swz_h = download_vec<uint8_t>(swz_dev.get(), swz_bytes);
            for (int r = m; r < m_pad16; ++r) {
                for (int c = 0; c < k / 2; ++c) {
                    SEPPIA_TEST_EQ(fp4_h[sz(r, k / 2) + sz(c)], uint8_t{0});
                }
            }
            for (int r = 0; r < m_pad128; ++r) {
                for (int kb = 0; kb < k_sf_tiles * 4; ++kb) {
                    const uint8_t sb = swz_h[host_sf_128x4_swizzle_idx(r, kb, k_sf_tiles)];
                    SEPPIA_TEST_CHECK(sb != 0x7Fu);
                    if (r >= m || kb >= n_blks) {
                        SEPPIA_TEST_EQ(sb, uint8_t{0});
                    }
                }
            }
            SEPPIA_TEST_EQ(swz_h[host_sf_128x4_swizzle_idx(0, 0, k_sf_tiles)], uint8_t{0});

            std::vector<float> recon(sz(m, k), 0.0f);
            std::vector<double> ref(sz(m, k), 0.0);
            for (int r = 0; r < m; ++r) {
                for (int kb = 0; kb < n_blks; ++kb) {
                    const uint8_t sb = swz_h[host_sf_128x4_swizzle_idx(r, kb, k_sf_tiles)];
                    const float sc = fp8_e4m3_to_f32(sb) * k_act_scale * 0.5f;
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t packed = fp4_h[sz(r, k / 2) + sz(kb * 8 + j)];
                        const int c0 = kb * 16 + 2 * j;
                        const int c1 = c0 + 1;
                        recon[sz(r, k) + sz(c0)] =
                            static_cast<float>(kernels::mxfp4_value(packed & 0x0Fu)) * sc;
                        recon[sz(r, k) + sz(c1)] =
                            static_cast<float>(kernels::mxfp4_value(packed >> 4)) * sc;
                        ref[sz(r, k) + sz(c0)] = static_cast<double>(x_clean[sz(r, k) + sz(c0)]);
                        ref[sz(r, k) + sz(c1)] = static_cast<double>(x_clean[sz(r, k) + sz(c1)]);
                    }
                }
            }
            SEPPIA_TEST_CHECK(check_rel_l2("nvfp4_quant_swz_recon", recon, ref, 0.20));
        }
    }
}

void test_nvfp4_dequant_fp8_and_linear_a16_only(Rng& rng, const gpu::Facts& facts,
                                               const gpu::Paths& paths, Stream stream) {
    using F = weights::DenseFormat;
    using EK = kernels::dense::DenseEpilogueKind;
    for (float gs : {0.25f, 1.0f, 1e-3f}) {
        const int rows = 64;
        const int cols = 256;
        const int sc_cols = cols / 16;
        std::vector<uint8_t> codes(sz(rows, cols / 2), 0u);
        std::vector<uint8_t> sc(sz(rows, sc_cols), 0u);
        std::vector<double> ref(sz(rows, cols), 0.0);
        for (int r = 0; r < rows; ++r) {
            if (r == 0 || r == rows - 1) continue;
            for (int sb = 0; sb < sc_cols; ++sb) {
                const uint8_t sb_val =
                    f32_to_e4m3(static_cast<float>(rng.uniform(0.25, 2.0))) & 0x7Fu;
                sc[sz(r, sc_cols) + sz(sb)] = sb_val;
                const double s =
                    static_cast<double>(fp8_e4m3_to_f32(sb_val)) * static_cast<double>(gs) * 0.5;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t lo = static_cast<uint8_t>(rng.next() & 0xFu);
                    const uint8_t hi = static_cast<uint8_t>(rng.next() & 0xFu);
                    codes[sz(r, cols / 2) + sz(sb * 8 + j)] = static_cast<uint8_t>(lo | (hi << 4));
                    ref[sz(r, cols) + sz(sb * 16 + 2 * j + 0)] =
                        static_cast<double>(kernels::mxfp4_value(lo)) * s;
                    ref[sz(r, cols) + sz(sb * 16 + 2 * j + 1)] =
                        static_cast<double>(kernels::mxfp4_value(hi)) * s;
                }
            }
        }
        DeviceArray<uint8_t> w_dev(codes);
        DeviceArray<uint8_t> s_dev(sc);
        weights::Dense w{};
        w.data = w_dev.get();
        w.scales = s_dev.get();
        w.rows = rows;
        w.cols = cols;
        w.format = F::nvfp4;
        w.global_scale = gs;

        DeviceArray<uint8_t> fp8_dev(sz(rows, cols));
        DeviceArray<float> sc_dev(sz(rows));
        kernels::dense::dequant_fp8_rows(w, fp8_dev.get(), sc_dev.get(), stream);
        cuda::sync_download(stream);
        const auto fp8_h = download_vec<uint8_t>(fp8_dev.get(), sz(rows, cols));
        const auto sc_h = download_vec<float>(sc_dev.get(), sz(rows));
        std::vector<float> got(sz(rows, cols));
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                got[sz(r, cols) + sz(c)] =
                    fp8_e4m3_to_f32(fp8_h[sz(r, cols) + sz(c)]) * sc_h[sz(r)];
            }
        }
        std::vector<double> ref_fp8(sz(rows, cols), 0.0);
        for (int r = 0; r < rows; ++r) {
            if (r == 0 || r == rows - 1) continue;
            std::vector<float> row_f(sz(cols), 0.0f);
            float amax = 0.0f;
            for (int sb = 0; sb < sc_cols; ++sb) {
                const float sf = fp8_e4m3_to_f32(sc[sz(r, sc_cols) + sz(sb)]) * gs * 0.5f;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t b = codes[sz(r, cols / 2) + sz(sb * 8 + j)];
                    const float v0 = static_cast<float>(kernels::mxfp4_value(b & 0x0Fu)) * sf;
                    const float v1 = static_cast<float>(kernels::mxfp4_value(b >> 4)) * sf;
                    row_f[sz(sb * 16 + 2 * j + 0)] = v0;
                    row_f[sz(sb * 16 + 2 * j + 1)] = v1;
                    amax = std::max(amax, std::max(std::fabs(v0), std::fabs(v1)));
                }
            }
            const float row_sc = amax * (1.0f / 448.0f);
            const float inv_s = amax > 0.0f ? (448.0f / amax) : 0.0f;
            for (int c = 0; c < cols; ++c) {
                ref_fp8[sz(r, cols) + sz(c)] =
                    static_cast<double>(fp8_e4m3_to_f32(f32_to_e4m3(row_f[sz(c)] * inv_s)) * row_sc);
            }
        }
        for (int c = 0; c < cols; ++c) {
            SEPPIA_TEST_EQ(got[sz(0, cols) + sz(c)], 0.0f);
            SEPPIA_TEST_EQ(got[sz(rows - 1, cols) + sz(c)], 0.0f);
        }
        SEPPIA_TEST_CHECK(check_rel_l2("nvfp4_dequant_fp8_exact", got, ref_fp8, 1e-4));
        SEPPIA_TEST_CHECK(check_rel_l2("nvfp4_dequant_fp8_f64", got, ref, 3.5e-2));
    }

    for (auto [m, n, k] : std::array<std::tuple<int, int, int>, 3>{
             {{64, 128, 256}, {128, 512, 1024}, {131, 128, 256}}}) {
        const MxDenseHolder mh = make_mx_dense(rng, n, k, F::nvfp4);
        weights::Dense w = mh.desc();
        w.nvfp4_act_mode = weights::Nvfp4ActMode::a16_only;

        const nn::LinearPath path = nn::pick_linear_path(w, m, facts, paths, true, nullptr, true);
        SEPPIA_TEST_CHECK(path != nn::LinearPath::block_gemm_120a);
        SEPPIA_TEST_CHECK(path != nn::LinearPath::nvfp4_lt);
        if (facts.has_fp8) {
            SEPPIA_TEST_EQ(path, nn::LinearPath::fp8_dequant);
        } else if (m >= 128 && n >= 512 && k >= 1024) {
            SEPPIA_TEST_EQ(path, nn::LinearPath::w8a8);
        }

        const auto x_f = randn_bf16(rng, sz(m, k), 0.5);
        const auto bias_f = randn_bf16(rng, sz(n), 0.2);
        const auto res_f = randn_bf16(rng, sz(m, n), 0.3);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        DeviceArray<uint16_t> bias_dev(to_bf16(bias_f));
        DeviceArray<uint16_t> y_dev(sz(m, n));

        nn::Linear lin{};
        lin.w = w;
        lin.facts = &facts;
        lin.paths = &paths;
        lin.blas_workspace_bytes = std::size_t{4} << 20;

        auto measure_and_run = [&](auto&& fn) {
            nn::Ctx mc = nn::Ctx::measure();
            fn(mc);
            cuda::Arena scratch(std::max<std::size_t>(mc.total_bytes(), 256));
            nn::Ctx live = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), stream);
            fn(live);
            SEPPIA_TEST_CHECK(live.total_bytes() <= scratch.capacity_bytes());
            cuda::sync_download(stream);
        };

        const auto ref = matmul_ref_f64(x_f, m, k, mh.ref_vals, n);
        const nn::Tensor<const __nv_bfloat16> xt{
            reinterpret_cast<const __nv_bfloat16*>(x_dev.get()), m, k};
        const nn::Tensor<__nv_bfloat16> yt{reinterpret_cast<__nv_bfloat16*>(y_dev.get()), m, n};

        lin.bias = reinterpret_cast<const __nv_bfloat16*>(bias_dev.get());
        measure_and_run([&](nn::Ctx& c) { lin.forward(c, xt, yt); });
        std::vector<double> ref_bias(sz(m, n));
        for (int r = 0; r < m; ++r) {
            for (int c = 0; c < n; ++c) {
                ref_bias[sz(r, n) + sz(c)] = ref[sz(r, n) + sz(c)] + static_cast<double>(bias_f[sz(c)]);
            }
        }
        SEPPIA_TEST_CHECK(check_rel_l2("nvfp4_a16_bias",
                                       from_bf16(download_vec<uint16_t>(y_dev.get(), sz(m, n))),
                                       ref_bias, 4.5e-2));

        lin.bias = nullptr;
        DeviceArray<uint16_t> h_dev(to_bf16(res_f));
        const nn::Tensor<__nv_bfloat16> ht{reinterpret_cast<__nv_bfloat16*>(h_dev.get()), m, n};
        measure_and_run([&](nn::Ctx& c) { lin.add_to(c, xt, ht); });
        std::vector<double> ref_res(sz(m, n));
        for (std::size_t i = 0; i < ref_res.size(); ++i) {
            ref_res[i] = ref[i] + static_cast<double>(res_f[i]);
        }
        SEPPIA_TEST_CHECK(check_rel_l2("nvfp4_a16_add_to",
                                       from_bf16(download_vec<uint16_t>(h_dev.get(), sz(m, n))),
                                       ref_res, 4.5e-2));

        measure_and_run([&](nn::Ctx& c) {
            lin.forward_with_epilogue(c, xt, yt,
                                      kernels::dense::DenseEpilogue{EK::squared_relu_tanh, 8.0f});
        });
        std::vector<double> ref_sq(sz(m, n));
        for (std::size_t i = 0; i < ref_sq.size(); ++i) {
            double v = ref[i];
            if (!(v > 0.0)) {
                v = 0.0;
            } else {
                v = 8.0 * std::tanh(v / 8.0);
                v = v * v;
            }
            ref_sq[i] = v;
        }
        SEPPIA_TEST_CHECK(check_rel_l2("nvfp4_a16_sqrelu",
                                       from_bf16(download_vec<uint16_t>(y_dev.get(), sz(m, n))),
                                       ref_sq, 6.0e-2));
    }
}

void test_blas_nvfp4_gemm_and_linear_lt(Rng& rng, const gpu::Facts& facts, const gpu::Paths& paths,
                                        Stream stream) {
    using F = weights::DenseFormat;
    using EK = kernels::dense::DenseEpilogueKind;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    const bool expect_blas = facts.cc() >= 120;
#else
    const bool expect_blas = false;
#endif
    const bool expect_quant_lt = expect_blas && facts.has_block_scaled_mma;
    SEPPIA_TEST_EQ(kernels::blas::supports_nvfp4_gemm(), expect_blas);

    DeviceArray<uint8_t> d_a(sz(64, 64));
    DeviceArray<uint8_t> d_b(sz(64, 64));
    DeviceArray<uint8_t> d_sa(kernels::dense::nvfp4_swizzled_scale_bytes(64, 128));
    DeviceArray<uint8_t> d_sb(kernels::dense::nvfp4_swizzled_scale_bytes(64, 128));
    DeviceArray<uint16_t> d_y(sz(64, 64));
    DeviceArray<uint8_t> d_ws(std::size_t{4} << 20);

    SEPPIA_TEST_CHECK(kernels::blas::nvfp4_gemm(d_a.get(), d_sa.get(), 128, d_b.get(), d_sb.get(),
                                                128, d_y.get(), 64, 0, 64, 128, 1.0f, d_ws.get(),
                                                d_ws.bytes(), stream));
    SEPPIA_TEST_CHECK(!kernels::blas::nvfp4_gemm(d_a.get(), d_sa.get(), 128, d_b.get(), d_sb.get(),
                                                 128, d_y.get(), 64, 15, 64, 128, 1.0f, d_ws.get(),
                                                 d_ws.bytes(), stream));
    SEPPIA_TEST_CHECK(!kernels::blas::nvfp4_gemm(d_a.get(), d_sa.get(), 128, d_b.get(), d_sb.get(),
                                                 128, d_y.get(), 64, 64, 15, 128, 1.0f, d_ws.get(),
                                                 d_ws.bytes(), stream));
    SEPPIA_TEST_CHECK(!kernels::blas::nvfp4_gemm(d_a.get(), d_sa.get(), 16, d_b.get(), d_sb.get(),
                                                 16, d_y.get(), 64, 64, 64, 16, 1.0f, d_ws.get(),
                                                 d_ws.bytes(), stream));
    SEPPIA_TEST_CHECK(!kernels::blas::nvfp4_gemm(nullptr, d_sa.get(), 128, d_b.get(), d_sb.get(),
                                                 128, d_y.get(), 64, 64, 64, 128, 1.0f, d_ws.get(),
                                                 d_ws.bytes(), stream));
    SEPPIA_TEST_CHECK(!kernels::blas::nvfp4_gemm(
        d_a.get(), d_sa.get(), 128, d_b.get(), d_sb.get(), 128, d_y.get(), 64, 64, 64, 128,
        std::numeric_limits<float>::quiet_NaN(), d_ws.get(), d_ws.bytes(), stream));
    SEPPIA_TEST_EQ(cudaGetLastError(), cudaSuccess);

    if (!expect_blas) {
        SEPPIA_TEST_CHECK(!kernels::blas::nvfp4_gemm(d_a.get(), d_sa.get(), 128, d_b.get(),
                                                     d_sb.get(), 128, d_y.get(), 64, 64, 64, 128,
                                                     1.0f, d_ws.get(), d_ws.bytes(), stream));
        SEPPIA_TEST_EQ(cudaGetLastError(), cudaSuccess);
        return;
    }
    if (!expect_quant_lt) return;

    constexpr float k_act_scale = 2.0f;
    for (int m : {40, 45, 64, 65, 131}) {
        const int n = 128;
        const int k = 256;
        const MxDenseHolder mh = make_mx_dense(rng, n, k, F::nvfp4);
        weights::Dense w = mh.desc();
        w.act_scale = k_act_scale;
        SEPPIA_TEST_EQ(nn::pick_linear_path(w, m, facts, paths, true, nullptr, true),
                       nn::LinearPath::nvfp4_lt);

        constexpr float k_exact_e2m1[8] = {-4.0f, -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 4.0f, 0.0f};
        std::vector<float> xe_f(sz(m, k));
        for (std::size_t i = 0; i < xe_f.size(); ++i) {
            xe_f[i] = ((i & 15u) == 0u) ? 12.0f : k_exact_e2m1[rng.next() & 7u];
        }
        DeviceArray<uint16_t> xe_dev(to_bf16(xe_f));
        DeviceArray<uint16_t> ye_dev(sz(m, n));

        nn::Linear lin{};
        lin.w = w;
        lin.facts = &facts;
        lin.paths = &paths;
        lin.blas_workspace_bytes = std::size_t{8} << 20;

        auto run_lin = [&](auto&& fn) {
            nn::Ctx mc = nn::Ctx::measure();
            fn(mc);
            cuda::Arena scratch(std::max<std::size_t>(mc.total_bytes(), 256));
            nn::Ctx live = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), stream);
            fn(live);
            SEPPIA_TEST_CHECK(live.total_bytes() <= scratch.capacity_bytes());
            cuda::sync_download(stream);
        };

        const nn::Tensor<const __nv_bfloat16> xet{
            reinterpret_cast<const __nv_bfloat16*>(xe_dev.get()), m, k};
        const nn::Tensor<__nv_bfloat16> yet{reinterpret_cast<__nv_bfloat16*>(ye_dev.get()), m, n};
        run_lin([&](nn::Ctx& c) { lin.forward(c, xet, yet); });
        const auto refe = matmul_ref_f64(xe_f, m, k, mh.ref_vals, n);
        SEPPIA_TEST_CHECK(check_rel_l2(("nvfp4_lt_exact_m" + std::to_string(m)).c_str(),
                                       from_bf16(download_vec<uint16_t>(ye_dev.get(), sz(m, n))),
                                       refe, 5e-3));

        const auto xg_f = randn_bf16(rng, sz(m, k), 0.5);
        DeviceArray<uint16_t> xg_dev(to_bf16(xg_f));
        DeviceArray<uint16_t> yg_dev(sz(m, n));
        DeviceArray<uint8_t> w_swz_dev(kernels::dense::nvfp4_swizzled_scale_bytes(n, k));
        kernels::dense::swizzle_nvfp4_scales_128x4(static_cast<const uint8_t*>(w.scales), n, k,
                                                   w_swz_dev.get(), stream);
        lin.w.swizzled_scales = w_swz_dev.get();
        const nn::Tensor<const __nv_bfloat16> xgt{
            reinterpret_cast<const __nv_bfloat16*>(xg_dev.get()), m, k};
        const nn::Tensor<__nv_bfloat16> ygt{reinterpret_cast<__nv_bfloat16*>(yg_dev.get()), m, n};
        run_lin([&](nn::Ctx& c) { lin.forward(c, xgt, ygt); });
        const auto refg = matmul_ref_f64(xg_f, m, k, mh.ref_vals, n);
        SEPPIA_TEST_CHECK(check_rel_l2(("nvfp4_lt_gauss_m" + std::to_string(m)).c_str(),
                                       from_bf16(download_vec<uint16_t>(yg_dev.get(), sz(m, n))),
                                       refg, 0.15));

        if (m == 65) {
            const auto bias_f = randn_bf16(rng, sz(n), 0.2);
            const auto res_f = randn_bf16(rng, sz(m, n), 0.3);
            DeviceArray<uint16_t> bias_dev(to_bf16(bias_f));
            DeviceArray<uint16_t> h_dev(to_bf16(res_f));
            lin.bias = reinterpret_cast<const __nv_bfloat16*>(bias_dev.get());
            run_lin([&](nn::Ctx& c) { lin.forward(c, xgt, ygt); });
            std::vector<double> ref_b(sz(m, n));
            for (int r = 0; r < m; ++r) {
                for (int c = 0; c < n; ++c) {
                    ref_b[sz(r, n) + sz(c)] = refg[sz(r, n) + sz(c)] + static_cast<double>(bias_f[sz(c)]);
                }
            }
            SEPPIA_TEST_CHECK(check_rel_l2("nvfp4_lt_bias",
                                           from_bf16(download_vec<uint16_t>(yg_dev.get(), sz(m, n))),
                                           ref_b, 0.15));

            lin.bias = nullptr;
            const nn::Tensor<__nv_bfloat16> ht{reinterpret_cast<__nv_bfloat16*>(h_dev.get()), m, n};
            run_lin([&](nn::Ctx& c) { lin.add_to(c, xgt, ht); });
            std::vector<double> ref_r(sz(m, n));
            for (std::size_t i = 0; i < ref_r.size(); ++i) {
                ref_r[i] = refg[i] + static_cast<double>(res_f[i]);
            }
            SEPPIA_TEST_CHECK(check_rel_l2("nvfp4_lt_add_to",
                                           from_bf16(download_vec<uint16_t>(h_dev.get(), sz(m, n))),
                                           ref_r, 0.15));

            run_lin([&](nn::Ctx& c) {
                lin.forward_with_epilogue(c, xgt, ygt,
                                          kernels::dense::DenseEpilogue{EK::squared_relu_tanh, 6.0f});
            });
            std::vector<double> ref_s(sz(m, n));
            for (std::size_t i = 0; i < ref_s.size(); ++i) {
                double v = refg[i];
                if (!(v > 0.0)) {
                    v = 0.0;
                } else {
                    v = 6.0 * std::tanh(v / 6.0);
                    v = v * v;
                }
                ref_s[i] = v;
            }
            SEPPIA_TEST_CHECK(check_rel_l2("nvfp4_lt_sqrelu",
                                           from_bf16(download_vec<uint16_t>(yg_dev.get(), sz(m, n))),
                                           ref_s, 0.20));
        }
    }

    for (auto [m, n, k, cold_first] : std::array<std::tuple<int, int, int, bool>, 2>{
             {{80, 144, 288, true}, {64, 128, 256, false}}}) {
        const MxDenseHolder mh = make_mx_dense(rng, n, k, F::nvfp4);
        const auto x_f = randn_bf16(rng, sz(m, k), 0.5);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        DeviceArray<uint8_t> x_fp4(sz(m, k / 2));
        DeviceArray<uint8_t> x_swz(kernels::dense::nvfp4_swizzled_scale_bytes(m, k));
        DeviceArray<uint8_t> w_swz(kernels::dense::nvfp4_swizzled_scale_bytes(n, k));
        DeviceArray<uint16_t> y_eager(sz(m, n));
        DeviceArray<uint16_t> y_graph(sz(m, n));
        kernels::dense::quantize_bf16_to_nvfp4_swz(x_dev.get(), m, k, 0.5f, x_fp4.get(),
                                                   x_swz.get(), stream);
        kernels::dense::swizzle_nvfp4_scales_128x4(static_cast<const uint8_t*>(mh.desc().scales), n,
                                                   k, w_swz.get(), stream);
        cuda::sync_download(stream);

        auto launch = [&](uint16_t* dst) {
            SEPPIA_TEST_CHECK(kernels::blas::nvfp4_gemm(
                x_fp4.get(), x_swz.get(), k, mh.desc().data, w_swz.get(), k, dst, n, m, n, k,
                mh.global_scale * k_act_scale, d_ws.get(), d_ws.bytes(), stream));
        };
        if (cold_first) {
            capture_and_run_once(stream, [&] { launch(y_graph.get()); });
            launch(y_eager.get());
            cuda::sync_download(stream);
        } else {
            launch(y_eager.get());
            cuda::sync_download(stream);
            capture_and_run_once(stream, [&] { launch(y_graph.get()); });
        }
        const auto ve = download_vec<uint16_t>(y_eager.get(), sz(m, n));
        const auto vg = download_vec<uint16_t>(y_graph.get(), sz(m, n));
        SEPPIA_TEST_CHECK(std::memcmp(ve.data(), vg.data(), ve.size() * sizeof(uint16_t)) == 0);
    }

    {
        constexpr int k_threads = 8;
        const int m = 64, n = 128, k = 256;
        const MxDenseHolder mh = make_mx_dense(rng, n, k, F::nvfp4);
        const auto x_f = randn_bf16(rng, sz(m, k), 0.5);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        DeviceArray<uint8_t> x_fp4(sz(m, k / 2));
        DeviceArray<uint8_t> x_swz(kernels::dense::nvfp4_swizzled_scale_bytes(m, k));
        DeviceArray<uint8_t> w_swz(kernels::dense::nvfp4_swizzled_scale_bytes(n, k));
        kernels::dense::quantize_bf16_to_nvfp4_swz(x_dev.get(), m, k, 0.5f, x_fp4.get(),
                                                   x_swz.get(), stream);
        kernels::dense::swizzle_nvfp4_scales_128x4(static_cast<const uint8_t*>(mh.desc().scales), n,
                                                   k, w_swz.get(), stream);
        cuda::sync_download(stream);

        DeviceArray<uint16_t> y_ref_dev(sz(m, n));
        SEPPIA_TEST_CHECK(kernels::blas::nvfp4_gemm(x_fp4.get(), x_swz.get(), k, mh.desc().data,
                                                    w_swz.get(), k, y_ref_dev.get(), n, m, n, k,
                                                    mh.global_scale * k_act_scale, d_ws.get(),
                                                    d_ws.bytes(), stream));
        cuda::sync_download(stream);
        const auto y_ref = download_vec<uint16_t>(y_ref_dev.get(), sz(m, n));

        std::barrier sync_pt(k_threads);
        std::array<std::exception_ptr, k_threads> errs{};
        std::vector<std::thread> workers;
        workers.reserve(k_threads);
        for (int t = 0; t < k_threads; ++t) {
            workers.emplace_back([&, t] {
                try {
                    auto ts = cuda::OwnedStream::create();
                    DeviceArray<uint16_t> ty(sz(m, n));
                    DeviceArray<uint8_t> tws(std::size_t{4} << 20);
                    sync_pt.arrive_and_wait();
                    for (int iter = 0; iter < 4; ++iter) {
                        SEPPIA_TEST_CHECK(kernels::blas::nvfp4_gemm(
                            x_fp4.get(), x_swz.get(), k, mh.desc().data, w_swz.get(), k, ty.get(),
                            n, m, n, k, mh.global_scale * k_act_scale, tws.get(), tws.bytes(),
                            ts.get()));
                    }
                    cuda::sync_download(ts.get());
                    const auto got = download_vec<uint16_t>(ty.get(), sz(m, n));
                    SEPPIA_TEST_CHECK(
                        std::memcmp(got.data(), y_ref.data(), y_ref.size() * sizeof(uint16_t)) ==
                        0);
                } catch (...) {
                    errs[static_cast<std::size_t>(t)] = std::current_exception();
                }
            });
        }
        for (auto& th : workers) th.join();
        for (const auto& ep : errs) {
            if (ep) std::rethrow_exception(ep);
        }

        cuda::sync_download(stream);
        std::size_t free0 = 0, total0 = 0, free1 = 0, total1 = 0;
        CUDA_CHECK(cudaMemGetInfo(&free0, &total0));
        for (int iter = 0; iter < 4; ++iter) {
            SEPPIA_TEST_CHECK(kernels::blas::nvfp4_gemm(
                x_fp4.get(), x_swz.get(), k, mh.desc().data, w_swz.get(), k, y_ref_dev.get(), n, m,
                n, k, mh.global_scale * k_act_scale, d_ws.get(), d_ws.bytes(), stream));
        }
        cuda::sync_download(stream);
        CUDA_CHECK(cudaMemGetInfo(&free1, &total1));
        SEPPIA_TEST_EQ(free0, free1);
    }
}

void test_blas_fp8_splitk_invariance(Rng& rng, const gpu::Facts& facts, const gpu::Paths& paths,
                                     Stream stream) {
    if (!facts.has_fp8) return;
    constexpr int k_n = 272;
    constexpr int k_k = 8192;
    constexpr int k_max_m = 256;
    constexpr int k_ms[] = {64, 80, 96, 112, 128, 144, 160, 192, 256};

    std::vector<uint8_t> w_host(sz(k_n, k_k));
    std::vector<uint8_t> x_host(sz(k_max_m, k_k));
    const uint8_t e4m3_pos_big = f32_to_e4m3(448.0f);
    const uint8_t e4m3_neg_big = f32_to_e4m3(-448.0f);

    for (int c = 0; c < k_k; ++c) {
        if (c < 512) {
            x_host[sz(c)] = e4m3_pos_big;
        } else if (c >= k_k - 512) {
            x_host[sz(c)] = e4m3_neg_big;
        } else {
            x_host[sz(c)] = f32_to_e4m3(static_cast<float>(rng.normal() * 0.5));
        }
    }
    for (int r = 1; r < k_max_m; ++r) {
        for (int c = 0; c < k_k; ++c) {
            x_host[sz(r, k_k) + sz(c)] = f32_to_e4m3(static_cast<float>(rng.normal() * 0.5));
        }
    }
    for (int r = 0; r < k_n; ++r) {
        for (int c = 0; c < k_k; ++c) {
            if (c < 512 || c >= k_k - 512) {
                w_host[sz(r, k_k) + sz(c)] = ((r & 1) == 0) ? e4m3_pos_big : e4m3_neg_big;
            } else {
                w_host[sz(r, k_k) + sz(c)] = f32_to_e4m3(static_cast<float>(rng.normal() * 0.5));
            }
        }
    }

    DeviceArray<uint8_t> w_dev(w_host);
    DeviceArray<uint8_t> x_dev(x_host);
    DeviceArray<uint16_t> y_dev(sz(k_max_m, k_n));
    DeviceArray<uint8_t> ws_dev(kernels::blas::k_default_workspace_bytes);

    std::vector<uint16_t> ref_row0;
    for (int m : k_ms) {
        const bool ok = kernels::blas::fp8_gemm(
            x_dev.get(), k_k, w_dev.get(), k_k, y_dev.get(), k_n, false, m, k_n, k_k, false,
            ws_dev.get(), ws_dev.bytes(), stream, paths.prefill_gemm, facts.sms);
        SEPPIA_TEST_CHECK(ok);
        cuda::sync_download(stream);
        const auto row0 = download_vec<uint16_t>(y_dev.get(), sz(k_n));
        if (ref_row0.empty()) {
            ref_row0 = row0;
            continue;
        }
        int bit_diffs = 0;
        for (int i = 0; i < k_n; ++i) {
            if (row0[sz(i)] != ref_row0[sz(i)]) ++bit_diffs;
        }
        if (facts.cc() == 89) {
            if (bit_diffs != 0) {
                std::fprintf(stderr, "FAIL fp8_gemm sm_89 M=%d row0 bit_diffs=%d/%d\n", m,
                             bit_diffs, k_n);
            }
            SEPPIA_TEST_EQ(bit_diffs, 0);
        }
    }
    std::printf("PASS blas::fp8_gemm splitk invariance (272x8192, cc=%d)\n", facts.cc());
}

void test_v26_flashinfer_8corner_adversarial_activations(const gpu::Facts& facts,
                                                        const gpu::Paths& paths, Stream stream) {
    constexpr int k_m = 8;
    constexpr int k_k = 256;
    constexpr int k_n = 64;
    std::vector<float> x_f32(sz(k_m, k_k), 0.0f);
    for (int c = 0; c < k_k; ++c) {
        const float binade = std::ldexp(1.0f, (c % 40) - 20);
        x_f32[sz(0, k_k) + sz(c)] = ((c % 100) == 0) ? 4096.0f : binade;
        x_f32[sz(1, k_k) + sz(c)] = (c & 1) ? -1.001f : 1.0f;
        x_f32[sz(2, k_k) + sz(c)] = std::ldexp(1.0f, -130);
        x_f32[sz(3, k_k) + sz(c)] = 0.0f;
        x_f32[sz(4, k_k) + sz(c)] = (c < 32) ? 0.0f : 0.25f;
        x_f32[sz(5, k_k) + sz(c)] = (c < 32) ? -0.0f : 0.5f;
        x_f32[sz(6, k_k) + sz(c)] = (c & 1) ? std::ldexp(1.0f, -40) : std::ldexp(1.0f, -125);
        x_f32[sz(7, k_k) + sz(c)] = (c == 0) ? 65000.0f : 0.125f;
    }
    DeviceArray<uint16_t> x_dev(to_bf16(x_f32));
    DeviceArray<uint16_t> w_bf16(to_bf16(std::vector<float>(sz(k_n, k_k), 0.01f)));
    weights::Dense w{};
    w.data = w_bf16.get();
    w.rows = k_n;
    w.cols = k_k;
    w.format = weights::DenseFormat::bf16;

    DeviceArray<float> y_f32(sz(k_m, k_n));
    kernels::dense::gemv(x_dev.get(), k_m, k_k, w, y_f32.get(), facts, paths, stream);
    cuda::sync_download(stream);
    const auto y_host = download_vec<float>(y_f32.get(), sz(k_m, k_n));
    for (int r = 0; r < k_m; ++r) {
        for (int c = 0; c < k_n; ++c) {
            const float v = y_host[sz(r, k_n) + sz(c)];
            SEPPIA_TEST_CHECK(std::isfinite(v));
            if (r == 3) SEPPIA_TEST_EQ(v, 0.0f);
        }
    }
    std::printf("PASS v26_flashinfer_8corner_adversarial_activations (0 NaN/Inf, zero-row exact)\n");
}

}  // namespace

int main(int argc, char** argv) {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    bool fast = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--fast") == 0) fast = true;
    }
    return seppia::test::run("kernels_quant_matrix", [fast] {
        GpuContext gpu;
        TestQ8Workspace q8_ws(gpu.stream.get());
        const gpu::Facts& facts = gpu.facts;
        const gpu::Paths& paths = gpu.paths;
        Stream stream = gpu.stream.get();
        Rng rng(0x5E991A01ULL);

        test_dense_gguf_and_s8tc(rng, facts, paths, stream, fast);
        test_tail_safe_and_edge_cases(rng, facts, paths, stream);
        test_mx_decode_and_paired_gate_up(rng, facts, paths, stream);
        test_block_gemm_120a_nvfp4(facts, paths, stream);
        test_nvfp4_quant_and_swizzle_oracle(facts, stream);
        test_nvfp4_dequant_fp8_and_linear_a16_only(rng, facts, paths, stream);
        test_blas_nvfp4_gemm_and_linear_lt(rng, facts, paths, stream);
        test_blas_fp8_splitk_invariance(rng, facts, paths, stream);
        test_v26_flashinfer_8corner_adversarial_activations(facts, paths, stream);
        test_moe_quant_matrix(rng, facts, paths, stream, fast);
        test_graph_nn_and_vram_leak(rng, facts, paths, stream);
    });
}
