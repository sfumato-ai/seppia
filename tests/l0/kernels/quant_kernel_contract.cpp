#include "cuda/arena.h"
#include "core/convert.h"
#include "cuda/check.h"
#include "cuda/graph.h"
#include "core/perf.h"
#include "gpu_profiles.h"
#include "kernels/attn/attn.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/attn/mla.h"
#include "kernels/attn/sparse_indexer.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/gdn/gdn.h"
#include "kernels/moe/moe.h"
#include "kernels/norm/norm.h"
#include "kernels/rope/rope.h"
#include "l0_harness.h"
#include "l0_q8.h"
#include "matrix_ledger.h"
#include "models/inkling2/arch.h"
#include "nn/ctx.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "nn/moe.h"
#include "seppia/spec.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "seppia/weights.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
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
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test;
using namespace seppia::test::l0;
namespace attn = seppia::kernels::attn;
namespace moe = seppia::kernels::moe;

enum class QuantTier : uint8_t { bf16, b8, b4, b1_3, exl3 };

constexpr QuantTier dense_quant_tier(weights::QuantFormat fmt) noexcept {
    using F = weights::QuantFormat;
    switch (fmt) {
        case F::bf16:
            return QuantTier::bf16;
        case F::fp8:
        case F::int8:
        case F::q8_0:
        case F::mxfp8:
        case F::mxfp8_block32:
        case F::fp8_block:
            return QuantTier::b8;
        case F::int4:
        case F::q4_0:
        case F::q4_1:
        case F::q5_0:
        case F::q5_1:
        case F::q4_k:
        case F::q5_k:
        case F::q6_k:
        case F::iq4_nl:
        case F::iq4_xs:
        case F::mxfp4:
        case F::nvfp4:
            return QuantTier::b4;
        case F::q2_k:
        case F::q3_k:
        case F::q2_0:
        case F::iq1_s:
        case F::iq1_m:
        case F::iq2_xxs:
        case F::iq2_xs:
        case F::iq2_s:
        case F::iq3_xxs:
        case F::iq3_s:
            return QuantTier::b1_3;
        case F::exl3:
            return QuantTier::exl3;
        case F::f32:
        case F::f16:
        case F::fp8_e5m2:
        case F::mxfp6_e3m2:
        case F::mxfp6_e2m3:
        case F::aqlm:
        case F::tq1_0:
        case F::tq2_0:
        case F::q8_1:
        case F::q8_k:
            return QuantTier::b1_3;
    }
    return QuantTier::b1_3;
}

constexpr double e2e_fidelity_bar(QuantTier tier) noexcept {
    switch (tier) {
        case QuantTier::bf16:
            return 5e-4;
        case QuantTier::b8:
            return 2e-2;
        case QuantTier::b4:
            return 8e-2;
        case QuantTier::b1_3:
        case QuantTier::exl3:
            return 2e-1;
    }
    return 2e-1;
}

constexpr bool expect_quant_supported(const gpu::Facts& facts, weights::QuantFormat fmt,
                                      weights::Role role) noexcept {
    if (facts.cc() < 80) return false;
    switch (role) {
        case weights::Role::dense:
            return weights::has_cap(fmt, weights::QuantCap::dense) &&
                   (fmt != weights::QuantFormat::fp8 || facts.has_fp8);
        case weights::Role::expert:
            return weights::has_cap(fmt, weights::QuantCap::expert);
        case weights::Role::vision:
            return weights::has_cap(fmt, weights::QuantCap::vision) &&
                   (fmt != weights::QuantFormat::fp8 || facts.has_fp8);
    }
    return false;
}

constexpr bool expect_kv_supported(const gpu::Facts& facts, kv::Format fmt) noexcept {
    if (facts.cc() < 80) return false;
    return !kv::spec(fmt).is_hw_fp8_required || facts.has_fp8;
}

constexpr bool is_dp4a_dense(weights::QuantFormat fmt) noexcept {
    using F = weights::QuantFormat;
    switch (fmt) {
        case F::q4_0:
        case F::q5_0:
        case F::q8_0:
        case F::q2_k:
        case F::q3_k:
        case F::q4_k:
        case F::q5_k:
        case F::q6_k:
        case F::iq4_nl:
        case F::iq4_xs:
        case F::mxfp4:
        case F::q4_1:
        case F::q5_1:
        case F::q2_0:
        case F::iq1_s:
        case F::iq1_m:
        case F::iq2_xxs:
        case F::iq2_xs:
        case F::iq2_s:
        case F::iq3_xxs:
        case F::iq3_s:
            return true;
        case F::bf16:
        case F::fp8:
        case F::int8:
        case F::int4:
        case F::exl3:
        case F::mxfp8:
        case F::mxfp8_block32:
        case F::nvfp4:
        case F::fp8_block:
        case F::f32:
        case F::f16:
        case F::fp8_e5m2:
        case F::mxfp6_e3m2:
        case F::mxfp6_e2m3:
        case F::aqlm:
        case F::tq1_0:
        case F::tq2_0:
        case F::q8_1:
        case F::q8_k:
            return false;
    }
    return false;
}

constexpr double linear_path_exact_bar(nn::LinearPath path, weights::QuantFormat fmt) noexcept {
    using LP = nn::LinearPath;
    switch (path) {
        case LP::bf16_row1:
        case LP::fp8_a16:
        case LP::native_wide:
        case LP::bf16_dequant:
        case LP::mx_mma:
            return 5e-3;
        case LP::gemv:
            return is_dp4a_dense(fmt) ? 2.5e-2 : 5e-3;
        case LP::mxfp8_lt:
        case LP::native_fp8:
        case LP::q8_tc:
        case LP::fp8_dequant:
        case LP::w8a8:
        case LP::small_gemm_q8:
            return 3.5e-2;
        case LP::nvfp4_lt:
        case LP::block_gemm_120a:
            return (fmt == weights::QuantFormat::nvfp4) ? 1.2e-1 : 3.5e-2;
    }
    return 3.5e-2;
}

uint8_t quant_e2m1_code(double scaled_abs, bool neg) noexcept {
    constexpr double k_vals[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    int best = 0;
    double best_d = std::fabs(scaled_abs - k_vals[0]);
    for (int i = 1; i < 8; ++i) {
        const double d = std::fabs(scaled_abs - k_vals[i]);
        if (d < best_d) {
            best_d = d;
            best = i;
        }
    }
    return static_cast<uint8_t>(best | (neg ? 8 : 0));
}

DenseMat quantize_from_f64(const std::vector<double>& src, int rows, int cols,
                           weights::QuantFormat fmt) {
    DenseMat m{};
    m.rows = rows;
    m.cols = cols;
    m.fmt = fmt;
    m.ref_vals.resize(sz(rows, cols));

    if (fmt == weights::QuantFormat::bf16) {
        std::vector<uint16_t> raw(sz(rows, cols));
        for (std::size_t i = 0; i < src.size(); ++i) {
            raw[i] = f32_to_bf16(static_cast<float>(src[i]));
            m.ref_vals[i] = bf16_to_f32(raw[i]);
        }
        m.data.emplace(as_bytes_vec(raw));
        return m;
    }
    if (fmt == weights::QuantFormat::fp8 || fmt == weights::QuantFormat::int8) {
        const bool is_fp8 = (fmt == weights::QuantFormat::fp8);
        std::vector<uint8_t> codes(sz(rows, cols));
        m.row_scales.resize(sz(rows));
        for (int r = 0; r < rows; ++r) {
            double amax = 1e-6;
            for (int c = 0; c < cols; ++c) amax = std::max(amax, std::fabs(src[sz(r, cols) + sz(c)]));
            const float sc = static_cast<float>(amax / (is_fp8 ? 448.0 : 127.0));
            m.row_scales[sz(r)] = sc;
            if (is_fp8) {
                for (int c = 0; c < cols; ++c) {
                    const uint8_t code =
                        f32_to_e4m3(static_cast<float>(src[sz(r, cols) + sz(c)] / sc));
                    codes[sz(r, cols) + sz(c)] = code;
                    m.ref_vals[sz(r, cols) + sz(c)] =
                        static_cast<double>(fp8_e4m3_to_f32(code)) * static_cast<double>(sc);
                }
            } else {
                for (int c = 0; c < cols; c += 4) {
                    int q[4];
                    for (int j = 0; j < 4; ++j) {
                        q[j] = std::clamp(
                            static_cast<int>(std::lround(src[sz(r, cols) + sz(c + j)] / sc)), -127,
                            127);
                        m.ref_vals[sz(r, cols) + sz(c + j)] =
                            static_cast<double>(q[j]) * static_cast<double>(sc);
                    }
                    pack_int8_sm(q, &codes[sz(r, cols) + sz(c)]);
                }
            }
        }
        m.data.emplace(codes);
        m.scales.emplace(as_bytes_vec(m.row_scales));
        return m;
    }
    if (fmt == weights::QuantFormat::q8_0) {
        const std::size_t rb = weights::storage_bytes(weights::Storage::q8_0, sz(cols)).value();
        std::vector<uint8_t> raw(sz(rows) * rb, 0u);
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < cols / 32; ++b) {
                double amax = 1e-6;
                for (int j = 0; j < 32; ++j) {
                    amax = std::max(amax, std::fabs(src[sz(r, cols) + sz(b * 32 + j)]));
                }
                const uint16_t dh = f32_to_f16(static_cast<float>(amax / 127.0));
                const float df = f16_to_f32(dh);
                kernels::BlockQ8_0 blk{};
                blk.d = dh;
                for (int j = 0; j < 32; ++j) {
                    const int q = std::clamp(
                        static_cast<int>(std::lround(src[sz(r, cols) + sz(b * 32 + j)] / df)), -127,
                        127);
                    blk.qs[j] = static_cast<int8_t>(q);
                    m.ref_vals[sz(r, cols) + sz(b * 32 + j)] =
                        static_cast<double>(q) * static_cast<double>(df);
                }
                std::memcpy(raw.data() + sz(r) * rb + sz(b) * sizeof(blk), &blk, sizeof(blk));
            }
        }
        m.data.emplace(raw);
        return m;
    }
    if (fmt == weights::QuantFormat::q4_0) {
        const std::size_t rb = weights::storage_bytes(weights::Storage::q4_0, sz(cols)).value();
        std::vector<uint8_t> raw(sz(rows) * rb, 0u);
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < cols / 32; ++b) {
                double amax = 1e-6;
                for (int j = 0; j < 32; ++j) {
                    amax = std::max(amax, std::fabs(src[sz(r, cols) + sz(b * 32 + j)]));
                }
                const uint16_t dh = f32_to_f16(static_cast<float>(amax / 7.5));
                const float df = f16_to_f32(dh);
                kernels::BlockQ4_0 blk{};
                blk.d = dh;
                for (int j = 0; j < 16; ++j) {
                    const int q0 = std::clamp(
                        static_cast<int>(std::lround(src[sz(r, cols) + sz(b * 32 + j)] / df)) + 8,
                        0, 15);
                    const int q1 = std::clamp(
                        static_cast<int>(std::lround(src[sz(r, cols) + sz(b * 32 + j + 16)] / df)) +
                            8,
                        0, 15);
                    blk.qs[j] = static_cast<uint8_t>(q0 | (q1 << 4));
                    m.ref_vals[sz(r, cols) + sz(b * 32 + j)] =
                        static_cast<double>(q0 - 8) * static_cast<double>(df);
                    m.ref_vals[sz(r, cols) + sz(b * 32 + j + 16)] =
                        static_cast<double>(q1 - 8) * static_cast<double>(df);
                }
                std::memcpy(raw.data() + sz(r) * rb + sz(b) * sizeof(blk), &blk, sizeof(blk));
            }
        }
        m.data.emplace(raw);
        return m;
    }
    if (fmt == weights::QuantFormat::nvfp4) {
        m.global_scale = 1.0f / 256.0f;
        const int sc_cols = cols / 16;
        std::vector<uint8_t> codes(sz(rows, cols / 2));
        std::vector<uint8_t> sc(sz(rows, sc_cols));
        for (int r = 0; r < rows; ++r) {
            for (int sb = 0; sb < sc_cols; ++sb) {
                double amax = 1e-6;
                for (int j = 0; j < 16; ++j) {
                    amax = std::max(amax, std::fabs(src[sz(r, cols) + sz(sb * 16 + j)]));
                }
                const uint8_t s_byte =
                    f32_to_e4m3(static_cast<float>(amax / (6.0 * static_cast<double>(m.global_scale)))) &
                    0x7Fu;
                sc[sz(r, sc_cols) + sz(sb)] = s_byte;
                const double s_full = static_cast<double>(fp8_e4m3_to_f32(s_byte)) *
                                      static_cast<double>(m.global_scale);
                const double s_half = s_full * 0.5;
                for (int j = 0; j < 8; ++j) {
                    const double v0 = src[sz(r, cols) + sz(sb * 16 + 2 * j)];
                    const double v1 = src[sz(r, cols) + sz(sb * 16 + 2 * j + 1)];
                    const uint8_t c0 =
                        quant_e2m1_code(std::fabs(v0) / std::max(s_full, 1e-12), v0 < 0.0);
                    const uint8_t c1 =
                        quant_e2m1_code(std::fabs(v1) / std::max(s_full, 1e-12), v1 < 0.0);
                    codes[sz(r, cols / 2) + sz(sb * 8 + j)] = static_cast<uint8_t>(c0 | (c1 << 4));
                    m.ref_vals[sz(r, cols) + sz(sb * 16 + 2 * j)] =
                        static_cast<double>(kernels::mxfp4_value(c0)) * s_half;
                    m.ref_vals[sz(r, cols) + sz(sb * 16 + 2 * j + 1)] =
                        static_cast<double>(kernels::mxfp4_value(c1)) * s_half;
                }
            }
        }
        m.data.emplace(codes);
        m.scales.emplace(sc);
        return m;
    }
    if (fmt == weights::QuantFormat::q3_k) {
        const std::size_t rb = weights::storage_bytes(weights::Storage::q3_k, sz(cols)).value();
        std::vector<uint8_t> raw(sz(rows) * rb, 0u);
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < cols / 256; ++b) {
                double amax = 1e-6;
                for (int j = 0; j < 256; ++j) {
                    amax = std::max(amax, std::fabs(src[sz(r, cols) + sz(b * 256 + j)]));
                }
                const uint16_t dh = f32_to_f16(static_cast<float>(amax / 3.5));
                const float df = f16_to_f32(dh);
                kernels::BlockQ3_K blk{};
                blk.d = dh;
                for (int k = 0; k < 8; ++k) blk.scales[k] = 0x11u;
                for (int k = 8; k < 12; ++k) blk.scales[k] = 0xAAu;
                uint8_t mask = 1u;
                int elem = 0;
                for (int n = 0; n < 2; ++n) {
                    uint8_t* q = blk.qs + n * 32;
                    for (int j = 0; j < 4; ++j) {
                        const int shift = 2 * j;
                        for (int l = 0; l < 32; ++l) {
                            const double v = src[sz(r, cols) + sz(b * 256 + elem)];
                            ++elem;
                            const int qi = std::clamp(
                                static_cast<int>(std::lround(v / std::max<double>(df, 1e-12))), -4,
                                3);
                            const uint8_t low2 = static_cast<uint8_t>((qi + 4) & 3);
                            q[l] |= static_cast<uint8_t>(low2 << shift);
                            if (qi >= 0) blk.hmask[l] |= mask;
                        }
                        mask = static_cast<uint8_t>(mask << 1);
                    }
                }
                std::memcpy(raw.data() + sz(r) * rb + sz(b) * sizeof(blk), &blk, sizeof(blk));
            }
            std::vector<float> row_f(sz(cols));
            weights::dequant_row_f32(weights::Storage::q3_k, raw.data() + sz(r) * rb, cols,
                                   row_f.data());
            for (int c = 0; c < cols; ++c) m.ref_vals[sz(r, cols) + sz(c)] = row_f[sz(c)];
        }
        m.data.emplace(raw);
        return m;
    }
    throw std::invalid_argument("quantize_from_f64: unsupported format");
}

void run_dense_linear_checked(const GpuContext& ctx, const weights::Dense& w,
                              const std::vector<float>& x_f, int m, std::vector<uint16_t>& out_bits,
                              weights::Q8WorkspaceView q8_ws = {}, bool prefer_a16_decode = true) {
    DeviceArray<uint16_t> d_x(to_bf16(x_f));
    DeviceArray<uint16_t> d_y = DeviceArray<uint16_t>::uninit(sz(m, w.rows));

    nn::Linear lin{};
    lin.w = w;
    lin.facts = &ctx.facts;
    lin.paths = &ctx.paths;
    lin.blas_workspace_bytes = std::size_t{4} << 20;
    lin.prefer_a16_decode = prefer_a16_decode;

    nn::Ctx mc = nn::Ctx::measure();
    lin.forward(mc, nn::Tensor<const __nv_bfloat16>{nullptr, m, w.cols},
                nn::Tensor<__nv_bfloat16>{nullptr, m, w.rows});
    cuda::Arena arena(std::max<std::size_t>(mc.total_bytes(), 256));

    d_y.poison_nan(ctx.stream.get());
    nn::Ctx c = nn::Ctx::over(arena.data(), arena.capacity_bytes(), ctx.stream.get(), {}, q8_ws);
    lin.forward(c, nn::Tensor<const Bf16>{reinterpret_cast<const Bf16*>(d_x.get()), m, w.cols},
                nn::Tensor<Bf16>{reinterpret_cast<Bf16*>(d_y.get()), m, w.rows});
    ctx.sync();
    SEPPIA_TEST_CHECK(c.total_bytes() <= arena.capacity_bytes());
    out_bits = d_y.download();
}

void test_dense_matrix(const GpuContext& ctx, weights::Q8WorkspaceView q8_ws, MatrixLedger& ledger) {
    Rng rng(0x73D00001ULL);
    constexpr int k_rows = 64;
    constexpr int k_cols = 256;

    const std::array<int, 8> all_ms = {1, 2, 3, 4, 7, 8, 16, 33};
    const std::array<int, 4> repeat_ms = {1, 2, 4, 8};

    for (std::size_t i = 0; i < weights::k_quant_format_count; ++i) {
        const auto [name, fmt] = weights::k_quant_format_names[i];
        if (!weights::has_cap(fmt, weights::QuantCap::dense)) continue;
        const bool expected = expect_quant_supported(ctx.facts, fmt, weights::Role::dense);
        SEPPIA_TEST_EQ(gpu::is_supported(fmt, weights::Role::dense, ctx.facts), expected);
        if (!expected) {
            mem::Overrides ov{};
            ov.dense = fmt;
            SEPPIA_TEST_THROWS((void)mem::pick(ctx.facts, mem::Preset::auto_pick, ov),
                               std::invalid_argument);
            ledger.record_negative("M2", "dense_kernel", std::string(name) + "_unsupported_sm",
                                   "exception", 2);
            continue;
        }

        const QuantTier tier = dense_quant_tier(fmt);
        if (fmt == weights::QuantFormat::exl3) {
            constexpr int k_er = 128;
            constexpr int k_ec = 128;
            constexpr int k_bits = 4;
            const std::size_t words = sz(k_ec / 16) * sz(k_er / 16) * sz(8 * k_bits);
            std::vector<uint32_t> tr(words);
            for (uint32_t& v : tr) v = static_cast<uint32_t>(rng.next());
            DeviceArray<uint32_t> d_tr(tr);
            DeviceArray<uint16_t> d_suh(std::vector<uint16_t>(k_ec, f32_to_f16(1.0f)));
            DeviceArray<uint16_t> d_svh(std::vector<uint16_t>(k_er, f32_to_f16(0.25f)));
            weights::Dense w{d_tr.get(), d_suh.get(), d_svh.get(), nullptr, k_er, k_ec, 128,
                             weights::QuantFormat::exl3, static_cast<uint8_t>(k_bits),
                             static_cast<uint8_t>(weights::Exl3Codebook::mcg), 0u};
            int assertions = 0;
            for (int m : repeat_ms) {
                const auto row0 = randn_bf16(rng, k_ec, 0.5);
                std::vector<float> x_rep(sz(m, k_ec));
                for (int r = 0; r < m; ++r) {
                    std::memcpy(&x_rep[sz(r, k_ec)], row0.data(), sz(k_ec) * sizeof(float));
                }
                DeviceArray<uint16_t> d_x(to_bf16(x_rep));
                DeviceArray<float> d_y1 = DeviceArray<float>::uninit(sz(m, k_er));
                DeviceArray<float> d_y2 = DeviceArray<float>::uninit(sz(m, k_er));
                const std::size_t ws_b =
                    std::max<std::size_t>(kernels::dense::exl3_gemv_scratch_bytes(m, w, ctx.facts.sms), 256);
                DeviceArray<uint8_t> d_ws(ws_b);
                d_y1.poison_nan(ctx.stream.get());
                kernels::dense::exl3_gemv(d_x.get(), m, w, d_y1.get(), nullptr, d_ws.get(), ws_b,
                                          ctx.facts.sms, ctx.stream.get());
                ctx.sync();
                d_y2.poison_nan(ctx.stream.get());
                kernels::dense::exl3_gemv(d_x.get(), m, w, d_y2.get(), nullptr, d_ws.get(), ws_b,
                                          ctx.facts.sms, ctx.stream.get());
                ctx.sync();
                const auto r1 = d_y1.download();
                const auto r2 = d_y2.download();
                for (float v : r1) SEPPIA_TEST_CHECK(std::isfinite(v));
                SEPPIA_TEST_CHECK(std::memcmp(r1.data(), r2.data(), r1.size() * sizeof(float)) == 0);
                for (int r = 1; r < m; ++r) {
                    SEPPIA_TEST_CHECK(std::memcmp(&r1[0], &r1[sz(r, k_er)], sz(k_er) * sizeof(float)) == 0);
                }
                assertions += 3;
            }
            ledger.record_positive("M2", "dense_kernel", name, "zero_ulp", assertions);
            continue;
        }

        const DenseMat dm = make_dense(rng, k_rows, k_cols, fmt, 0.2);
        const weights::Dense w = dm.desc();
        int assertions = 0;

        DeviceArray<uint16_t> dq_dev = DeviceArray<uint16_t>::uninit(sz(k_rows, k_cols));
        kernels::dense::dequant_rows(w, dq_dev.get(), ctx.stream.get());
        ctx.sync();
        const auto dq_f = bf16_download(dq_dev);
        SEPPIA_TEST_CHECK(rel_l2(dq_f, dm.ref_vals) <= 5e-3);
        ++assertions;

        const bool full_m_sweep =
            (fmt == weights::QuantFormat::bf16 || fmt == weights::QuantFormat::fp8 ||
             fmt == weights::QuantFormat::int8 || fmt == weights::QuantFormat::int4 ||
             fmt == weights::QuantFormat::q8_0 || fmt == weights::QuantFormat::q4_k ||
             fmt == weights::QuantFormat::mxfp4 || fmt == weights::QuantFormat::mxfp8 ||
             fmt == weights::QuantFormat::nvfp4 || fmt == weights::QuantFormat::fp8_block);

        for (int m : all_ms) {
            const bool is_repeat_m = (m == 1 || m == 2 || m == 4 || m == 8);
            if (!full_m_sweep && !is_repeat_m) continue;

            const auto row0 = randn_bf16(rng, k_cols, 0.5);
            std::vector<float> x_f(sz(m, k_cols));
            for (int r = 0; r < m; ++r) {
                if (is_repeat_m) {
                    std::memcpy(&x_f[sz(r, k_cols)], row0.data(), sz(k_cols) * sizeof(float));
                } else {
                    const auto xr = randn_bf16(rng, k_cols, 0.5);
                    std::memcpy(&x_f[sz(r, k_cols)], xr.data(), sz(k_cols) * sizeof(float));
                }
            }

            std::vector<uint16_t> run1, run2;
            run_dense_linear_checked(ctx, w, x_f, m, run1, q8_ws);
            if (is_repeat_m) {
                run_dense_linear_checked(ctx, w, x_f, m, run2, q8_ws);
                SEPPIA_TEST_CHECK(
                    std::memcmp(run1.data(), run2.data(), run1.size() * sizeof(uint16_t)) == 0);
                for (int r = 1; r < m; ++r) {
                    SEPPIA_TEST_CHECK(std::memcmp(&run1[0], &run1[sz(r, k_rows)],
                                                  sz(k_rows) * sizeof(uint16_t)) == 0);
                }
                assertions += 2;
            }

            const auto got_f = bf16_to_f32_vec(run1);
            const auto ref = matmul_ref(x_f, m, k_cols, dm.ref_vals, k_rows);
            std::vector<double> ref_bf16(ref.size());
            for (std::size_t ri = 0; ri < ref.size(); ++ri) ref_bf16[ri] = rbf(ref[ri]);
            const double l2 = rel_l2(got_f, ref_bf16);
            const nn::LinearPath lpath = nn::pick_linear_path(
                {.w = w, .rows = m, .facts = ctx.facts, .paths = ctx.paths, .prefer_a16_decode = true});
            const double exact_bar = linear_path_exact_bar(lpath, fmt);
            if (!(std::isfinite(l2) && l2 <= exact_bar)) {
                std::fprintf(stderr, "FAIL linear fmt=%s m=%d path=%d l2=%.6e bar=%.4g\n",
                             std::string(name).c_str(), m, static_cast<int>(lpath), l2, exact_bar);
            }
            SEPPIA_TEST_CHECK(std::isfinite(l2) && l2 <= exact_bar);
            ++assertions;

            if (is_repeat_m && kernels::dense::supports_gemv(w, m) && !is_dp4a_dense(fmt)) {
                DeviceArray<uint16_t> d_x(to_bf16(x_f));
                DeviceArray<float> d_g1 = DeviceArray<float>::uninit(sz(m, k_rows));
                DeviceArray<float> d_g2 = DeviceArray<float>::uninit(sz(m, k_rows));
                kernels::dense::gemv(d_x.get(), m, k_cols, w, d_g1.get(), ctx.facts, ctx.paths,
                                     ctx.stream.get(), q8_ws);
                ctx.sync();
                kernels::dense::gemv(d_x.get(), m, k_cols, w, d_g2.get(), ctx.facts, ctx.paths,
                                     ctx.stream.get(), q8_ws);
                ctx.sync();
                const auto g1 = d_g1.download();
                const auto g2 = d_g2.download();
                SEPPIA_TEST_CHECK(std::memcmp(g1.data(), g2.data(), g1.size() * sizeof(float)) == 0);
                const double g_l2 = rel_l2(g1, ref_bf16);
                if (!(std::isfinite(g_l2) && g_l2 <= 5e-4)) {
                    std::fprintf(stderr, "FAIL gemv fmt=%s m=%d g_l2=%.6e\n",
                                 std::string(name).c_str(), m, g_l2);
                }
                SEPPIA_TEST_CHECK(std::isfinite(g_l2) && g_l2 <= 5e-4);
                assertions += 2;
            }
        }

        ledger.record_positive("M2", "dense_kernel", name, "fp64_oracle", assertions);
        std::printf("PASS dense_matrix %-14s tier=%d checks=%d\n", std::string(name).c_str(),
                    static_cast<int>(tier), assertions);
    }

    std::vector<double> w_src(sz(k_rows, k_cols));
    for (double& v : w_src) v = rng.uniform(-0.5, 0.5);
    const auto x_e2e = randn_bf16(rng, sz(16, k_cols), 0.5);
    const auto ref_e2e = matmul_ref(x_e2e, 16, k_cols, w_src, k_rows);

    const std::array<weights::QuantFormat, 7> e2e_fmts = {
        weights::QuantFormat::bf16, weights::QuantFormat::fp8,  weights::QuantFormat::int8,
        weights::QuantFormat::q8_0, weights::QuantFormat::q4_0, weights::QuantFormat::nvfp4,
        weights::QuantFormat::q3_k,
    };
    for (weights::QuantFormat fmt : e2e_fmts) {
        if (!expect_quant_supported(ctx.facts, fmt, weights::Role::dense)) continue;
        const DenseMat qm = quantize_from_f64(w_src, k_rows, k_cols, fmt);
        const weights::Dense w = qm.desc();
        double l2 = 0.0;
        if (fmt == weights::QuantFormat::bf16) {
            DeviceArray<uint16_t> d_x(to_bf16(x_e2e));
            DeviceArray<float> d_y = DeviceArray<float>::uninit(sz(16, k_rows));
            nn::LmHead hd{};
            hd.w = w;
            hd.facts = &ctx.facts;
            hd.paths = &ctx.paths;
            nn::Ctx mc = nn::Ctx::measure();
            hd.forward(mc, nn::Tensor<const __nv_bfloat16>{nullptr, 16, k_cols},
                       nn::Tensor<float>{nullptr, 16, k_rows});
            cuda::Arena arena(std::max<std::size_t>(mc.total_bytes(), 256));
            nn::Ctx c = nn::Ctx::over(arena.data(), arena.capacity_bytes(), ctx.stream.get(), {},
                                      q8_ws);
            hd.forward(
                c,
                nn::Tensor<const __nv_bfloat16>{reinterpret_cast<const __nv_bfloat16*>(d_x.get()), 16,
                                                k_cols},
                nn::Tensor<float>{d_y.get(), 16, k_rows});
            ctx.sync();
            const auto ref_bf16_src = matmul_ref(x_e2e, 16, k_cols, qm.ref_vals, k_rows);
            l2 = rel_l2(d_y.download(), ref_bf16_src);
        } else {
            std::vector<uint16_t> y_bits;
            run_dense_linear_checked(ctx, w, x_e2e, 16, y_bits, q8_ws);
            l2 = rel_l2(bf16_to_f32_vec(y_bits), ref_e2e);
        }
        const double bar = (fmt == weights::QuantFormat::fp8)
                               ? 3e-2
                               : ((fmt == weights::QuantFormat::nvfp4)
                                      ? 1.1e-1
                                      : e2e_fidelity_bar(dense_quant_tier(fmt)));
        std::printf("PASS dense_e2e %-14s rel_l2=%.5f (bar=%.4g)\n",
                    std::string(weights::name_of(fmt)).c_str(), l2, bar);
        SEPPIA_TEST_CHECK(std::isfinite(l2) && l2 <= bar);
        ledger.record_positive("M2", "dense_e2e_fidelity", weights::name_of(fmt), "fp64_oracle", 1);
    }

    for (weights::QuantFormat fmt : {weights::QuantFormat::bf16, weights::QuantFormat::int8,
                                     weights::QuantFormat::q8_0, weights::QuantFormat::q4_k,
                                     weights::QuantFormat::mxfp4, weights::QuantFormat::nvfp4}) {
        const DenseMat dm_un = make_dense(rng, 37, 256, fmt, 0.2);
        const auto x_un = randn_bf16(rng, sz(3, 256), 0.5);
        std::vector<uint16_t> y_bits;
        run_dense_linear_checked(ctx, dm_un.desc(), x_un, 3, y_bits, q8_ws);
        const auto ref_un = matmul_ref(x_un, 3, 256, dm_un.ref_vals, 37);
        const double l2 = rel_l2(bf16_to_f32_vec(y_bits), ref_un);
        SEPPIA_TEST_CHECK(std::isfinite(l2) && l2 <= (is_dp4a_dense(fmt) ? 2.5e-2 : 6e-3));

        const std::vector<float> x_zero(sz(2, 256), 0.0f);
        std::vector<uint16_t> y_zero;
        run_dense_linear_checked(ctx, dm_un.desc(), x_zero, 2, y_zero, q8_ws);
        for (uint16_t b : y_zero) SEPPIA_TEST_EQ(bf16_to_f32(b), 0.0f);
    }
    ledger.record_positive("M2", "dense_unaligned_and_zero", "n37_k256_m3_zero", "fp64_oracle", 12);

    const auto profiles = make_gpu_profiles();
    mem::Overrides ov_fp8{};
    ov_fp8.dense = weights::QuantFormat::fp8;
    SEPPIA_TEST_THROWS((void)mem::pick(profiles[0].facts, mem::Preset::auto_pick, ov_fp8),
                       std::invalid_argument);
    weights::Dense bad_w{};
    bad_w.rows = -1;
    bad_w.cols = 256;
    SEPPIA_TEST_THROWS(weights::validate_dense(bad_w), std::runtime_error);
    ledger.record_negative("M2", "dense_negative", "fp8_on_sm80_and_neg_rows", "exception", 2);
}

struct ExpertHolder {
    int experts = 0;
    int rows = 0;
    int cols = 0;
    weights::QuantFormat fmt = weights::QuantFormat::bf16;
    std::vector<double> ref_vals;
    std::optional<DeviceArray<uint8_t>> codes;
    std::optional<DeviceArray<uint8_t>> scales;
    std::optional<DeviceArray<float>> factor;
};

ExpertHolder make_experts(Rng& rng, int experts, int rows, int cols, weights::QuantFormat fmt,
                          double sd) {
    using EF = weights::QuantFormat;
    ExpertHolder h{};
    h.experts = experts;
    h.rows = rows;
    h.cols = cols;
    h.fmt = fmt;
    const std::size_t n = sz(experts, rows, cols);
    h.ref_vals.resize(n);

    if (fmt == EF::bf16) {
        const auto v = randn_bf16(rng, n, sd);
        for (std::size_t i = 0; i < n; ++i) h.ref_vals[i] = v[i];
        h.codes.emplace(as_bytes_vec(to_bf16(v)));
    } else if (fmt == EF::nvfp4) {
        std::vector<uint8_t> codes(n / 2);
        std::vector<uint8_t> scales(n / 16);
        std::vector<float> factor(sz(experts));
        for (uint8_t& c : codes) c = static_cast<uint8_t>(rng.next());
        for (uint8_t& s : scales) s = f32_to_e4m3(static_cast<float>(rng.uniform(0.5, 4.0))) & 0x7Fu;
        for (int e = 0; e < experts; ++e) {
            factor[sz(e)] = static_cast<float>(rng.uniform(0.5, 1.5) * sd * 0.25);
        }
        std::vector<float> tmp(sz(cols));
        for (int e = 0; e < experts; ++e) {
            for (int r = 0; r < rows; ++r) {
                const std::size_t ri = sz(e, rows) + sz(r);
                weights::dequant_nvfp4_native_row_f32(&codes[ri * sz(cols / 2)],
                                                    &scales[ri * sz(cols / 16)], cols, tmp.data(),
                                                    factor[sz(e)]);
                for (int c = 0; c < cols; ++c) h.ref_vals[ri * sz(cols) + sz(c)] = tmp[sz(c)];
            }
        }
        h.codes.emplace(codes);
        h.scales.emplace(scales);
        h.factor.emplace(factor);
    } else if (fmt == EF::mxfp8 || fmt == EF::mxfp8_block32) {
        const bool blk32 = (fmt == EF::mxfp8_block32);
        const int sc_r = blk32 ? ((experts * rows) / 32) : (experts * rows);
        const int sc_c = cols / 32;
        std::vector<uint8_t> codes(n);
        std::vector<uint8_t> sc(sz(sc_r, sc_c));
        for (uint8_t& s : sc) s = static_cast<uint8_t>(124 + (rng.next() % 5));
        for (int r = 0; r < experts * rows; ++r) {
            const int sr = blk32 ? (r >> 5) : r;
            for (int c = 0; c < cols; ++c) {
                const uint8_t code = f32_to_e4m3(static_cast<float>(rng.normal() * 1.2));
                codes[sz(r, cols) + sz(c)] = code;
                h.ref_vals[sz(r, cols) + sz(c)] =
                    static_cast<double>(fp8_e4m3_to_f32(code)) *
                    static_cast<double>(ue8m0_to_f32(sc[sz(sr, sc_c) + sz(c >> 5)]));
            }
        }
        h.codes.emplace(codes);
        h.scales.emplace(sc);
    } else if (fmt == EF::fp8_block) {
        const int rb_n = rows / 128;
        const int cb_n = cols / 128;
        std::vector<uint8_t> codes(n);
        std::vector<float> sc(sz(experts * rb_n, cb_n));
        for (float& s : sc) s = static_cast<float>(rng.uniform(0.05, 0.25));
        for (int e = 0; e < experts; ++e) {
            for (int r = 0; r < rows; ++r) {
                const std::size_t ri = sz(e, rows) + sz(r);
                for (int c = 0; c < cols; ++c) {
                    const uint8_t code = f32_to_e4m3(static_cast<float>(rng.normal() * 1.2));
                    codes[ri * sz(cols) + sz(c)] = code;
                    h.ref_vals[ri * sz(cols) + sz(c)] =
                        static_cast<double>(fp8_e4m3_to_f32(code)) *
                        static_cast<double>(sc[sz(e * rb_n + r / 128, cb_n) + sz(c / 128)]);
                }
            }
        }
        h.codes.emplace(codes);
        h.scales.emplace(as_bytes_vec(sc));
    } else if (fmt == EF::fp8 || fmt == EF::int8) {
        const bool is_fp8 = (fmt == EF::fp8);
        std::vector<uint8_t> codes(n);
        std::vector<float> sc =
            rand_uniform_vec(rng, sz(experts, rows), 0.5 * sd / (is_fp8 ? 16.0 : 64.0),
                             1.5 * sd / (is_fp8 ? 16.0 : 64.0));
        for (std::size_t ri = 0; ri < sc.size(); ++ri) {
            for (int c = 0; c < cols; ++c) {
                if (is_fp8) {
                    const uint8_t code = f32_to_e4m3(static_cast<float>(rng.normal() * 16.0));
                    codes[ri * sz(cols) + sz(c)] = code;
                    h.ref_vals[ri * sz(cols) + sz(c)] =
                        static_cast<double>(fp8_e4m3_to_f32(code)) * static_cast<double>(sc[ri]);
                } else {
                    const int8_t q = static_cast<int8_t>(static_cast<int>(rng.next() % 255) - 127);
                    codes[ri * sz(cols) + sz(c)] = static_cast<uint8_t>(q);
                    h.ref_vals[ri * sz(cols) + sz(c)] =
                        static_cast<double>(q) * static_cast<double>(sc[ri]);
                }
            }
        }
        h.codes.emplace(codes);
        h.scales.emplace(as_bytes_vec(sc));
    } else {
        const weights::Storage st = gguf_storage_of(fmt);
        const std::size_t rb = weights::storage_bytes(st, sz(cols)).value();
        std::vector<uint8_t> raw(sz(experts, rows) * rb, 0u);
        std::vector<float> tmp(sz(cols));
        for (int r = 0; r < experts * rows; ++r) {
            uint8_t* rp = raw.data() + sz(r) * rb;
            fill_gguf_row(rng, st, rp, cols, sd, GgufProfile::moe);
            weights::dequant_row_f32(st, rp, cols, tmp.data());
            for (int c = 0; c < cols; ++c) h.ref_vals[sz(r, cols) + sz(c)] = tmp[sz(c)];
        }
        h.codes.emplace(raw);
    }
    return h;
}

void test_expert_matrix(const GpuContext& ctx, weights::Q8WorkspaceView q8_ws, MatrixLedger& ledger) {
    (void)q8_ws;
    Rng rng(0x73E00002ULL);
    constexpr int k_e = 4;
    constexpr int k_h = 256;
    constexpr int k_i = 256;
    constexpr int k_topk = 2;
    const moe::Shape shape{.hidden = k_h, .inter = k_i, .experts = k_e, .top_k = k_topk, .softcap_act = false};
    const moe::LaunchConfig pol = nn::moe_launch_config(ctx.facts, ctx.paths);

    for (std::size_t idx_fmt = 0; idx_fmt < weights::k_quant_format_count; ++idx_fmt) {
        const auto [name, fmt] = weights::k_quant_format_names[idx_fmt];
        if (!weights::has_cap(fmt, weights::QuantCap::expert)) continue;
        const bool expected = expect_quant_supported(ctx.facts, fmt, weights::Role::expert);
        SEPPIA_TEST_EQ(gpu::is_supported(fmt, weights::Role::expert, ctx.facts), expected);
        SEPPIA_TEST_CHECK(expected);

        if (fmt == weights::QuantFormat::exl3) {
            constexpr int k_bits = 4;
            const std::size_t w13_words = sz(k_e) * sz(k_h / 16) * sz((2 * k_i) / 16) * sz(8 * k_bits);
            const std::size_t w2_words = sz(k_e) * sz(k_i / 16) * sz(k_h / 16) * sz(8 * k_bits);
            std::vector<uint32_t> tr13(w13_words, 0x13572468u);
            std::vector<uint32_t> tr2(w2_words, 0x24681357u);
            DeviceArray<uint32_t> d_w13(tr13), d_w2(tr2);
            DeviceArray<uint16_t> d_suh13(std::vector<uint16_t>(sz(k_e, k_h), f32_to_f16(1.0f)));
            DeviceArray<uint16_t> d_svh13(std::vector<uint16_t>(sz(k_e, 2 * k_i), f32_to_f16(0.25f)));
            DeviceArray<uint16_t> d_suh2(std::vector<uint16_t>(sz(k_e, k_i), f32_to_f16(1.0f)));
            DeviceArray<uint16_t> d_svh2(std::vector<uint16_t>(sz(k_e, k_h), f32_to_f16(0.25f)));
            weights::Expert ex{};
            ex.w13 = d_w13.get();
            ex.w13_scale = d_suh13.get();
            ex.w13_svh = d_svh13.get();
            ex.w2 = d_w2.get();
            ex.w2_scale = d_suh2.get();
            ex.w2_svh = d_svh2.get();
            ex.w13_format = weights::QuantFormat::exl3;
            ex.w2_format = weights::QuantFormat::exl3;
            ex.gate_up = weights::GateUpLayout::split;
            ex.exl3_w13_bits = k_bits;
            ex.exl3_w2_bits = k_bits;
            ex.exl3_codebook = static_cast<uint8_t>(weights::Exl3Codebook::mcg);
            ex.exl3_flags = weights::k_exl3_flag_moe_strips;

            int assertions = 0;
            for (int m : {1, 2, 4, 8}) {
                const auto row0 = randn_bf16(rng, k_h, 0.25);
                std::vector<float> x_f(sz(m, k_h));
                std::vector<int32_t> idx_h(sz(m, k_topk));
                std::vector<float> wts_h(sz(m, k_topk));
                for (int r = 0; r < m; ++r) {
                    std::memcpy(&x_f[sz(r, k_h)], row0.data(), sz(k_h) * sizeof(float));
                    idx_h[sz(r, k_topk) + 0] = 0;
                    idx_h[sz(r, k_topk) + 1] = 2;
                    wts_h[sz(r, k_topk) + 0] = 0.6f;
                    wts_h[sz(r, k_topk) + 1] = 0.4f;
                }
                DeviceArray<uint16_t> d_x(to_bf16(x_f));
                DeviceArray<int32_t> d_idx(idx_h);
                DeviceArray<float> d_wts(wts_h);
                const std::size_t ws_b = std::max<std::size_t>(moe::exl3_v2_scratch_bytes(m, shape), 256);
                DeviceArray<uint8_t> d_ws(ws_b);
                DeviceArray<float> d_o1 = DeviceArray<float>::uninit(sz(m, k_h));
                DeviceArray<float> d_o2 = DeviceArray<float>::uninit(sz(m, k_h));

                const float* p1 = moe::exl3_up_down_slots(d_x.get(), m, d_idx.get(), d_wts.get(), ex,
                                                          d_ws.get(), ws_b, pol, ctx.stream.get(),
                                                          shape);
                moe::exl3_reduce_slots_f32(p1, m, k_topk, k_h, d_o1.get(), ctx.stream.get());
                ctx.sync();
                const float* p2 = moe::exl3_up_down_slots(d_x.get(), m, d_idx.get(), d_wts.get(), ex,
                                                          d_ws.get(), ws_b, pol, ctx.stream.get(),
                                                          shape);
                moe::exl3_reduce_slots_f32(p2, m, k_topk, k_h, d_o2.get(), ctx.stream.get());
                ctx.sync();
                const auto o1 = d_o1.download();
                const auto o2 = d_o2.download();
                for (float v : o1) SEPPIA_TEST_CHECK(std::isfinite(v));
                SEPPIA_TEST_CHECK(std::memcmp(o1.data(), o2.data(), o1.size() * sizeof(float)) == 0);
                for (int r = 1; r < m; ++r) {
                    SEPPIA_TEST_CHECK(std::memcmp(&o1[0], &o1[sz(r, k_h)], sz(k_h) * sizeof(float)) == 0);
                }
                assertions += 3;
            }
            ledger.record_positive("M2", "expert_kernel", name, "zero_ulp", assertions);
            continue;
        }

        const ExpertHolder e13 = make_experts(rng, k_e, 2 * k_i, k_h, fmt, 0.2);
        const ExpertHolder e2 = make_experts(rng, k_e, k_h, k_i, fmt, 0.2);
        weights::Expert ex{};
        ex.w13 = e13.codes->get();
        ex.w13_scale = e13.scales ? e13.scales->get() : nullptr;
        ex.w13_factor = e13.factor ? e13.factor->get() : nullptr;
        ex.w2 = e2.codes->get();
        ex.w2_scale = e2.scales ? e2.scales->get() : nullptr;
        ex.w2_factor = e2.factor ? e2.factor->get() : nullptr;
        ex.w13_format = fmt;
        ex.w2_format = fmt;
        ex.gate_up = weights::GateUpLayout::split;

        DeviceArray<int32_t> d_eids(std::vector<int32_t>{0, 3});
        DeviceArray<uint16_t> d_dq = DeviceArray<uint16_t>::uninit(sz(2, 2 * k_i, k_h));
        moe::dequant_experts(ex.w13, ex.w13_scale, ex.w13_factor, d_eids.get(), 2, 2 * k_i, k_h, fmt,
                             d_dq.get(), ctx.stream.get());
        ctx.sync();
        const auto dq_f = bf16_download(d_dq);
        std::vector<double> dq_ref(sz(2, 2 * k_i, k_h));
        std::memcpy(dq_ref.data(), e13.ref_vals.data(), sz(2 * k_i, k_h) * sizeof(double));
        std::memcpy(dq_ref.data() + sz(2 * k_i, k_h), e13.ref_vals.data() + sz(3, 2 * k_i, k_h),
                    sz(2 * k_i, k_h) * sizeof(double));
        SEPPIA_TEST_CHECK(rel_l2(dq_f, dq_ref) <= 5e-3);

        const auto wb = moe::workspace_bytes(pol, 8, 8, shape);
        DeviceArray<uint8_t> d_ws(std::max<std::size_t>(wb.scratch_bytes, 256));
        auto d_cnt = DeviceArray<uint32_t>::zeroed(
            std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64u));
        const moe::Workspace mws{d_ws.get(), d_ws.bytes(), d_cnt.get(), d_cnt.bytes()};

        int assertions = 1;
        for (int m : {1, 2, 4, 8}) {
            const auto row0 = randn_bf16(rng, k_h, 0.35);
            std::vector<float> x_f(sz(m, k_h));
            std::vector<int32_t> idx_h(sz(m, k_topk));
            std::vector<float> wts_h(sz(m, k_topk));
            for (int r = 0; r < m; ++r) {
                std::memcpy(&x_f[sz(r, k_h)], row0.data(), sz(k_h) * sizeof(float));
                idx_h[sz(r, k_topk) + 0] = 1;
                idx_h[sz(r, k_topk) + 1] = 3;
                wts_h[sz(r, k_topk) + 0] = 0.65f;
                wts_h[sz(r, k_topk) + 1] = 0.35f;
            }
            DeviceArray<uint16_t> d_x(to_bf16(x_f));
            DeviceArray<int32_t> d_idx(idx_h);
            DeviceArray<float> d_wts(wts_h);
            DeviceArray<uint16_t> d_act = DeviceArray<uint16_t>::uninit(sz(m * k_topk, k_i));
            DeviceArray<float> d_o1 = DeviceArray<float>::uninit(sz(m, k_h));
            DeviceArray<float> d_o2 = DeviceArray<float>::uninit(sz(m, k_h));

            auto run_once = [&](DeviceArray<float>& dst) {
                d_act.poison_nan(ctx.stream.get());
                dst.poison_nan(ctx.stream.get());
                moe::up(d_x.get(), m, d_idx.get(), ex, d_act.get(), pol, ctx.stream.get(), shape,
                        nullptr, &mws);
                moe::down(d_act.get(), m, d_idx.get(), d_wts.get(), ex, nullptr, nullptr, dst.get(),
                          nullptr, mws, pol, ctx.stream.get(), shape);
                ctx.sync();
            };
            run_once(d_o1);
            run_once(d_o2);
            const auto o1 = d_o1.download();
            const auto o2 = d_o2.download();
            SEPPIA_TEST_CHECK(std::memcmp(o1.data(), o2.data(), o1.size() * sizeof(float)) == 0);
            for (int r = 1; r < m; ++r) {
                SEPPIA_TEST_CHECK(std::memcmp(&o1[0], &o1[sz(r, k_h)], sz(k_h) * sizeof(float)) == 0);
            }

            std::vector<double> ref_out(sz(m, k_h), 0.0);
            for (int r = 0; r < m; ++r) {
                for (int k = 0; k < k_topk; ++k) {
                    const int e = idx_h[sz(r, k_topk) + sz(k)];
                    const double wgt = wts_h[sz(r, k_topk) + sz(k)];
                    std::vector<double> act_e(k_i);
                    for (int j = 0; j < k_i; ++j) {
                        double g = 0.0;
                        double u = 0.0;
                        const double* wg = &e13.ref_vals[sz(e, 2 * k_i, k_h) + sz(j, k_h)];
                        const double* wu = &e13.ref_vals[sz(e, 2 * k_i, k_h) + sz(k_i + j, k_h)];
                        for (int c = 0; c < k_h; ++c) {
                            const double xv = x_f[sz(r, k_h) + sz(c)];
                            g += xv * wg[c];
                            u += xv * wu[c];
                        }
                        act_e[sz(j)] = rbf(silu_f64(rbf(g)) * rbf(u));
                    }
                    for (int o = 0; o < k_h; ++o) {
                        double s = 0.0;
                        const double* w2r = &e2.ref_vals[sz(e, k_h, k_i) + sz(o, k_i)];
                        for (int j = 0; j < k_i; ++j) s += act_e[sz(j)] * w2r[j];
                        ref_out[sz(r, k_h) + sz(o)] += wgt * s;
                    }
                }
            }
            const double l2 = rel_l2(o1, ref_out);
            SEPPIA_TEST_CHECK(std::isfinite(l2) && l2 <= 0.08);
            assertions += 3;
        }
        ledger.record_positive("M2", "expert_kernel", name, "fp64_oracle", assertions);
        std::printf("PASS expert_matrix %-14s checks=%d\n", std::string(name).c_str(), assertions);
    }

    weights::Expert bad_ex{};
    SEPPIA_TEST_THROWS(weights::validate_expert(bad_ex, k_h, k_i, k_e, k_topk), std::runtime_error);
    SEPPIA_TEST_THROWS(weights::validate_expert(bad_ex, k_h, k_i, k_e, -1), std::runtime_error);
    ledger.record_negative("M2", "expert_negative", "null_and_neg_topk", "exception", 2);
}

void test_kv_all12_matrix(const GpuContext& ctx, MatrixLedger& ledger) {
    Rng rng(0x73C00003ULL);
    constexpr int k_hq = models::inkling2::k_q_heads;
    constexpr int k_hkv = models::inkling2::k_kv_heads;
    constexpr int k_d = models::inkling2::k_head_dim;
    constexpr int k_drel = attn::k_rel_dim;
    constexpr int k_ext = attn::k_rel_extent;
    constexpr int k_r = attn::k_proj_cols_full;

    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        const auto [name, fmt] = kv::k_format_names[i];
        const bool expected = expect_kv_supported(ctx.facts, fmt);
        const bool supported = gpu::is_supported(fmt, ctx.facts);
        SEPPIA_TEST_EQ(supported, expected);
        if (!expected) {
            SEPPIA_TEST_CHECK(!supported);
            mem::Overrides ov{};
            ov.kv = fmt;
            SEPPIA_TEST_THROWS((void)mem::pick(ctx.facts, mem::Preset::auto_pick, ov),
                               std::invalid_argument);
            ledger.record_negative("M2", "kv_kernel", std::string(name) + "_unsupported_sm",
                                   "exception", 2);
            continue;
        }

        const bool sealed = kv::is_sealed(fmt);
        const int n_ctx = sealed ? 512 : 128;
        const int cap = n_ctx + 32;

        std::vector<float> rk(sz(n_ctx, k_hkv, k_d));
        std::vector<float> rv(sz(n_ctx, k_hkv, k_d));
        for (float& v : rk) v = round_bf16_f32(static_cast<float>(rng.normal() * 0.5));
        for (float& v : rv) v = round_bf16_f32(static_cast<float>(rng.normal() * 0.5));
        DeviceArray<uint16_t> drk(to_bf16(rk)), drv(to_bf16(rv));

        const ModelConfig kv_cfg = ModelConfig::inkling2_mini();
        DeviceArray<uint8_t> dk(kv::k_bytes(fmt, cap, kv_cfg));
        DeviceArray<uint8_t> dv(kv::v_bytes(fmt, cap, kv_cfg));
        DeviceArray<uint8_t> daux(std::max<std::size_t>(kv::aux_bytes(fmt, cap, kv_cfg), 16u));
        DeviceArray<uint16_t> dks(sealed ? kv::seal_sink_visit_bytes(kv_cfg) / 2 : 16u);
        DeviceArray<uint16_t> dvs(sealed ? kv::seal_sink_visit_bytes(kv_cfg) / 2 : 16u);
        DeviceArray<uint16_t> dkw(sealed ? kv::seal_win_visit_bytes(kv_cfg) / 2 : 16u);
        DeviceArray<uint16_t> dvw(sealed ? kv::seal_win_visit_bytes(kv_cfg) / 2 : 16u);

        attn::PackKv pk{};
        pk.format = fmt;
        pk.k = drk.get();
        pk.v = drv.get();
        pk.tokens = n_ctx;
        pk.pos0 = 0;
        pk.k_cache = dk.get();
        pk.v_cache = dv.get();
        if (sealed) {
            pk.aux_cache = daux.get();
            pk.k_sink = dks.get();
            pk.v_sink = dvs.get();
            pk.k_win = dkw.get();
            pk.v_win = dvw.get();
        }
        attn::pack_kv(pk, ctx.stream.get());

        auto q_scale = randn_bf16(rng, k_hq * k_d, 0.2);
        for (float& v : q_scale) v += 1.0f;
        auto r_scale = randn_bf16(rng, k_hq * k_drel, 0.2);
        for (float& v : r_scale) v += 1.0f;
        auto rel_proj = randn_bf16(rng, k_drel * k_ext, 0.3);
        std::vector<float> kconv(4 * k_hkv * k_d, 0.0f);
        std::vector<float> vconv(4 * k_hkv * k_d, 0.0f);
        for (int c = 0; c < k_hkv * k_d; ++c) {
            kconv[sz(3, k_hkv * k_d) + sz(c)] = 1.0f;
            vconv[sz(3, k_hkv * k_d) + sz(c)] = 1.0f;
        }
        DeviceArray<float> dqs(q_scale), drs(r_scale), drp(rel_proj), dkc(kconv), dvc(vconv);
        const attn::WorkspaceBytes wb = attn::workspace_bytes(ctx.facts, ctx.paths, 8, cap, fmt);
        DeviceArray<uint8_t> dsc(std::max<std::size_t>(wb.scratch_bytes, 256u));
        auto dcnt = DeviceArray<uint32_t>::zeroed(
            std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64u));

        int assertions = 0;
        const bool full_kv_ms =
            (fmt == kv::Format::bf16 || fmt == kv::Format::fp8 || fmt == kv::Format::int8 ||
             fmt == kv::Format::k8v4 || fmt == kv::Format::seal4);
        for (int m : {1, 2, 4, 8}) {
            if (!full_kv_ms && (m == 2 || m == 8)) continue;
            std::vector<float> proj(sz(m, k_r));
            for (float& v : proj) v = round_bf16_f32(static_cast<float>(rng.normal() * 0.5));
            DeviceArray<float> dproj(proj);
            DeviceArray<int64_t> dpos(std::vector<int64_t>{n_ctx});

            auto run_dec = [&]() {
                DeviceArray<float> dck = DeviceArray<float>::zeroed(3 * k_hkv * k_d);
                DeviceArray<float> dcv = DeviceArray<float>::zeroed(3 * k_hkv * k_d);
                DeviceArray<uint16_t> dout = DeviceArray<uint16_t>::uninit(sz(m, k_hq, k_d));
                dout.poison_nan(ctx.stream.get());
                attn::Decode dec{};
                dec.proj = dproj.get();
                dec.m = m;
                dec.q_scale = dqs.get();
                dec.r_scale = drs.get();
                dec.rel_proj = drp.get();
                dec.k_conv = dkc.get();
                dec.v_conv = dvc.get();
                dec.conv_k_state = dck.get();
                dec.conv_v_state = dcv.get();
                dec.k_cache = dk.get();
                dec.v_cache = dv.get();
                if (sealed) {
                    dec.aux_cache = daux.get();
                    dec.k_sink = dks.get();
                    dec.v_sink = dvs.get();
                    dec.k_win = dkw.get();
                    dec.v_win = dvw.get();
                }
                dec.format = fmt;
                dec.cache_rows = cap;
                dec.pos = dpos.get();
                dec.window = 0;
                dec.log_scaling = true;
                dec.workspace = {dsc.get(), dsc.bytes(), dcnt.get(), dcnt.bytes()};
                dec.out = dout.get();
                attn::decode(dec, ctx.facts, ctx.paths, ctx.stream.get());
                ctx.sync();
                return dout.download();
            };

            const auto r1 = run_dec();
            const auto r2 = run_dec();
            for (uint16_t b : r1) SEPPIA_TEST_CHECK(std::isfinite(bf16_to_f32(b)));
            SEPPIA_TEST_CHECK(std::memcmp(r1.data(), r2.data(), r1.size() * sizeof(uint16_t)) == 0);
            assertions += 2;
        }
        ledger.record_positive("M2", "kv_kernel", name, "zero_ulp", assertions);
        std::printf("PASS kv_matrix %-8s checks=%d\n", std::string(name).c_str(), assertions);
    }

    attn::DispatchQuery bad_q{};
    bad_q.facts = ctx.facts;
    bad_q.paths = ctx.paths;
    bad_q.shape.head_dim = 64;
    SEPPIA_TEST_EQ(attn::pick_decode_path(bad_q), attn::DecodePath::none);
    ledger.record_negative("M2", "kv_negative", "unsupported_head_dim_64", "exception", 1);
}

void test_long_ctx_numerics_oracle(const GpuContext& ctx, MatrixLedger& ledger) {
    Rng rng(0xB5020001ULL);
    constexpr int k_heads = 2;
    constexpr int k_head_dim = 128;
    constexpr int k_rot_dim = 64;
    constexpr int k_half = k_rot_dim / 2;

    std::vector<uint16_t> h_base(sz(k_heads, k_head_dim));
    for (uint16_t& v : h_base) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.7));

    const std::array<int64_t, 5> positions = {0, 32768, 131072, 524288, 1048576};
    int rope_assertions = 0;
    for (int64_t pos : positions) {
        for (bool interleaved : {false, true}) {
            DeviceArray<uint16_t> d_q(h_base);
            kernels::rope::Args args{};
            args.q = reinterpret_cast<__nv_bfloat16*>(d_q.get());
            args.tokens = 1;
            args.q_heads = k_heads;
            args.q_row_stride = k_heads * k_head_dim;
            args.pos_offset = pos;
            args.params.theta = 1000000.0f;
            args.params.head_dim = k_head_dim;
            args.params.rotary_dim = k_rot_dim;
            args.params.scale = 4.0f;
            args.params.orig_max_pos = 32768;
            args.params.yarn_beta_fast = 32.0f;
            args.params.yarn_beta_slow = 1.0f;
            args.params.yarn_attn_scale = 1.15f;
            if (interleaved) {
                kernels::rope::apply_interleaved(args, ctx.stream.get());
            } else {
                kernels::rope::apply_neox(args, ctx.stream.get());
            }
            ctx.sync();
            const auto fwd = d_q.download();

            constexpr double k_two_pi = 6.283185307179586476925286766559;
            const double log_theta = std::log(1000000.0);
            auto corr_dim = [&](double n_rot) {
                return (static_cast<double>(k_rot_dim) * std::log(32768.0 / (n_rot * k_two_pi))) /
                       (2.0 * log_theta);
            };
            const double lo = std::max(0.0, std::floor(corr_dim(32.0)));
            const double hi = std::min(static_cast<double>(k_half - 1), std::ceil(corr_dim(1.0)));
            const double span = (hi > lo) ? (hi - lo) : 1e-3;
            double worst = 0.0;
            for (int h = 0; h < k_heads; ++h) {
                const std::size_t off = sz(h, k_head_dim);
                for (int p = 0; p < k_half; ++p) {
                    const double base_inv =
                        std::pow(1000000.0, -static_cast<double>(2 * p) / static_cast<double>(k_rot_dim));
                    const double ramp =
                        1.0 - std::clamp((static_cast<double>(p) - lo) / span, 0.0, 1.0);
                    const double inv_freq = base_inv * (ramp * 0.75 + 0.25);
                    const double ang = static_cast<double>(pos) * inv_freq;
                    const double ce = std::cos(ang) * 1.15;
                    const double se = std::sin(ang) * 1.15;
                    const std::size_t i0 = interleaved ? (off + 2u * sz(p)) : (off + sz(p));
                    const std::size_t i1 =
                        interleaved ? (off + 2u * sz(p) + 1u) : (off + sz(p) + sz(k_half));
                    const double x0 = bf16_to_f32(h_base[i0]);
                    const double x1 = bf16_to_f32(h_base[i1]);
                    const double g0 = bf16_to_f32(fwd[i0]);
                    const double g1 = bf16_to_f32(fwd[i1]);
                    SEPPIA_TEST_CHECK(std::isfinite(g0) && std::isfinite(g1));
                    worst = std::max(worst, std::fabs(g0 - (x0 * ce - x1 * se)));
                    worst = std::max(worst, std::fabs(g1 - (x0 * se + x1 * ce)));
                }
            }
            SEPPIA_TEST_CHECK(worst < 0.02);

            args.inverse = true;
            if (interleaved) {
                kernels::rope::apply_interleaved(args, ctx.stream.get());
            } else {
                kernels::rope::apply_neox(args, ctx.stream.get());
            }
            ctx.sync();
            const auto back = d_q.download();
            double rt_worst = 0.0;
            for (std::size_t k = 0; k < back.size(); ++k) {
                rt_worst = std::max(rt_worst,
                                    static_cast<double>(std::fabs(bf16_to_f32(back[k]) - bf16_to_f32(h_base[k]))));
            }
            SEPPIA_TEST_CHECK(rt_worst < 0.04);
            rope_assertions += 2;
        }
    }
    ledger.record_positive("M2", "numerics_b1_b10", "rope_yarn_0_to_1m", "fp64_oracle",
                           rope_assertions);

    {
        constexpr int k_mla_h = 16;
        constexpr int k_mla_d = attn::mla::k_latent_dim;
        constexpr int k_ring = 16;
        constexpr int k_pos_base = 524288;
        DeviceArray<uint16_t> d_big_q(std::vector<uint16_t>(sz(k_mla_h, k_mla_d), f32_to_bf16(80000.0f)));
        DeviceArray<uint16_t> d_big_lat(
            std::vector<uint16_t>(sz(k_ring, k_mla_d), f32_to_bf16(80000.0f)));
        DeviceArray<uint8_t> d_win =
            DeviceArray<uint8_t>::uninit(sz(k_ring) * attn::mla::k_latent_row_fp16_bytes);
        attn::mla::pack_window_fp16(d_big_lat.get(), k_ring, k_pos_base - (k_ring - 1), k_ring,
                                    d_win.get(), ctx.stream.get());
        DeviceArray<uint16_t> d_out = DeviceArray<uint16_t>::uninit(sz(k_mla_h, k_mla_d));
        attn::mla::DualBranchArgs da{};
        da.q_bf16 = d_big_q.get();
        da.window_cache = d_win.get();
        da.out_bf16 = d_out.get();
        da.batch = 1;
        da.q_heads = k_mla_h;
        da.head_dim = k_mla_d;
        da.rope_dim = 64;
        da.window_size = 128;
        da.ring_slots = k_ring;
        da.pos_base = k_pos_base;
        da.apply_inverse_rope = true;
        da.kv_format = attn::mla::LatentKvFormat::fp16;
        da.precision = attn::mla::PrecisionMode::fp16_split;
        attn::mla::dual_branch_decode(da, ctx.stream.get());
        ctx.sync();
        for (uint16_t b : d_out.download()) SEPPIA_TEST_CHECK(std::isfinite(bf16_to_f32(b)));
    }

    {
        kernels::gdn::Shape gsh{};
        gsh.k_heads = 2;
        gsh.v_heads = 4;
        gsh.head_dim = 128;
        gsh.conv_k = 4;
        gsh.rms_eps = 1e-6f;
        const std::size_t st_elems = gsh.recurrent_state_elems();
        DeviceArray<float> d_st_big(std::vector<float>(st_elems, 75000.0f));
        DeviceArray<float> d_st_out = DeviceArray<float>::uninit(st_elems);
        DeviceArray<__half> d_snap = DeviceArray<__half>::uninit(st_elems);
        DeviceArray<uint16_t> d_a1(std::vector<uint16_t>(gsh.v_heads, f32_to_bf16(-20.0f)));
        DeviceArray<uint16_t> d_b1(std::vector<uint16_t>(gsh.v_heads, f32_to_bf16(0.0f)));
        DeviceArray<float> d_alog(std::vector<float>(gsh.v_heads, 0.0f));
        DeviceArray<float> d_dtbias(std::vector<float>(gsh.v_heads, -20.0f));
        DeviceArray<uint16_t> d_k1(std::vector<uint16_t>(gsh.key_dim(), f32_to_bf16(1.0f)));
        DeviceArray<uint16_t> d_v1(std::vector<uint16_t>(gsh.value_dim(), f32_to_bf16(10000.0f)));
        DeviceArray<float> d_out1 = DeviceArray<float>::uninit(gsh.value_dim());
        kernels::gdn::recurrent_step_fused_snap16(
            gsh, reinterpret_cast<const __nv_bfloat16*>(d_k1.get()),
            reinterpret_cast<const __nv_bfloat16*>(d_k1.get()),
            reinterpret_cast<const __nv_bfloat16*>(d_v1.get()), gsh.key_dim(), gsh.key_dim(),
            gsh.value_dim(), reinterpret_cast<const __nv_bfloat16*>(d_a1.get()),
            reinterpret_cast<const __nv_bfloat16*>(d_b1.get()), d_alog.get(), d_dtbias.get(), false,
            d_st_big.get(), d_st_out.get(), d_out1.get(), 1, ctx.stream.get(), d_snap.get(), 1, 1);
        ctx.sync();
        std::vector<uint16_t> snap_bits(st_elems);
        CUDA_CHECK(cudaMemcpy(snap_bits.data(), d_snap.get(), st_elems * sizeof(uint16_t),
                              cudaMemcpyDeviceToHost));
        for (uint16_t hbits : snap_bits) {
            const float f = f16_to_f32(hbits);
            SEPPIA_TEST_CHECK(std::isfinite(f) && std::fabs(f) <= 65504.0f);
        }
    }

    {
        constexpr int k_c = 256;
        std::vector<uint16_t> h_sub(sz(4, k_c), 0u);
        h_sub[0] = 0x0001u;
        h_sub[k_c] = f32_to_bf16(1e-37f);
        h_sub[2 * k_c] = f32_to_bf16(1e20f);
        h_sub[3 * k_c] = 0x7F80u;
        DeviceArray<uint16_t> d_sub(h_sub);
        DeviceArray<int8_t> d_i8 = DeviceArray<int8_t>::uninit(sz(4, k_c));
        DeviceArray<float> d_ds = DeviceArray<float>::uninit(sz(4, k_c / 32));
        kernels::dense::quantize_act_q8_tc(d_sub.get(), 4, k_c, d_i8.get(), d_ds.get(),
                                           ctx.stream.get());
        ctx.sync();
        for (float d : d_ds.download()) SEPPIA_TEST_CHECK(std::isfinite(d));

        DeviceArray<uint16_t> d_f16_in(std::vector<uint16_t>(k_c, f32_to_f16(1.0f)));
        DeviceArray<float> d_w_big(std::vector<float>(k_c, 100000.0f));
        DeviceArray<uint16_t> d_f16_out = DeviceArray<uint16_t>::uninit(k_c);
        kernels::norm::rms_norm(reinterpret_cast<const __half*>(d_f16_in.get()), d_w_big.get(), 1,
                                k_c, 1e-6f, reinterpret_cast<__half*>(d_f16_out.get()),
                                ctx.stream.get());
        ctx.sync();
        for (uint16_t hbits : d_f16_out.download()) {
            const float f = f16_to_f32(hbits);
            SEPPIA_TEST_CHECK(std::isfinite(f));
            SEPPIA_TEST_NEAR(f, 65504.0f, 1.0f);
        }

        std::vector<uint8_t> nv_codes(48, 0x77u);
        std::vector<uint8_t> nv_sc = {0x00u, 0x7Eu, 0x7Fu, 0x80u, 0xFEu, 0xFFu};
        DeviceArray<uint8_t> d_c(nv_codes), d_s(nv_sc);
        DeviceArray<uint16_t> d_dq = DeviceArray<uint16_t>::uninit(96);
        weights::Dense w_nv{};
        w_nv.data = d_c.get();
        w_nv.scales = d_s.get();
        w_nv.rows = 1;
        w_nv.cols = 96;
        w_nv.global_scale = 1.0f;
        w_nv.format = weights::QuantFormat::nvfp4;
        kernels::dense::dequant_rows(w_nv, d_dq.get(), ctx.stream.get());
        ctx.sync();
        const auto nv_got = d_dq.download();
        for (uint16_t b : nv_got) SEPPIA_TEST_CHECK(std::isfinite(bf16_to_f32(b)));
        SEPPIA_TEST_EQ(bf16_to_f32(nv_got[32]), 0.0f);
        SEPPIA_TEST_EQ(bf16_to_f32(nv_got[80]), 0.0f);
    }

    ledger.record_positive("M2", "numerics_b1_b10", "mla_gdn_q8_norm_scale_extremes", "fp64_oracle",
                           6);
    std::printf("PASS long_ctx_numerics_oracle (0..1048576)\n");
}

void test_non_monotonic_scratch_sweep(const GpuContext& ctx, weights::Q8WorkspaceView q8_ws,
                                      MatrixLedger& ledger) {
    Rng rng(0x63100001ULL);
    constexpr int k_max_m = 128;
    constexpr int k_in = 512;
    constexpr int k_out = 512;
    constexpr int k_vocab = 1024;

    DeviceArray<uint16_t> d_x = DeviceArray<uint16_t>::zeroed(sz(k_max_m, k_in));
    DeviceArray<uint16_t> d_y = DeviceArray<uint16_t>::uninit(sz(k_max_m, k_out));
    DeviceArray<float> d_logits = DeviceArray<float>::uninit(sz(k_max_m, k_vocab));
    const DenseMat head_m = make_dense(rng, k_vocab, k_in, weights::QuantFormat::bf16, 0.1);

    nn::LmHead head{};
    head.w = head_m.desc();
    head.facts = &ctx.facts;
    head.paths = &ctx.paths;

    const std::array<weights::QuantFormat, 8> sweep_dense = {
        weights::QuantFormat::bf16, weights::QuantFormat::fp8,  weights::QuantFormat::int8,
        weights::QuantFormat::int4, weights::QuantFormat::q8_0, weights::QuantFormat::q4_k,
        weights::QuantFormat::mxfp8, weights::QuantFormat::nvfp4,
    };

    for (weights::QuantFormat fmt : sweep_dense) {
        if (!expect_quant_supported(ctx.facts, fmt, weights::Role::dense)) continue;
        const DenseMat dm = make_dense(rng, k_out, k_in, fmt, 0.2);
        nn::Linear lin{};
        lin.w = dm.desc();
        lin.facts = &ctx.facts;
        lin.paths = &ctx.paths;
        lin.blas_workspace_bytes = std::size_t{4} << 20;

        nn::Linear null_lin = lin;
        null_lin.w.data = nullptr;
        null_lin.w.scales = nullptr;
        null_lin.w.zeros = nullptr;

        auto measure_pair = [&](const nn::Linear& target, int m) -> std::size_t {
            nn::Ctx mc = nn::Ctx::measure();
            {
                auto sc = mc.scope();
                target.forward(mc, nn::Tensor<const __nv_bfloat16>{nullptr, m, k_in},
                               nn::Tensor<__nv_bfloat16>{nullptr, m, k_out});
            }
            {
                auto sc = mc.scope();
                head.forward(mc, nn::Tensor<const __nv_bfloat16>{nullptr, 1, k_in},
                             nn::Tensor<float>{nullptr, 1, k_vocab});
            }
            return mc.total_bytes();
        };

        std::size_t measured_peak = 256;
        std::array<std::size_t, k_max_m + 1> per_m_bytes{};
        for (int m = 1; m <= k_max_m; ++m) {
            const std::size_t live_b = measure_pair(lin, m);
            const std::size_t null_b = measure_pair(null_lin, m);
            SEPPIA_TEST_EQ(live_b, null_b);
            per_m_bytes[sz(m)] = live_b;
            measured_peak = std::max(measured_peak, live_b);
        }

        constexpr std::array<int, 24> k_regime_ms = {
            1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 95, 96, 97, 127, 128};
        const bool exec_all_128 = (fmt == weights::QuantFormat::q8_0);
        cuda::Arena arena(measured_peak);
        auto exec_one = [&](int m) {
            nn::Ctx exec = nn::Ctx::over(arena.data(), per_m_bytes[sz(m)], ctx.stream.get(), {},
                                         q8_ws);
            {
                auto sc = exec.scope();
                lin.forward(
                    exec,
                    nn::Tensor<const __nv_bfloat16>{
                        reinterpret_cast<const __nv_bfloat16*>(d_x.get()), m, k_in},
                    nn::Tensor<__nv_bfloat16>{reinterpret_cast<__nv_bfloat16*>(d_y.get()), m,
                                              k_out});
            }
            if (m == 1 || m == 8 || m == 16 || m == 33 || m == 64 || m == 128) {
                auto sc = exec.scope();
                head.forward(
                    exec,
                    nn::Tensor<const __nv_bfloat16>{
                        reinterpret_cast<const __nv_bfloat16*>(d_x.get()), 1, k_in},
                    nn::Tensor<float>{d_logits.get(), 1, k_vocab});
            }
            SEPPIA_TEST_CHECK(exec.total_bytes() <= per_m_bytes[sz(m)]);
            SEPPIA_TEST_CHECK(exec.total_bytes() <= measured_peak);
        };
        if (exec_all_128) {
            for (int m = 1; m <= k_max_m; ++m) exec_one(m);
        } else {
            for (int m : k_regime_ms) exec_one(m);
        }
        ctx.sync();
        ledger.record_positive("M2", "scratch_sweep_1_128",
                               std::string("dense_") + std::string(weights::name_of(fmt)),
                               "state_conservation", k_max_m * 3);
        if (fmt == weights::QuantFormat::q8_0 || fmt == weights::QuantFormat::q4_k ||
            fmt == weights::QuantFormat::bf16) {
            ledger.record_positive("M6", "mtp_scratch_sweep_1_128", weights::name_of(fmt),
                                   "state_conservation", k_max_m * 2);
        }
    }

    constexpr int k_mh = 256;
    constexpr int k_mi = 256;
    constexpr int k_me = 4;
    constexpr int k_mk = 2;
    const moe::Shape mshape{.hidden = k_mh, .inter = k_mi, .experts = k_me, .top_k = k_mk, .softcap_act = false};
    DeviceArray<uint16_t> d_mx = DeviceArray<uint16_t>::zeroed(sz(k_max_m, k_mh));
    DeviceArray<uint16_t> d_my = DeviceArray<uint16_t>::uninit(sz(k_max_m, k_mh));
    std::vector<float> rlog(sz(k_max_m, k_me), 0.25f);
    for (int t = 0; t < k_max_m; ++t) rlog[sz(t, k_me) + sz(t % k_me)] = 1.5f;
    DeviceArray<float> d_rlog(rlog);

    for (weights::QuantFormat fmt :
         {weights::QuantFormat::bf16, weights::QuantFormat::fp8, weights::QuantFormat::q8_0,
          weights::QuantFormat::q4_k, weights::QuantFormat::nvfp4, weights::QuantFormat::mxfp4}) {
        const ExpertHolder e13 = make_experts(rng, k_me, 2 * k_mi, k_mh, fmt, 0.2);
        const ExpertHolder e2 = make_experts(rng, k_me, k_mh, k_mi, fmt, 0.2);
        weights::Expert ex{};
        ex.w13 = e13.codes->get();
        ex.w13_scale = e13.scales ? e13.scales->get() : nullptr;
        ex.w13_factor = e13.factor ? e13.factor->get() : nullptr;
        ex.w2 = e2.codes->get();
        ex.w2_scale = e2.scales ? e2.scales->get() : nullptr;
        ex.w2_factor = e2.factor ? e2.factor->get() : nullptr;
        ex.w13_format = fmt;
        ex.w2_format = fmt;
        ex.gate_up = weights::GateUpLayout::split;

        nn::MoE moe_layer{ex, nullptr, nullptr, &ctx.facts, &ctx.paths, mshape};
        const auto wb = moe_layer.workspace_bytes(k_max_m, k_max_m);
        DeviceArray<uint8_t> d_ws(std::max<std::size_t>(wb.scratch_bytes, 256));
        auto d_cnt = DeviceArray<uint32_t>::zeroed(
            std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64u));
        const moe::Workspace mws{d_ws.get(), d_ws.bytes(), d_cnt.get(), d_cnt.bytes()};

        std::size_t peak = 256;
        std::array<std::size_t, k_max_m + 1> per_m{};
        for (int m = 1; m <= k_max_m; ++m) {
            nn::Ctx mc = nn::Ctx::measure();
            moe_layer.prefill(mc, nn::MoePrefillArgs{
                                      .x = {nullptr, m, k_mh},
                                      .router_logits = {nullptr, m, moe_layer.shape.experts},
                                      .out = {nullptr, m, k_mh},
                                      .ws = mws,
                                  });
            per_m[sz(m)] = std::max<std::size_t>(mc.total_bytes(), 256);
            peak = std::max(peak, per_m[sz(m)]);
        }
        constexpr std::array<int, 16> k_moe_exec_ms = {
            1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 96, 128};
        cuda::Arena arena(peak);
        for (int m : k_moe_exec_ms) {
            nn::Ctx exec = nn::Ctx::over(arena.data(), per_m[sz(m)], ctx.stream.get(), {}, q8_ws);
            moe_layer.prefill(
                exec, nn::MoePrefillArgs{
                          .x = {reinterpret_cast<const __nv_bfloat16*>(d_mx.get()), m, k_mh},
                          .router_logits = {d_rlog.get(), m, moe_layer.shape.experts},
                          .out = {reinterpret_cast<__nv_bfloat16*>(d_my.get()), m, k_mh},
                          .ws = mws,
                      });
            SEPPIA_TEST_CHECK(exec.total_bytes() <= per_m[sz(m)]);
        }
        ctx.sync();
        ledger.record_positive("M2", "scratch_sweep_1_128",
                               std::string("moe_") + std::string(weights::name_of(fmt)),
                               "state_conservation", k_max_m);
    }
    std::printf("PASS non_monotonic_scratch_sweep (M=1..128 dense+moe+mtp)\n");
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

void test_nvfp4_quant_swiglu_and_swizzle_oracle(const GpuContext& ctx, MatrixLedger& ledger) {
    Rng rng(0x5E991A77ULL);
    const Stream stream = ctx.stream.get();
    int assertions = 0;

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
            ctx.sync();
            const auto got = swz_dev.download();
            for (int r = 0; r < rows_pad; ++r) {
                for (int kb = 0; kb < k_sf_tiles * 4; ++kb) {
                    const uint8_t exp_b =
                        (r < rows && kb < n_blks) ? flat[sz(r, n_blks) + sz(kb)] : 0u;
                    SEPPIA_TEST_EQ(got[host_sf_128x4_swizzle_idx(r, kb, k_sf_tiles)], exp_b);
                }
            }
            assertions += 2;
        }
    }

    const bool expect_supported = ctx.facts.has_block_scaled_mma && ctx.facts.cc() >= 120;
    if (!expect_supported) {
#ifndef SEPPIA_HAS_SM120A
        DeviceArray<uint16_t> x_dev = DeviceArray<uint16_t>::zeroed(sz(16, 32));
        DeviceArray<uint16_t> gu_dev = DeviceArray<uint16_t>::zeroed(sz(16, 64));
        DeviceArray<uint8_t> fp4_dev(sz(16, 16));
        DeviceArray<uint8_t> swz_dev(kernels::dense::nvfp4_swizzled_scale_bytes(16, 32));
        SEPPIA_TEST_THROWS(kernels::dense::quantize_bf16_to_nvfp4_swz(
                               x_dev.get(), 16, 32, 0.5f, fp4_dev.get(), swz_dev.get(), stream),
                           std::runtime_error);
        SEPPIA_TEST_THROWS(kernels::dense::swiglu_quantize_bf16_to_nvfp4_swz(
                               gu_dev.get(), 16, 32, 0.5f, fp4_dev.get(), swz_dev.get(), stream),
                           std::runtime_error);
        assertions += 2;
#endif
        ledger.record_positive("M2", "nvfp4_swizzle_quant", "swizzle_and_guard", "fp64_oracle",
                               assertions);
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
            ctx.sync();

            const auto fp4_h = fp4_dev.download();
            const auto swz_h = swz_dev.download();
            for (int r = m; r < m_pad16; ++r) {
                for (int c = 0; c < k / 2; ++c) {
                    SEPPIA_TEST_EQ(fp4_h[sz(r, k / 2) + sz(c)], uint8_t{0});
                }
            }
            for (int r = 0; r < m_pad128; ++r) {
                for (int kb = 0; kb < k_sf_tiles * 4; ++kb) {
                    const uint8_t sb = swz_h[host_sf_128x4_swizzle_idx(r, kb, k_sf_tiles)];
                    SEPPIA_TEST_CHECK(sb != 0x7Fu);
                    if (r >= m || kb >= n_blks) SEPPIA_TEST_EQ(sb, uint8_t{0});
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
            SEPPIA_TEST_CHECK(rel_l2(recon, ref) <= 0.20);
            ++assertions;

            if (k == 64 || k == 288) {
                const auto gu_f = randn_bf16(rng, sz(m, 2 * k), 0.8);
                DeviceArray<uint16_t> gu_dev(to_bf16(gu_f));
                CUDA_CHECK(cudaMemsetAsync(fp4_dev.get(), 0xA5, fp4_bytes, stream));
                CUDA_CHECK(cudaMemsetAsync(swz_dev.get(), 0xA5, swz_bytes, stream));
                kernels::dense::swiglu_quantize_bf16_to_nvfp4_swz(
                    gu_dev.get(), m, k, 1.0f / k_act_scale, fp4_dev.get(), swz_dev.get(), stream);
                ctx.sync();
                const auto s_fp4 = fp4_dev.download();
                const auto s_swz = swz_dev.download();
                std::vector<float> s_recon(sz(m, k), 0.0f);
                std::vector<double> s_ref(sz(m, k), 0.0);
                for (int r = 0; r < m; ++r) {
                    for (int kb = 0; kb < n_blks; ++kb) {
                        const uint8_t sb = s_swz[host_sf_128x4_swizzle_idx(r, kb, k_sf_tiles)];
                        const float sc = fp8_e4m3_to_f32(sb) * k_act_scale * 0.5f;
                        for (int j = 0; j < 8; ++j) {
                            const uint8_t packed = s_fp4[sz(r, k / 2) + sz(kb * 8 + j)];
                            for (int p = 0; p < 2; ++p) {
                                const int c = kb * 16 + 2 * j + p;
                                const uint8_t code = (p == 0) ? (packed & 0x0Fu) : (packed >> 4);
                                s_recon[sz(r, k) + sz(c)] =
                                    static_cast<float>(kernels::mxfp4_value(code)) * sc;
                                const double g = static_cast<double>(gu_f[sz(r, 2 * k) + sz(c)]);
                                const double u =
                                    static_cast<double>(gu_f[sz(r, 2 * k) + sz(k + c)]);
                                s_ref[sz(r, k) + sz(c)] = (g / (1.0 + std::exp(-g))) * u;
                            }
                        }
                    }
                }
                SEPPIA_TEST_CHECK(rel_l2(s_recon, s_ref) <= 0.20);
                ++assertions;
            }
        }
    }
    ledger.record_positive("M2", "nvfp4_swizzle_quant", "sm120a_quant_swiglu", "fp64_oracle",
                           assertions);
    std::printf("PASS nvfp4_quant_swiglu_and_swizzle_oracle (checks=%d)\n", assertions);
}

void test_blas_nvfp4_gemm_and_linear_lt(const GpuContext& ctx, weights::Q8WorkspaceView q8_ws,
                                        MatrixLedger& ledger) {
    Rng rng(0x5E991A88ULL);
    const Stream stream = ctx.stream.get();
    using F = weights::QuantFormat;
    using EK = kernels::dense::DenseEpilogueKind;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    const bool expect_blas = ctx.facts.cc() >= 120;
#else
    const bool expect_blas = false;
#endif
    const bool expect_quant_lt = expect_blas && ctx.facts.has_block_scaled_mma;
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
        ledger.record_negative("M2", "blas_nvfp4_gemm", "unsupported_sm_reject", "return_false", 8);
        return;
    }
    if (!expect_quant_lt) return;

    constexpr float k_act_scale = 2.0f;
    for (int m : {40, 45, 64, 65, 131}) {
        const int n = 128;
        const int k = 256;
        const DenseMat dm = make_dense(rng, n, k, F::nvfp4, 0.2);
        weights::Dense w = dm.desc();
        w.act.scale = k_act_scale;
        SEPPIA_TEST_EQ(nn::pick_linear_path({w, m, ctx.facts, ctx.paths}),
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
        lin.facts = &ctx.facts;
        lin.paths = &ctx.paths;
        lin.blas_workspace_bytes = std::size_t{8} << 20;

        auto run_lin = [&](auto&& fn) {
            nn::Ctx mc = nn::Ctx::measure();
            fn(mc);
            cuda::Arena scratch(std::max<std::size_t>(mc.total_bytes(), 256));
            nn::Ctx live = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), stream, {},
                                         q8_ws);
            fn(live);
            SEPPIA_TEST_CHECK(live.total_bytes() <= scratch.capacity_bytes());
            ctx.sync();
        };

        const nn::Tensor<const __nv_bfloat16> xet{
            reinterpret_cast<const __nv_bfloat16*>(xe_dev.get()), m, k};
        const nn::Tensor<__nv_bfloat16> yet{reinterpret_cast<__nv_bfloat16*>(ye_dev.get()), m, n};
        run_lin([&](nn::Ctx& c) { lin.forward(c, xet, yet); });
        const auto refe = matmul_ref(xe_f, m, k, dm.ref_vals, n);
        SEPPIA_TEST_CHECK(rel_l2(bf16_download(ye_dev), refe) <= 5e-3);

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
        const auto refg = matmul_ref(xg_f, m, k, dm.ref_vals, n);
        SEPPIA_TEST_CHECK(rel_l2(bf16_download(yg_dev), refg) <= 0.15);

        if (m == 65) {
            const auto bias_f = randn_bf16(rng, sz(n), 0.2);
            const auto res_f = randn_bf16(rng, sz(m, n), 0.3);
            DeviceArray<uint16_t> bias_dev(to_bf16(bias_f));
            DeviceArray<uint16_t> h_dev(to_bf16(res_f));
            lin.bias = reinterpret_cast<const Bf16*>(bias_dev.get());
            run_lin([&](nn::Ctx& c) { lin.forward(c, xgt, ygt); });
            std::vector<double> ref_b(sz(m, n));
            for (int r = 0; r < m; ++r) {
                for (int c = 0; c < n; ++c) {
                    ref_b[sz(r, n) + sz(c)] =
                        refg[sz(r, n) + sz(c)] + static_cast<double>(bias_f[sz(c)]);
                }
            }
            SEPPIA_TEST_CHECK(rel_l2(bf16_download(yg_dev), ref_b) <= 0.15);

            lin.bias = nullptr;
            const nn::Tensor<__nv_bfloat16> ht{reinterpret_cast<__nv_bfloat16*>(h_dev.get()), m, n};
            run_lin([&](nn::Ctx& c) { lin.add_to(c, xgt, ht); });
            std::vector<double> ref_r(sz(m, n));
            for (std::size_t i = 0; i < ref_r.size(); ++i) {
                ref_r[i] = refg[i] + static_cast<double>(res_f[i]);
            }
            SEPPIA_TEST_CHECK(rel_l2(bf16_download(h_dev), ref_r) <= 0.15);

            run_lin([&](nn::Ctx& c) {
                lin.forward_with_epilogue(
                    c, xgt, ygt,
                    kernels::dense::DenseEpilogue{.kind = EK::squared_relu_tanh,
                                                  .act_clamp = 6.0f});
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
            SEPPIA_TEST_CHECK(rel_l2(bf16_download(yg_dev), ref_s) <= 0.20);
        }
    }

    auto capture_once = [&](auto&& fn) {
        cuda::Graph g;
        g.capture(stream, fn);
        g.instantiate(stream);
        g.launch(stream);
        ctx.sync();
    };

    for (auto [m, n, k, cold_first] : std::array<std::tuple<int, int, int, bool>, 2>{
             {{80, 144, 288, true}, {64, 128, 256, false}}}) {
        const DenseMat dm = make_dense(rng, n, k, F::nvfp4, 0.2);
        const auto x_f = randn_bf16(rng, sz(m, k), 0.5);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        DeviceArray<uint8_t> x_fp4(sz(m, k / 2));
        DeviceArray<uint8_t> x_swz(kernels::dense::nvfp4_swizzled_scale_bytes(m, k));
        DeviceArray<uint8_t> w_swz(kernels::dense::nvfp4_swizzled_scale_bytes(n, k));
        DeviceArray<uint16_t> y_eager(sz(m, n));
        DeviceArray<uint16_t> y_graph(sz(m, n));
        kernels::dense::quantize_bf16_to_nvfp4_swz(x_dev.get(), m, k, 0.5f, x_fp4.get(),
                                                   x_swz.get(), stream);
        kernels::dense::swizzle_nvfp4_scales_128x4(static_cast<const uint8_t*>(dm.desc().scales), n,
                                                   k, w_swz.get(), stream);
        ctx.sync();

        auto launch = [&](uint16_t* dst) {
            SEPPIA_TEST_CHECK(kernels::blas::nvfp4_gemm(
                x_fp4.get(), x_swz.get(), k, dm.desc().data, w_swz.get(), k, dst, n, m, n, k,
                dm.global_scale * k_act_scale, d_ws.get(), d_ws.bytes(), stream));
        };
        if (cold_first) {
            capture_once([&] { launch(y_graph.get()); });
            launch(y_eager.get());
            ctx.sync();
        } else {
            launch(y_eager.get());
            ctx.sync();
            capture_once([&] { launch(y_graph.get()); });
        }
        const auto ve = y_eager.download();
        const auto vg = y_graph.download();
        SEPPIA_TEST_CHECK(std::memcmp(ve.data(), vg.data(), ve.size() * sizeof(uint16_t)) == 0);
    }

    {
        constexpr int k_threads = 8;
        const int m = 64;
        const int n = 128;
        const int k = 256;
        const DenseMat dm = make_dense(rng, n, k, F::nvfp4, 0.2);
        const auto x_f = randn_bf16(rng, sz(m, k), 0.5);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        DeviceArray<uint8_t> x_fp4(sz(m, k / 2));
        DeviceArray<uint8_t> x_swz(kernels::dense::nvfp4_swizzled_scale_bytes(m, k));
        DeviceArray<uint8_t> w_swz(kernels::dense::nvfp4_swizzled_scale_bytes(n, k));
        DeviceArray<uint16_t> y_ref_dev(sz(m, n));
        kernels::dense::quantize_bf16_to_nvfp4_swz(x_dev.get(), m, k, 0.5f, x_fp4.get(),
                                                   x_swz.get(), stream);
        kernels::dense::swizzle_nvfp4_scales_128x4(static_cast<const uint8_t*>(dm.desc().scales), n,
                                                   k, w_swz.get(), stream);
        SEPPIA_TEST_CHECK(kernels::blas::nvfp4_gemm(
            x_fp4.get(), x_swz.get(), k, dm.desc().data, w_swz.get(), k, y_ref_dev.get(), n, m, n,
            k, dm.global_scale * k_act_scale, d_ws.get(), d_ws.bytes(), stream));
        ctx.sync();
        const auto y_ref = y_ref_dev.download();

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
                            x_fp4.get(), x_swz.get(), k, dm.desc().data, w_swz.get(), k, ty.get(),
                            n, m, n, k, dm.global_scale * k_act_scale, tws.get(), tws.bytes(),
                            ts.get()));
                    }
                    cuda::sync_download(ts.get());
                    const auto got = ty.download();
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

        VramScope vram;
        for (int iter = 0; iter < 4; ++iter) {
            SEPPIA_TEST_CHECK(kernels::blas::nvfp4_gemm(
                x_fp4.get(), x_swz.get(), k, dm.desc().data, w_swz.get(), k, y_ref_dev.get(), n, m,
                n, k, dm.global_scale * k_act_scale, d_ws.get(), d_ws.bytes(), stream));
        }
        ctx.sync();
        vram.check_clean("blas_nvfp4_gemm_loop");
    }
    ledger.record_positive("M2", "blas_nvfp4_gemm", "sm120a_lt_graph_mt", "fp64_oracle", 16);
}

void test_blas_fp8_splitk_invariance(const GpuContext& ctx, MatrixLedger& ledger) {
    if (!ctx.facts.has_fp8) return;
    Rng rng(0x5E991A99ULL);
    const Stream stream = ctx.stream.get();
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
    y_dev.zero(stream);
    DeviceArray<uint8_t> ws_dev(kernels::blas::k_default_workspace_bytes);

    std::vector<uint16_t> ref_row0;
    int checks = 0;
    for (int m : k_ms) {
        const bool ok = kernels::blas::fp8_gemm(
            x_dev.get(), k_k, w_dev.get(), k_k, y_dev.get(), k_n, false, m, k_n, k_k, false,
            ws_dev.get(), ws_dev.bytes(), stream, ctx.paths.prefill_gemm, ctx.facts.sms);
        SEPPIA_TEST_CHECK(ok);
        ctx.sync();
        const auto all_y = y_dev.download();
        std::vector<uint16_t> row0(all_y.begin(), all_y.begin() + k_n);
        ++checks;
        if (ref_row0.empty()) {
            ref_row0 = std::move(row0);
            continue;
        }
        int bit_diffs = 0;
        for (int i = 0; i < k_n; ++i) {
            if (row0[sz(i)] != ref_row0[sz(i)]) ++bit_diffs;
        }
        if (ctx.facts.cc() == 89) SEPPIA_TEST_EQ(bit_diffs, 0);
        ++checks;
    }
    ledger.record_positive("M2", "blas_fp8_gemm", "splitk_invariance_272x8192", "zero_ulp", checks);
    std::printf("PASS blas::fp8_gemm splitk invariance (272x8192, cc=%d)\n", ctx.facts.cc());
}

void test_uncalibrated_nvfp4_fp64_oracle_and_m_invariance(const GpuContext& ctx,
                                                          weights::Q8WorkspaceView q8_ws,
                                                          MatrixLedger& ledger) {
    using F = weights::QuantFormat;
    Rng rng(0x73F40009ULL);
    constexpr std::array<int, 8> k_ms = {1, 2, 4, 8, 16, 32, 64, 128};
    constexpr std::array<std::pair<int, int>, 2> k_shapes = {{{256, 256}, {512, 512}}};
    const std::array<std::pair<const char*, weights::ActConfig>, 2> k_modes = {{
        {"a16_forced", {weights::ActMode::a16, weights::ActMode::a16, 0.0f}},
        {"auto_uncalibrated", {weights::ActMode::auto_pick, weights::ActMode::auto_pick, 0.0f}},
    }};

    int checks = 0;
    for (const auto& [rows, cols] : k_shapes) {
        const DenseMat dm = make_dense(rng, rows, cols, F::nvfp4, 0.25);
        const auto x_full_f = randn_bf16(rng, sz(k_ms.back(), cols), 0.5);

        for (const auto& [mode_name, act_cfg] : k_modes) {
            weights::Dense w = dm.desc();
            w.act = act_cfg;
            w.swizzled_scales = nullptr;

            std::vector<double> row0_m1;
            for (const int m : k_ms) {
                std::vector<float> x_sub_f(x_full_f.begin(),
                                           x_full_f.begin() + static_cast<std::ptrdiff_t>(sz(m, cols)));
                std::vector<uint16_t> out_bits;
                run_dense_linear_checked(ctx, w, x_sub_f, m, out_bits, q8_ws, false);

                std::vector<float> y_f(out_bits.size());
                for (std::size_t i = 0; i < out_bits.size(); ++i) {
                    y_f[i] = bf16_to_f32(out_bits[i]);
                    SEPPIA_TEST_CHECK(std::isfinite(y_f[i]));
                }

                const auto ref_f64 = matmul_ref(x_sub_f, m, cols, dm.ref_vals, rows);
                const nn::LinearPath path =
                    nn::pick_linear_path({w, m, ctx.facts, ctx.paths});
                const double err = rel_l2(y_f, ref_f64);
                const double bar =
                    (path == nn::LinearPath::fp8_dequant) ? 4.5e-2
                                                          : linear_path_exact_bar(path, F::nvfp4);
                if (!(err <= bar)) {
                    std::fprintf(stderr,
                                 "FAIL nvfp4 oracle mode=%s [%d,%d] m=%d path=%d err=%.6e bar=%.4g\n",
                                 mode_name, rows, cols, m, static_cast<int>(path), err, bar);
                }
                SEPPIA_TEST_CHECK(err <= bar);
                ++checks;

                std::vector<double> row0(static_cast<std::size_t>(rows));
                for (int r = 0; r < rows; ++r) row0[sz(r)] = static_cast<double>(y_f[sz(r)]);
                if (m == 1) {
                    row0_m1 = std::move(row0);
                } else {
                    std::vector<float> row0_f(static_cast<std::size_t>(rows));
                    for (int r = 0; r < rows; ++r) row0_f[sz(r)] = y_f[sz(r)];
                    const double inv_err = rel_l2(row0_f, row0_m1);
                    const double inv_bar =
                        (path == nn::LinearPath::mx_mma || path == nn::LinearPath::bf16_dequant)
                            ? 5e-3
                            : bar;
                    SEPPIA_TEST_CHECK(inv_err <= inv_bar);
                    ++checks;
                }
            }
            (void)mode_name;
        }
    }
    ledger.record_positive("M2", "nvfp4_uncalibrated", "fp64_oracle_and_m_invariance",
                           "fp64_oracle", checks);
    std::printf("PASS nvfp4 uncalibrated FP64 oracle + M-invariance (M=1..128, checks=%d)\n",
                checks);
}

}  // namespace

int main() {
    return run_gpu("quant_kernel_contract", [] {
        GpuContext ctx;
        TestQ8Workspace q8_ws(ctx.stream.get());
        kernels::blas::prewarm(0, ctx.stream.get());
        ctx.sync();
        MatrixLedger ledger("quant_kernel_contract");

        test_dense_matrix(ctx, q8_ws.view(), ledger);
        test_expert_matrix(ctx, q8_ws.view(), ledger);
        test_kv_all12_matrix(ctx, ledger);
        test_long_ctx_numerics_oracle(ctx, ledger);
        test_non_monotonic_scratch_sweep(ctx, q8_ws.view(), ledger);
        test_nvfp4_quant_swiglu_and_swizzle_oracle(ctx, ledger);
        test_blas_nvfp4_gemm_and_linear_lt(ctx, q8_ws.view(), ledger);
        test_blas_fp8_splitk_invariance(ctx, ledger);
        test_uncalibrated_nvfp4_fp64_oracle_and_m_invariance(ctx, q8_ws.view(), ledger);
        ctx.sync();

        VramScope vram;
        test_long_ctx_numerics_oracle(ctx, ledger);
        ctx.sync();
        vram.check_clean("quant_kernel_contract");
    });
}
