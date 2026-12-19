#include "core/arena.h"
#include "core/checkpoint.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "gguf_writer.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/moe.h"
#include "l0_quant_helpers.h"
#include "models/common/nvfp4_reorder.h"
#include "nn/linear.h"
#include "nn/moe.h"
#include "seppia/weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace kdense = seppia::kernels::dense;
namespace kmoe = seppia::kernels::moe;

struct MxDense {
    int rows = 0;
    int cols = 0;
    weights::DenseFormat fmt = weights::DenseFormat::mxfp8;
    float global_scale = 1.0f;
    std::vector<double> ref_vals;
    std::optional<DeviceArray<uint8_t>> data;
    std::optional<DeviceArray<uint8_t>> scales;

    weights::Dense desc() const noexcept {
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

MxDense make_mx_dense(Rng& rng, int rows, int cols, weights::DenseFormat fmt) {
    MxDense h{};
    h.rows = rows;
    h.cols = cols;
    h.fmt = fmt;
    h.ref_vals.resize(sz(rows, cols));
    if (fmt == weights::DenseFormat::mxfp8) {
        const int sc_cols = (cols + 31) / 32;
        std::vector<uint8_t> codes(sz(rows, cols));
        std::vector<uint8_t> sc(sz(rows, sc_cols));
        for (uint8_t& s : sc) s = static_cast<uint8_t>(124 + (rng.next() % 5));
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const uint8_t code = f32_to_e4m3(static_cast<float>(rng.normal() * 1.2));
                codes[sz(r, cols) + sz(c)] = code;
                const float s = ue8m0_to_f32(sc[sz(r, sc_cols) + sz(c >> 5)]);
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
                const uint8_t code = f32_to_e4m3(static_cast<float>(rng.normal() * 1.2));
                codes[sz(r, cols) + sz(c)] = code;
                h.ref_vals[sz(r, cols) + sz(c)] =
                    static_cast<double>(fp8_e4m3_to_f32(code)) *
                    static_cast<double>(sc[sz(r >> 7, sc_cols) + sz(c >> 7)]);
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
                const uint8_t sb_byte =
                    f32_to_e4m3(static_cast<float>(rng.uniform(0.25, 2.0))) & 0x7Fu;
                sc[sz(r, sc_cols) + sz(sb)] = sb_byte;
                const double s = static_cast<double>(fp8_e4m3_to_f32(sb_byte)) *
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

float decode_mcg_state(uint32_t s) noexcept {
    const uint32_t x = ((s * weights::k_exl3_mcg_mult) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const float lo = f16_to_f32(static_cast<uint16_t>(x & 0xFFFFu));
    const float hi = f16_to_f32(static_cast<uint16_t>(x >> 16));
    return f16_to_f32(f32_to_f16(lo + hi));
}

void fwht128_f64(double* x) noexcept {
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

std::vector<double> reconstruct_exl3_ref(const std::vector<uint32_t>& trellis,
                                         const std::vector<uint16_t>& suh,
                                         const std::vector<uint16_t>& svh, int rows, int cols,
                                         int bits) {
    const int kt = cols / 16;
    const int nt = rows / 16;
    const int tw = 8 * bits;
    const int total_bits = 256 * bits;
    std::vector<double> w_kn(sz(cols, rows), 0.0);
    for (int k = 0; k < kt; ++k) {
        for (int n = 0; n < nt; ++n) {
            const uint32_t* tile = trellis.data() + (sz(k, nt) + sz(n)) * sz(tw);
            auto get_bit = [&](int pos) -> uint32_t {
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
                    for (int b = 0; b < 16; ++b) st = (st << 1) | get_bit(end - 15 + b);
                    const int r = r_lo + (j & 1) + 8 * ((j >> 1) & 1);
                    const int c = c0 + 8 * (j >> 2);
                    w_kn[sz(k * 16 + r, rows) + sz(n * 16 + c)] =
                        static_cast<double>(decode_mcg_state(st));
                }
            }
        }
    }
    for (int r = 0; r < cols; ++r) {
        for (int n0 = 0; n0 < rows; n0 += 128) {
            double* row = w_kn.data() + sz(r, rows) + sz(n0);
            fwht128_f64(row);
            for (int j = 0; j < 128; ++j) row[j] *= static_cast<double>(f16_to_f32(svh[n0 + j]));
        }
    }
    std::vector<double> col_tmp(128);
    std::vector<double> w_nk(sz(rows, cols), 0.0);
    for (int c = 0; c < rows; ++c) {
        for (int k0 = 0; k0 < cols; k0 += 128) {
            for (int j = 0; j < 128; ++j) col_tmp[j] = w_kn[sz(k0 + j, rows) + sz(c)];
            fwht128_f64(col_tmp.data());
            for (int j = 0; j < 128; ++j) {
                w_nk[sz(c, cols) + sz(k0 + j)] =
                    col_tmp[j] * static_cast<double>(f16_to_f32(suh[k0 + j]));
            }
        }
    }
    return w_nk;
}

std::vector<double> matmul_ref(const std::vector<float>& x, int m, int k,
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

void run_linear_parity(const GpuContext& gpu, Rng& rng, const char* tag, const weights::Dense& w,
                       const std::vector<double>& ref_w, double max_rel) {
    nn::Linear lin{};
    lin.w = w;
    lin.facts = &gpu.facts;
    lin.paths = &gpu.paths;
    lin.blas_workspace_bytes = std::size_t{4} << 20;

    for (int m : {1, 4, 16}) {
        const auto x_f = randn_bf16(rng, sz(m, w.cols), 0.5);
        DeviceArray<uint16_t> d_x(to_bf16(x_f));
        DeviceArray<uint16_t> d_y(sz(m, w.rows));

        nn::Ctx mc = nn::Ctx::measure();
        lin.forward(mc, {nullptr, m, w.cols}, {nullptr, m, w.rows});
        cuda::Arena arena(std::max<std::size_t>(mc.total_bytes(), 4096u));
        nn::Ctx c = nn::Ctx::over(arena.at(0), arena.capacity_bytes(), gpu.stream.get());
        lin.forward(c, {reinterpret_cast<const __nv_bfloat16*>(d_x.get()), m, w.cols},
                    {reinterpret_cast<__nv_bfloat16*>(d_y.get()), m, w.rows});
        gpu.sync();

        const auto got = bf16_download(d_y);
        const auto ref = matmul_ref(x_f, m, w.cols, ref_w, w.rows);
        const double l2 = rel_l2(got, ref);
        const double cos = cosine(got, ref);
        std::printf("  linear %-12s m=%2d: rel_l2=%.5f cos=%.6f\n", tag, m, l2, cos);
        SEPPIA_TEST_CHECK(std::isfinite(l2) && l2 <= max_rel && cos >= 0.999);
    }
}

void test_all11_linear_and_slice_rows(const GpuContext& gpu, Rng& rng) {
    constexpr int k_rows = 128;
    constexpr int k_cols = 256;
    using F = weights::DenseFormat;

    auto check_slice = [&](const char* tag, const weights::Dense& w,
                           const std::vector<double>& ref_w, int r0, int nr, double max_rel) {
        const auto sl_opt = weights::slice_rows(w, r0, nr);
        SEPPIA_TEST_CHECK(sl_opt.has_value());
        std::vector<double> sub_ref(ref_w.begin() + static_cast<std::ptrdiff_t>(sz(r0, w.cols)),
                                    ref_w.begin() + static_cast<std::ptrdiff_t>(sz(r0 + nr, w.cols)));
        run_linear_parity(gpu, rng, tag, *sl_opt, sub_ref, max_rel);
    };

    for (F fmt : {F::bf16, F::fp8, F::mxfp4, F::q4_k, F::q5_k, F::q6_k, F::iq4_xs}) {
        const DenseMat dm = make_dense(rng, k_rows, k_cols, fmt, 0.25);
        const std::string nm(weights::name_of(fmt));
        run_linear_parity(gpu, rng, nm.c_str(), dm.desc(), dm.ref_vals, 2.5e-2);
        check_slice(("slice_" + nm).c_str(), dm.desc(), dm.ref_vals, 16, 64, 2.5e-2);
    }

    {
        const DenseMat q8 = make_q8_split_dense(rng, k_rows, k_cols, 0.25);
        run_linear_parity(gpu, rng, "q8_0_split", q8.desc(), q8.ref_vals, 2.5e-2);
        check_slice("slice_q8_0", q8.desc(), q8.ref_vals, 16, 64, 2.5e-2);
    }

    for (F fmt : {F::fp8_block, F::mxfp8, F::nvfp4}) {
        const MxDense mx = make_mx_dense(rng, k_rows, k_cols, fmt);
        const std::string nm(weights::name_of(fmt));
        run_linear_parity(gpu, rng, nm.c_str(), mx.desc(), mx.ref_vals, 3.0e-2);
        if (fmt != F::fp8_block) {
            check_slice(("slice_" + nm).c_str(), mx.desc(), mx.ref_vals, 16, 64, 3.0e-2);
        }
    }

    {
        LockGen gen(0xE13A1111ULL);
        constexpr int k_erows = 256;
        constexpr int k_ecols = 256;
        constexpr int k_bits = 4;
        const std::size_t words = sz(k_ecols / 16, k_erows / 16) * sz(8 * k_bits);
        std::vector<uint32_t> h_tr(words);
        for (uint32_t& w : h_tr) w = static_cast<uint32_t>(gen.next());
        std::vector<uint16_t> h_suh(k_ecols), h_svh(k_erows);
        for (auto& s : h_suh) s = f32_to_f16(((gen.next() & 1u) ? 0.2f : -0.2f));
        for (auto& s : h_svh) s = f32_to_f16(((gen.next() & 1u) ? 0.2f : -0.2f));
        const auto ref_w = reconstruct_exl3_ref(h_tr, h_suh, h_svh, k_erows, k_ecols, k_bits);

        DeviceArray<uint32_t> d_tr(h_tr), d_strip(words);
        DeviceArray<uint16_t> d_suh(h_suh), d_svh(h_svh);
        kdense::exl3_repack_strips(d_tr.get(), d_strip.get(), k_erows, k_ecols, k_bits,
                                   gpu.stream.get());
        weights::Dense w_exl3{d_strip.get(), d_suh.get(), d_svh.get(), nullptr, k_erows, k_ecols,
                              128, F::exl3, static_cast<uint8_t>(k_bits),
                              static_cast<uint8_t>(weights::Exl3Codebook::mcg),
                              weights::k_exl3_flag_strips};
        run_linear_parity(gpu, rng, "exl3_4b", w_exl3, ref_w, 2.5e-2);
    }
}

struct SynthExpertBank {
    int experts = 0;
    int rows = 0;
    int cols = 0;
    weights::ExpertFormat fmt = weights::ExpertFormat::bf16;
    std::vector<double> ref_vals;
    std::optional<DeviceArray<uint8_t>> codes, scales;
    std::optional<DeviceArray<float>> factor;
};

SynthExpertBank make_expert_bank(Rng& rng, int experts, int rows, int cols,
                                 weights::ExpertFormat fmt, double sd) {
    using F = weights::ExpertFormat;
    SynthExpertBank b{};
    b.experts = experts;
    b.rows = rows;
    b.cols = cols;
    b.fmt = fmt;
    const std::size_t n = sz(experts, rows, cols);
    b.ref_vals.resize(n);

    if (fmt == F::bf16) {
        const auto vals = randn_bf16(rng, n, sd);
        for (std::size_t i = 0; i < n; ++i) b.ref_vals[i] = static_cast<double>(vals[i]);
        b.codes.emplace(as_bytes_vec(to_bf16(vals)));
    } else if (fmt == F::fp8) {
        std::vector<uint8_t> codes(n);
        std::vector<float> row_sc(sz(experts, rows));
        for (int e = 0; e < experts; ++e) {
            for (int r = 0; r < rows; ++r) {
                const float sc = static_cast<float>(sd / 64.0 * rng.uniform(0.5, 1.5));
                row_sc[sz(e, rows) + sz(r)] = sc;
                for (int c = 0; c < cols; ++c) {
                    const uint8_t q = f32_to_e4m3(static_cast<float>(rng.normal() * 64.0));
                    const std::size_t idx = (sz(e, rows) + sz(r)) * sz(cols) + sz(c);
                    codes[idx] = q;
                    b.ref_vals[idx] = static_cast<double>(fp8_e4m3_to_f32(q)) * static_cast<double>(sc);
                }
            }
        }
        b.codes.emplace(codes);
        b.scales.emplace(as_bytes_vec(row_sc));
    } else if (fmt == F::mxfp8) {
        std::vector<uint8_t> codes(n), sc(n / 32);
        for (uint8_t& s : sc) s = static_cast<uint8_t>(120 + (rng.next() % 5));
        for (std::size_t i = 0; i < n; ++i) {
            const uint8_t q = f32_to_e4m3(static_cast<float>(rng.normal() * 1.2));
            codes[i] = q;
            b.ref_vals[i] = static_cast<double>(fp8_e4m3_to_f32(q)) *
                            static_cast<double>(ue8m0_to_f32(sc[i / 32]));
        }
        b.codes.emplace(codes);
        b.scales.emplace(sc);
    } else if (fmt == F::nvfp4) {
        std::vector<uint8_t> codes(n / 2), sc(n / 16);
        std::vector<float> factor(sz(experts), 0.25f);
        for (uint8_t& c : codes) c = static_cast<uint8_t>(rng.next());
        for (uint8_t& s : sc) s = f32_to_e4m3(static_cast<float>(rng.uniform(0.5, 4.0))) & 0x7Fu;
        std::vector<float> tmp(sz(cols));
        for (int e = 0; e < experts; ++e) {
            for (int r = 0; r < rows; ++r) {
                const std::size_t ri = sz(e, rows) + sz(r);
                model::dequant_nvfp4_native_row_f32(&codes[ri * sz(cols / 2)],
                                                    &sc[ri * sz(cols / 16)], cols, tmp.data(),
                                                    factor[sz(e)]);
                for (int c = 0; c < cols; ++c) b.ref_vals[ri * sz(cols) + sz(c)] = tmp[sz(c)];
            }
        }
        b.codes.emplace(codes);
        b.scales.emplace(sc);
        b.factor.emplace(factor);
    } else {
        const weights::Storage st = gguf_storage_of(fmt);
        const std::size_t rb = weights::storage_bytes(st, sz(cols)).value();
        std::vector<uint8_t> raw(sz(experts, rows) * rb, 0u);
        std::vector<float> tmp(sz(cols));
        for (int e = 0; e < experts; ++e) {
            for (int r = 0; r < rows; ++r) {
                const std::size_t ri = sz(e, rows) + sz(r);
                uint8_t* rp = raw.data() + ri * rb;
                fill_gguf_row(rng, st, rp, cols, sd, GgufProfile::moe);
                model::dequant_row_f32(st, rp, cols, tmp.data());
                for (int c = 0; c < cols; ++c) b.ref_vals[ri * sz(cols) + sz(c)] = tmp[sz(c)];
            }
        }
        b.codes.emplace(raw);
    }
    return b;
}

void test_moe_all_quant_formats(const GpuContext& gpu, Rng& rng) {
    constexpr int k_h = 256;
    constexpr int k_i = 256;
    constexpr int k_e = 8;
    constexpr int k_topk = 2;
    constexpr int k_m = 4;

    using EF = weights::ExpertFormat;
    const std::array<EF, 10> fmts = {
        EF::bf16, EF::fp8, EF::mxfp8, EF::nvfp4, EF::mxfp4,
        EF::q8_0, EF::q4_k, EF::q5_k, EF::q6_k, EF::iq4_xs,
    };

    const auto x_f = randn_bf16(rng, sz(k_m, k_h), 0.5);
    DeviceArray<uint16_t> d_x(to_bf16(x_f));
    std::vector<int32_t> idx_h(sz(k_m, k_topk));
    std::vector<float> wts_h(sz(k_m, k_topk));
    for (int mi = 0; mi < k_m; ++mi) {
        idx_h[sz(mi, k_topk) + 0] = (mi * 2) % k_e;
        idx_h[sz(mi, k_topk) + 1] = (mi * 2 + 3) % k_e;
        wts_h[sz(mi, k_topk) + 0] = 0.65f;
        wts_h[sz(mi, k_topk) + 1] = 0.35f;
    }
    DeviceArray<int32_t> d_idx(idx_h);
    DeviceArray<float> d_wts(wts_h);

    for (EF fmt : fmts) {
        const SynthExpertBank w1 = make_expert_bank(rng, k_e, 2 * k_i, k_h, fmt, 0.25);
        const SynthExpertBank w2 = make_expert_bank(rng, k_e, k_h, k_i, fmt, 0.25);

        weights::Expert ew{};
        ew.w13 = w1.codes->get();
        ew.w13_scale = w1.scales ? w1.scales->get() : nullptr;
        ew.w13_factor = w1.factor ? w1.factor->get() : nullptr;
        ew.w2 = w2.codes->get();
        ew.w2_scale = w2.scales ? w2.scales->get() : nullptr;
        ew.w2_factor = w2.factor ? w2.factor->get() : nullptr;
        ew.w13_format = fmt;
        ew.w2_format = fmt;
        ew.gate_up = weights::GateUpLayout::split;

        nn::MoE moe{};
        moe.experts = ew;
        moe.facts = &gpu.facts;
        moe.paths = &gpu.paths;
        moe.shape = kmoe::Shape{
            .hidden = k_h,
            .inter = k_i,
            .experts = k_e,
            .top_k = k_topk,
            .softcap_act = false,
            .swiglu_limit = 0.0f,
        };

        const kmoe::WorkspaceBytes wb = moe.workspace_bytes(k_m, k_m);
        DeviceArray<uint8_t> d_ws(std::max<std::size_t>(wb.scratch_bytes, 256u));
        DeviceArray<uint32_t> d_cnt(std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64u));
        DeviceArray<float> d_out(sz(k_m, k_h));

        kmoe::Workspace ws{d_ws.get(), d_ws.bytes(), d_cnt.get(), d_cnt.bytes()};
        nn::Ctx mc = nn::Ctx::measure();
        moe.decode(mc, {nullptr, k_m, k_h}, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                   nullptr, ws);
        cuda::Arena arena(std::max<std::size_t>(mc.total_bytes(), 4096u));
        nn::Ctx c = nn::Ctx::over(arena.at(0), arena.capacity_bytes(), gpu.stream.get());
        moe.decode(c, {reinterpret_cast<const __nv_bfloat16*>(d_x.get()), k_m, k_h}, d_idx.get(),
                   d_wts.get(), nullptr, nullptr, d_out.get(), nullptr, nullptr, ws);
        gpu.sync();

        std::vector<double> ref(sz(k_m, k_h), 0.0);
        for (int mi = 0; mi < k_m; ++mi) {
            for (int k = 0; k < k_topk; ++k) {
                const int e = idx_h[sz(mi, k_topk) + sz(k)];
                const double wt = static_cast<double>(wts_h[sz(mi, k_topk) + sz(k)]);
                std::vector<double> hid(k_i, 0.0);
                for (int r = 0; r < k_i; ++r) {
                    double g = 0.0;
                    double u = 0.0;
                    for (int c_i = 0; c_i < k_h; ++c_i) {
                        const double xv = static_cast<double>(x_f[sz(mi, k_h) + sz(c_i)]);
                        g += xv * w1.ref_vals[(sz(e, 2 * k_i) + sz(r)) * sz(k_h) + sz(c_i)];
                        u += xv * w1.ref_vals[(sz(e, 2 * k_i) + sz(k_i + r)) * sz(k_h) + sz(c_i)];
                    }
                    hid[sz(r)] = silu_f64(rbf(g)) * rbf(u);
                }
                for (int r = 0; r < k_h; ++r) {
                    double s = 0.0;
                    for (int c_i = 0; c_i < k_i; ++c_i) {
                        s += hid[sz(c_i)] * w2.ref_vals[(sz(e, k_h) + sz(r)) * sz(k_i) + sz(c_i)];
                    }
                    ref[sz(mi, k_h) + sz(r)] += wt * s;
                }
            }
        }
        const auto got = d_out.download();
        const double l2 = rel_l2(got, ref);
        const double cos = cosine(got, ref);
        std::printf("  moe    %-12s m=%2d: rel_l2=%.5f cos=%.6f\n",
                    std::string(weights::name_of(fmt)).c_str(), k_m, l2, cos);
        SEPPIA_TEST_CHECK(std::isfinite(l2) && l2 <= 3.5e-2 && cos >= 0.999);
    }
}

void test_synthetic_checkpoint_loaders(const GpuContext& gpu, Rng& rng) {
    test::TempDir tmp("seppia_quant_loaders");
    constexpr int k_rows = 64;
    constexpr int k_cols = 256;

    {
        const DenseMat q4k = make_dense(rng, k_rows, k_cols, weights::DenseFormat::q4_k, 0.25);
        const DenseMat iq4 = make_dense(rng, k_rows, k_cols, weights::DenseFormat::iq4_xs, 0.25);
        const DenseMat mxf = make_dense(rng, k_rows, k_cols, weights::DenseFormat::mxfp4, 0.25);
        const auto gguf_path = tmp.path() / "synth.gguf";
        test::GgufWriter w;
        w.header(3, 1);
        w.kv_str("general.architecture", "qwen35moe");
        const std::array<uint64_t, 2> ne = {static_cast<uint64_t>(k_cols),
                                            static_cast<uint64_t>(k_rows)};
        w.add_tensor("blk.0.attn_q.weight", ne, 12u,
                     std::as_bytes(std::span<const uint8_t>(q4k.raw_host)));
        w.add_tensor("blk.0.attn_k.weight", ne, 23u,
                     std::as_bytes(std::span<const uint8_t>(iq4.raw_host)));
        w.add_tensor("blk.0.attn_v.weight", ne, 39u,
                     std::as_bytes(std::span<const uint8_t>(mxf.raw_host)));
        w.emit_tensors();
        w.write_to(gguf_path);

        checkpoint::Bundle bundle(gguf_path);
        SEPPIA_TEST_EQ(bundle.container(), weights::Container::gguf);
        for (const auto& [name, fmt, ref] :
             std::array<std::tuple<const char*, weights::DenseFormat, const std::vector<double>*>, 3>{
                 {{"blk.0.attn_q.weight", weights::DenseFormat::q4_k, &q4k.ref_vals},
                  {"blk.0.attn_k.weight", weights::DenseFormat::iq4_xs, &iq4.ref_vals},
                  {"blk.0.attn_v.weight", weights::DenseFormat::mxfp4, &mxf.ref_vals}}}) {
            const auto bytes = bundle.read_bytes(name);
            DeviceArray<uint8_t> d_w(bytes.size());
            CUDA_CHECK(cudaMemcpy(d_w.get(), bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
            weights::Dense wd{d_w.get(), nullptr, nullptr, nullptr, k_rows, k_cols, 0, fmt};
            run_linear_parity(gpu, rng, name, wd, *ref, 2.5e-2);
        }
    }

    {
        const auto bf_vals = randn_bf16(rng, sz(k_rows, k_cols), 0.25);
        const auto bf_bits = to_bf16(bf_vals);
        std::vector<double> bf_ref(bf_vals.begin(), bf_vals.end());
        const auto st_path = tmp.path() / "model.safetensors";
        const std::array<safetensors::WriteTensor, 1> tensors = {{
            {"model.layers.0.self_attn.q_proj.weight", weights::Storage::bf16, {k_rows, k_cols},
             std::as_bytes(std::span<const uint16_t>(bf_bits))},
        }};
        safetensors::write_file(st_path, tensors);

        checkpoint::Bundle bundle(st_path);
        SEPPIA_TEST_EQ(bundle.container(), weights::Container::safetensors);
        const auto bytes = bundle.read_bytes("model.layers.0.self_attn.q_proj.weight");
        DeviceArray<uint8_t> d_w(bytes.size());
        CUDA_CHECK(cudaMemcpy(d_w.get(), bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
        weights::Dense wd{d_w.get(), nullptr, nullptr, nullptr, k_rows, k_cols, 0,
                          weights::DenseFormat::bf16};
        run_linear_parity(gpu, rng, "st_bf16", wd, bf_ref, 1.5e-2);
    }
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("quant_all_loaders", [] {
        GpuContext gpu;
        Rng rng(0x5155414E54313154ULL);
        perf::state().reset();
        test_all11_linear_and_slice_rows(gpu, rng);
        test_moe_all_quant_formats(gpu, rng);
        test_synthetic_checkpoint_loaders(gpu, rng);
        gpu.sync();

        VramScope vram;
        test_all11_linear_and_slice_rows(gpu, rng);
        test_moe_all_quant_formats(gpu, rng);
        test_synthetic_checkpoint_loaders(gpu, rng);
        gpu.sync();
        vram.check_clean("quant_all_loaders");
    });
}
