#include "cuda/arena.h"
#include "weights/io/checkpoint.h"
#include "cuda/heap.h"
#include "cuda/buffer.h"
#include "core/perf.h"
#include "weights/io/safetensors.h"
#include "cuda/uploader.h"
#include "gguf_writer.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/moe.h"
#include "l0_q8.h"
#include "l0_harness.h"
#include "weights/bundle.h"
#include "models/common/loader.h"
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

void run_linear_parity(const GpuContext& gpu, weights::Q8WorkspaceView q8_ws, Rng& rng,
                       const char* tag, const weights::Dense& w, const std::vector<double>& ref_w,
                       double max_rel) {
    nn::Linear lin{};
    lin.w = w;
    lin.facts = &gpu.facts;
    lin.paths = &gpu.paths;
    lin.blas_workspace_bytes = std::size_t{4} << 20;
    lin.prefer_a16_decode = true;

    for (int m : {1, 4, 16}) {
        const bool nvfp4_w4a4 =
            gpu.facts.has_block_scaled_mma && w.format == weights::QuantFormat::nvfp4 && m >= 16;
        const auto run_one = [&](const std::vector<float>& x_f, const char* subtag, double tol_l2,
                                 double tol_cos) {
            DeviceArray<uint16_t> d_x(to_bf16(x_f));
            DeviceArray<uint16_t> d_y(sz(m, w.rows));

            nn::Ctx mc = nn::Ctx::measure();
            lin.forward(mc, {nullptr, m, w.cols}, {nullptr, m, w.rows});
            cuda::Arena arena(std::max<std::size_t>(mc.total_bytes(), 4096u));
            nn::Ctx c = nn::Ctx::over(arena.at(0), arena.capacity_bytes(), gpu.stream.get(), {},
                                      q8_ws);
            lin.forward(c, {reinterpret_cast<const __nv_bfloat16*>(d_x.get()), m, w.cols},
                        {reinterpret_cast<__nv_bfloat16*>(d_y.get()), m, w.rows});
            gpu.sync();

            const auto got = bf16_download(d_y);
            const auto ref = matmul_ref(x_f, m, w.cols, ref_w, w.rows);
            const double l2 = rel_l2(got, ref);
            const double cos = cosine(got, ref);
            std::printf("  linear %-12s m=%2d%s: rel_l2=%.5f cos=%.6f\n", tag, m, subtag, l2, cos);
            SEPPIA_TEST_CHECK(std::isfinite(l2) && l2 <= tol_l2 && cos >= tol_cos);
        };

        const auto x_f = randn_bf16(rng, sz(m, w.cols), 0.5);
        run_one(x_f, "", nvfp4_w4a4 ? 0.13 : max_rel, nvfp4_w4a4 ? 0.990 : 0.999);

        if (nvfp4_w4a4) {
            constexpr float k_e2m1_vals[15] = {-6.0f, -4.0f, -3.0f, -2.0f, -1.5f, -1.0f, -0.5f,
                                               0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,
                                               6.0f};
            std::vector<float> x_exact(sz(m, w.cols));
            for (int r = 0; r < m; ++r) {
                for (int c = 0; c < w.cols; ++c) {
                    const std::size_t idx = sz(r, w.cols) + sz(c);
                    x_exact[idx] = ((c % 16) == 0) ? 6.0f : k_e2m1_vals[rng.next() % 15u];
                }
            }
            run_one(x_exact, " [exact-e2m1]", 5.0e-3, 0.9999);
        }
    }
}

void test_all11_linear_and_slice_rows(const GpuContext& gpu, weights::Q8WorkspaceView q8_ws,
                                      Rng& rng) {
    constexpr int k_rows = 128;
    constexpr int k_cols = 256;
    using F = weights::QuantFormat;

    auto check_slice = [&](const char* tag, const weights::Dense& w,
                           const std::vector<double>& ref_w, int r0, int nr, double max_rel) {
        const auto sl_opt = weights::slice_rows(w, r0, nr);
        SEPPIA_TEST_CHECK(sl_opt.has_value());
        std::vector<double> sub_ref(ref_w.begin() + static_cast<std::ptrdiff_t>(sz(r0, w.cols)),
                                    ref_w.begin() + static_cast<std::ptrdiff_t>(sz(r0 + nr, w.cols)));
        run_linear_parity(gpu, q8_ws, rng, tag, *sl_opt, sub_ref, max_rel);
    };

    for (F fmt : {F::bf16, F::fp8, F::fp8_block, F::mxfp8, F::nvfp4, F::mxfp4, F::q4_k, F::q5_k,
                  F::q6_k, F::iq4_xs}) {
        const DenseMat dm = make_dense(rng, k_rows, k_cols, fmt, 0.25);
        const std::string nm(weights::name_of(fmt));
        const double max_rel =
            (fmt == F::fp8_block || fmt == F::mxfp8 || fmt == F::nvfp4) ? 3.0e-2 : 2.5e-2;
        run_linear_parity(gpu, q8_ws, rng, nm.c_str(), dm.desc(), dm.ref_vals, max_rel);
        if (fmt != F::fp8_block) {
            check_slice(("slice_" + nm).c_str(), dm.desc(), dm.ref_vals, 16, 64, max_rel);
        }
    }

    {
        const DenseMat q8 = make_q8_split_dense(rng, k_rows, k_cols, 0.25);
        run_linear_parity(gpu, q8_ws, rng, "q8_0_split", q8.desc(), q8.ref_vals, 2.5e-2);
        check_slice("slice_q8_0", q8.desc(), q8.ref_vals, 16, 64, 2.5e-2);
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
        run_linear_parity(gpu, q8_ws, rng, "exl3_4b", w_exl3, ref_w, 2.5e-2);
    }
}

struct SynthExpertBank {
    int experts = 0;
    int rows = 0;
    int cols = 0;
    weights::QuantFormat fmt = weights::QuantFormat::bf16;
    std::vector<double> ref_vals;
    std::optional<DeviceArray<uint8_t>> codes, scales;
    std::optional<DeviceArray<float>> factor;
};

SynthExpertBank make_expert_bank(Rng& rng, int experts, int rows, int cols,
                                 weights::QuantFormat fmt, double sd) {
    using F = weights::QuantFormat;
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
                weights::dequant_nvfp4_native_row_f32(&codes[ri * sz(cols / 2)],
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
                weights::dequant_row_f32(st, rp, cols, tmp.data());
                for (int c = 0; c < cols; ++c) b.ref_vals[ri * sz(cols) + sz(c)] = tmp[sz(c)];
            }
        }
        b.codes.emplace(raw);
    }
    return b;
}

void test_moe_all_quant_formats(const GpuContext& gpu, weights::Q8WorkspaceView q8_ws, Rng& rng) {
    constexpr int k_h = 256;
    constexpr int k_i = 256;
    constexpr int k_e = 8;
    constexpr int k_topk = 2;
    constexpr int k_m = 4;

    using EF = weights::QuantFormat;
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
        auto d_cnt = DeviceArray<uint32_t>::zeroed(
            std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64u));
        DeviceArray<float> d_out(sz(k_m, k_h));

        kmoe::Workspace ws{d_ws.get(), d_ws.bytes(), d_cnt.get(), d_cnt.bytes()};
        nn::Ctx mc = nn::Ctx::measure();
        moe.decode(mc, nn::MoeDecodeArgs{.x = {nullptr, k_m, k_h}, .ws = ws});
        cuda::Arena arena(std::max<std::size_t>(mc.total_bytes(), 4096u));
        nn::Ctx c = nn::Ctx::over(arena.at(0), arena.capacity_bytes(), gpu.stream.get(), {}, q8_ws);
        moe.decode(c, nn::MoeDecodeArgs{
                          .x = {reinterpret_cast<const __nv_bfloat16*>(d_x.get()), k_m, k_h},
                          .idx = d_idx.get(),
                          .wts = d_wts.get(),
                          .out_f32 = d_out.get(),
                          .ws = ws,
                      });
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

void test_synthetic_checkpoint_loaders(const GpuContext& gpu, weights::Q8WorkspaceView q8_ws,
                                       Rng& rng) {
    test::TempDir tmp("seppia_quant_loaders");
    constexpr int k_rows = 64;
    constexpr int k_cols = 256;

    {
        const DenseMat q4k = make_dense(rng, k_rows, k_cols, weights::QuantFormat::q4_k, 0.25);
        const DenseMat iq4 = make_dense(rng, k_rows, k_cols, weights::QuantFormat::iq4_xs, 0.25);
        const DenseMat mxf = make_dense(rng, k_rows, k_cols, weights::QuantFormat::mxfp4, 0.25);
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

        weights::checkpoint::Bundle bundle(gguf_path);
        SEPPIA_TEST_EQ(bundle.container(), weights::Container::gguf);
        for (const auto& [name, fmt, ref] :
             std::array<std::tuple<const char*, weights::QuantFormat, const std::vector<double>*>, 3>{
                 {{"blk.0.attn_q.weight", weights::QuantFormat::q4_k, &q4k.ref_vals},
                  {"blk.0.attn_k.weight", weights::QuantFormat::iq4_xs, &iq4.ref_vals},
                  {"blk.0.attn_v.weight", weights::QuantFormat::mxfp4, &mxf.ref_vals}}}) {
            const auto bytes = bundle.read_bytes(name);
            DeviceArray<uint8_t> d_w(bytes.size());
            CUDA_CHECK(cudaMemcpy(d_w.get(), bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
            weights::Dense wd{d_w.get(), nullptr, nullptr, nullptr, k_rows, k_cols, 0, fmt};
            run_linear_parity(gpu, q8_ws, rng, name, wd, *ref, 2.5e-2);
        }
    }

    {
        const auto bf_vals = randn_bf16(rng, sz(k_rows, k_cols), 0.25);
        const auto bf_bits = to_bf16(bf_vals);
        std::vector<double> bf_ref(bf_vals.begin(), bf_vals.end());
        const auto st_path = tmp.path() / "model.safetensors";
        const std::array<weights::safetensors::WriteTensor, 1> tensors = {{
            {"model.layers.0.self_attn.q_proj.weight", weights::Storage::bf16, {k_rows, k_cols},
             std::as_bytes(std::span<const uint16_t>(bf_bits))},
        }};
        weights::safetensors::write_file(st_path, tensors);

        weights::checkpoint::Bundle bundle(st_path);
        SEPPIA_TEST_EQ(bundle.container(), weights::Container::safetensors);
        const auto bytes = bundle.read_bytes("model.layers.0.self_attn.q_proj.weight");
        DeviceArray<uint8_t> d_w(bytes.size());
        CUDA_CHECK(cudaMemcpy(d_w.get(), bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
        weights::Dense wd{d_w.get(), nullptr, nullptr, nullptr, k_rows, k_cols, 0,
                          weights::QuantFormat::bf16};
        run_linear_parity(gpu, q8_ws, rng, "st_bf16", wd, bf_ref, 1.5e-2);
    }
}

void dequant_ggml_nvfp4_row_f64(const uint8_t* raw, int cols, double factor, double* out) {
    static constexpr std::array<double, 16> k_e2m1 = {
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    };
    const int nb = cols / 64;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = raw + sz(b, 36);
        const uint8_t* d = blk;
        const uint8_t* qs = blk + 4;
        for (int sb = 0; sb < 4; ++sb) {
            const uint8_t mag = d[sb] & 0x7Fu;
            const double sc =
                (mag == 0x7Fu) ? 0.0 : static_cast<double>(fp8_e4m3_to_f32(mag)) * factor;
            const uint8_t* q = qs + sz(sb, 8);
            double* dst = out + sz(b, 64) + sz(sb, 16);
            for (int j = 0; j < 8; ++j) {
                dst[j] = k_e2m1[q[j] & 0x0Fu] * sc;
                dst[j + 8] = k_e2m1[q[j] >> 4] * sc;
            }
        }
    }
}

std::vector<uint8_t> make_ggml_nvfp4_blocks(Rng& rng, int total_rows, int cols) {
    const int nb = cols / 64;
    std::vector<uint8_t> raw(sz(total_rows, nb) * 36u);
    for (int r = 0; r < total_rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = raw.data() + (sz(r, nb) + sz(b)) * 36u;
            for (int sb = 0; sb < 4; ++sb) {
                blk[sb] = static_cast<uint8_t>(
                    f32_to_e4m3(static_cast<float>(rng.uniform(0.25, 2.5))) & 0x7Fu);
            }
            for (int j = 0; j < 32; ++j) {
                blk[4 + j] = static_cast<uint8_t>(rng.next() & 0xFFu);
            }
        }
    }
    return raw;
}

void test_gguf_nvfp4_dense_and_separate_experts_gpu_parity(const GpuContext& gpu,
                                                           weights::Q8WorkspaceView q8_ws,
                                                           Rng& rng) {
    test::TempDir tmp("seppia_gguf_nvfp4_l0");
    const auto gguf_path = tmp.path() / "nvfp4_all.gguf";

    constexpr int k_rows = 64;
    constexpr int k_cols = 256;
    constexpr int k_part_rows = 32;
    constexpr int k_e = 8;
    constexpr int k_i = 256;
    constexpr int k_h = 256;
    constexpr int k_topk = 2;
    constexpr int k_m = 4;
    constexpr uint32_t k_ggml_nvfp4 = 40u;

    const auto q_raw = make_ggml_nvfp4_blocks(rng, k_rows, k_cols);
    const auto k_raw = make_ggml_nvfp4_blocks(rng, k_part_rows, k_cols);
    const auto v_raw = make_ggml_nvfp4_blocks(rng, k_part_rows, k_cols);
    const float q_scale = 0.375f;
    const float kv_scale = 0.5f;

    const auto gate_raw = make_ggml_nvfp4_blocks(rng, k_e * k_i, k_h);
    const auto up_raw = make_ggml_nvfp4_blocks(rng, k_e * k_i, k_h);
    const auto down_raw = make_ggml_nvfp4_blocks(rng, k_e * k_h, k_i);
    std::vector<float> gate_scales(k_e);
    std::vector<float> up_scales(k_e);
    std::vector<float> down_scales(k_e);
    for (int e = 0; e < k_e; ++e) {
        gate_scales[sz(e)] = 0.25f + 0.05f * static_cast<float>(e);
        up_scales[sz(e)] = (e % 2 == 0) ? gate_scales[sz(e)]
                                        : (0.20f + 0.04f * static_cast<float>(e));
        down_scales[sz(e)] = 0.30f + 0.03f * static_cast<float>(e);
    }

    test::GgufWriter w;
    w.header(12, 1);
    w.kv_str("general.architecture", "qwen35moe");
    const std::array<uint64_t, 2> ne_q = {static_cast<uint64_t>(k_cols),
                                          static_cast<uint64_t>(k_rows)};
    const std::array<uint64_t, 2> ne_kv = {static_cast<uint64_t>(k_cols),
                                           static_cast<uint64_t>(k_part_rows)};
    const std::array<uint64_t, 3> ne_gu = {static_cast<uint64_t>(k_h), static_cast<uint64_t>(k_i),
                                           static_cast<uint64_t>(k_e)};
    const std::array<uint64_t, 3> ne_dn = {static_cast<uint64_t>(k_i), static_cast<uint64_t>(k_h),
                                           static_cast<uint64_t>(k_e)};
    w.add_tensor("blk.0.attn_q.weight", ne_q, k_ggml_nvfp4,
                 std::as_bytes(std::span<const uint8_t>(q_raw)));
    w.add_f32_tensor("blk.0.attn_q.scale", {1}, std::span<const float>(&q_scale, 1));
    w.add_tensor("blk.0.attn_k.weight", ne_kv, k_ggml_nvfp4,
                 std::as_bytes(std::span<const uint8_t>(k_raw)));
    w.add_f32_tensor("blk.0.attn_k.scale", {1}, std::span<const float>(&kv_scale, 1));
    w.add_tensor("blk.0.attn_v.weight", ne_kv, k_ggml_nvfp4,
                 std::as_bytes(std::span<const uint8_t>(v_raw)));
    w.add_f32_tensor("blk.0.attn_v.scale", {1}, std::span<const float>(&kv_scale, 1));

    w.add_tensor("blk.0.ffn_gate_exps.weight", ne_gu, k_ggml_nvfp4,
                 std::as_bytes(std::span<const uint8_t>(gate_raw)));
    w.add_f32_tensor("blk.0.ffn_gate_exps.scale", {static_cast<uint64_t>(k_e)}, gate_scales);
    w.add_tensor("blk.0.ffn_up_exps.weight", ne_gu, k_ggml_nvfp4,
                 std::as_bytes(std::span<const uint8_t>(up_raw)));
    w.add_f32_tensor("blk.0.ffn_up_exps.scale", {static_cast<uint64_t>(k_e)}, up_scales);
    w.add_tensor("blk.0.ffn_down_exps.weight", ne_dn, k_ggml_nvfp4,
                 std::as_bytes(std::span<const uint8_t>(down_raw)));
    w.add_f32_tensor("blk.0.ffn_down_exps.scale", {static_cast<uint64_t>(k_e)}, down_scales);
    w.emit_tensors();
    w.write_to(gguf_path);

    const weights::checkpoint::Bundle bundle(gguf_path);
    cuda::Heap heap;
    heap.reserve(std::size_t{32} << 20);
    cuda::Uploader uploader(std::size_t{4} << 20);
    std::vector<std::byte> raw_scratch;

    const weights::Dense wq = models::upload_gguf_nvfp4_dense(
        bundle, bundle.require("blk.0.attn_q.weight"), k_rows, k_cols, heap, uploader,
        gpu.stream.get(), raw_scratch);
    std::vector<double> q_ref(sz(k_rows, k_cols));
    for (int r = 0; r < k_rows; ++r) {
        dequant_ggml_nvfp4_row_f64(q_raw.data() + sz(r, k_cols / 64) * 36u, k_cols, q_scale,
                                   q_ref.data() + sz(r, k_cols));
    }
    run_linear_parity(gpu, q8_ws, rng, "gguf_nvfp4_q", wq, q_ref, 3.0e-2);

    constexpr int k_slice_first = 16;
    constexpr int k_slice_rows = 32;
    DeviceArray<uint16_t> d_dq_slice(sz(k_slice_rows, k_cols));
    const std::size_t dq_stage_bytes =
        math::align_up(sz(k_slice_rows, k_cols / 2), std::size_t{256}) +
        math::align_up(sz(k_slice_rows, k_cols / 16), std::size_t{256});
    cuda::DeviceBuffer dq_stage(dq_stage_bytes);
    models::dequant_gguf_nvfp4_rows_to_bf16(
        bundle, bundle.require("blk.0.attn_q.weight"), k_slice_first, k_slice_rows, k_cols,
        std::span<std::byte>(static_cast<std::byte*>(dq_stage.data()), dq_stage.bytes()),
        d_dq_slice.get(), uploader, gpu.stream.get(), raw_scratch);
    gpu.sync();
    const auto got_dq_u16 = d_dq_slice.download();
    std::vector<float> got_dq_f32(got_dq_u16.size());
    for (std::size_t i = 0; i < got_dq_u16.size(); ++i) got_dq_f32[i] = bf16_to_f32(got_dq_u16[i]);
    const std::vector<double> dq_ref(q_ref.begin() + static_cast<std::ptrdiff_t>(sz(k_slice_first, k_cols)),
                                     q_ref.begin() + static_cast<std::ptrdiff_t>(sz(k_slice_first + k_slice_rows, k_cols)));
    SEPPIA_TEST_CHECK(rel_l2(got_dq_f32, dq_ref) <= 1.0e-2 && cosine(got_dq_f32, dq_ref) >= 0.9999);

    const std::array<models::TensorUploadPart, 2> kv_parts = {{
        {&bundle.require("blk.0.attn_k.weight"), k_part_rows},
        {&bundle.require("blk.0.attn_v.weight"), k_part_rows},
    }};
    const weights::Dense wkv = models::upload_gguf_nvfp4_dense_parts(
        bundle, kv_parts, 2 * k_part_rows, k_cols, heap, uploader, gpu.stream.get(), raw_scratch);
    std::vector<double> kv_ref(sz(2 * k_part_rows, k_cols));
    for (int r = 0; r < k_part_rows; ++r) {
        dequant_ggml_nvfp4_row_f64(k_raw.data() + sz(r, k_cols / 64) * 36u, k_cols, kv_scale,
                                   kv_ref.data() + sz(r, k_cols));
        dequant_ggml_nvfp4_row_f64(v_raw.data() + sz(r, k_cols / 64) * 36u, k_cols, kv_scale,
                                   kv_ref.data() + sz(k_part_rows + r, k_cols));
    }
    run_linear_parity(gpu, q8_ws, rng, "gguf_nvfp4_kv", wkv, kv_ref, 3.0e-2);

    const models::GgufNvfp4SeparateGateUpOut gu_dev =
        models::upload_gguf_nvfp4_separate_gate_up_experts(
            bundle, bundle.require("blk.0.ffn_gate_exps.weight"),
            bundle.require("blk.0.ffn_up_exps.weight"), k_e, k_i, k_h, heap, nullptr, uploader,
            gpu.stream.get());
    SEPPIA_TEST_EQ(gu_dev.factors.size(), static_cast<std::size_t>(k_e));

    std::vector<cuda::PinnedHost> pinned_planes;
    const void* pinned_w13_host = nullptr;
    const models::GgufNvfp4SeparateGateUpOut gu_pin =
        models::upload_gguf_nvfp4_separate_gate_up_experts(
            bundle, bundle.require("blk.0.ffn_gate_exps.weight"),
            bundle.require("blk.0.ffn_up_exps.weight"), k_e, k_i, k_h, heap, &pinned_planes,
            uploader, gpu.stream.get(), &pinned_w13_host);
    SEPPIA_TEST_CHECK(pinned_w13_host != nullptr);
    SEPPIA_TEST_EQ(pinned_planes.size(), std::size_t{2});
    SEPPIA_TEST_CHECK(gu_pin.factors == gu_dev.factors);

    const std::size_t w13_bytes = sz(k_e, 2 * k_i) * sz(k_h / 2);
    const std::size_t w13_sc_bytes = sz(k_e, 2 * k_i) * sz(k_h / 16);
    std::vector<uint8_t> dev_w13_dl(w13_bytes);
    std::vector<uint8_t> dev_sc_dl(w13_sc_bytes);
    gpu.sync();
    CUDA_CHECK(cudaMemcpy(dev_w13_dl.data(), gu_dev.w13, w13_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(dev_sc_dl.data(), gu_dev.w13_scale, w13_sc_bytes, cudaMemcpyDeviceToHost));
    SEPPIA_TEST_CHECK(std::memcmp(dev_w13_dl.data(), pinned_planes[0].data(), w13_bytes) == 0);
    SEPPIA_TEST_CHECK(std::memcmp(dev_sc_dl.data(), pinned_planes[1].data(), w13_sc_bytes) == 0);

    const std::size_t w2_bytes = sz(k_e, k_h) * sz(k_i / 2);
    const std::size_t w2_sc_bytes = sz(k_e, k_h) * sz(k_i / 16);
    std::vector<uint8_t> h_w2(w2_bytes);
    std::vector<uint8_t> h_w2_sc(w2_sc_bytes);
    weights::reorder_nvfp4_down_experts(down_raw.data(), k_e, k_h, k_i, h_w2.data(), h_w2_sc.data());
    DeviceArray<uint8_t> d_w2(h_w2);
    DeviceArray<uint8_t> d_w2_sc(h_w2_sc);
    DeviceArray<float> d_w13_f(gu_dev.factors);
    DeviceArray<float> d_w2_f(down_scales);

    weights::Expert ew{};
    ew.w13 = gu_dev.w13;
    ew.w13_scale = gu_dev.w13_scale;
    ew.w13_factor = d_w13_f.get();
    ew.w2 = d_w2.get();
    ew.w2_scale = d_w2_sc.get();
    ew.w2_factor = d_w2_f.get();
    ew.w13_format = weights::QuantFormat::nvfp4;
    ew.w2_format = weights::QuantFormat::nvfp4;
    ew.gate_up = weights::GateUpLayout::interleaved;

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

    const auto x_f = randn_bf16(rng, sz(k_m, k_h), 0.5);
    DeviceArray<uint16_t> d_x(to_bf16(x_f));
    std::vector<int32_t> idx_h(sz(k_m, k_topk));
    std::vector<float> wts_h(sz(k_m, k_topk));
    for (int mi = 0; mi < k_m; ++mi) {
        idx_h[sz(mi, k_topk) + 0] = (mi * 2) % k_e;
        idx_h[sz(mi, k_topk) + 1] = (mi * 2 + 1) % k_e;
        wts_h[sz(mi, k_topk) + 0] = 0.6f;
        wts_h[sz(mi, k_topk) + 1] = 0.4f;
    }
    DeviceArray<int32_t> d_idx(idx_h);
    DeviceArray<float> d_wts(wts_h);

    const kmoe::WorkspaceBytes wb = moe.workspace_bytes(k_m, k_m);
    DeviceArray<uint8_t> d_ws(std::max<std::size_t>(wb.scratch_bytes, 256u));
    auto d_cnt = DeviceArray<uint32_t>::zeroed(
        std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64u));
    DeviceArray<float> d_out(sz(k_m, k_h));
    kmoe::Workspace ws{d_ws.get(), d_ws.bytes(), d_cnt.get(), d_cnt.bytes()};

    nn::Ctx mc = nn::Ctx::measure();
    moe.decode(mc, nn::MoeDecodeArgs{.x = {nullptr, k_m, k_h}, .ws = ws});
    cuda::Arena arena(std::max<std::size_t>(mc.total_bytes(), 4096u));
    nn::Ctx c = nn::Ctx::over(arena.at(0), arena.capacity_bytes(), gpu.stream.get(), {}, q8_ws);
    moe.decode(c, nn::MoeDecodeArgs{
                      .x = {reinterpret_cast<const __nv_bfloat16*>(d_x.get()), k_m, k_h},
                      .idx = d_idx.get(),
                      .wts = d_wts.get(),
                      .out_f32 = d_out.get(),
                      .ws = ws,
                  });
    gpu.sync();

    std::vector<double> w13_ref(sz(k_e, 2 * k_i, k_h));
    std::vector<double> w2_ref(sz(k_e, k_h, k_i));
    for (int e = 0; e < k_e; ++e) {
        for (int r = 0; r < k_i; ++r) {
            dequant_ggml_nvfp4_row_f64(gate_raw.data() + sz(e * k_i + r, k_h / 64) * 36u, k_h,
                                       gate_scales[sz(e)],
                                       w13_ref.data() + sz(e * 2 * k_i + r, k_h));
            dequant_ggml_nvfp4_row_f64(up_raw.data() + sz(e * k_i + r, k_h / 64) * 36u, k_h,
                                       up_scales[sz(e)],
                                       w13_ref.data() + sz(e * 2 * k_i + k_i + r, k_h));
        }
        for (int r = 0; r < k_h; ++r) {
            dequant_ggml_nvfp4_row_f64(down_raw.data() + sz(e * k_h + r, k_i / 64) * 36u, k_i,
                                       down_scales[sz(e)], w2_ref.data() + sz(e * k_h + r, k_i));
        }
    }

    std::vector<double> ref(sz(k_m, k_h), 0.0);
    for (int mi = 0; mi < k_m; ++mi) {
        for (int k = 0; k < k_topk; ++k) {
            const int e = idx_h[sz(mi, k_topk) + sz(k)];
            const double wt = static_cast<double>(wts_h[sz(mi, k_topk) + sz(k)]);
            std::vector<double> hid(k_i, 0.0);
            for (int r = 0; r < k_i; ++r) {
                double g = 0.0;
                double u = 0.0;
                for (int ci = 0; ci < k_h; ++ci) {
                    const double xv = static_cast<double>(x_f[sz(mi, k_h) + sz(ci)]);
                    g += xv * w13_ref[(sz(e, 2 * k_i) + sz(r)) * sz(k_h) + sz(ci)];
                    u += xv * w13_ref[(sz(e, 2 * k_i) + sz(k_i + r)) * sz(k_h) + sz(ci)];
                }
                hid[sz(r)] = silu_f64(rbf(g)) * rbf(u);
            }
            for (int r = 0; r < k_h; ++r) {
                double s = 0.0;
                for (int ci = 0; ci < k_i; ++ci) {
                    s += hid[sz(ci)] * w2_ref[(sz(e, k_h) + sz(r)) * sz(k_i) + sz(ci)];
                }
                ref[sz(mi, k_h) + sz(r)] += wt * s;
            }
        }
    }
    const auto got = d_out.download();
    const double l2 = rel_l2(got, ref);
    const double cos = cosine(got, ref);
    std::printf("  moe    gguf_nvfp4_sep m=%2d: rel_l2=%.5f cos=%.6f\n", k_m, l2, cos);
    SEPPIA_TEST_CHECK(std::isfinite(l2) && l2 <= 4.5e-2 && cos >= 0.998);
}

void dequant_modelopt_nvfp4_row_f64(const uint8_t* codes, const uint8_t* scales, int cols,
                                    double factor, double* out) {
    static constexpr std::array<double, 16> k_e2m1 = {
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    };
    const int nsb = cols / 16;
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t mag = scales[sb] & 0x7Fu;
        const double sc =
            (mag == 0x7Fu) ? 0.0 : static_cast<double>(fp8_e4m3_to_f32(mag)) * factor;
        const uint8_t* q = codes + sz(sb, 8);
        double* dst = out + sz(sb, 16);
        for (int j = 0; j < 8; ++j) {
            dst[2 * j] = k_e2m1[q[j] & 0x0Fu] * sc;
            dst[2 * j + 1] = k_e2m1[q[j] >> 4] * sc;
        }
    }
}

void test_modelopt_nvfp4_moe_loader_interleaved_parity(const GpuContext& gpu,
                                                       weights::Q8WorkspaceView q8_ws, Rng& rng) {
    test::TempDir tmp("seppia_modelopt_nvfp4_moe_l0");
    const auto st_path = tmp.path() / "model.safetensors";

    constexpr int k_e = 4;
    constexpr int k_i = 256;
    constexpr int k_h = 256;
    constexpr int k_topk = 2;
    constexpr int k_m = 4;

    auto make_codes = [&](int rows, int cols) {
        std::vector<uint8_t> c(sz(rows, cols / 2));
        for (uint8_t& b : c) b = static_cast<uint8_t>(rng.next() & 0xFFu);
        return c;
    };
    auto make_scales = [&](int rows, int cols) {
        std::vector<uint8_t> s(sz(rows, cols / 16));
        for (uint8_t& b : s) {
            b = static_cast<uint8_t>(f32_to_e4m3(static_cast<float>(rng.uniform(0.25, 2.0))) &
                                     0x7Fu);
        }
        return s;
    };

    std::vector<std::vector<uint8_t>> g_codes(k_e), g_scales(k_e), u_codes(k_e), u_scales(k_e),
        d_codes(k_e), d_scales(k_e);
    std::vector<float> g_s2(k_e), u_s2(k_e), d_s2(k_e);
    std::vector<std::string> names;
    names.reserve(sz(k_e) * 9u);
    std::vector<weights::safetensors::WriteTensor> tensors;
    tensors.reserve(sz(k_e) * 9u);

    auto push_mat = [&](const std::string& pfx, const std::vector<uint8_t>& c,
                        const std::vector<uint8_t>& sc, const float& s2, int rows, int cols) {
        names.push_back(pfx + ".weight");
        tensors.push_back({names.back(), weights::Storage::u8, {rows, cols / 2},
                           std::as_bytes(std::span<const uint8_t>(c))});
        names.push_back(pfx + ".weight_scale");
        tensors.push_back({names.back(), weights::Storage::fp8_e4m3, {rows, cols / 16},
                           std::as_bytes(std::span<const uint8_t>(sc))});
        names.push_back(pfx + ".weight_scale_2");
        tensors.push_back({names.back(), weights::Storage::f32, {1},
                           std::as_bytes(std::span<const float>(&s2, 1))});
    };

    for (int e = 0; e < k_e; ++e) {
        g_codes[sz(e)] = make_codes(k_i, k_h);
        g_scales[sz(e)] = make_scales(k_i, k_h);
        g_s2[sz(e)] = 0.25f + 0.05f * static_cast<float>(e);
        u_codes[sz(e)] = make_codes(k_i, k_h);
        u_scales[sz(e)] = make_scales(k_i, k_h);
        u_s2[sz(e)] = 0.30f + 0.04f * static_cast<float>(e);
        d_codes[sz(e)] = make_codes(k_h, k_i);
        d_scales[sz(e)] = make_scales(k_h, k_i);
        d_s2[sz(e)] = 0.22f + 0.03f * static_cast<float>(e);

        const std::string ep = "model.layers.0.mlp.experts." + std::to_string(e) + ".";
        push_mat(ep + "gate_proj", g_codes[sz(e)], g_scales[sz(e)], g_s2[sz(e)], k_i, k_h);
        push_mat(ep + "up_proj", u_codes[sz(e)], u_scales[sz(e)], u_s2[sz(e)], k_i, k_h);
        push_mat(ep + "down_proj", d_codes[sz(e)], d_scales[sz(e)], d_s2[sz(e)], k_h, k_i);
    }
    weights::safetensors::write_file(st_path, tensors);

    const weights::checkpoint::Bundle bundle(st_path);
    cuda::Heap heap;
    heap.reserve(std::size_t{32} << 20);
    cuda::Uploader uploader(std::size_t{4} << 20);
    models::Loader loader(bundle, uploader, heap, gpu.stream.get(), weights::QuantFormat::bf16);
    const weights::Expert ex = loader.load_moe_experts(models::MoeLoadSpec{
        .layer = 0,
        .num_experts = k_e,
        .inter = k_i,
        .hidden = k_h,
        .hf_layer_prefix = "model.layers.0.",
    });
    loader.flush();
    gpu.sync();

    SEPPIA_TEST_EQ(ex.w13_format, weights::QuantFormat::nvfp4);
    SEPPIA_TEST_EQ(ex.w2_format, weights::QuantFormat::nvfp4);
    SEPPIA_TEST_EQ(ex.gate_up, weights::GateUpLayout::interleaved);

    const auto x_f = randn_bf16(rng, sz(k_m, k_h), 0.3);
    const auto x_b = to_bf16(x_f);
    std::vector<int32_t> idx_h(sz(k_m, k_topk));
    std::vector<float> wts_h(sz(k_m, k_topk));
    for (int mi = 0; mi < k_m; ++mi) {
        idx_h[sz(mi, k_topk) + 0] = (mi * 2) % k_e;
        idx_h[sz(mi, k_topk) + 1] = (mi * 2 + 1) % k_e;
        wts_h[sz(mi, k_topk) + 0] = 0.65f;
        wts_h[sz(mi, k_topk) + 1] = 0.35f;
    }

    DeviceArray<uint16_t> d_x(x_b);
    DeviceArray<int32_t> d_idx(idx_h);
    DeviceArray<float> d_wts(wts_h);

    nn::MoE moe{};
    moe.experts = ex;
    moe.shape = kmoe::Shape{
        .hidden = k_h,
        .inter = k_i,
        .experts = k_e,
        .top_k = k_topk,
        .softcap_act = false,
        .swiglu_limit = 0.0f,
    };
    moe.facts = &gpu.facts;
    moe.paths = &gpu.paths;

    const kmoe::WorkspaceBytes wb = moe.workspace_bytes(k_m, k_m);
    DeviceArray<uint8_t> d_ws(std::max<std::size_t>(wb.scratch_bytes, 256u));
    auto d_cnt = DeviceArray<uint32_t>::zeroed(
        std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64u));
    DeviceArray<float> d_out(sz(k_m, k_h));
    kmoe::Workspace ws{d_ws.get(), d_ws.bytes(), d_cnt.get(), d_cnt.bytes()};

    nn::Ctx mc = nn::Ctx::measure();
    moe.decode(mc, nn::MoeDecodeArgs{.x = {nullptr, k_m, k_h}, .ws = ws});
    cuda::Arena scratch(std::max<std::size_t>(mc.total_bytes(), 4096u));
    nn::Ctx rc = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get(), {},
                               q8_ws);
    moe.decode(rc, nn::MoeDecodeArgs{
                       .x = {reinterpret_cast<const __nv_bfloat16*>(d_x.get()), k_m, k_h},
                       .idx = d_idx.get(),
                       .wts = d_wts.get(),
                       .out_f32 = d_out.get(),
                       .ws = ws,
                   });
    gpu.sync();

    std::vector<double> g_ref(sz(k_e, k_i) * sz(k_h));
    std::vector<double> u_ref(sz(k_e, k_i) * sz(k_h));
    std::vector<double> d_ref(sz(k_e, k_h) * sz(k_i));
    for (int e = 0; e < k_e; ++e) {
        for (int r = 0; r < k_i; ++r) {
            dequant_modelopt_nvfp4_row_f64(g_codes[sz(e)].data() + sz(r, k_h / 2),
                                           g_scales[sz(e)].data() + sz(r, k_h / 16), k_h,
                                           g_s2[sz(e)], g_ref.data() + (sz(e, k_i) + sz(r)) * sz(k_h));
            dequant_modelopt_nvfp4_row_f64(u_codes[sz(e)].data() + sz(r, k_h / 2),
                                           u_scales[sz(e)].data() + sz(r, k_h / 16), k_h,
                                           u_s2[sz(e)], u_ref.data() + (sz(e, k_i) + sz(r)) * sz(k_h));
        }
        for (int r = 0; r < k_h; ++r) {
            dequant_modelopt_nvfp4_row_f64(d_codes[sz(e)].data() + sz(r, k_i / 2),
                                           d_scales[sz(e)].data() + sz(r, k_i / 16), k_i,
                                           d_s2[sz(e)], d_ref.data() + (sz(e, k_h) + sz(r)) * sz(k_i));
        }
    }

    std::vector<double> ref(sz(k_m, k_h), 0.0);
    for (int mi = 0; mi < k_m; ++mi) {
        for (int k = 0; k < k_topk; ++k) {
            const int e = idx_h[sz(mi, k_topk) + sz(k)];
            const double wt = static_cast<double>(wts_h[sz(mi, k_topk) + sz(k)]);
            std::vector<double> hid(k_i, 0.0);
            for (int r = 0; r < k_i; ++r) {
                double g = 0.0;
                double u = 0.0;
                for (int ci = 0; ci < k_h; ++ci) {
                    const double xv = static_cast<double>(x_f[sz(mi, k_h) + sz(ci)]);
                    g += xv * g_ref[(sz(e, k_i) + sz(r)) * sz(k_h) + sz(ci)];
                    u += xv * u_ref[(sz(e, k_i) + sz(r)) * sz(k_h) + sz(ci)];
                }
                hid[sz(r)] = silu_f64(rbf(g)) * rbf(u);
            }
            for (int r = 0; r < k_h; ++r) {
                double s = 0.0;
                for (int ci = 0; ci < k_i; ++ci) {
                    s += hid[sz(ci)] * d_ref[(sz(e, k_h) + sz(r)) * sz(k_i) + sz(ci)];
                }
                ref[sz(mi, k_h) + sz(r)] += wt * s;
            }
        }
    }

    const auto got = d_out.download();
    const double l2 = rel_l2(got, ref);
    const double cos = cosine(got, ref);
    std::printf("  moe    modelopt_nvfp4 m=%2d: rel_l2=%.5f cos=%.6f\n", k_m, l2, cos);
    SEPPIA_TEST_CHECK(std::isfinite(l2) && l2 <= 4.5e-2 && cos >= 0.998);
}

void test_repack_moe_s8tc_layer_nongated_exact_bounds(const GpuContext& gpu, Rng& rng) {
    using F = weights::QuantFormat;
    constexpr int k_e = 4;
    constexpr int k_h = 256;
    constexpr int k_i = 256;
    for (const F fmt : {F::q4_k, F::iq4_xs}) {
        const auto spec = weights::format_spec(fmt);
        const std::size_t w13_bytes = static_cast<std::size_t>(k_e) * static_cast<std::size_t>(k_i) *
                                      static_cast<std::size_t>(k_h / spec.qk) * spec.block_bytes;
        const std::size_t w2_bytes = static_cast<std::size_t>(k_e) * static_cast<std::size_t>(k_h) *
                                     static_cast<std::size_t>(k_i / spec.qk) * spec.block_bytes;
        SEPPIA_TEST_CHECK(w13_bytes > 0 && w2_bytes > 0);
        std::vector<uint8_t> h_w13(w13_bytes), h_w2(w2_bytes);
        for (uint8_t& b : h_w13) b = static_cast<uint8_t>(rng.next());
        for (uint8_t& b : h_w2) b = static_cast<uint8_t>(rng.next());
        DeviceArray<uint8_t> d_w13(h_w13);
        DeviceArray<uint8_t> d_w2(h_w2);

        weights::Expert ex{};
        ex.w13 = d_w13.get();
        ex.w2 = d_w2.get();
        ex.w13_format = fmt;
        ex.w2_format = fmt;
        ex.gate_up = weights::GateUpLayout::nongated;

        models::repack_moe_s8tc_layer(ex, nullptr, nullptr, k_e, k_i, k_h, gpu.stream.get());
        gpu.sync();
        SEPPIA_TEST_EQ(ex.w13_layout, weights::ExpertLayout::s8tc_16x256);
        SEPPIA_TEST_EQ(ex.w2_layout, weights::ExpertLayout::s8tc_16x256);
    }
    std::printf("  repack moe_s8tc_layer nongated exact-bounds PASS\n");
}

}  // namespace

int main() {
    if (!require_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("quant_all_loaders", [] {
        GpuContext gpu;
        TestQ8Workspace q8_ws(gpu.stream.get());
        Rng rng(0x5155414E54313154ULL);
        perf::state().reset();
        test_all11_linear_and_slice_rows(gpu, q8_ws.view(), rng);
        test_moe_all_quant_formats(gpu, q8_ws.view(), rng);
        test_synthetic_checkpoint_loaders(gpu, q8_ws.view(), rng);
        test_gguf_nvfp4_dense_and_separate_experts_gpu_parity(gpu, q8_ws.view(), rng);
        test_modelopt_nvfp4_moe_loader_interleaved_parity(gpu, q8_ws.view(), rng);
        test_repack_moe_s8tc_layer_nongated_exact_bounds(gpu, rng);
        gpu.sync();

        VramScope vram;
        test_all11_linear_and_slice_rows(gpu, q8_ws.view(), rng);
        test_moe_all_quant_formats(gpu, q8_ws.view(), rng);
        test_synthetic_checkpoint_loaders(gpu, q8_ws.view(), rng);
        test_gguf_nvfp4_dense_and_separate_experts_gpu_parity(gpu, q8_ws.view(), rng);
        test_modelopt_nvfp4_moe_loader_interleaved_parity(gpu, q8_ws.view(), rng);
        test_repack_moe_s8tc_layer_nongated_exact_bounds(gpu, rng);
        gpu.sync();
        vram.check_clean("quant_all_loaders");
    });
}
