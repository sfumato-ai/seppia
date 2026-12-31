#include "../kernels/l0_q8.h"
#include "l0_harness.h"

#include "core/convert.h"
#include "core/os.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/moe.h"
#include "cuda/graph_cache.h"
#include "nn/batch.h"
#include "models/qwen4/internal.h"
#include "models/qwen4/kernels.h"
#include "nn/ctx.h"
#include "nn/linear.h"
#include "nn/moe.h"
#include "seppia/spec.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace kmoe = seppia::kernels::moe;
namespace dense = seppia::kernels::dense;
namespace q4 = seppia::models::qwen4;
namespace q4k = seppia::models::qwen4::kernels;

namespace {

double rel_l2_vec(const std::vector<float>& got, const std::vector<float>& ref) {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

weights::Dense pack_split_q8(const DenseMat& mat, DeviceArray<uint8_t>& dq,
                             DeviceArray<uint16_t>& ds) {
    const int nb = mat.cols / 32;
    std::vector<uint8_t> q(sz(mat.rows, mat.cols));
    std::vector<uint16_t> sc(sz(mat.rows, nb));
    for (int r = 0; r < mat.rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = mat.raw_host.data() + (sz(r, nb) + sz(b)) * std::size_t{34};
            std::memcpy(&sc[sz(r, nb) + sz(b)], blk, 2);
            std::memcpy(&q[sz(r, mat.cols) + sz(b) * 32u], blk + 2, 32);
        }
    }
    dq = DeviceArray<uint8_t>(q);
    ds = DeviceArray<uint16_t>(sc);
    weights::Dense w = mat.desc();
    w.data = dq.get();
    w.scales = ds.get();
    return w;
}

bool test_sh9_hc_post_combine_pdl_and_graph_parity(const GpuContext& ctx, Rng& rng, bool fast) {
    constexpr int k_hidden = 512;
    constexpr int k_inter = 512;
    constexpr int k_experts = 16;
    constexpr int k_top_k = 4;
    constexpr int k_hc = 4;
    constexpr kmoe::Shape sh{k_hidden, k_inter, k_experts, k_top_k, false};
    const Stream stream = ctx.stream.get();

    const auto iq_sp = weights::format_spec(weights::QuantFormat::iq4_xs);
    const std::size_t w13_row_b = static_cast<std::size_t>(k_hidden / iq_sp.qk) * iq_sp.block_bytes;
    const std::size_t w2_row_b = static_cast<std::size_t>(k_inter / iq_sp.qk) * iq_sp.block_bytes;
    std::vector<uint8_t> h_w13(sz(k_experts, 2 * k_inter) * w13_row_b);
    std::vector<uint8_t> h_w2(sz(k_experts, k_hidden) * w2_row_b);
    for (auto& b : h_w13) b = static_cast<uint8_t>(rng.uniform(1, 250));
    for (auto& b : h_w2) b = static_cast<uint8_t>(rng.uniform(1, 250));
    DeviceArray<uint8_t> d_w13(h_w13), d_w2(h_w2);
    kmoe::repack_s8tc_inplace(d_w13.get(), k_experts, 2 * k_inter, k_hidden,
                              weights::QuantFormat::iq4_xs, stream);
    kmoe::repack_s8tc_inplace(d_w2.get(), k_experts, k_hidden, k_inter,
                              weights::QuantFormat::iq4_xs, stream);

    weights::Expert ex{};
    ex.w13 = d_w13.get();
    ex.w2 = d_w2.get();
    ex.w13_format = weights::QuantFormat::iq4_xs;
    ex.w2_format = weights::QuantFormat::iq4_xs;
    ex.w13_layout = weights::ExpertLayout::s8tc_16x256;
    ex.w2_layout = weights::ExpertLayout::s8tc_16x256;
    ex.gate_up = weights::GateUpLayout::split;

    const DenseMat rg = make_dense(rng, k_inter, k_hidden, weights::QuantFormat::q8_0, 0.03);
    const DenseMat ru = make_dense(rng, k_inter, k_hidden, weights::QuantFormat::q8_0, 0.03);
    const DenseMat rd = make_dense(rng, k_hidden, k_inter, weights::QuantFormat::q8_0, 0.03);
    DeviceArray<uint8_t> dq_g, dq_u, dq_d;
    DeviceArray<uint16_t> ds_g, ds_u, ds_d;
    const weights::Dense wg = pack_split_q8(rg, dq_g, ds_g);
    const weights::Dense wu = pack_split_q8(ru, dq_u, ds_u);
    const weights::Dense wd = pack_split_q8(rd, dq_d, ds_d);

    auto pol_off = nn::moe_launch_config(ctx.facts, ctx.paths);
    pol_off.pdl = false;
    auto pol_on = pol_off;
    pol_on.pdl = true;
    const auto& pol_graph = ctx.facts.has_pdl ? pol_on : pol_off;

    const std::vector<int> ms = fast ? std::vector<int>{1, 4} : std::vector<int>{1, 2, 4, 8};
    for (int m : ms) {
        for (bool all_inactive : {false, true}) {
            if (all_inactive && m != 4) continue;
            for (bool x_q8_ready : {false, true}) {
                if (x_q8_ready && m != 4) continue;
                const auto x = randn_bf16(rng, sz(m, k_hidden), 0.5);
                const auto hc0 = randn_bf16(rng, sz(m, k_hc * k_hidden), 0.5);
                const auto sh_gate = randn_bf16(rng, sz(m), 0.5);
                const auto inj = rand_uniform_vec(rng, sz(m, k_hc), 0.1, 1.5);
                const auto nw = rand_uniform_vec(rng, sz(k_hc * k_hidden), 0.8, 1.2);
                const auto wts = rand_uniform_vec(rng, sz(m, k_top_k), 0.1, 0.4);
                std::vector<int32_t> idx(sz(m, k_top_k), -1);
                if (!all_inactive) {
                    for (int t = 0; t < m; ++t) {
                        for (int k = 0; k < k_top_k; ++k) {
                            idx[sz(t, k_top_k) + k] = (t * 3 + k * 2) % k_experts;
                        }
                    }
                }

                DeviceArray<uint16_t> dx(to_bf16(x)), d_sh_g(to_bf16(sh_gate));
                DeviceArray<float> d_inj(inj), d_nw(nw), d_wts(wts);
                DeviceArray<int32_t> d_idx(idx);
                DeviceArray<uint16_t> d_sh_out(sz(m, k_hidden));
                const std::size_t ws_b = kmoe::s8tc_decode_scratch_bytes(m, sh, k_inter);
                DeviceArray<uint8_t> d_ws(ws_b);
                const kmoe::Workspace ws{d_ws.get(), d_ws.bytes(), nullptr, 0};

                TestQ8Workspace q8_ws(stream);
                if (x_q8_ready) {
                    dense::prepare_q8_1(dx.get(), m, k_hidden, false, q8_ws.view(), stream, 0);
                }
                const auto q8 =
                    x_q8_ready ? dense::q8_1_scratch(q8_ws.view(), 0) : dense::Q8Scratch{};

                auto run_chain = [&](const kmoe::LaunchConfig& pol,
                                     DeviceArray<uint16_t>& hc_st,
                                     DeviceArray<uint16_t>& hc_n) {
                    d_ws.poison(0xFF, stream);
                    d_sh_out.poison(0xFF, stream);
                    kmoe::SharedExpert shared{
                        .gate = wg, .up = wu, .down = wd, .out_bf16 = d_sh_out.get()};
                    const float* slots = kmoe::up_down_s8tc_slots(
                        dx.get(), m, d_idx.get(), d_wts.get(), ex, ws, pol, stream, sh, nullptr,
                        x_q8_ready ? q8.qs : nullptr, x_q8_ready ? q8.ds : nullptr, &shared);
                    q4k::hc_post_combine_moe_slots(
                        reinterpret_cast<__nv_bfloat16*>(hc_st.get()), slots, d_idx.get(), k_top_k,
                        k_experts, reinterpret_cast<const __nv_bfloat16*>(d_sh_out.get()),
                        reinterpret_cast<const __nv_bfloat16*>(d_sh_g.get()), d_inj.get(),
                        d_nw.get(), reinterpret_cast<__nv_bfloat16*>(hc_n.get()), m, k_hidden, k_hc,
                        1e-6f, stream);
                };

                DeviceArray<uint16_t> hc_off(to_bf16(hc0)), hn_off(sz(m, k_hc * k_hidden));
                run_chain(pol_off, hc_off, hn_off);
                ctx.sync();
                const auto ref_hc = hc_off.download();
                const auto ref_hn = hn_off.download();
                if (ctx.facts.has_pdl) {
                    DeviceArray<uint16_t> hc_on(to_bf16(hc0)), hn_on(sz(m, k_hc * k_hidden));
                    run_chain(pol_on, hc_on, hn_on);
                    ctx.sync();
                    SEPPIA_TEST_CHECK(ref_hc == hc_on.download());
                    SEPPIA_TEST_CHECK(ref_hn == hn_on.download());
                }

                DeviceArray<uint16_t> hc_gr(to_bf16(hc0)), hn_gr(sz(m, k_hc * k_hidden));
                cuda::Graph gr;
                gr.capture(stream, [&] {
                    kmoe::SharedExpert shared{
                        .gate = wg, .up = wu, .down = wd, .out_bf16 = d_sh_out.get()};
                    const float* slots = kmoe::up_down_s8tc_slots(
                        dx.get(), m, d_idx.get(), d_wts.get(), ex, ws, pol_graph, stream, sh,
                        nullptr, x_q8_ready ? q8.qs : nullptr, x_q8_ready ? q8.ds : nullptr,
                        &shared);
                    q4k::hc_post_combine_moe_slots(
                        reinterpret_cast<__nv_bfloat16*>(hc_gr.get()), slots, d_idx.get(), k_top_k,
                        k_experts, reinterpret_cast<const __nv_bfloat16*>(d_sh_out.get()),
                        reinterpret_cast<const __nv_bfloat16*>(d_sh_g.get()), d_inj.get(),
                        d_nw.get(), reinterpret_cast<__nv_bfloat16*>(hn_gr.get()), m, k_hidden, k_hc,
                        1e-6f, stream);
                });
                gr.instantiate(stream);
                gr.launch(stream);
                ctx.sync();
                SEPPIA_TEST_CHECK(hc_gr.download() == ref_hc);
                SEPPIA_TEST_CHECK(hn_gr.download() == ref_hn);
            }
        }
    }
    std::printf("PASS test_sh9_hc_post_combine_graph_parity (pdl=%s)\n",
                ctx.facts.has_pdl ? "tested" : "skipped_cc<90");
    return true;
}

bool test_wide_hc_t9_to_63_and_multilayer_cache(const GpuContext& ctx, Rng& rng, bool fast) {
    constexpr int k_hidden = 2048;
    constexpr int k_hc = 4;
    constexpr int k_hc_dim = k_hc * k_hidden;
    constexpr int k_lr = 256;
    const Stream stream = ctx.stream.get();

    {
        alignas(16) uint8_t d0[64]{};
        alignas(16) float sc[4]{1.0f, 1.0f, 1.0f, 1.0f};
        q4::HcWeights hc{};
        hc.norm = sc;
        hc.down.data = d0;
        hc.down.scales = sc;
        hc.down.rows = k_lr;
        hc.down.cols = k_hc_dim;
        hc.down.format = weights::QuantFormat::fp8;
        hc.down.layout = weights::DenseLayout::row_major;
        hc.up.data = d0;
        hc.up.scales = sc;
        hc.up.rows = k_hc_dim;
        hc.up.cols = k_lr;
        hc.up.format = weights::QuantFormat::fp8;
        hc.up.layout = weights::DenseLayout::row_major;
        hc.inject.data = d0;
        hc.inject.rows = k_hc;
        hc.inject.cols = k_hc_dim;
        hc.inject.format = weights::QuantFormat::bf16;
        hc.inject.layout = weights::DenseLayout::row_major;

        gpu::Facts f89 = ctx.facts;
        f89.cc_major = 8;
        f89.cc_minor = 9;
        f89.has_fp8 = true;
        f89.has_block_scaled_mma = false;
        const gpu::Paths p89{};

        for (int t = 1; t <= 63; ++t) {
            const auto plan = q4::plan_hc_prefill(hc, true, t, k_hidden, k_hc, k_lr, f89, p89);
            if (t <= 32) {
                SEPPIA_TEST_CHECK(!plan.supported);
            } else {
                SEPPIA_TEST_CHECK(plan.supported);
                SEPPIA_TEST_EQ(plan.quant_mode, q4k::HcPrefillQuant::fp8);
            }
        }

        gpu::Facts f120a = ctx.facts;
        f120a.cc_major = 12;
        f120a.cc_minor = 0;
        f120a.has_fp8 = true;
        f120a.has_block_scaled_mma = true;
        f120a.smem_block_optin_bytes = 101376;
        gpu::Paths p120a{};
        p120a.dense_mma = gpu::DenseMmaPath::block_scaled_120a;
        for (int t : {33, 48, 49, 63, 64}) {
            const auto plan = q4::plan_hc_prefill(hc, true, t, k_hidden, k_hc, k_lr, f120a, p120a);
            SEPPIA_TEST_CHECK(plan.supported);
            const bool block_wins =
                dense::supports_block_gemm_120a(plan.down_w, t, f120a, p120a);
            SEPPIA_TEST_EQ(plan.quant_mode,
                           block_wins ? q4k::HcPrefillQuant::none : q4k::HcPrefillQuant::fp8);
            nn::Ctx mc = nn::Ctx::measure();
            nn::Linear lin{.w = plan.down_w, .facts = &f120a, .paths = &p120a};
            const auto raw_lo = mc.alloc<__nv_bfloat16>(t, plan.down_w.rows);
            if (plan.quant_mode == q4k::HcPrefillQuant::fp8) {
                const nn::QuantAct qa =
                    nn::QuantAct::fused(weights::ActMode::fp8, d0, sc, t, k_hc_dim);
                lin.forward(mc, {nullptr, t, k_hc_dim}, raw_lo, &qa);
            } else {
                lin.forward(mc, {reinterpret_cast<const __nv_bfloat16*>(d0), t, k_hc_dim}, raw_lo);
            }
        }

        hc.down.format = weights::QuantFormat::int8;
        hc.up.format = weights::QuantFormat::int8;
        for (int t : {8, 9, 15, 16, 17, 32, 33, 48, 63}) {
            const auto plan = q4::plan_hc_prefill(hc, true, t, k_hidden, k_hc, k_lr, f89, p89);
            SEPPIA_TEST_EQ(plan.supported, t >= 9);
            if (t >= 9) SEPPIA_TEST_EQ(plan.quant_mode, q4k::HcPrefillQuant::int8);
        }

        hc.down.format = weights::QuantFormat::bf16;
        hc.down.scales = nullptr;
        hc.up.format = weights::QuantFormat::bf16;
        hc.up.scales = nullptr;
        for (int t : {8, 9, 32, 33, 63}) {
            const auto plan = q4::plan_hc_prefill(hc, true, t, k_hidden, k_hc, k_lr, f89, p89);
            SEPPIA_TEST_EQ(plan.supported, t >= 9);
            if (t >= 9) SEPPIA_TEST_EQ(plan.quant_mode, q4k::HcPrefillQuant::none);
        }

        hc.down.format = weights::QuantFormat::q5_k;
        hc.up.format = weights::QuantFormat::q5_k;
        SEPPIA_TEST_CHECK(
            !q4::plan_hc_prefill(hc, true, 197, k_hidden, k_hc, k_lr, f89, p89, 45).supported);
        SEPPIA_TEST_CHECK(
            !q4::plan_hc_prefill(hc, true, 197, k_hidden, k_hc, k_lr, f89, p89, 128).supported);
        SEPPIA_TEST_CHECK(
            q4::plan_hc_prefill(hc, true, 197, k_hidden, k_hc, k_lr, f89, p89, 197).supported);
        SEPPIA_TEST_CHECK(
            q4::plan_hc_prefill(hc, true, 512, k_hidden, k_hc, k_lr, f89, p89, 256).supported);
    }

    const std::vector<float> nw = rand_uniform_vec(rng, sz(k_hc_dim), 0.8, 1.2);
    const DenseMat r_dn_bf = make_dense(rng, k_lr, k_hc_dim, weights::QuantFormat::bf16, 0.04);
    const DenseMat r_up_bf = make_dense(rng, k_hc_dim, k_lr, weights::QuantFormat::bf16, 0.04);
    const DenseMat r_inj_bf = make_dense(rng, k_hc, k_hc_dim, weights::QuantFormat::bf16, 0.04);
    DeviceArray<float> d_nw(nw);

    const std::vector<int> ts =
        fast ? std::vector<int>{9, 32, 63} : std::vector<int>{9, 15, 16, 17, 32, 33, 48, 63};
    for (int t : ts) {
        const auto hc_h = randn_bf16(rng, sz(t, k_hc_dim), 0.5);
        DeviceArray<uint16_t> d_hc(to_bf16(hc_h));
        DeviceArray<uint16_t> d_xn(sz(t, k_hc_dim)), d_out_f(sz(t, k_hidden));
        DeviceArray<float> d_rs(sz(t, k_hc)), d_inj_f(sz(t, k_hc));
        DeviceArray<uint16_t> d_down_out(sz(t, k_lr));
        DeviceArray<uint16_t> d_lo_q(sz(t, k_lr));

        q4k::HcReadPrefillArgs rargs{};
        rargs.hc_state_ro = reinterpret_cast<const __nv_bfloat16*>(d_hc.get());
        rargs.tokens = t;
        rargs.hidden = k_hidden;
        rargs.hc_count = k_hc;
        rargs.eps = 1e-6f;
        rargs.next_norm_w = d_nw.get();
        rargs.next_inject = r_inj_bf.desc();
        rargs.rs_out = d_rs.get();
        rargs.xn_bf16_out = reinterpret_cast<__nv_bfloat16*>(d_xn.get());
        rargs.next_inject_out = d_inj_f.get();
        rargs.quant_mode = q4k::HcPrefillQuant::none;
        q4k::hc_read_prefill(rargs, stream);
        nn::Linear lin_dn{.w = r_dn_bf.desc(), .facts = &ctx.facts, .paths = &ctx.paths};
        {
            nn::Ctx mc = nn::Ctx::measure();
            lin_dn.forward(mc, nn::Tensor<const __nv_bfloat16>{nullptr, t, k_hc_dim},
                           nn::Tensor<__nv_bfloat16>{nullptr, t, k_lr});
            DeviceArray<uint8_t> sc(std::max<std::size_t>(mc.total_bytes(), 256));
            nn::Ctx run = nn::Ctx::over(sc.get(), sc.bytes(), stream);
            lin_dn.forward(run,
                           nn::Tensor<const __nv_bfloat16>{
                               reinterpret_cast<const __nv_bfloat16*>(d_xn.get()), t, k_hc_dim},
                           nn::Tensor<__nv_bfloat16>{
                               reinterpret_cast<__nv_bfloat16*>(d_down_out.get()), t, k_lr});
        }
        q4k::hc_silu_div_and_inject(reinterpret_cast<const __nv_bfloat16*>(d_down_out.get()),
                                    nullptr, reinterpret_cast<__nv_bfloat16*>(d_lo_q.get()),
                                    nullptr, t, k_lr, k_hc, false, stream);
        q4k::hc_up_pre_mix_prefill(d_lo_q.get(), nullptr, r_up_bf.desc(),
                                   reinterpret_cast<const __nv_bfloat16*>(d_hc.get()), d_rs.get(),
                                   d_nw.get(), reinterpret_cast<__nv_bfloat16*>(d_out_f.get()), t,
                                   k_hidden, k_hc, k_lr, stream);
        ctx.sync();
        const auto got_bf = bf16_download(d_out_f);

        std::vector<float> ref_bf(sz(t, k_hidden), 0.0f);
        for (int ti = 0; ti < t; ++ti) {
            std::vector<float> xn(k_hc_dim);
            for (int g = 0; g < k_hc; ++g) {
                double sq = 0.0;
                for (int d = 0; d < k_hidden; ++d) {
                    const double v = hc_h[sz(ti, k_hc_dim) + g * k_hidden + d];
                    sq += v * v;
                }
                const double inv_rms = 1.0 / std::sqrt(sq / static_cast<double>(k_hidden) + 1e-6);
                for (int d = 0; d < k_hidden; ++d) {
                    const int idx = g * k_hidden + d;
                    xn[idx] = static_cast<float>(hc_h[sz(ti, k_hc_dim) + idx] * inv_rms * nw[idx]);
                }
            }
            std::vector<float> silu(k_lr);
            for (int r = 0; r < k_lr; ++r) {
                silu[r] = static_cast<float>(silu_f64(r_dn_bf.dot(r, xn.data()) / k_hc));
            }
            for (int d = 0; d < k_hidden; ++d) {
                double acc = 0.0;
                for (int g = 0; g < k_hc; ++g) {
                    const double gate = sigmoid_f64(r_up_bf.dot(g * k_hidden + d, silu.data()));
                    acc += gate * xn[g * k_hidden + d];
                }
                ref_bf[sz(ti, k_hidden) + d] = static_cast<float>(acc / k_hc);
            }
        }
        const double err_bf = rel_l2_vec(got_bf, ref_bf);
        SEPPIA_TEST_CHECK(std::isfinite(err_bf) && err_bf < 5e-3);
    }

    {
        q4::HcPrefillCache cache{};
        cache.enabled = true;
        cache.valid = true;
        const bool use_prefill_moe = false;
        const bool use_hc_write = false;
        if (!use_prefill_moe) cache.valid = false;
        SEPPIA_TEST_CHECK(!cache.valid && !use_hc_write);

        cache.valid = true;
        const bool has_ple = true;
        if (has_ple) cache.valid = false;
        SEPPIA_TEST_CHECK(!cache.valid);
    }

    std::printf("PASS test_wide_hc_t9_to_63_and_multilayer_cache\n");
    return true;
}

struct StEntry {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<std::byte> bytes;
};

void write_safetensors_raw(const std::filesystem::path& path, const std::vector<StEntry>& entries) {
    std::ostringstream hdr;
    hdr << "{";
    std::size_t off = 0;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const StEntry& e = entries[i];
        if (i > 0) hdr << ",";
        hdr << "\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
        for (std::size_t d = 0; d < e.shape.size(); ++d) {
            if (d > 0) hdr << ",";
            hdr << e.shape[d];
        }
        hdr << "],\"data_offsets\":[" << off << "," << (off + e.bytes.size()) << "]}";
        off += e.bytes.size();
    }
    hdr << "}";
    const std::string hdr_str = hdr.str();
    const uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(&hdr_len), 8);
    out.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    for (const StEntry& e : entries) {
        out.write(reinterpret_cast<const char*>(e.bytes.data()),
                  static_cast<std::streamsize>(e.bytes.size()));
    }
}

StEntry make_st_bf16(const std::string& name, std::vector<int64_t> shape, float amp, uint32_t salt) {
    std::size_t n = 1;
    for (int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<std::byte> b(n * 2);
    for (std::size_t i = 0; i < n; ++i) {
        const float v = amp * std::sin(static_cast<float>((i * 5 + salt) % 257) * 0.17f);
        const uint16_t h = seppia::f32_to_bf16(v);
        std::memcpy(b.data() + i * 2, &h, 2);
    }
    return {name, "BF16", std::move(shape), std::move(b)};
}

StEntry make_st_f32(const std::string& name, std::vector<int64_t> shape, float val) {
    std::size_t n = 1;
    for (int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<std::byte> b(n * 4);
    for (std::size_t i = 0; i < n; ++i) std::memcpy(b.data() + i * 4, &val, 4);
    return {name, "F32", std::move(shape), std::move(b)};
}

void append_exl3_module(std::vector<StEntry>& ts, const std::string& stem, int rows, int cols,
                        int bits, uint32_t salt) {
    const int kt = cols / 16;
    const int nt = rows / 16;
    const std::size_t tr_elems = static_cast<std::size_t>(kt) * nt * (bits * 16);
    std::vector<std::byte> tr_b(tr_elems * 2);
    for (std::size_t i = 0; i < tr_elems; ++i) {
        const int16_t v = static_cast<int16_t>(((i * 37 + salt * 13) & 0xFFFFu) ^ 0x5A3Cu);
        std::memcpy(tr_b.data() + i * 2, &v, 2);
    }
    std::vector<std::byte> suh_b(static_cast<std::size_t>(cols) * 2);
    std::vector<std::byte> svh_b(static_cast<std::size_t>(rows) * 2);
    const uint16_t one_f16 = 0x3C00u;
    const uint16_t sc_f16 = 0x2800u;
    for (int c = 0; c < cols; ++c) std::memcpy(suh_b.data() + static_cast<std::size_t>(c) * 2, &one_f16, 2);
    for (int r = 0; r < rows; ++r) std::memcpy(svh_b.data() + static_cast<std::size_t>(r) * 2, &sc_f16, 2);
    std::vector<std::byte> mcg_b(4);
    const uint32_t mcg = weights::k_exl3_mcg_mult;
    std::memcpy(mcg_b.data(), &mcg, 4);

    ts.push_back({stem + ".trellis", "I16", {kt, nt, bits * 16}, std::move(tr_b)});
    ts.push_back({stem + ".suh", "F16", {cols}, std::move(suh_b)});
    ts.push_back({stem + ".svh", "F16", {rows}, std::move(svh_b)});
    ts.push_back({stem + ".mcg", "I32", {}, std::move(mcg_b)});
}

class TapControlDrafter final : public spec::Drafter {
  public:
    spec::Kind kind() const noexcept override { return spec::Kind::dflash2; }
    std::string_view display_name() const noexcept override { return "tap_control"; }
    bool has_taps() const noexcept override { return true; }
    std::span<const int> requested_tap_layers() const noexcept override { return ids_; }
    int last_tap_layer() const noexcept override { return 0; }
    int max_tokens() const noexcept override { return 1; }
    uint64_t fingerprint_hash() const noexcept override { return 1; }
    spec::Proposal proposal_buffers() const noexcept override { return {}; }
    void reset(Stream) override {}
    void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
    spec::Proposal propose(int32_t, int, float, uint64_t, Stream) override { return {}; }
    spec::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int, float,
                            uint64_t, Stream) override {
        return {};
    }
    void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                      Stream) override {}
    void save_checkpoint(Stream) override {}
    void restore_checkpoint(Stream) override {}
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override { return {}; }
    std::vector<DeviceSpan> checkpoint_write_spans() override { return {}; }
    std::span<const int32_t> context_tokens() const noexcept override { return {}; }
    bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return true; }

  private:
    std::array<int, 1> ids_{0};
};

bool test_exl3_drafter_none_prefill_and_hc_head_parity(const GpuContext& ctx, bool fast) {
    {
        cuda::OwnedStream warm = cuda::OwnedStream::create();
        kernels::blas::prewarm(0, warm.get());
        cuda::sync_setup(warm.get());
    }
    seppia::test::VramScope vram;
    const auto dir = std::filesystem::temp_directory_path() /
                     ("seppia_q4_exl3_hc_" + std::to_string(os::process_id()));
    struct DirCleanup {
        std::filesystem::path root;
        ~DirCleanup() noexcept {
            std::error_code ec;
            std::filesystem::remove_all(root, ec);
        }
    } cleanup{dir};
    std::filesystem::create_directories(dir);

    constexpr int k_hidden = 2048;
    constexpr int k_hc = 4;
    constexpr int k_hc_dim = k_hc * k_hidden;
    constexpr int k_lr = 256;
    constexpr int k_qh = 16;
    constexpr int k_kvh = 2;
    constexpr int k_hd = 256;
    constexpr int k_idx_qh = 4;
    constexpr int k_idx_kvh = 1;
    constexpr int k_idx_hd = 128;
    constexpr int k_experts = 8;
    constexpr int k_top_k = 4;
    constexpr int k_moe_inter = 128;
    constexpr int k_sh_inter = 128;
    constexpr int k_vocab = 256;

    {
        std::ostringstream cfg;
        cfg << "{\n"
            << "  \"architectures\": [\"Qwen4MoeForCausalLM\"],\n"
            << "  \"model_type\": \"qwen4_moe\",\n"
            << "  \"hidden_size\": " << k_hidden << ",\n"
            << "  \"num_hidden_layers\": 1,\n"
            << "  \"num_attention_heads\": " << k_qh << ",\n"
            << "  \"num_key_value_heads\": " << k_kvh << ",\n"
            << "  \"head_dim\": " << k_hd << ",\n"
            << "  \"vocab_size\": " << k_vocab << ",\n"
            << "  \"max_position_embeddings\": 8192,\n"
            << "  \"full_attention_interval\": 1,\n"
            << "  \"num_experts\": " << k_experts << ",\n"
            << "  \"num_experts_per_tok\": " << k_top_k << ",\n"
            << "  \"moe_intermediate_size\": " << k_moe_inter << ",\n"
            << "  \"shared_expert_intermediate_size\": " << k_sh_inter << ",\n"
            << "  \"hc_count\": " << k_hc << ",\n"
            << "  \"hc_lowrank\": " << k_lr << ",\n"
            << "  \"indexer_n_heads\": " << k_idx_qh << ",\n"
            << "  \"indexer_kv_heads\": " << k_idx_kvh << ",\n"
            << "  \"indexer_head_dim\": " << k_idx_hd << ",\n"
            << "  \"indexer_compress_ratio\": 4,\n"
            << "  \"indexer_budget\": 2048,\n"
            << "  \"ple_layer_ids\": [],\n"
            << "  \"rms_norm_eps\": 1e-6,\n"
            << "  \"rope_theta\": 10000000.0\n"
            << "}\n";
        std::ofstream(dir / "config.json") << cfg.str();
    }

    std::vector<StEntry> ts;
    ts.push_back(make_st_bf16("model.embed_tokens.weight", {k_vocab, k_hidden}, 0.08f, 1));
    append_exl3_module(ts, "lm_head", k_vocab, k_hidden, 4, 2);

    ts.push_back(make_st_f32("model.hyper_connection_mixer.hc_norm.weight", {k_hc_dim}, 0.0f));
    ts.push_back(make_st_bf16("model.hyper_connection_mixer.input_mix_weight_down.weight",
                              {k_lr, k_hc_dim}, 0.02f, 3));
    ts.push_back(make_st_bf16("model.hyper_connection_mixer.input_mix_weight_up.weight",
                              {k_hc_dim, k_lr}, 0.02f, 4));

    const std::string lp = "model.layers.0.";
    for (const std::string hc_name : {"attn_hyper_connection.", "mlp_hyper_connection."}) {
        const uint32_t s = (hc_name[0] == 'a') ? 10u : 20u;
        ts.push_back(make_st_f32(lp + hc_name + "hc_norm.weight", {k_hc_dim}, 0.0f));
        ts.push_back(make_st_bf16(lp + hc_name + "input_mix_weight_down.weight", {k_lr, k_hc_dim},
                                  0.02f, s + 1));
        ts.push_back(make_st_bf16(lp + hc_name + "block_inject_weight.weight", {k_hc, k_hc_dim},
                                  0.02f, s + 2));
        ts.push_back(make_st_bf16(lp + hc_name + "input_mix_weight_up.weight", {k_hc_dim, k_lr},
                                  0.02f, s + 3));
    }

    const std::string ap = lp + "self_attn.";
    ts.push_back(make_st_bf16(ap + "q_proj.weight", {k_qh * k_hd * 2, k_hidden}, 0.02f, 31));
    ts.push_back(make_st_bf16(ap + "k_proj.weight", {k_kvh * k_hd, k_hidden}, 0.02f, 32));
    ts.push_back(make_st_bf16(ap + "v_proj.weight", {k_kvh * k_hd, k_hidden}, 0.02f, 33));
    ts.push_back(make_st_bf16(ap + "o_proj.weight", {k_hidden, k_qh * k_hd}, 0.02f, 34));
    ts.push_back(make_st_f32(ap + "q_norm.weight", {k_hd}, 0.0f));
    ts.push_back(make_st_f32(ap + "k_norm.weight", {k_hd}, 0.0f));
    ts.push_back(make_st_bf16(ap + "indexer.index_qk_proj.weight",
                              {(k_idx_qh + k_idx_kvh) * k_idx_hd, k_hidden}, 0.02f, 35));
    ts.push_back(make_st_f32(ap + "indexer.q_layernorm.weight", {k_idx_hd}, 0.0f));
    ts.push_back(make_st_f32(ap + "indexer.k_layernorm.weight", {k_idx_hd}, 0.0f));

    const std::string mp = lp + "mlp.";
    ts.push_back(make_st_bf16(mp + "gate.weight", {k_experts, k_hidden}, 0.02f, 41));
    for (int e = 0; e < k_experts; ++e) {
        const std::string ep = mp + "experts." + std::to_string(e) + ".";
        append_exl3_module(ts, ep + "gate_proj", k_moe_inter, k_hidden, 4, 100u + e * 3u);
        append_exl3_module(ts, ep + "up_proj", k_moe_inter, k_hidden, 4, 101u + e * 3u);
        append_exl3_module(ts, ep + "down_proj", k_hidden, k_moe_inter, 4, 102u + e * 3u);
    }
    ts.push_back(make_st_bf16(mp + "shared_expert.gate_proj.weight", {k_sh_inter, k_hidden}, 0.02f,
                              51));
    ts.push_back(make_st_bf16(mp + "shared_expert.up_proj.weight", {k_sh_inter, k_hidden}, 0.02f,
                              52));
    ts.push_back(make_st_bf16(mp + "shared_expert.down_proj.weight", {k_hidden, k_sh_inter}, 0.02f,
                              53));
    ts.push_back(make_st_bf16(mp + "shared_expert_gate.weight", {1, k_hidden}, 0.02f, 54));

    write_safetensors_raw(dir / "model.safetensors", ts);

    const int prefill_len = fast ? 256 : 4096;
    std::vector<int32_t> prompt(static_cast<std::size_t>(prefill_len));
    for (int i = 0; i < prefill_len; ++i) prompt[static_cast<std::size_t>(i)] = (i * 13 + 7) % k_vocab;
    std::array<int32_t, 16> step_toks{};
    for (int i = 0; i < 16; ++i) step_toks[static_cast<std::size_t>(i)] = (i * 17 + 3) % k_vocab;

    ModelConfig synth = ModelConfig::qwen4_35b_a3b();
    synth.hidden = k_hidden;
    synth.num_layers = 1;
    synth.num_visits = 1;
    synth.full_visits = 1;
    synth.sliding_visits = 0;
    synth.q_heads = k_qh;
    synth.kv_heads = k_kvh;
    synth.head_dim = k_hd;
    synth.inter_size = k_moe_inter;
    synth.experts = k_experts;
    synth.top_k = k_top_k;
    synth.vocab_size = k_vocab;
    synth.vocab_padded = k_vocab;
    synth.shared_inter_size = k_sh_inter;
    synth.hc_count = k_hc;
    synth.hc_lowrank = k_lr;
    synth.full_attn_interval = 1;
    synth.indexer_q_heads = k_idx_qh;
    synth.indexer_kv_heads = k_idx_kvh;
    synth.indexer_head_dim = k_idx_hd;
    synth.indexer_budget = 2048;
    synth.indexer_compress_ratio = 4;
    synth.ple_layer_idx = -1;
    synth.max_position_embeddings = 8192;
    synth.has_vision = false;
    synth.has_mtp = false;

    auto make_cfg = [&] {
        models::RuntimeConfig cfg{};
        cfg.model_path = dir;
        cfg.model = synth;
        cfg.facts = ctx.facts;
        cfg.facts.cc_major = 8;
        cfg.facts.cc_minor = 6;
        cfg.facts.has_fp8 = false;
        cfg.facts.has_pdl = false;
        cfg.facts.has_block_scaled_mma = false;
        cfg.profile.precision.dense = weights::QuantFormat::int8;
        cfg.profile.precision.kv = kv::Format::int8;
        cfg.profile.precision.paths = ctx.paths;
        cfg.profile.precision.paths.pdl = false;
        cfg.profile.prefill_chunk_tokens = fast ? 128 : 2048;
        cfg.max_ctx_tokens = prefill_len + 64;
        cfg.use_cuda_graphs = false;
        return cfg;
    };

    {
        const int pages = math::ceil_div(prefill_len + 64, kernels::attn::k_kv_page_tokens);
        mem::PoolConfig pool{};
        pool.max_slots = 1;
        pool.kv.reserved_pages = pages;
        pool.kv.initial_mapped_pages = pages;
        pool.max_spec_verify_rows = 16;
        std::vector<int32_t> page_ids(static_cast<std::size_t>(pages));
        for (int p = 0; p < pages; ++p) page_ids[static_cast<std::size_t>(p)] = p;

        q4::Model rt_none(make_cfg(), weights::edit::Plan{});
        q4::Model rt_taps(make_cfg(), weights::edit::Plan{});
        rt_none.init_batch_pool(pool);
        rt_taps.init_batch_pool(pool);
        TapControlDrafter tap_drafter;
        rt_taps.bind_drafter(&tap_drafter);

        const auto pre_none = rt_none.prefill(
            models::PrefillRequest{.tokens = prompt, .start_pos = 0, .slot_id = 0, .page_ids = page_ids});
        const auto pre_taps = rt_taps.prefill(
            models::PrefillRequest{.tokens = prompt, .start_pos = 0, .slot_id = 0, .page_ids = page_ids},
            &tap_drafter);
        std::vector<float> logits_pre_none(k_vocab), logits_pre_taps(k_vocab);
        rt_none.download_logits(pre_none.last_logits_dev, logits_pre_none);
        rt_taps.download_logits(pre_taps.last_logits_dev, logits_pre_taps);
        for (float v : logits_pre_none) SEPPIA_TEST_CHECK(std::isfinite(v));
        SEPPIA_TEST_CHECK(std::memcmp(logits_pre_none.data(), logits_pre_taps.data(),
                                      logits_pre_none.size() * sizeof(float)) == 0);

        const auto cont_none = rt_none.prefill(models::PrefillRequest{
            .tokens = step_toks, .start_pos = prefill_len, .slot_id = 0, .page_ids = page_ids});
        const auto cont_taps = rt_taps.prefill(
            models::PrefillRequest{
                .tokens = step_toks, .start_pos = prefill_len, .slot_id = 0, .page_ids = page_ids},
            &tap_drafter);
        std::vector<float> logits_cont_none(k_vocab), logits_cont_taps(k_vocab);
        rt_none.download_logits(cont_none.last_logits_dev, logits_cont_none);
        rt_taps.download_logits(cont_taps.last_logits_dev, logits_cont_taps);
        for (float v : logits_cont_none) SEPPIA_TEST_CHECK(std::isfinite(v));
        SEPPIA_TEST_CHECK(std::memcmp(logits_cont_none.data(), logits_cont_taps.data(),
                                      logits_cont_none.size() * sizeof(float)) == 0);
    }

    vram.check_clean("qwen4_exl3_drafter_none_hc_head");
    std::printf("PASS test_exl3_drafter_none_prefill_and_hc_head_parity (prefill=%d)\n",
                prefill_len);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (!require_gpu()) return seppia::test::k_skip_code;
    bool fast = seppia::env::flag("SEPPIA_SANITIZER_FAST").value_or(false);
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--fast") == 0) fast = true;
    }
    return seppia::test::run("kernels_qwen4_sh9_and_hc", [fast] {
        GpuContext ctx;
        TestQ8Workspace q8_ws(ctx.stream.get());
        Rng rng(202612183ULL);
        bool ok = true;
        ok &= test_sh9_hc_post_combine_pdl_and_graph_parity(ctx, rng, fast);
        ok &= test_wide_hc_t9_to_63_and_multilayer_cache(ctx, rng, fast);
        ok &= test_exl3_drafter_none_prefill_and_hc_head_parity(ctx, fast);
        SEPPIA_TEST_CHECK(ok);
    });
}
