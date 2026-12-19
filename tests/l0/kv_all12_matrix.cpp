#include "core/perf.h"
#include "kernels/attn/attn.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/attn/mla.h"
#include "l0_common.h"
#include "models/inkling2/arch.h"
#include "seppia/kv.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace attn = seppia::kernels::attn;

constexpr int k_ink_hq = seppia::models::inkling2::k_q_heads;
constexpr int k_ink_hkv = seppia::models::inkling2::k_kv_heads;
constexpr int k_ink_d = seppia::models::inkling2::k_head_dim;
constexpr int k_ink_drel = attn::k_rel_dim;
constexpr int k_ink_ext = attn::k_rel_extent;
constexpr int k_ink_win = attn::k_window;
constexpr int k_ink_r = attn::k_proj_cols_full;
constexpr int k_ink_off_gate = 3072;
constexpr int k_ink_off_rel = 6144;
constexpr int k_ink_off_sink = 6528;
constexpr int k_ink_off_k = 6552;
constexpr int k_ink_off_v = 7576;
constexpr int k_ink_off_kdyn = 8600;
constexpr double k_ink_qk_clip = 22.627416997969522;
constexpr double k_ink_rel_clip = 8.0;

constexpr std::array<kv::Format, 12> k_all12_formats = {
    kv::Format::bf16,   kv::Format::fp8,    kv::Format::int8,   kv::Format::k8v4,
    kv::Format::int4,   kv::Format::fp4,    kv::Format::tq4,    kv::Format::tq3,
    kv::Format::seal4,  kv::Format::seal42, kv::Format::seal3,  kv::Format::seal2,
};

constexpr std::array<kv::Format, 7> k_gqa_formats = {
    kv::Format::bf16,  kv::Format::fp8,    kv::Format::int8, kv::Format::seal4,
    kv::Format::seal42, kv::Format::seal3, kv::Format::seal2,
};

struct ParityBar {
    double max_rel;
    double min_cos;
};

ParityBar inkling_bar(kv::Format fmt) noexcept {
    switch (fmt) {
        case kv::Format::bf16:   return {2e-2, 0.9998};
        case kv::Format::fp8:    return {6e-2, 0.9980};
        case kv::Format::int8:   return {5e-2, 0.9985};
        case kv::Format::k8v4:   return {0.22, 0.9750};
        case kv::Format::int4:   return {0.28, 0.9550};
        case kv::Format::fp4:    return {0.28, 0.9550};
        case kv::Format::tq4:    return {0.25, 0.9650};
        case kv::Format::tq3:    return {0.35, 0.9300};
        case kv::Format::seal4:  return {0.25, 0.9650};
        case kv::Format::seal42: return {0.32, 0.9400};
        case kv::Format::seal3:  return {0.30, 0.9500};
        case kv::Format::seal2:  return {0.38, 0.9150};
    }
    return {0.1, 0.99};
}

ParityBar gqa_bar(kv::Format fmt) noexcept {
    switch (fmt) {
        case kv::Format::bf16:   return {1.5e-2, 0.9999};
        case kv::Format::fp8:    return {6e-2, 0.9980};
        case kv::Format::int8:   return {3e-2, 0.9995};
        case kv::Format::seal4:  return {0.20, 0.9750};
        case kv::Format::seal42: return {0.28, 0.9550};
        case kv::Format::seal3:  return {0.22, 0.9700};
        case kv::Format::seal2:  return {0.32, 0.9400};
        default:                 return {0.1, 0.99};
    }
}

void assert_no_perf_notes(const char* tag) {
    const auto notes = perf::state().snapshot_notes();
    if (!notes.empty()) {
        std::fprintf(stderr, "FAIL %s: unexpected perf notes (%zu):\n", tag, notes.size());
        for (const auto& [k, v] : notes) {
            std::fprintf(stderr, "  note %s count=%llu\n", k.c_str(),
                         static_cast<unsigned long long>(v));
        }
        SEPPIA_TEST_CHECK(notes.empty());
    }
}

void clip_rows_f64(std::vector<double>& x, int rows, int dim, double lim) noexcept {
    for (int r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (int d = 0; d < dim; ++d) {
            const double v = x[static_cast<std::size_t>(r) * dim + d];
            ss += v * v;
        }
        const double f = std::min(1.0, lim / (std::sqrt(ss) + 1e-6));
        for (int d = 0; d < dim; ++d) x[static_cast<std::size_t>(r) * dim + d] *= f;
    }
}

void make_ink_kv_rows(Rng& rng, int rows, std::vector<float>& rk, std::vector<float>& rv) {
    rk.resize(static_cast<std::size_t>(rows) * k_ink_hkv * k_ink_d);
    rv.resize(rk.size());
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < k_ink_hkv; ++g) {
            std::vector<double> kv(k_ink_d), vv(k_ink_d);
            const double scale = rng.uniform(0.5, 2.5);
            double sk = 0.0;
            double sv = 0.0;
            for (int d = 0; d < k_ink_d; ++d) {
                kv[d] = rng.normal() * scale;
                vv[d] = rng.normal();
                sk += kv[d] * kv[d];
                sv += vv[d] * vv[d];
            }
            const double fk = std::min(1.0, k_ink_qk_clip / (std::sqrt(sk) + 1e-6));
            const double fv = 1.0 / std::sqrt(sv / k_ink_d + 1e-6);
            const std::size_t base = (static_cast<std::size_t>(r) * k_ink_hkv + g) * k_ink_d;
            for (int d = 0; d < k_ink_d; ++d) {
                rk[base + d] = round_bf16_f32(static_cast<float>(kv[d] * fk));
                rv[base + d] = round_bf16_f32(static_cast<float>(vv[d] * fv));
            }
        }
    }
}

std::vector<double> ink_attend_ref(const std::vector<float>& q, const std::vector<float>& rel,
                                   const std::vector<float>& proj, const std::vector<float>& K,
                                   const std::vector<float>& V, int tokens, int pos0, int kv_len,
                                   int window, const std::vector<int>* kpos = nullptr) {
    std::vector<double> out(static_cast<std::size_t>(tokens) * k_ink_hq * k_ink_d, 0.0);
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(k_ink_d));
    std::vector<double> scores(static_cast<std::size_t>(kv_len));
    for (int t = 0; t < tokens; ++t) {
        const int qp = pos0 + t;
        for (int h = 0; h < k_ink_hq; ++h) {
            const int g = h / attn::k_gqa;
            const std::size_t q_off = (static_cast<std::size_t>(t) * k_ink_hq + h) * k_ink_d;
            const double sink =
                static_cast<double>(proj[static_cast<std::size_t>(t) * k_ink_r + k_ink_off_sink + h]);
            double mx = sink;
            for (int j = 0; j < kv_len; ++j) {
                const int kp = kpos ? (*kpos)[static_cast<std::size_t>(j)] : j;
                const int dist = qp - kp;
                const bool valid = kp >= 0 && dist >= 0 && (window == 0 || dist < window);
                if (!valid) {
                    scores[static_cast<std::size_t>(j)] = -INFINITY;
                    continue;
                }
                const std::size_t k_off = (static_cast<std::size_t>(j) * k_ink_hkv + g) * k_ink_d;
                double dot = 0.0;
                for (int d = 0; d < k_ink_d; ++d) {
                    dot += static_cast<double>(q[q_off + d]) * static_cast<double>(K[k_off + d]);
                }
                const double rb =
                    dist < k_ink_ext
                        ? static_cast<double>(
                              rel[(static_cast<std::size_t>(t) * k_ink_hq + h) * k_ink_ext + dist])
                        : 0.0;
                scores[static_cast<std::size_t>(j)] = dot * inv_sqrt_d + rb;
                mx = std::max(mx, scores[static_cast<std::size_t>(j)]);
            }
            double den = std::exp(sink - mx);
            std::array<double, k_ink_d> acc{};
            for (int j = 0; j < kv_len; ++j) {
                const double s = scores[static_cast<std::size_t>(j)];
                if (s == -INFINITY) continue;
                const double e = std::exp(s - mx);
                den += e;
                const std::size_t v_off = (static_cast<std::size_t>(j) * k_ink_hkv + g) * k_ink_d;
                for (int d = 0; d < k_ink_d; ++d) acc[d] += e * static_cast<double>(V[v_off + d]);
            }
            for (int d = 0; d < k_ink_d; ++d) {
                const double gate = sigmoid_f64(static_cast<double>(
                    proj[static_cast<std::size_t>(t) * k_ink_r + k_ink_off_gate + h * k_ink_d + d]));
                out[q_off + d] = (acc[d] / den) * gate;
            }
        }
    }
    return out;
}

void test_inkling2_all12_kv(const GpuContext& ctx, Rng& rng) {
    SEPPIA_TEST_EQ(k_all12_formats.size(), kv::k_format_names.size());
    for (kv::Format fmt : k_all12_formats) {
        perf::state().reset();
        const bool sealed = kv::is_sealed(fmt);
        const int n_ctx = sealed ? 517 : 256;
        const int cap = ((n_ctx + 31) / 16) * 16;
        const int pre_t = 32;
        const int pre_pos0 = n_ctx - pre_t;

        std::vector<float> rk, rv;
        make_ink_kv_rows(rng, n_ctx, rk, rv);
        DeviceArray<uint16_t> drk(to_bf16(rk)), drv(to_bf16(rv));

        DeviceArray<uint8_t> dk(kv::k_bytes(fmt, cap));
        DeviceArray<uint8_t> dv(kv::v_bytes(fmt, cap));
        DeviceArray<uint8_t> daux(std::max<std::size_t>(kv::aux_bytes(fmt, cap), 1u));
        DeviceArray<uint16_t> dks(sealed ? kv::seal_sink_visit_bytes() / 2 : 1u);
        DeviceArray<uint16_t> dvs(sealed ? kv::seal_sink_visit_bytes() / 2 : 1u);
        DeviceArray<uint16_t> dkw(sealed ? kv::seal_win_visit_bytes() / 2 : 1u);
        DeviceArray<uint16_t> dvw(sealed ? kv::seal_win_visit_bytes() / 2 : 1u);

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

        const auto q_pre = randn_bf16(rng, static_cast<std::size_t>(pre_t) * k_ink_hq * k_ink_d, 1.0);
        const auto rel_pre =
            randn_bf16(rng, static_cast<std::size_t>(pre_t) * k_ink_hq * k_ink_ext, 1.0);
        std::vector<float> proj_pre(static_cast<std::size_t>(pre_t) * k_ink_r, 0.0f);
        for (int t = 0; t < pre_t; ++t) {
            for (int c = 0; c < k_ink_hq * k_ink_d; ++c) {
                proj_pre[static_cast<std::size_t>(t) * k_ink_r + k_ink_off_gate + c] =
                    round_bf16_f32(static_cast<float>(rng.normal()));
            }
            for (int h = 0; h < k_ink_hq; ++h) {
                proj_pre[static_cast<std::size_t>(t) * k_ink_r + k_ink_off_sink + h] =
                    round_bf16_f32(static_cast<float>(rng.normal() * 1.5));
            }
        }
        DeviceArray<uint16_t> dq(to_bf16(q_pre)), drel(to_bf16(rel_pre)),
            dproj_pre(to_bf16(proj_pre)),
            dout_pre(static_cast<std::size_t>(pre_t) * k_ink_hq * k_ink_d);

        attn::Prefill pf{};
        pf.q = dq.get();
        pf.k = dk.get();
        pf.v = dv.get();
        if (sealed) {
            pf.aux = daux.get();
            pf.k_sink = dks.get();
            pf.v_sink = dvs.get();
            pf.k_win = dkw.get();
            pf.v_win = dvw.get();
        }
        pf.format = fmt;
        pf.kv_len = n_ctx;
        pf.tokens = pre_t;
        pf.pos0 = pre_pos0;
        pf.window = 0;
        pf.rel = drel.get();
        pf.proj = dproj_pre.get();
        pf.proj_ld = k_ink_r;
        pf.out = dout_pre.get();
        attn::prefill(pf, ctx.facts, ctx.paths, ctx.stream.get());
        ctx.sync();

        const auto ref_pre =
            ink_attend_ref(q_pre, rel_pre, proj_pre, rk, rv, pre_t, pre_pos0, n_ctx, 0);
        const auto got_pre = bf16_download(dout_pre);
        const double pre_rel = rel_l2(got_pre, ref_pre);
        const double pre_cos = cosine(got_pre, ref_pre);
        const ParityBar bar = inkling_bar(fmt);
        std::printf("  ink12 %-6s prefill ctx=%d: rel_l2=%.4f cos=%.5f\n",
                    std::string(kv::name_of(fmt)).c_str(), n_ctx, pre_rel, pre_cos);
        SEPPIA_TEST_CHECK(pre_rel <= bar.max_rel && pre_cos >= bar.min_cos);

        const int m = 4;
        const int p0 = n_ctx;
        std::vector<float> proj_dec(static_cast<std::size_t>(m) * k_ink_r, 0.0f);
        for (int mi = 0; mi < m; ++mi) {
            for (int r = 0; r < k_ink_r; ++r) {
                double s = 1.0;
                if (r >= k_ink_off_rel && r < k_ink_off_sink) s = 2.0;
                else if (r >= k_ink_off_sink && r < k_ink_off_k) s = 1.5;
                else if (r >= k_ink_off_kdyn) s = 0.25;
                proj_dec[static_cast<std::size_t>(mi) * k_ink_r + r] =
                    round_bf16_f32(static_cast<float>(rng.normal() * s));
            }
        }
        auto q_scale = randn(rng, k_ink_hq * k_ink_d, 0.3, 1.0);
        auto r_scale = randn(rng, k_ink_hq * k_ink_drel, 0.3, 1.0);
        for (float& v : q_scale) v = round_bf16_f32(v);
        for (float& v : r_scale) v = round_bf16_f32(v);
        auto rel_proj = randn_bf16(rng, k_ink_drel * k_ink_ext, 0.4);
        std::vector<float> kconv(4 * k_ink_hkv * k_ink_d, 0.0f);
        std::vector<float> vconv(4 * k_ink_hkv * k_ink_d, 0.0f);
        for (int c = 0; c < k_ink_hkv * k_ink_d; ++c) {
            kconv[static_cast<std::size_t>(3) * k_ink_hkv * k_ink_d + c] = 1.0f;
            vconv[static_cast<std::size_t>(3) * k_ink_hkv * k_ink_d + c] = 1.0f;
        }
        std::vector<float> ck0(3 * k_ink_hkv * k_ink_d, 0.0f);
        std::vector<float> cv0(3 * k_ink_hkv * k_ink_d, 0.0f);

        DeviceArray<float> dproj_dec(proj_dec), dqs(q_scale), drs(r_scale), drp(rel_proj),
            dkc(kconv), dvc(vconv), dck(ck0), dcv(cv0);
        DeviceArray<int64_t> dpos(std::vector<int64_t>{p0});
        DeviceArray<uint16_t> dout_dec(static_cast<std::size_t>(m) * k_ink_hq * k_ink_d);
        const attn::WorkspaceBytes wb = attn::workspace_bytes(ctx.facts, ctx.paths, m, cap, fmt);
        DeviceArray<uint8_t> dsc(std::max<std::size_t>(wb.scratch_bytes, 256u));
        DeviceArray<uint32_t> dcnt(std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64u));

        attn::Decode dec{};
        dec.proj = dproj_dec.get();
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
        dec.out = dout_dec.get();
        attn::decode(dec, ctx.facts, ctx.paths, ctx.stream.get());

        if (sealed) {
            attn::SealStep st{};
            st.format = fmt;
            st.pos = dpos.get();
            st.m = m;
            st.full_visits = 1;
            st.k_cache[0] = dk.get();
            st.v_cache[0] = dv.get();
            st.aux_cache[0] = daux.get();
            st.k_win[0] = dkw.get();
            st.v_win[0] = dvw.get();
            attn::seal_step(st, ctx.stream.get());
        }
        ctx.sync();

        std::vector<float> rk_full = rk;
        std::vector<float> rv_full = rv;
        rk_full.resize(static_cast<std::size_t>(p0 + m) * k_ink_hkv * k_ink_d);
        rv_full.resize(rk_full.size());
        std::vector<float> q_dec(static_cast<std::size_t>(m) * k_ink_hq * k_ink_d);
        std::vector<float> rel_dec(static_cast<std::size_t>(m) * k_ink_hq * k_ink_ext);
        for (int mi = 0; mi < m; ++mi) {
            const int p = p0 + mi;
            const double tau = 1.0 + 0.1 * std::log(std::max((p + 1) / 8192.0, 1.0));
            std::vector<double> qm(k_ink_hq * k_ink_d), rm(k_ink_hq * k_ink_drel),
                km(k_ink_hkv * k_ink_d), vm(k_ink_hkv * k_ink_d);
            for (int i = 0; i < k_ink_hq * k_ink_d; ++i) {
                qm[i] = proj_dec[static_cast<std::size_t>(mi) * k_ink_r + i] * q_scale[i];
            }
            for (int i = 0; i < k_ink_hq * k_ink_drel; ++i) {
                rm[i] = proj_dec[static_cast<std::size_t>(mi) * k_ink_r + k_ink_off_rel + i] *
                        r_scale[i];
            }
            for (int i = 0; i < k_ink_hkv * k_ink_d; ++i) {
                km[i] = proj_dec[static_cast<std::size_t>(mi) * k_ink_r + k_ink_off_k + i];
                vm[i] = proj_dec[static_cast<std::size_t>(mi) * k_ink_r + k_ink_off_v + i];
            }
            clip_rows_f64(qm, k_ink_hq, k_ink_d, k_ink_qk_clip);
            clip_rows_f64(rm, k_ink_hq, k_ink_drel, k_ink_rel_clip);
            clip_rows_f64(km, k_ink_hkv, k_ink_d, k_ink_qk_clip);
            for (int g = 0; g < k_ink_hkv; ++g) {
                double sv = 0.0;
                for (int d = 0; d < k_ink_d; ++d) {
                    const double v = vm[static_cast<std::size_t>(g) * k_ink_d + d];
                    sv += v * v;
                }
                const double inv = 1.0 / std::sqrt(sv / k_ink_d + 1e-6);
                for (int d = 0; d < k_ink_d; ++d) {
                    const std::size_t off = (static_cast<std::size_t>(p) * k_ink_hkv + g) * k_ink_d + d;
                    rk_full[off] = round_bf16_f32(static_cast<float>(km[static_cast<std::size_t>(g) * k_ink_d + d]));
                    rv_full[off] = round_bf16_f32(static_cast<float>(vm[static_cast<std::size_t>(g) * k_ink_d + d] * inv));
                }
            }
            for (int i = 0; i < k_ink_hq * k_ink_d; ++i) {
                q_dec[static_cast<std::size_t>(mi) * k_ink_hq * k_ink_d + i] =
                    static_cast<float>(rbf(rbf(qm[i]) * tau));
            }
            for (int h = 0; h < k_ink_hq; ++h) {
                for (int d = 0; d < k_ink_ext; ++d) {
                    double s = 0.0;
                    for (int j = 0; j < k_ink_drel; ++j) {
                        s += rbf(rbf(rm[static_cast<std::size_t>(h) * k_ink_drel + j]) * tau) *
                             rbf(rel_proj[static_cast<std::size_t>(j) * k_ink_ext + d]);
                    }
                    rel_dec[(static_cast<std::size_t>(mi) * k_ink_hq + h) * k_ink_ext + d] =
                        static_cast<float>(rbf(s));
                }
            }
        }
        const auto ref_dec =
            ink_attend_ref(q_dec, rel_dec, proj_dec, rk_full, rv_full, m, p0, p0 + m, 0);
        const auto got_dec = bf16_download(dout_dec);
        const double dec_rel = rel_l2(got_dec, ref_dec);
        const double dec_cos = cosine(got_dec, ref_dec);
        std::printf("  ink12 %-6s decode  p0=%d m=%d: rel_l2=%.4f cos=%.5f\n",
                    std::string(kv::name_of(fmt)).c_str(), p0, m, dec_rel, dec_cos);
        SEPPIA_TEST_CHECK(dec_rel <= bar.max_rel && dec_cos >= bar.min_cos);
        assert_no_perf_notes("inkling2_all12");
    }
}

void test_inkling2_swa_ring(const GpuContext& ctx, Rng& rng) {
    perf::state().reset();
    const int pos0 = 1300;
    const int tokens = 64;
    const int l_len = k_ink_win + tokens;
    const int kpos_rows = ((l_len + 63) / 64) * 64;

    std::vector<float> ring_k, ring_v;
    make_ink_kv_rows(rng, k_ink_win, ring_k, ring_v);
    std::vector<int64_t> ring_pos(k_ink_win, -1);
    for (int p = pos0 - k_ink_win; p < pos0; ++p) ring_pos[p % k_ink_win] = p;

    std::vector<float> new_k, new_v;
    make_ink_kv_rows(rng, tokens, new_k, new_v);
    std::vector<float> K(static_cast<std::size_t>(l_len) * k_ink_hkv * k_ink_d);
    std::vector<float> V(K.size());
    std::vector<int> kpos(l_len);
    for (int i = 0; i < k_ink_win; ++i) {
        const int slot = (pos0 + i) % k_ink_win;
        std::copy_n(&ring_k[static_cast<std::size_t>(slot) * k_ink_hkv * k_ink_d],
                    k_ink_hkv * k_ink_d, &K[static_cast<std::size_t>(i) * k_ink_hkv * k_ink_d]);
        std::copy_n(&ring_v[static_cast<std::size_t>(slot) * k_ink_hkv * k_ink_d],
                    k_ink_hkv * k_ink_d, &V[static_cast<std::size_t>(i) * k_ink_hkv * k_ink_d]);
        kpos[i] = static_cast<int>(ring_pos[slot]);
    }
    std::copy(new_k.begin(), new_k.end(),
              K.begin() + static_cast<std::ptrdiff_t>(k_ink_win) * k_ink_hkv * k_ink_d);
    std::copy(new_v.begin(), new_v.end(),
              V.begin() + static_cast<std::ptrdiff_t>(k_ink_win) * k_ink_hkv * k_ink_d);
    for (int t = 0; t < tokens; ++t) kpos[k_ink_win + t] = pos0 + t;

    std::vector<uint16_t> rows_k(K.size(), 0u), rows_v(V.size(), 0u);
    const auto new_k_bf = to_bf16(new_k);
    const auto new_v_bf = to_bf16(new_v);
    std::copy(new_k_bf.begin(), new_k_bf.end(),
              rows_k.begin() + static_cast<std::ptrdiff_t>(k_ink_win) * k_ink_hkv * k_ink_d);
    std::copy(new_v_bf.begin(), new_v_bf.end(),
              rows_v.begin() + static_cast<std::ptrdiff_t>(k_ink_win) * k_ink_hkv * k_ink_d);

    DeviceArray<uint16_t> drk(to_bf16(ring_k)), drv(to_bf16(ring_v)), dkr(rows_k), dvr(rows_v);
    DeviceArray<int64_t> drpos(ring_pos);
    DeviceArray<int32_t> dkp(kpos_rows), dbounds(static_cast<std::size_t>(kpos_rows / 64) * 4);
    attn::ring_gather(drk.get(), drv.get(), drpos.get(), pos0, tokens, dkr.get(), dvr.get(),
                      dkp.get(), kpos_rows, ctx.stream.get());
    attn::key_tile_bounds(dkp.get(), l_len, dbounds.get(), ctx.stream.get());

    const auto q_in = randn_bf16(rng, static_cast<std::size_t>(tokens) * k_ink_hq * k_ink_d, 1.0);
    const auto rel_in =
        randn_bf16(rng, static_cast<std::size_t>(tokens) * k_ink_hq * k_ink_ext, 1.0);
    std::vector<float> proj_in(static_cast<std::size_t>(tokens) * k_ink_r, 0.0f);
    for (int t = 0; t < tokens; ++t) {
        for (int c = 0; c < k_ink_hq * k_ink_d; ++c) {
            proj_in[static_cast<std::size_t>(t) * k_ink_r + k_ink_off_gate + c] =
                round_bf16_f32(static_cast<float>(rng.normal()));
        }
        for (int h = 0; h < k_ink_hq; ++h) {
            proj_in[static_cast<std::size_t>(t) * k_ink_r + k_ink_off_sink + h] =
                round_bf16_f32(static_cast<float>(rng.normal() * 1.5));
        }
    }
    DeviceArray<uint16_t> dq(to_bf16(q_in)), drel(to_bf16(rel_in)), dproj(to_bf16(proj_in)),
        dout(static_cast<std::size_t>(tokens) * k_ink_hq * k_ink_d);

    attn::Prefill pf{};
    pf.q = dq.get();
    pf.k = dkr.get();
    pf.v = dvr.get();
    pf.format = kv::Format::bf16;
    pf.kpos = dkp.get();
    pf.bounds = dbounds.get();
    pf.kv_len = l_len;
    pf.tokens = tokens;
    pf.pos0 = pos0;
    pf.window = k_ink_win;
    pf.rel = drel.get();
    pf.proj = dproj.get();
    pf.proj_ld = k_ink_r;
    pf.out = dout.get();
    attn::prefill(pf, ctx.facts, ctx.paths, ctx.stream.get());
    attn::ring_update(dkr.get(), dvr.get(), pos0, tokens, drk.get(), drv.get(), drpos.get(),
                      ctx.stream.get());
    ctx.sync();

    const auto ref =
        ink_attend_ref(q_in, rel_in, proj_in, K, V, tokens, pos0, l_len, k_ink_win, &kpos);
    const auto got = bf16_download(dout);
    const double rel = rel_l2(got, ref);
    const double cos = cosine(got, ref);
    std::printf("  ink_swa ring pos0=%d T=%d: rel_l2=%.5f cos=%.6f\n", pos0, tokens, rel, cos);
    SEPPIA_TEST_CHECK(rel < 1.5e-2 && cos > 0.9998);
    const auto updated_pos = drpos.download();
    for (int t = 0; t < tokens; ++t) {
        SEPPIA_TEST_EQ(updated_pos[(pos0 + t) % k_ink_win], static_cast<int64_t>(pos0 + t));
    }
    assert_no_perf_notes("inkling2_swa_ring");
}

std::vector<double> cpu_gqa_ref(const attn::GqaShape& shape, const std::vector<float>& q,
                                const std::vector<float>& k, const std::vector<float>& v,
                                int tokens, int pos0,
                                const std::vector<std::vector<int>>* sparse_keys = nullptr) {
    const int hq = shape.q_heads;
    const int hkv = shape.kv_heads;
    const int d_dim = shape.head_dim;
    const int gqa = hq / hkv;
    const double scale = 1.0 / std::sqrt(static_cast<double>(d_dim));
    std::vector<double> out(static_cast<std::size_t>(tokens) * hq * d_dim, 0.0);
    for (int ti = 0; ti < tokens; ++ti) {
        const int ctx = pos0 + ti + 1;
        std::vector<int> keys;
        if (sparse_keys != nullptr) {
            keys = (*sparse_keys)[static_cast<std::size_t>(ti)];
        } else {
            keys.resize(static_cast<std::size_t>(ctx));
            std::iota(keys.begin(), keys.end(), 0);
        }
        for (int h = 0; h < hq; ++h) {
            const int g = h / gqa;
            const std::size_t q_off = (static_cast<std::size_t>(ti) * hq + h) * d_dim;
            double mx = -1e300;
            std::vector<double> logits(keys.size(), 0.0);
            for (std::size_t j = 0; j < keys.size(); ++j) {
                const std::size_t k_off = (static_cast<std::size_t>(keys[j]) * hkv + g) * d_dim;
                double dot = 0.0;
                for (int d = 0; d < d_dim; ++d) {
                    dot += static_cast<double>(q[q_off + d]) * static_cast<double>(k[k_off + d]);
                }
                logits[j] = dot * scale;
                mx = std::max(mx, logits[j]);
            }
            double l = 0.0;
            std::vector<double> probs(keys.size(), 0.0);
            for (std::size_t j = 0; j < keys.size(); ++j) {
                probs[j] = std::exp(logits[j] - mx);
                l += probs[j];
            }
            const double inv_l = l > 0.0 ? (1.0 / l) : 0.0;
            for (int d = 0; d < d_dim; ++d) {
                double acc = 0.0;
                for (std::size_t j = 0; j < keys.size(); ++j) {
                    acc += probs[j] *
                           static_cast<double>(
                               v[(static_cast<std::size_t>(keys[j]) * hkv + g) * d_dim + d]);
                }
                out[q_off + d] = acc * inv_l;
            }
        }
    }
    return out;
}

struct GqaKvBuffers {
    DeviceArray<uint8_t> k_cache, v_cache, aux_cache;
    DeviceArray<uint16_t> k_sink, v_sink, k_win, v_win;
    bool sealed = false;

    GqaKvBuffers(kv::Format fmt, int max_tokens, const attn::GqaShape& shape)
        : sealed(kv::is_sealed(fmt)) {
        k_cache = DeviceArray<uint8_t>(attn::gqa_k_bytes(fmt, max_tokens, shape.kv_heads, shape.head_dim));
        v_cache = DeviceArray<uint8_t>(attn::gqa_v_bytes(fmt, max_tokens, shape.kv_heads, shape.head_dim));
        const std::size_t aux_b = attn::gqa_aux_bytes(fmt, max_tokens, shape.kv_heads, shape.head_dim);
        aux_cache = DeviceArray<uint8_t>(std::max<std::size_t>(aux_b, 1u));
        if (sealed) {
            const std::size_t se = attn::gqa_seal_sink_bytes(shape.kv_heads, shape.head_dim) / 2;
            const std::size_t we = attn::gqa_seal_win_bytes(shape.kv_heads, shape.head_dim) / 2;
            k_sink = DeviceArray<uint16_t>(se);
            v_sink = DeviceArray<uint16_t>(se);
            k_win = DeviceArray<uint16_t>(we);
            v_win = DeviceArray<uint16_t>(we);
        }
    }

    template <class T>
    void bind(T& args, kv::Format fmt) noexcept {
        args.k_cache = k_cache.get();
        args.v_cache = v_cache.get();
        args.aux_cache = (fmt == kv::Format::bf16) ? nullptr : aux_cache.get();
        if (sealed) {
            args.k_sink = k_sink.get();
            args.v_sink = v_sink.get();
            args.k_win = k_win.get();
            args.v_win = v_win.get();
        }
    }
};

void test_gqa_geometries_and_seal_tail(const GpuContext& ctx, Rng& rng) {
    for (kv::Format fmt : k_all12_formats) {
        const bool expected =
            std::find(k_gqa_formats.begin(), k_gqa_formats.end(), fmt) != k_gqa_formats.end();
        SEPPIA_TEST_EQ(attn::gqa_supports_kv_format(fmt), expected);
    }

    struct GeomCase {
        const char* tag;
        attn::GqaShape shape;
    };
    const std::array<GeomCase, 2> geoms = {{
        {"qwen4_gqa8", attn::GqaShape{.q_heads = 16, .kv_heads = 2, .head_dim = 256}},
        {"nemochonk_mqa16", attn::GqaShape{.q_heads = 16, .kv_heads = 1, .head_dim = 256}},
    }};

    for (const GeomCase& g : geoms) {
        for (kv::Format fmt : k_gqa_formats) {
            perf::state().reset();
            const bool sealed = kv::is_sealed(fmt);
            const int total_ctx = sealed ? 517 : 261;
            const int m_dec = 4;
            const int pre_tail = 32;
            const int pre_pos0 = total_ctx - pre_tail;
            const int dec_pos0 = total_ctx - m_dec;

            const auto k_all = randn_bf16(
                rng, static_cast<std::size_t>(total_ctx) * g.shape.kv_heads * g.shape.head_dim, 0.5);
            const auto v_all = randn_bf16(
                rng, static_cast<std::size_t>(total_ctx) * g.shape.kv_heads * g.shape.head_dim, 0.5);
            const auto q_all = randn_bf16(
                rng, static_cast<std::size_t>(pre_tail) * g.shape.q_heads * g.shape.head_dim, 0.5);

            DeviceArray<uint16_t> d_k(to_bf16(k_all)), d_v(to_bf16(v_all)), d_q(to_bf16(q_all));
            DeviceArray<uint16_t> d_out_pre(q_all.size());
            DeviceArray<uint16_t> d_out_dec(static_cast<std::size_t>(m_dec) * g.shape.q_heads *
                                            g.shape.head_dim);

            GqaKvBuffers kv_buf(fmt, total_ctx + 16, g.shape);
            if (sealed) {
                const int pre_n = total_ctx - 21;
                attn::GqaPackKv p0{};
                p0.format = fmt;
                p0.k = d_k.get();
                p0.v = d_v.get();
                p0.tokens = pre_n;
                p0.pos0 = 0;
                p0.shape = g.shape;
                kv_buf.bind(p0, fmt);
                attn::gqa_pack_kv(p0, ctx.stream.get());

                DeviceArray<int64_t> d_pos(1);
                for (int pos = pre_n; pos < total_ctx; pos += m_dec) {
                    const int step = std::min(m_dec, total_ctx - pos);
                    d_pos.upload(std::vector<int64_t>{pos});
                    attn::GqaPackKv ps{};
                    ps.format = fmt;
                    ps.k = d_k.get() + static_cast<std::size_t>(pos) * g.shape.kv_heads * g.shape.head_dim;
                    ps.v = d_v.get() + static_cast<std::size_t>(pos) * g.shape.kv_heads * g.shape.head_dim;
                    ps.tokens = step;
                    ps.pos_dev = d_pos.get();
                    ps.shape = g.shape;
                    kv_buf.bind(ps, fmt);
                    attn::gqa_pack_kv(ps, ctx.stream.get());

                    attn::GqaSealStep st{};
                    st.format = fmt;
                    st.pos = d_pos.get();
                    st.m = step;
                    st.layers = 1;
                    st.shape = g.shape;
                    st.k_cache[0] = kv_buf.k_cache.get();
                    st.v_cache[0] = kv_buf.v_cache.get();
                    st.aux_cache[0] = kv_buf.aux_cache.get();
                    st.k_win[0] = kv_buf.k_win.get();
                    st.v_win[0] = kv_buf.v_win.get();
                    attn::gqa_seal_step(st, ctx.stream.get());
                    ctx.sync();
                }
            } else {
                attn::GqaPackKv pk{};
                pk.format = fmt;
                pk.k = d_k.get();
                pk.v = d_v.get();
                pk.tokens = total_ctx;
                pk.pos0 = 0;
                pk.shape = g.shape;
                kv_buf.bind(pk, fmt);
                attn::gqa_pack_kv(pk, ctx.stream.get());
            }

            const std::size_t pre_sc = attn::gqa_prefill_scratch_bytes(fmt, pre_tail, g.shape);
            DeviceArray<uint8_t> d_pre_sc(std::max<std::size_t>(pre_sc, 256u));
            attn::GqaPrefill pre{};
            pre.q = d_q.get();
            pre.format = fmt;
            kv_buf.bind(pre, fmt);
            pre.tokens = pre_tail;
            pre.pos0 = pre_pos0;
            pre.kv_len = total_ctx;
            pre.scratch = d_pre_sc.get();
            pre.scratch_bytes = pre_sc;
            pre.out = d_out_pre.get();
            pre.shape = g.shape;
            attn::gqa_prefill(pre, ctx.stream.get());

            DeviceArray<int64_t> d_dec_pos(std::vector<int64_t>{dec_pos0});
            const std::size_t dec_sc = attn::gqa_decode_scratch_bytes(m_dec, g.shape);
            DeviceArray<uint8_t> d_dec_sc(std::max<std::size_t>(dec_sc, 256u));
            attn::GqaDecode dec{};
            dec.q = d_q.get() +
                    static_cast<std::size_t>(pre_tail - m_dec) * g.shape.q_heads * g.shape.head_dim;
            dec.m = m_dec;
            dec.format = fmt;
            kv_buf.bind(dec, fmt);
            dec.pos_dev = d_dec_pos.get();
            dec.max_ctx_tokens = total_ctx;
            dec.scratch = d_dec_sc.get();
            dec.scratch_bytes = dec_sc;
            dec.out = d_out_dec.get();
            dec.shape = g.shape;
            attn::gqa_decode(dec, ctx.stream.get());
            ctx.sync();

            const auto ref_pre = cpu_gqa_ref(g.shape, q_all, k_all, v_all, pre_tail, pre_pos0);
            const std::vector<double> ref_dec(
                ref_pre.begin() +
                    static_cast<std::ptrdiff_t>(pre_tail - m_dec) * g.shape.q_heads * g.shape.head_dim,
                ref_pre.end());
            const auto got_pre = bf16_download(d_out_pre);
            const auto got_dec = bf16_download(d_out_dec);
            const double pre_rel = rel_l2(got_pre, ref_pre);
            const double pre_cos = cosine(got_pre, ref_pre);
            const double dec_rel = rel_l2(got_dec, ref_dec);
            const double dec_cos = cosine(got_dec, ref_dec);
            const ParityBar bar = gqa_bar(fmt);
            std::printf("  %-15s %-6s ctx=%d: pre_rel=%.4f dec_rel=%.4f cos=%.5f\n", g.tag,
                        std::string(kv::name_of(fmt)).c_str(), total_ctx, pre_rel, dec_rel,
                        std::min(pre_cos, dec_cos));
            SEPPIA_TEST_CHECK(pre_rel <= bar.max_rel && pre_cos >= bar.min_cos);
            SEPPIA_TEST_CHECK(dec_rel <= bar.max_rel && dec_cos >= bar.min_cos);
            assert_no_perf_notes("gqa_geom");
        }
    }
}

void test_gqa_seal_paged_partial_tail(const GpuContext& ctx, Rng& rng) {
    const attn::GqaShape shape{.q_heads = 16, .kv_heads = 2, .head_dim = 256};
    constexpr int k_total = 517;
    constexpr int k_pages = (k_total + attn::k_kv_page_tokens - 1) / attn::k_kv_page_tokens + 2;
    std::vector<int32_t> bt(k_pages);
    for (int i = 0; i < k_pages; ++i) bt[static_cast<std::size_t>(i)] = k_pages - 1 - i;
    DeviceArray<int32_t> d_bt(bt);

    const std::size_t tok_elems = static_cast<std::size_t>(shape.kv_heads) * shape.head_dim;
    const auto k_all = randn_bf16(rng, static_cast<std::size_t>(k_total) * tok_elems, 0.5);
    const auto v_all = randn_bf16(rng, static_cast<std::size_t>(k_total) * tok_elems, 0.5);
    const int tail_q = 29;
    const int pos0 = k_total - tail_q;
    const auto q_tail =
        randn_bf16(rng, static_cast<std::size_t>(tail_q) * shape.q_heads * shape.head_dim, 0.5);
    const auto ref = cpu_gqa_ref(shape, q_tail, k_all, v_all, tail_q, pos0);
    const int wide_q = 301;
    const int wide_pos0 = k_total - wide_q;
    const auto q_wide =
        randn_bf16(rng, static_cast<std::size_t>(wide_q) * shape.q_heads * shape.head_dim, 0.5);
    const auto ref_wide = cpu_gqa_ref(shape, q_wide, k_all, v_all, wide_q, wide_pos0);
    DeviceArray<uint16_t> d_k(to_bf16(k_all)), d_v(to_bf16(v_all)), d_q(to_bf16(q_tail)),
        d_qw(to_bf16(q_wide));

    for (kv::Format fmt :
         {kv::Format::seal4, kv::Format::seal42, kv::Format::seal3, kv::Format::seal2}) {
        perf::state().reset();
        const std::size_t k_pb =
            attn::gqa_seal_k_block_bytes(fmt, shape.head_dim) * shape.kv_heads;
        const std::size_t v_pb =
            attn::gqa_seal_v_block_bytes(fmt, shape.head_dim) * shape.kv_heads;
        const std::size_t aux_pb =
            attn::gqa_seal_aux_block_bytes(shape.head_dim) * shape.kv_heads;
        DeviceArray<uint8_t> ck(k_pages * k_pb), cv(k_pages * v_pb), caux(k_pages * aux_pb);
        DeviceArray<uint16_t> sk(attn::gqa_seal_sink_bytes(shape.kv_heads, shape.head_dim) / 2),
            sv(attn::gqa_seal_sink_bytes(shape.kv_heads, shape.head_dim) / 2),
            wk(attn::gqa_seal_win_bytes(shape.kv_heads, shape.head_dim) / 2),
            wv(attn::gqa_seal_win_bytes(shape.kv_heads, shape.head_dim) / 2);

        const std::array<int, 3> chunks = {131, 200, 186};
        int cur = 0;
        for (int c : chunks) {
            attn::GqaPackKvPaged pg{};
            pg.format = fmt;
            pg.k = d_k.get() + static_cast<std::size_t>(cur) * tok_elems;
            pg.v = d_v.get() + static_cast<std::size_t>(cur) * tok_elems;
            pg.tokens = c;
            pg.pos0 = cur;
            pg.block_table = d_bt.get();
            pg.max_pages = k_pages;
            pg.k_cache = ck.get();
            pg.v_cache = cv.get();
            pg.aux_cache = caux.get();
            pg.k_sink = sk.get();
            pg.v_sink = sv.get();
            pg.k_win = wk.get();
            pg.v_win = wv.get();
            pg.shape = shape;
            attn::gqa_pack_kv_paged(pg, ctx.stream.get());
            cur += c;
        }
        SEPPIA_TEST_EQ(cur, k_total);

        const std::size_t psc = attn::gqa_prefill_scratch_bytes(fmt, tail_q, shape);
        DeviceArray<uint8_t> d_psc(std::max<std::size_t>(psc, 256u));
        DeviceArray<uint16_t> d_out(q_tail.size());
        attn::GqaPrefill gp{};
        gp.q = d_q.get();
        gp.format = fmt;
        gp.k_cache = ck.get();
        gp.v_cache = cv.get();
        gp.aux_cache = caux.get();
        gp.k_sink = sk.get();
        gp.v_sink = sv.get();
        gp.k_win = wk.get();
        gp.v_win = wv.get();
        gp.tokens = tail_q;
        gp.pos0 = pos0;
        gp.kv_len = k_total;
        gp.block_table = d_bt.get();
        gp.max_pages = k_pages;
        gp.scratch = d_psc.get();
        gp.scratch_bytes = psc;
        gp.out = d_out.get();
        gp.shape = shape;
        attn::gqa_prefill(gp, ctx.stream.get());
        ctx.sync();

        const auto got = bf16_download(d_out);
        const double rel = rel_l2(got, ref);
        const double cos = cosine(got, ref);
        const ParityBar bar = gqa_bar(fmt);
        std::printf("  seal_paged %-6s ctx=%d (chunks 131+200+186): rel_l2=%.4f cos=%.5f\n",
                    std::string(kv::name_of(fmt)).c_str(), k_total, rel, cos);
        SEPPIA_TEST_CHECK(rel <= bar.max_rel && cos >= bar.min_cos);

        const std::size_t wsc = attn::gqa_prefill_scratch_bytes(fmt, wide_q, shape);
        DeviceArray<uint8_t> d_wsc(std::max<std::size_t>(wsc, 256u));
        DeviceArray<uint16_t> d_out_w(q_wide.size());
        gp.q = d_qw.get();
        gp.tokens = wide_q;
        gp.pos0 = wide_pos0;
        gp.scratch = d_wsc.get();
        gp.scratch_bytes = wsc;
        gp.out = d_out_w.get();
        attn::gqa_prefill(gp, ctx.stream.get());
        ctx.sync();
        const auto got_w = bf16_download(d_out_w);
        const double rel_w = rel_l2(got_w, ref_wide);
        const double cos_w = cosine(got_w, ref_wide);
        std::printf("  seal_wide  %-6s ctx=%d wide_q=%d: rel_l2=%.4f cos=%.5f\n",
                    std::string(kv::name_of(fmt)).c_str(), k_total, wide_q, rel_w, cos_w);
        SEPPIA_TEST_CHECK(rel_w <= bar.max_rel && cos_w >= bar.min_cos);
        assert_no_perf_notes("gqa_seal_paged");
    }
}

void test_qwen4_qsa_sparse(const GpuContext& ctx, Rng& rng) {
    perf::state().reset();
    const attn::GqaShape shape{.q_heads = 16, .kv_heads = 2, .head_dim = 256};
    constexpr int k_ctx = 512;
    constexpr int k_ratio = attn::k_qsa_compress_ratio;
    constexpr int k_qsa_hq = 4;
    constexpr int k_qsa_d = attn::k_qsa_head_dim;
    constexpr int k_budget = 64;
    constexpr int k_max_blocks = k_budget / k_ratio;
    constexpr int k_m = 4;
    constexpr int k_pos0 = k_ctx - k_m;

    const auto k_raw = randn_bf16(rng, static_cast<std::size_t>(k_ctx) * k_qsa_d, 0.5);
    const auto k_norm_w = randn(rng, k_qsa_d, 0.2, 1.0);
    const auto q_idx = randn_bf16(rng, static_cast<std::size_t>(k_m) * k_qsa_hq * k_qsa_d, 0.5);
    DeviceArray<uint16_t> d_kraw(to_bf16(k_raw)), d_qidx(to_bf16(q_idx));
    DeviceArray<float> d_knw(k_norm_w), d_tail(static_cast<std::size_t>(k_ratio) * k_qsa_d);
    DeviceArray<uint8_t> d_pool(static_cast<std::size_t>(k_ctx / k_ratio) * k_qsa_d);

    for (const auto [p0, n] : std::array<std::pair<int, int>, 2>{{{0, 300}, {300, k_ctx - 300}}}) {
        attn::QsaIndexAppend app{};
        app.k_raw = d_kraw.get() + static_cast<std::size_t>(p0) * k_qsa_d;
        app.k_norm_weight = d_knw.get();
        app.head_dim = k_qsa_d;
        app.compress_ratio = k_ratio;
        app.tokens = n;
        app.pos0 = p0;
        app.k_raw_tail = d_tail.get();
        app.k_pool_fp8 = d_pool.get();
        app.save_tail = true;
        attn::qsa_index_append(app, ctx.stream.get());
    }

    const std::size_t sel_ws = attn::qsa_index_select_scratch_bytes(k_m, k_ctx / k_ratio);
    const std::size_t wide_ws = attn::qsa_index_select_scratch_bytes(8, 285000 / k_ratio);
    SEPPIA_TEST_CHECK(wide_ws > 0 && wide_ws < (std::size_t{256} << 20));
    DeviceArray<uint8_t> d_sel_ws(std::max<std::size_t>(sel_ws, 256u));
    DeviceArray<int32_t> d_sel(static_cast<std::size_t>(k_m) * k_max_blocks);
    DeviceArray<int32_t> d_cnt(k_m);

    attn::QsaIndexSelect sel{};
    sel.q_idx = d_qidx.get();
    sel.k_pool_fp8 = d_pool.get();
    sel.m = k_m;
    sel.q_heads = k_qsa_hq;
    sel.head_dim = k_qsa_d;
    sel.compress_ratio = k_ratio;
    sel.budget_tokens = k_budget;
    sel.pos0 = k_pos0;
    sel.max_blocks = k_max_blocks;
    sel.scratch = d_sel_ws.get();
    sel.scratch_bytes = sel_ws;
    sel.selected_blocks = d_sel.get();
    sel.selected_counts = d_cnt.get();
    sel.sort_output = true;
    attn::qsa_index_select(sel, ctx.stream.get());
    ctx.sync();

    const auto sel_h = d_sel.download();
    const auto cnt_h = d_cnt.download();
    std::vector<std::vector<int>> sparse_keys(k_m);
    for (int mi = 0; mi < k_m; ++mi) {
        const int c = cnt_h[static_cast<std::size_t>(mi)];
        SEPPIA_TEST_CHECK(c > 0 && c <= k_max_blocks);
        const int pos = k_pos0 + mi;
        const int n_vis_blocks = (pos + 1) / k_ratio;
        for (int b = 0; b < c; ++b) {
            const int blk = sel_h[static_cast<std::size_t>(mi) * k_max_blocks + b];
            SEPPIA_TEST_CHECK(blk >= 0 && blk < n_vis_blocks);
            for (int r = 0; r < k_ratio; ++r) {
                const int tok = blk * k_ratio + r;
                if (tok <= pos) sparse_keys[static_cast<std::size_t>(mi)].push_back(tok);
            }
        }
        for (int tok = n_vis_blocks * k_ratio; tok <= pos; ++tok) {
            sparse_keys[static_cast<std::size_t>(mi)].push_back(tok);
        }
        std::sort(sparse_keys[static_cast<std::size_t>(mi)].begin(),
                  sparse_keys[static_cast<std::size_t>(mi)].end());
        sparse_keys[static_cast<std::size_t>(mi)].erase(
            std::unique(sparse_keys[static_cast<std::size_t>(mi)].begin(),
                        sparse_keys[static_cast<std::size_t>(mi)].end()),
            sparse_keys[static_cast<std::size_t>(mi)].end());
    }

    const auto k_all = randn_bf16(rng, static_cast<std::size_t>(k_ctx) * shape.kv_heads * shape.head_dim, 0.5);
    const auto v_all = randn_bf16(rng, static_cast<std::size_t>(k_ctx) * shape.kv_heads * shape.head_dim, 0.5);
    const auto q_all = randn_bf16(rng, static_cast<std::size_t>(k_m) * shape.q_heads * shape.head_dim, 0.5);
    DeviceArray<uint16_t> d_k(to_bf16(k_all)), d_v(to_bf16(v_all)), d_q(to_bf16(q_all)),
        d_out(q_all.size());
    GqaKvBuffers kv_buf(kv::Format::bf16, k_ctx, shape);
    attn::GqaPackKv pk{};
    pk.format = kv::Format::bf16;
    pk.k = d_k.get();
    pk.v = d_v.get();
    pk.tokens = k_ctx;
    pk.pos0 = 0;
    pk.shape = shape;
    kv_buf.bind(pk, kv::Format::bf16);
    attn::gqa_pack_kv(pk, ctx.stream.get());

    const std::size_t dec_sc = attn::gqa_decode_scratch_bytes(k_m, shape);
    DeviceArray<uint8_t> d_dec_sc(std::max<std::size_t>(dec_sc, 256u));
    attn::GqaDecode dec{};
    dec.q = d_q.get();
    dec.m = k_m;
    dec.format = kv::Format::bf16;
    kv_buf.bind(dec, kv::Format::bf16);
    dec.pos0 = k_pos0;
    dec.max_ctx_tokens = k_ctx;
    dec.selected_blocks = d_sel.get();
    dec.top_blocks = k_max_blocks;
    dec.budget_tokens = k_budget;
    dec.compress_ratio = k_ratio;
    dec.scratch = d_dec_sc.get();
    dec.scratch_bytes = dec_sc;
    dec.out = d_out.get();
    dec.shape = shape;
    attn::gqa_decode(dec, ctx.stream.get());
    ctx.sync();

    const auto ref = cpu_gqa_ref(shape, q_all, k_all, v_all, k_m, k_pos0, &sparse_keys);
    const auto got = bf16_download(d_out);
    const double rel = rel_l2(got, ref);
    const double cos = cosine(got, ref);
    std::printf("  qwen4_qsa sparse ctx=%d m=%d budget=%d: rel_l2=%.5f cos=%.6f wide_ws=%zu\n",
                k_ctx, k_m, k_budget, rel, cos, wide_ws);
    SEPPIA_TEST_CHECK(rel < 1.5e-2 && cos > 0.9998);
    assert_no_perf_notes("qwen4_qsa_sparse");
}

void test_deepseek_mla_dual_branch(const GpuContext& ctx, Rng& rng) {
    perf::state().reset();
    constexpr int k_qh = 64;
    constexpr int k_dim = 512;
    constexpr int k_rope = 64;
    constexpr int k_pos = 73;
    constexpr int k_ring = 136;
    constexpr int k_comp = 12;

    std::vector<uint16_t> q_bf(static_cast<std::size_t>(k_qh) * k_dim);
    std::vector<uint16_t> win_lat(static_cast<std::size_t>(k_pos + 1) * k_dim);
    std::vector<uint16_t> comp_lat(static_cast<std::size_t>(k_comp) * k_dim);
    for (auto& v : q_bf) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.3));
    for (auto& v : win_lat) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.3));
    for (auto& v : comp_lat) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.3));
    std::vector<float> sink(k_qh, 2.0f);
    std::vector<int32_t> sel(512u, -1);
    for (int i = 0; i < k_comp; ++i) sel[static_cast<std::size_t>(i)] = i;

    DeviceArray<uint16_t> d_q(q_bf), d_wlat(win_lat), d_clat(comp_lat);
    DeviceArray<uint8_t> d_wfp8(static_cast<std::size_t>(k_ring) * 528u),
        d_cfp4(static_cast<std::size_t>(k_comp) * 288u),
        d_wfp16(static_cast<std::size_t>(k_ring) * 1024u),
        d_cfp16(static_cast<std::size_t>(k_comp) * 1024u);
    DeviceArray<float> d_sink(sink);
    DeviceArray<int32_t> d_sel(sel);
    DeviceArray<uint16_t> d_out_fp84(static_cast<std::size_t>(k_qh) * k_dim),
        d_out_fp16(static_cast<std::size_t>(k_qh) * k_dim);

    attn::mla::pack_window_fp8(d_wlat.get(), k_pos + 1, 0, k_ring, d_wfp8.get(), ctx.stream.get());
    attn::mla::pack_compressed_fp4(d_clat.get(), k_comp, 0, d_cfp4.get(), nullptr, k_rope,
                                   ctx.stream.get());
    attn::mla::pack_window_fp16(d_wlat.get(), k_pos + 1, 0, k_ring, d_wfp16.get(),
                                ctx.stream.get());
    attn::mla::pack_compressed_fp16(d_clat.get(), k_comp, 0, d_cfp16.get(), nullptr, k_rope,
                                    ctx.stream.get());

    attn::mla::DualBranchArgs da{};
    da.q_bf16 = d_q.get();
    da.window_cache = d_wfp8.get();
    da.compressed_cache = d_cfp4.get();
    da.selected_indices = d_sel.get();
    da.attn_sink = d_sink.get();
    da.out_bf16 = d_out_fp84.get();
    da.batch = 1;
    da.q_heads = k_qh;
    da.head_dim = k_dim;
    da.rope_dim = k_rope;
    da.window_size = 128;
    da.ring_slots = k_ring;
    da.max_selected = 512;
    da.compress_ratio = 2;
    da.pos_base = k_pos;
    da.compress_len = k_comp;
    da.apply_inverse_rope = true;
    da.rope = attn::mla::RopeSpec{.theta = 160000.0f, .rotary_dim = k_rope};
    da.kv_format = attn::mla::LatentKvFormat::fp8_fp4;
    attn::mla::dual_branch_decode(da, ctx.stream.get());

    da.window_cache = d_wfp16.get();
    da.compressed_cache = d_cfp16.get();
    da.out_bf16 = d_out_fp16.get();
    da.kv_format = attn::mla::LatentKvFormat::fp16;
    attn::mla::dual_branch_decode(da, ctx.stream.get());
    ctx.sync();

    const auto out_fp84 = bf16_download(d_out_fp84);
    const auto out_fp16 = bf16_download(d_out_fp16);
    const auto out_fp16_d = to_f64(out_fp16);
    const double rel = rel_l2(out_fp84, out_fp16_d);
    const double cos = cosine(out_fp84, out_fp16_d);
    double sum_abs = 0.0;
    for (float v : out_fp16) {
        SEPPIA_TEST_CHECK(std::isfinite(v));
        sum_abs += std::fabs(static_cast<double>(v));
    }
    SEPPIA_TEST_CHECK(sum_abs > 1.0);
    std::printf("  deepseek_mla fp8_fp4 vs fp16: rel_l2=%.4f cos=%.5f\n", rel, cos);
    SEPPIA_TEST_CHECK(rel < 0.12 && cos > 0.992);
    assert_no_perf_notes("deepseek_mla");
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kv_all12_matrix", [] {
        GpuContext ctx;
        Rng rng(0x4B56313254455354ULL);
        test_inkling2_all12_kv(ctx, rng);
        test_inkling2_swa_ring(ctx, rng);
        test_gqa_geometries_and_seal_tail(ctx, rng);
        test_gqa_seal_paged_partial_tail(ctx, rng);
        test_qwen4_qsa_sparse(ctx, rng);
        test_deepseek_mla_dual_branch(ctx, rng);
        ctx.sync();

        VramScope vram;
        test_gqa_seal_paged_partial_tail(ctx, rng);
        test_qwen4_qsa_sparse(ctx, rng);
        test_deepseek_mla_dual_branch(ctx, rng);
        ctx.sync();
        vram.check_clean("kv_all12_matrix");
    });
}
