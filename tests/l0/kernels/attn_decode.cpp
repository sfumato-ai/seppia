#include "l0_harness.h"

#include "kernels/attn/attn.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "models/inkling2/arch.h"

using namespace seppia;
using namespace seppia::test::l0;
namespace attn = seppia::kernels::attn;

namespace {

constexpr int k_hq = seppia::models::inkling2::k_q_heads;
constexpr int k_hkv = seppia::models::inkling2::k_kv_heads;
constexpr int k_d = seppia::models::inkling2::k_head_dim;
constexpr int k_drel = attn::k_rel_dim;
constexpr int k_ext = attn::k_rel_extent;
constexpr int k_win = attn::k_window;
constexpr int k_c = k_hkv * k_d;
constexpr int k_cap = 10016;

constexpr int k_off_gate = 3072;
constexpr int k_off_rel = 6144;
constexpr int k_off_sink = 6528;
constexpr int k_off_k = 6552;
constexpr int k_off_v = 7576;
constexpr int k_off_kdyn = 8600;
constexpr int k_off_vdyn = 8632;

constexpr double k_qk_clip = 22.627416997969522;
constexpr double k_rel_clip = 8.0;

float stored_val(float x, bool fp8) { return fp8 ? fp8_e4m3_to_f32(f32_to_e4m3(x)) : x; }

struct KvCacheHost {
    std::vector<float> k;
    std::vector<float> v;
    DeviceArray<uint8_t> dk;
    DeviceArray<uint8_t> dv;
};

KvCacheHost make_cache(Rng& rng, int rows, bool fp8) {
    KvCacheHost c;
    c.k.resize(static_cast<std::size_t>(rows) * k_c);
    c.v.resize(c.k.size());
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < k_hkv; ++g) {
            std::vector<double> kv(k_d), vv(k_d);
            const double scale = rng.uniform(0.5, 3.5);
            double ss = 0.0, sv = 0.0;
            for (int d = 0; d < k_d; ++d) {
                kv[d] = rng.normal() * scale;
                ss += kv[d] * kv[d];
                vv[d] = rng.normal();
                sv += vv[d] * vv[d];
            }
            const double fk = std::min(1.0, k_qk_clip / (std::sqrt(ss) + 1e-6));
            const double fv = 1.0 / std::sqrt(sv / k_d + 1e-6);
            for (int d = 0; d < k_d; ++d) {
                c.k[(static_cast<std::size_t>(r) * k_hkv + g) * k_d + d] =
                    stored_val(round_bf16_f32(static_cast<float>(kv[d] * fk)), fp8);
                c.v[(static_cast<std::size_t>(r) * k_hkv + g) * k_d + d] =
                    stored_val(round_bf16_f32(static_cast<float>(vv[d] * fv)), fp8);
            }
        }
    }
    auto pack_bytes = [&](const std::vector<float>& x) {
        std::vector<uint8_t> b(x.size() * (fp8 ? 1 : 2));
        for (std::size_t i = 0; i < x.size(); ++i) {
            if (fp8) {
                b[i] = f32_to_e4m3(x[i]);
            } else {
                const uint16_t h = f32_to_bf16(x[i]);
                std::memcpy(&b[2 * i], &h, 2);
            }
        }
        return b;
    };
    c.dk = DeviceArray<uint8_t>(pack_bytes(c.k));
    c.dv = DeviceArray<uint8_t>(pack_bytes(c.v));
    return c;
}

std::vector<float> download_cache_vals(const DeviceArray<uint8_t>& d, bool fp8) {
    const auto b = d.download();
    std::vector<float> out(b.size() / (fp8 ? 1 : 2));
    for (std::size_t i = 0; i < out.size(); ++i) {
        if (fp8) {
            out[i] = fp8_e4m3_to_f32(b[i]);
        } else {
            uint16_t h = 0;
            std::memcpy(&h, &b[2 * i], 2);
            out[i] = bf16_to_f32(h);
        }
    }
    return out;
}

struct Case {
    std::string name;
    bool full = false;
    bool fp8 = false;
    int m = 1;
    int p0 = 0;
    int override_sms = 0;
    std::vector<int64_t> kpos;
};

bool run_case(const GpuContext& ctx, Rng& rng, const Case& cs) {
    const int m = cs.m;
    const int p0 = cs.p0;
    const bool full = cs.full;
    const bool fp8 = cs.fp8;
    const int r_cols = full ? attn::k_proj_cols_full : attn::k_proj_cols_sliding;
    const int rows = full ? k_cap : k_win;

    std::vector<float> proj(static_cast<std::size_t>(m) * r_cols);
    for (int mi = 0; mi < m; ++mi) {
        for (int r = 0; r < r_cols; ++r) {
            double s = 1.0;
            if (r >= k_off_rel && r < k_off_sink) s = 3.0;
            else if (r >= k_off_sink && r < k_off_k) s = 2.0;
            else if (r >= k_off_kdyn) s = 0.3;
            proj[static_cast<std::size_t>(mi) * r_cols + r] = round_bf16_f32(static_cast<float>(rng.normal() * s));
        }
    }
    std::vector<float> q_scale = randn(rng, k_hq * k_d, 0.3, 1.0);
    std::vector<float> r_scale = randn(rng, k_hq * k_drel, 0.3, 1.0);
    for (float& v : q_scale) v = round_bf16_f32(v);
    for (float& v : r_scale) v = round_bf16_f32(v);
    const std::vector<float> rel_proj = randn_bf16(rng, k_drel * k_ext, 0.5);
    const std::vector<float> kconv = randn_bf16(rng, 4 * k_c, 0.3);
    const std::vector<float> vconv = randn_bf16(rng, 4 * k_c, 0.3);
    const std::vector<float> ck0 = randn_bf16(rng, 3 * k_c, 1.0);
    const std::vector<float> cv0 = randn_bf16(rng, 3 * k_c, 1.0);

    KvCacheHost cache = make_cache(rng, rows, fp8);
    DeviceArray<float> dproj(proj), dqs(q_scale), drs(r_scale), drp(rel_proj), dkc(kconv), dvc(vconv),
        dck(ck0), dcv(cv0);
    std::vector<int64_t> kpos = cs.kpos;
    if (full) kpos.assign(1, 0);
    DeviceArray<int64_t> dkpos(kpos), dpos(std::vector<int64_t>{p0});
    DeviceArray<uint16_t> dout(static_cast<std::size_t>(m) * k_hq * k_d);

    gpu::Facts facts = ctx.facts;
    gpu::Paths paths = ctx.paths;
    if (cs.override_sms > 0) {
        facts.sms = cs.override_sms;
        paths.attn = gpu::AttnPath::atomic_reduce;
    }
    const kv::Format fmt = fp8 ? kv::Format::fp8 : kv::Format::bf16;
    const attn::WorkspaceBytes wb = attn::workspace_bytes(facts, paths, 8, rows, fmt);
    DeviceArray<uint8_t> scratch(wb.scratch_bytes);
    auto counters = DeviceArray<uint32_t>::zeroed(wb.counter_bytes / sizeof(uint32_t));

    attn::Decode a{};
    a.proj = dproj.get();
    a.m = m;
    a.q_scale = dqs.get();
    a.r_scale = drs.get();
    a.rel_proj = drp.get();
    a.k_conv = dkc.get();
    a.v_conv = dvc.get();
    a.conv_k_state = dck.get();
    a.conv_v_state = dcv.get();
    a.k_cache = cache.dk.get();
    a.v_cache = cache.dv.get();
    a.format = fmt;
    a.cache_rows = rows;
    a.kpos = full ? nullptr : dkpos.get();
    a.pos = dpos.get();
    a.window = full ? 0 : k_win;
    a.log_scaling = full;
    a.workspace = {scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
    a.out = dout.get();

    attn::decode(a, facts, paths, ctx.stream.get());
    ctx.sync();
    const auto out_first = dout.download();

    std::vector<double> q(static_cast<std::size_t>(m) * k_hq * k_d),
        rl(static_cast<std::size_t>(m) * k_hq * k_ext);
    for (int mi = 0; mi < m; ++mi) {
        const int p = p0 + mi;
        const double tau = 1.0 + 0.1 * std::log(std::max((p + 1) / 8192.0, 1.0));
        std::vector<double> qm(k_hq * k_d), rm(k_hq * k_drel);
        for (int i = 0; i < k_hq * k_d; ++i) qm[i] = proj[static_cast<std::size_t>(mi) * r_cols + i] * q_scale[i];
        for (int i = 0; i < k_hq * k_drel; ++i) rm[i] = proj[static_cast<std::size_t>(mi) * r_cols + k_off_rel + i] * r_scale[i];
        clip_rows(qm, k_hq, k_d, k_qk_clip);
        clip_rows(rm, k_hq, k_drel, k_rel_clip);
        for (double& v : qm) v = full ? rbf(rbf(v) * tau) : rbf(v);
        for (double& v : rm) v = full ? rbf(rbf(v) * tau) : rbf(v);
        std::copy(qm.begin(), qm.end(), q.begin() + static_cast<std::ptrdiff_t>(mi) * k_hq * k_d);
        for (int h = 0; h < k_hq; ++h) {
            for (int d = 0; d < k_ext; ++d) {
                double s = 0.0;
                for (int j = 0; j < k_drel; ++j) {
                    s += rm[static_cast<std::size_t>(h) * k_drel + j] * rbf(rel_proj[static_cast<std::size_t>(j) * k_ext + d]);
                }
                rl[(static_cast<std::size_t>(mi) * k_hq + h) * k_ext + d] = rbf(s);
            }
        }
    }

    std::vector<double> nk(static_cast<std::size_t>(m) * k_c), nv(static_cast<std::size_t>(m) * k_c);
    std::vector<float> want_ck(3 * k_c), want_cv(3 * k_c);
    for (int kv = 0; kv < 2; ++kv) {
        const auto& st = kv ? cv0 : ck0;
        const auto& w = kv ? vconv : kconv;
        const int off = kv ? k_off_v : k_off_k;
        const int offd = kv ? k_off_vdyn : k_off_kdyn;
        auto& o = kv ? nv : nk;
        for (int c = 0; c < k_c; ++c) {
            std::vector<double> ext(m + 3);
            for (int j = 0; j < 3; ++j) ext[j] = st[static_cast<std::size_t>(j) * k_c + c];
            for (int mi = 0; mi < m; ++mi) ext[3 + mi] = proj[static_cast<std::size_t>(mi) * r_cols + off + c];
            for (int mi = 0; mi < m; ++mi) {
                double s = 0.0;
                if (full) {
                    for (int lag = 0; lag < 4; ++lag) {
                        s += (static_cast<double>(w[static_cast<std::size_t>(lag) * k_c + c]) +
                              proj[static_cast<std::size_t>(mi) * r_cols + offd + (c / k_d) * 4 + lag]) *
                             ext[mi + 3 - lag];
                    }
                    o[static_cast<std::size_t>(mi) * k_c + c] = rbf((s + ext[mi + 3]) / 3.0);
                } else {
                    for (int j = 0; j < 4; ++j) s += static_cast<double>(w[static_cast<std::size_t>(c) * 4 + j]) * ext[mi + j];
                    o[static_cast<std::size_t>(mi) * k_c + c] = rbf((s + ext[mi + 3]) / std::sqrt(5.0));
                }
            }
            for (int j = 0; j < 3; ++j) (kv ? want_cv : want_ck)[static_cast<std::size_t>(j) * k_c + c] = static_cast<float>(ext[m + j]);
        }
    }
    clip_rows(nk, m * k_hkv, k_d, k_qk_clip);
    for (int r = 0; r < m * k_hkv; ++r) {
        double ss = 0.0;
        for (int d = 0; d < k_d; ++d) ss += nv[static_cast<std::size_t>(r) * k_d + d] * nv[static_cast<std::size_t>(r) * k_d + d];
        const double rv = 1.0 / std::sqrt(ss / k_d + 1e-6);
        for (int d = 0; d < k_d; ++d) nv[static_cast<std::size_t>(r) * k_d + d] *= rv;
    }
    for (double& v : nk) v = stored_val(static_cast<float>(rbf(v)), fp8);
    for (double& v : nv) v = stored_val(static_cast<float>(rbf(v)), fp8);

    std::vector<double> exact(static_cast<std::size_t>(m) * k_hq * k_d), spec(exact.size());
    std::vector<float> nkf(nk.size()), nvf(nv.size());
    for (std::size_t i = 0; i < nkf.size(); ++i) {
        nkf[i] = static_cast<float>(nk[i]);
        nvf[i] = static_cast<float>(nv[i]);
    }
    for (int mi = 0; mi < m; ++mi) {
        const int p = p0 + mi;
        std::vector<const float*> ok_k, ok_v;
        std::vector<int> dist;
        for (int r = 0; r < rows; ++r) {
            const int64_t kp = full ? r : kpos[r];
            if (full ? (kp >= p0) : (kp < 0 || kp >= p0 || p - kp >= k_win)) continue;
            ok_k.push_back(&cache.k[static_cast<std::size_t>(r) * k_c]);
            ok_v.push_back(&cache.v[static_cast<std::size_t>(r) * k_c]);
            dist.push_back(static_cast<int>(p - kp));
        }
        for (int i = 0; i <= mi; ++i) {
            ok_k.push_back(&nkf[static_cast<std::size_t>(i) * k_c]);
            ok_v.push_back(&nvf[static_cast<std::size_t>(i) * k_c]);
            dist.push_back(mi - i);
        }
        for (int h = 0; h < k_hq; ++h) {
            const int g = h / 3;
            const double* qh = &q[(static_cast<std::size_t>(mi) * k_hq + h) * k_d];
            std::vector<double> s(ok_k.size());
            double mx = proj[static_cast<std::size_t>(mi) * r_cols + k_off_sink + h];
            for (std::size_t j = 0; j < ok_k.size(); ++j) {
                double d = 0.0;
                for (int e = 0; e < k_d; ++e) d += qh[e] * ok_k[j][g * k_d + e];
                s[j] = d / std::sqrt(128.0) + (dist[j] < k_ext ? rl[(static_cast<std::size_t>(mi) * k_hq + h) * k_ext + dist[j]] : 0.0);
                mx = std::max(mx, s[j]);
            }
            double den = std::exp(proj[static_cast<std::size_t>(mi) * r_cols + k_off_sink + h] - mx);
            std::vector<double> o(k_d, 0.0);
            for (std::size_t j = 0; j < ok_k.size(); ++j) {
                const double e = std::exp(s[j] - mx);
                den += e;
                for (int d = 0; d < k_d; ++d) o[d] += e * ok_v[j][g * k_d + d];
            }
            for (int d = 0; d < k_d; ++d) {
                const std::size_t i = (static_cast<std::size_t>(mi) * k_hq + h) * k_d + d;
                const double gate = 1.0 / (1.0 + std::exp(-static_cast<double>(proj[static_cast<std::size_t>(mi) * r_cols + k_off_gate + h * k_d + d])));
                exact[i] = o[d] / den * gate;
                spec[i] = rbf(rbf(o[d] / den) * gate);
            }
        }
    }

    bool ok = OracleCheck{(cs.name + " out").c_str(), 1.0 / 128.0, 2e-3, 0.02}(
        bf16_to_f32_vec(out_first), exact, &spec);
    const auto gk = download_cache_vals(cache.dk, fp8);
    const auto gv = download_cache_vals(cache.dv, fp8);
    std::vector<float> rk, rv;
    std::vector<double> wk, wv;
    for (int mi = 0; mi < m; ++mi) {
        const int row = full ? (p0 + mi) : ((p0 + mi) % k_win);
        for (int c = 0; c < k_c; ++c) {
            rk.push_back(gk[static_cast<std::size_t>(row) * k_c + c]);
            wk.push_back(nk[static_cast<std::size_t>(mi) * k_c + c]);
            rv.push_back(gv[static_cast<std::size_t>(row) * k_c + c]);
            wv.push_back(nv[static_cast<std::size_t>(mi) * k_c + c]);
        }
    }
    const double ulp = fp8 ? (1.0 / 8.0) : (1.0 / 128.0);
    ok &= OracleCheck{(cs.name + " new_k").c_str(), ulp, 1e-6, 2e-3}(rk, wk, &wk);
    ok &= OracleCheck{(cs.name + " new_v").c_str(), ulp, 1e-6, 2e-3}(rv, wv, &wv);
    std::vector<double> sk(want_ck.begin(), want_ck.end()), sv(want_cv.begin(), want_cv.end());
    ok &= OracleCheck{(cs.name + " ck").c_str(), 0.0, 0.0, 0.0}(dck.download(), sk);
    ok &= OracleCheck{(cs.name + " cv").c_str(), 0.0, 0.0, 0.0}(dcv.download(), sv);

    if (!full) {
        const auto got_kp = dkpos.download();
        std::size_t bad = 0;
        for (int mi = 0; mi < m; ++mi) {
            if (got_kp[static_cast<std::size_t>(p0 + mi) % k_win] != p0 + mi) ++bad;
        }
        ok &= (bad == 0);
    } else {
        const std::size_t rb = static_cast<std::size_t>(k_c) * (fp8 ? 1 : 2);
        std::vector<uint8_t> kb = cache.dk.download(), vb = cache.dv.download();
        for (std::size_t i = static_cast<std::size_t>(p0) * rb; i < kb.size(); ++i) {
            kb[i] = static_cast<uint8_t>(rng.next());
            vb[i] = static_cast<uint8_t>(rng.next());
        }
        cache.dk.upload(kb);
        cache.dv.upload(vb);
        dck.upload(ck0);
        dcv.upload(cv0);
        attn::decode(a, facts, paths, ctx.stream.get());
        ctx.sync();
        const auto again = dout.download();
        ok &= (again == out_first);
    }
    return ok;
}

std::vector<int64_t> make_ring(const std::string& kind, int& p0) {
    std::vector<int64_t> kpos(k_win, -1);
    if (kind == "empty") {
        p0 = 0;
    } else if (kind == "partial") {
        p0 = 500;
        for (int s = 0; s < p0; ++s) kpos[s] = s;
    } else {
        p0 = 50000 + 37;
        for (int s = 0; s < k_win; ++s) {
            kpos[s] = p0 - 1 - (((p0 - 1 - s) % k_win + k_win) % k_win);
        }
        if (kind == "stale") {
            for (int i = 0; i < 6; ++i) kpos[(p0 + i) % k_win] = p0 + i;
        }
    }
    return kpos;
}


bool run_tree_case(const GpuContext& ctx, Rng& rng, const std::string& name, kv::Format fmt,
                   bool full, int p0, std::vector<int64_t> kpos_init) {
    constexpr int k_m = 8;
    const std::array<uint64_t, k_m> tree_mask = {
        0b00000001ULL, 0b00000011ULL, 0b00000101ULL, 0b00001011ULL,
        0b00010011ULL, 0b00100101ULL, 0b01000101ULL, 0b10001011ULL,
    };
    const std::array<int8_t, k_m> pos_delta = {0, 1, 1, 2, 2, 2, 2, 3};
    const std::vector<std::vector<int>> paths_list = {
        {0, 1, 3, 7},
        {0, 1, 4},
        {0, 2, 5},
        {0, 2, 6},
    };

    const bool low_bit = kv::is_low_bit(fmt);
    const bool fp8 = (fmt == kv::Format::fp8);
    const int r_cols = full ? attn::k_proj_cols_full : attn::k_proj_cols_sliding;
    const int rows = full ? k_cap : k_win;

    std::vector<float> proj(static_cast<std::size_t>(k_m) * r_cols);
    for (int mi = 0; mi < k_m; ++mi) {
        for (int r = 0; r < r_cols; ++r) {
            double sc = 1.0;
            if (r >= k_off_rel && r < k_off_sink) sc = 3.0;
            else if (r >= k_off_sink && r < k_off_k) sc = 2.0;
            else if (r >= k_off_kdyn) sc = 0.3;
            proj[static_cast<std::size_t>(mi) * r_cols + r] =
                round_bf16_f32(static_cast<float>(rng.normal() * sc));
        }
    }
    std::vector<float> followup_proj(static_cast<std::size_t>(r_cols));
    for (int r = 0; r < r_cols; ++r) {
        double sc = 1.0;
        if (r >= k_off_rel && r < k_off_sink) sc = 3.0;
        else if (r >= k_off_sink && r < k_off_k) sc = 2.0;
        else if (r >= k_off_kdyn) sc = 0.3;
        followup_proj[static_cast<std::size_t>(r)] =
            round_bf16_f32(static_cast<float>(rng.normal() * sc));
    }

    std::vector<float> q_scale = randn(rng, k_hq * k_d, 0.3, 1.0);
    std::vector<float> r_scale = randn(rng, k_hq * k_drel, 0.3, 1.0);
    for (float& v : q_scale) v = round_bf16_f32(v);
    for (float& v : r_scale) v = round_bf16_f32(v);
    const std::vector<float> rel_proj = randn_bf16(rng, k_drel * k_ext, 0.5);
    const std::vector<float> kconv = randn_bf16(rng, 4 * k_c, 0.3);
    const std::vector<float> vconv = randn_bf16(rng, 4 * k_c, 0.3);
    const std::vector<float> ck0 = randn_bf16(rng, 3 * k_c, 1.0);
    const std::vector<float> cv0 = randn_bf16(rng, 3 * k_c, 1.0);

    std::vector<uint8_t> k_init_bytes;
    std::vector<uint8_t> v_init_bytes;
    if (low_bit) {
        const ModelConfig kv_cfg = ModelConfig::inkling2_mini();
        const std::size_t kb = kv::k_bytes(fmt, rows, kv_cfg);
        const std::size_t vb = kv::v_bytes(fmt, rows, kv_cfg);
        auto dk_tmp = DeviceArray<uint8_t>::zeroed(kb);
        auto dv_tmp = DeviceArray<uint8_t>::zeroed(vb);
        if (p0 > 0) {
            KvCacheHost bf_src = make_cache(rng, p0, false);
            attn::PackKv pk{};
            pk.format = fmt;
            pk.k = bf_src.dk.get();
            pk.v = bf_src.dv.get();
            pk.tokens = p0;
            pk.pos0 = 0;
            pk.k_cache = dk_tmp.get();
            pk.v_cache = dv_tmp.get();
            attn::pack_kv(pk, ctx.stream.get());
            ctx.sync();
        }
        k_init_bytes = dk_tmp.download();
        v_init_bytes = dv_tmp.download();
    } else {
        KvCacheHost cache = make_cache(rng, rows, fp8);
        k_init_bytes = cache.dk.download();
        v_init_bytes = cache.dv.download();
    }

    if (full) kpos_init.assign(1, 0);

    DeviceArray<float> dproj(proj), dproj_f(followup_proj), dqs(q_scale), drs(r_scale),
        drp(rel_proj), dkc(kconv), dvc(vconv);
    DeviceArray<uint64_t> d_tmask(std::vector<uint64_t>(tree_mask.begin(), tree_mask.end()));
    DeviceArray<int8_t> d_pdelta(std::vector<int8_t>(pos_delta.begin(), pos_delta.end()));

    const attn::WorkspaceBytes wb = attn::workspace_bytes(ctx.facts, ctx.paths, k_m, rows, fmt);
    DeviceArray<uint8_t> scratch(wb.scratch_bytes);
    auto counters = DeviceArray<uint32_t>::zeroed(wb.counter_bytes / sizeof(uint32_t));

    DeviceArray<uint8_t> tree_dk(k_init_bytes), tree_dv(v_init_bytes);
    DeviceArray<float> tree_ck(ck0), tree_cv(cv0);
    DeviceArray<int64_t> tree_kpos(kpos_init), dpos(std::vector<int64_t>{p0});
    DeviceArray<uint16_t> tree_out(static_cast<std::size_t>(k_m) * k_hq * k_d);

    std::vector<uint8_t> bk_k_bytes, bk_v_bytes;
    std::vector<int64_t> bk_pos(k_m, -1);
    if (!full) {
        const std::size_t row_bytes = static_cast<std::size_t>(k_c) * sizeof(uint16_t);
        bk_k_bytes.resize(static_cast<std::size_t>(k_m) * row_bytes);
        bk_v_bytes.resize(static_cast<std::size_t>(k_m) * row_bytes);
        for (int r = 0; r < k_m; ++r) {
            const int slot = (p0 + r) & (k_win - 1);
            std::memcpy(bk_k_bytes.data() + static_cast<std::size_t>(r) * row_bytes,
                        k_init_bytes.data() + static_cast<std::size_t>(slot) * row_bytes,
                        row_bytes);
            std::memcpy(bk_v_bytes.data() + static_cast<std::size_t>(r) * row_bytes,
                        v_init_bytes.data() + static_cast<std::size_t>(slot) * row_bytes,
                        row_bytes);
            bk_pos[static_cast<std::size_t>(r)] = kpos_init[static_cast<std::size_t>(slot)];
        }
    }

    attn::Decode a{};
    a.proj = dproj.get();
    a.m = k_m;
    a.q_scale = dqs.get();
    a.r_scale = drs.get();
    a.rel_proj = drp.get();
    a.k_conv = dkc.get();
    a.v_conv = dvc.get();
    a.conv_k_state = tree_ck.get();
    a.conv_v_state = tree_cv.get();
    a.k_cache = tree_dk.get();
    a.v_cache = tree_dv.get();
    a.format = fmt;
    a.cache_rows = rows;
    a.kpos = full ? nullptr : tree_kpos.get();
    a.pos = dpos.get();
    a.window = full ? 0 : k_win;
    a.log_scaling = full;
    a.tree_mask = d_tmask.get();
    a.pos_delta = d_pdelta.get();
    a.workspace = {scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
    a.out = tree_out.get();

    attn::decode(a, ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();
    const auto got_tree_out = tree_out.download();

    bool ok = true;
    ok &= (tree_ck.download() == ck0);
    ok &= (tree_cv.download() == cv0);

    std::vector<uint16_t> ref_tree_out(static_cast<std::size_t>(k_m) * k_hq * k_d, 0);
    std::vector<float> win_ck_ref, win_cv_ref;
    std::vector<uint16_t> win_followup_ref;
    std::vector<int64_t> win_kpos_ref;

    for (std::size_t pi = 0; pi < paths_list.size(); ++pi) {
        const auto& path = paths_list[pi];
        DeviceArray<uint8_t> seq_dk(k_init_bytes), seq_dv(v_init_bytes);
        DeviceArray<float> seq_ck(ck0), seq_cv(cv0);
        DeviceArray<int64_t> seq_kpos(kpos_init);
        DeviceArray<uint16_t> seq_out(static_cast<std::size_t>(k_hq) * k_d);

        for (std::size_t step = 0; step < path.size(); ++step) {
            const int node = path[step];
            DeviceArray<int64_t> step_pos(std::vector<int64_t>{p0 + static_cast<int>(step)});
            attn::Decode sa = a;
            sa.proj = dproj.get() + static_cast<std::size_t>(node) * r_cols;
            sa.m = 1;
            sa.conv_k_state = seq_ck.get();
            sa.conv_v_state = seq_cv.get();
            sa.k_cache = seq_dk.get();
            sa.v_cache = seq_dv.get();
            sa.kpos = full ? nullptr : seq_kpos.get();
            sa.pos = step_pos.get();
            sa.tree_mask = nullptr;
            sa.pos_delta = nullptr;
            sa.out = seq_out.get();
            attn::decode(sa, ctx.facts, ctx.paths, ctx.stream.get());
            ctx.sync();
            const auto out1 = seq_out.download();
            std::copy(out1.begin(), out1.end(),
                      ref_tree_out.begin() + static_cast<std::ptrdiff_t>(node) * k_hq * k_d);
        }

        if (pi == 3) {
            win_ck_ref = seq_ck.download();
            win_cv_ref = seq_cv.download();
            if (!full) win_kpos_ref = seq_kpos.download();

            DeviceArray<int64_t> fpos(std::vector<int64_t>{p0 + static_cast<int>(path.size())});
            attn::Decode fa = a;
            fa.proj = dproj_f.get();
            fa.m = 1;
            fa.conv_k_state = seq_ck.get();
            fa.conv_v_state = seq_cv.get();
            fa.k_cache = seq_dk.get();
            fa.v_cache = seq_dv.get();
            fa.kpos = full ? nullptr : seq_kpos.get();
            fa.pos = fpos.get();
            fa.tree_mask = nullptr;
            fa.pos_delta = nullptr;
            fa.out = seq_out.get();
            attn::decode(fa, ctx.facts, ctx.paths, ctx.stream.get());
            ctx.sync();
            win_followup_ref = seq_out.download();
        }
    }

    const auto got_f32 = bf16_to_f32_vec(got_tree_out);
    const auto ref_f32 = bf16_to_f32_vec(ref_tree_out);
    std::vector<double> ref_f64(ref_f32.begin(), ref_f32.end());
    const double rtol = low_bit ? (2.0 / 128.0) : (1.0 / 128.0);
    const double off_tol = low_bit ? 0.05 : 0.02;
    ok &= OracleCheck{(name + " tree_vs_seq").c_str(), rtol, 2e-3, off_tol}(
        got_f32, ref_f64, &ref_f64);

    DeviceArray<uint8_t> dbk_k(bk_k_bytes.empty() ? std::vector<uint8_t>(1, 0) : bk_k_bytes);
    DeviceArray<uint8_t> dbk_v(bk_v_bytes.empty() ? std::vector<uint8_t>(1, 0) : bk_v_bytes);
    DeviceArray<int64_t> dbk_pos(bk_pos);

    attn::CompactKv ck{};
    ck.format = fmt;
    ck.window = full ? 0 : k_win;
    ck.pos0 = p0;
    ck.m = k_m;
    ck.path_len = 3;
    ck.path[0] = 0;
    ck.path[1] = 2;
    ck.path[2] = 6;
    ck.num_rings = 1;
    ck.k_cache = tree_dk.get();
    ck.v_cache = tree_dv.get();
    ck.kpos = full ? nullptr : tree_kpos.get();
    if (!full) {
        ck.backup_k = dbk_k.get();
        ck.backup_v = dbk_v.get();
        ck.backup_pos = dbk_pos.get();
    }
    attn::compact_kv(ck, ctx.stream.get());

    if (!full) {
        ctx.sync();
        ok &= (tree_kpos.download() == win_kpos_ref);
    }

    tree_ck.upload(win_ck_ref);
    tree_cv.upload(win_cv_ref);
    DeviceArray<int64_t> fpos(std::vector<int64_t>{p0 + 3});
    DeviceArray<uint16_t> tree_followup(static_cast<std::size_t>(k_hq) * k_d);
    attn::Decode fa = a;
    fa.proj = dproj_f.get();
    fa.m = 1;
    fa.conv_k_state = tree_ck.get();
    fa.conv_v_state = tree_cv.get();
    fa.k_cache = tree_dk.get();
    fa.v_cache = tree_dv.get();
    fa.kpos = full ? nullptr : tree_kpos.get();
    fa.pos = fpos.get();
    fa.tree_mask = nullptr;
    fa.pos_delta = nullptr;
    fa.out = tree_followup.get();
    attn::decode(fa, ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();
    const auto got_followup = tree_followup.download();
    if (got_followup != win_followup_ref) {
        std::fprintf(stderr, "FAIL %s compact_kv followup mismatch\n", name.c_str());
        ok = false;
    }
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (!require_gpu()) return seppia::test::k_skip_code;
    bool fast = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") fast = true;
    }
    return seppia::test::run("kernels_attn_decode", [fast] {
        GpuContext ctx;
        Rng rng(4242);
        bool ok = true;

        const std::vector<const char*> sliding_kinds =
            fast ? std::vector<const char*>{"empty", "wrapped"}
                 : std::vector<const char*>{"empty", "partial", "wrapped", "stale"};
        const std::vector<int> m_vals = fast ? std::vector<int>{1, 4} : std::vector<int>{1, 2, 4, 8};
        const std::vector<int> full_p0s =
            fast ? std::vector<int>{0, 3000} : std::vector<int>{0, 3000, 4637, 9000};

        for (const char* kind : sliding_kinds) {
            for (int m : m_vals) {
                Case c;
                c.full = false;
                c.fp8 = false;
                c.m = m;
                c.kpos = make_ring(kind, c.p0);
                c.name = std::string("sliding ") + kind + " M=" + std::to_string(m);
                ok &= run_case(ctx, rng, c);
            }
        }

        for (bool fp8 : {false, true}) {
            for (int p0 : full_p0s) {
                for (int m : m_vals) {
                    Case c;
                    c.full = true;
                    c.fp8 = fp8;
                    c.m = m;
                    c.p0 = p0;
                    c.name = std::string("full ") + (fp8 ? "fp8" : "bf16") + " p0=" +
                             std::to_string(p0) + " M=" + std::to_string(m);
                    ok &= run_case(ctx, rng, c);
                }
            }
        }

        for (bool full : {false, true}) {
            for (bool fp8 : {false, true}) {
                if (!full && fp8) continue;
                for (int sms : {4, 128}) {
                    Case c;
                    c.full = full;
                    c.fp8 = fp8;
                    c.m = 1;
                    c.override_sms = sms;
                    if (full) c.p0 = 3000;
                    else c.kpos = make_ring("wrapped", c.p0);
                    c.name = std::string(full ? "full " : "sliding ") + (fp8 ? "fp8 " : "bf16 ") +
                             (sms == 4 ? "single-split" : "multi-split");
                    ok &= run_case(ctx, rng, c);
                }
            }
        }

        for (const char* kind : (fast ? std::vector<const char*>{"wrapped"} : sliding_kinds)) {
            int p0 = 0;
            auto kpos = make_ring(kind, p0);
            ok &= run_tree_case(ctx, rng, std::string("tree sliding ") + kind, kv::Format::bf16,
                                false, p0, kpos);
        }
        const std::vector<int> tree_p0s =
            fast ? std::vector<int>{3013} : std::vector<int>{0, 3013, 9005};
        for (kv::Format fmt : {kv::Format::bf16, kv::Format::fp8, kv::Format::int8,
                               kv::Format::k8v4, kv::Format::int4, kv::Format::fp4,
                               kv::Format::tq4, kv::Format::tq3}) {
            for (int p0 : tree_p0s) {
                ok &= run_tree_case(ctx, rng,
                                    std::string("tree full ") + std::string(kv::name_of(fmt)) +
                                        " p0=" + std::to_string(p0),
                                    fmt, true, p0, {});
            }
        }

        SEPPIA_TEST_CHECK(ok);
    });
}
