#include "l0_harness.h"

#include "core/convert.h"
#include "kernels/attn/attn.h"
#include "models/inkling2/arch.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace attn = seppia::kernels::attn;

namespace {

constexpr int k_hq = seppia::models::inkling2::k_q_heads;
constexpr int k_hkv = seppia::models::inkling2::k_kv_heads;
constexpr int k_d = seppia::models::inkling2::k_head_dim;
constexpr int k_drel = attn::k_rel_dim;
constexpr int k_ext = attn::k_rel_extent;
constexpr int k_c = k_hkv * k_d;
constexpr int k_blk = 16;
constexpr int k_cap = 10016;
constexpr int k_r = attn::k_proj_cols_full;

constexpr int k_off_gate = 3072;
constexpr int k_off_rel = 6144;
constexpr int k_off_sink = 6528;
constexpr int k_off_k = 6552;
constexpr int k_off_kdyn = 8600;

constexpr double k_qk_clip = 22.627416997969522;
constexpr double k_rel_clip = 8.0;
constexpr double k_int8_rms_bound = 0.015;

inline constexpr uint64_t k_sign_lo = math::splitmix64(0x534841444B560001ULL);
inline constexpr uint64_t k_sign_hi = math::splitmix64(0x534841444B560002ULL);

float fwht_sign(int d) noexcept {
    return (((d < 64 ? k_sign_lo : k_sign_hi) >> (d & 63)) & 1ULL) ? -1.0f : 1.0f;
}

void rot_f32(float* x) noexcept {
    for (int d = 0; d < k_d; ++d) x[d] *= fwht_sign(d);
    for (int h = 1; h < k_d; h <<= 1) {
        for (int i = 0; i < k_d; i += 2 * h) {
            for (int k = i; k < i + h; ++k) {
                const float a = x[k];
                const float b = x[k + h];
                x[k] = a + b;
                x[k + h] = a - b;
            }
        }
    }
}

void fwht_f64(std::vector<double>& y) noexcept {
    for (int h = 1; h < k_d; h <<= 1) {
        for (int i = 0; i < k_d; ++i) {
            if ((i & h) == 0) {
                const double a = y[i];
                const double b = y[i + h];
                y[i] = a + b;
                y[i + h] = a - b;
            }
        }
    }
}

std::vector<double> rot_f64(const double* x) {
    std::vector<double> y(k_d);
    for (int d = 0; d < k_d; ++d) y[d] = x[d] * fwht_sign(d);
    fwht_f64(y);
    return y;
}

int block_bytes_of(kv::Format fmt, bool is_key) noexcept {
    const kv::Spec s = kv::spec(fmt);
    return static_cast<int>(is_key ? s.k_block_bytes : s.v_block_bytes);
}

int i8_byte_off(bool is_key, int j, int d) noexcept {
    if (is_key) {
        const int ks = d >> 4;
        const int sl = d & 15;
        const int lane = (j & 7) * 4 + ((sl & 7) >> 1);
        return (lane * 16 + ks * 2 + (j >> 3)) * 4 + (sl & 1) + ((sl >> 3) << 1);
    }
    const int dt = d >> 4;
    const int r = d & 15;
    const int lane = (r & 7) * 4 + ((j & 7) >> 1);
    return (lane * 16 + dt * 2 + (r >> 3)) * 4 + (j & 1) + ((j >> 3) << 1);
}

int i8_k_scale_off(int j) noexcept { return k_blk * k_d + 4 * (j & 7) + 2 * (j >> 3); }
int i8_v_scale_off(int j) noexcept {
    return k_blk * k_d + 8 * ((j & 7) >> 1) + 2 * ((j & 1) + 2 * (j >> 3));
}

double half_at(const uint8_t* blk, int off) noexcept {
    uint16_t h = 0;
    std::memcpy(&h, blk + off, 2);
    return f16_to_f32(h);
}

double key_at(const uint8_t* blk, int j, int d) noexcept {
    const int n = blk[i8_byte_off(true, j, d)];
    return half_at(blk, i8_k_scale_off(j)) * (n - 128);
}

double value_at(const uint8_t* blk, int j, int d) noexcept {
    const int n = blk[i8_byte_off(false, j, d)];
    const float raw_sc = static_cast<float>(half_at(blk, i8_v_scale_off(j)));
    const float sc = std::min(std::fabs(raw_sc), 2.0f);
    return f16_to_f32(f32_to_f16(static_cast<float>(n - 128) * sc));
}

void encode_i8_slot(bool is_key, const float* row, uint8_t* blk, int j) {
    float x[k_d];
    std::memcpy(x, row, sizeof(x));
    rot_f32(x);
    float a = 0.0f;
    for (int d = 0; d < k_d; ++d) a = std::max(a, std::fabs(x[d]));
    const uint16_t s = f32_to_f16(a / 127.0f);
    const float sf = f16_to_f32(s);
    for (int d = 0; d < k_d; ++d) {
        const int q =
            sf > 0.0f ? std::clamp(static_cast<int>(std::nearbyint(x[d] / sf)), -127, 127) : 0;
        blk[i8_byte_off(is_key, j, d)] = static_cast<uint8_t>(q + 128);
    }
    std::memcpy(blk + (is_key ? i8_k_scale_off(j) : i8_v_scale_off(j)), &s, 2);
}

struct Deq {
    std::vector<double> k;
    std::vector<double> v;
};

Deq dequant_cache(const std::vector<uint8_t>& kc, const std::vector<uint8_t>& vc, int rows) {
    Deq q;
    q.k.resize(static_cast<std::size_t>(rows) * k_c);
    q.v.resize(q.k.size());
    const int kb = block_bytes_of(kv::Format::int8, true);
    const int vb = block_bytes_of(kv::Format::int8, false);
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < k_hkv; ++g) {
            const uint8_t* kblk = &kc[(static_cast<std::size_t>(r / k_blk) * k_hkv + g) * kb];
            const uint8_t* vblk = &vc[(static_cast<std::size_t>(r / k_blk) * k_hkv + g) * vb];
            for (int d = 0; d < k_d; ++d) {
                const std::size_t i = (static_cast<std::size_t>(r) * k_hkv + g) * k_d + d;
                q.k[i] = key_at(kblk, r % k_blk, d);
                q.v[i] = value_at(vblk, r % k_blk, d);
            }
        }
    }
    return q;
}

void make_cache_rows(Rng& rng, int rows, std::vector<float>& rk, std::vector<float>& rv) {
    rk.resize(static_cast<std::size_t>(rows) * k_c);
    rv.resize(rk.size());
    for (int r = 0; r < rows * k_hkv; ++r) {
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
            rk[static_cast<std::size_t>(r) * k_d + d] =
                round_bf16_f32(static_cast<float>(kv[d] * fk));
            rv[static_cast<std::size_t>(r) * k_d + d] =
                round_bf16_f32(static_cast<float>(vv[d] * fv));
        }
    }
}

template <class Bias>
std::vector<double> attend_deq(const Deq& q, const double* qr, int g, int p, double sink,
                               Bias&& bias) {
    std::vector<double> s(p + 1), o(k_d, 0.0);
    double mx = sink;
    for (int j = 0; j <= p; ++j) {
        double d = 0.0;
        for (int e = 0; e < k_d; ++e) {
            d += qr[e] * q.k[(static_cast<std::size_t>(j) * k_hkv + g) * k_d + e];
        }
        s[j] = d / 128.0 / std::sqrt(128.0) + bias(p - j);
        mx = std::max(mx, s[j]);
    }
    double den = std::exp(sink - mx);
    for (int j = 0; j <= p; ++j) {
        const double e = std::exp(s[j] - mx);
        den += e;
        for (int d = 0; d < k_d; ++d) {
            o[d] += e * q.v[(static_cast<std::size_t>(j) * k_hkv + g) * k_d + d];
        }
    }
    for (double& x : o) x /= den;
    fwht_f64(o);
    for (int d = 0; d < k_d; ++d) o[d] *= fwht_sign(d) / 128.0;
    return o;
}

bool check_pack(const std::vector<float>& rk, const std::vector<float>& rv, int rows,
                const std::vector<uint8_t>& kc, const std::vector<uint8_t>& vc, const Deq& q) {
    const int kb = block_bytes_of(kv::Format::int8, true);
    const int vb = block_bytes_of(kv::Format::int8, false);
    std::size_t exact_off = 0;
    double se[2] = {0.0, 0.0}, sr[2] = {0.0, 0.0};
    std::vector<uint8_t> blk(std::max(kb, vb));
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < k_hkv; ++g) {
            for (int kv_idx = 0; kv_idx < 2; ++kv_idx) {
                const bool is_key = (kv_idx == 0);
                const int n = is_key ? kb : vb;
                const int j = r % k_blk;
                const uint8_t* got =
                    &(is_key ? kc : vc)[(static_cast<std::size_t>(r / k_blk) * k_hkv + g) * n];
                const float* row =
                    &(is_key ? rk : rv)[(static_cast<std::size_t>(r) * k_hkv + g) * k_d];
                std::fill(blk.begin(), blk.end(), uint8_t{0});
                encode_i8_slot(is_key, row, blk.data(), j);
                for (int d = 0; d < k_d; ++d) {
                    const int off = i8_byte_off(is_key, j, d);
                    if (got[off] != blk[off]) ++exact_off;
                }
                const int sc_off = is_key ? i8_k_scale_off(j) : i8_v_scale_off(j);
                if (got[sc_off] != blk[sc_off] || got[sc_off + 1] != blk[sc_off + 1]) ++exact_off;
                const auto& deq = is_key ? q.k : q.v;
                std::vector<double> x(row, row + k_d);
                const auto y = rot_f64(x.data());
                for (int d = 0; d < k_d; ++d) {
                    const double e =
                        deq[(static_cast<std::size_t>(r) * k_hkv + g) * k_d + d] - y[d];
                    se[kv_idx] += e * e;
                    sr[kv_idx] += y[d] * y[d];
                }
            }
        }
    }
    const double ek = std::sqrt(se[0] / sr[0]);
    const double ev = std::sqrt(se[1] / sr[1]);
    const bool ok = (exact_off == 0) && ek <= k_int8_rms_bound && ev <= k_int8_rms_bound;
    std::printf("%s int8 pack_kv %d rows: exact_off=%zu rms_k=%.4f rms_v=%.4f\n",
                ok ? "PASS" : "FAIL", rows, exact_off, ek, ev);
    return ok;
}

bool run_decode_lb(const GpuContext& ctx, Rng& rng, int m, int p0, bool check_packed) {
    constexpr kv::Format k_fmt = kv::Format::int8;
    std::vector<float> proj(static_cast<std::size_t>(m) * k_r);
    for (int mi = 0; mi < m; ++mi) {
        for (int r = 0; r < k_r; ++r) {
            double s = 1.0;
            if (r >= k_off_rel && r < k_off_sink) s = 3.0;
            else if (r >= k_off_sink && r < k_off_k) s = 2.0;
            else if (r >= k_off_kdyn) s = 0.3;
            proj[static_cast<std::size_t>(mi) * k_r + r] =
                round_bf16_f32(static_cast<float>(rng.normal() * s));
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

    std::vector<float> rk, rv;
    make_cache_rows(rng, k_cap, rk, rv);
    DeviceArray<uint16_t> drk(to_bf16(rk)), drv(to_bf16(rv));
    const ModelConfig kv_cfg = ModelConfig::inkling2_mini();
    DeviceArray<uint8_t> dk(kv::k_bytes(k_fmt, k_cap, kv_cfg)),
        dv(kv::v_bytes(k_fmt, k_cap, kv_cfg));

    attn::PackKv pk{};
    pk.format = k_fmt;
    pk.k = drk.get();
    pk.v = drv.get();
    pk.tokens = k_cap;
    pk.pos0 = 0;
    pk.k_cache = dk.get();
    pk.v_cache = dv.get();
    attn::pack_kv(pk, ctx.stream.get());
    ctx.sync();

    const auto packed_k = check_packed ? dk.download() : std::vector<uint8_t>{};
    const auto packed_v = check_packed ? dv.download() : std::vector<uint8_t>{};

    DeviceArray<float> dproj(proj), dqs(q_scale), drs(r_scale), drp(rel_proj), dkc(kconv),
        dvc(vconv), dck(ck0), dcv(cv0);
    DeviceArray<int64_t> dpos(std::vector<int64_t>{p0});
    DeviceArray<uint16_t> dout(static_cast<std::size_t>(m) * k_hq * k_d);
    const attn::WorkspaceBytes wb = attn::workspace_bytes(ctx.facts, ctx.paths, 8, k_cap, k_fmt);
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
    a.k_cache = dk.get();
    a.v_cache = dv.get();
    a.format = k_fmt;
    a.cache_rows = k_cap;
    a.pos = dpos.get();
    a.window = 0;
    a.log_scaling = true;
    a.workspace = {scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
    a.out = dout.get();

    attn::decode(a, ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();

    const auto out_first = dout.download();
    const auto kc = dk.download();
    const auto vc = dv.download();
    const Deq q = dequant_cache(kc, vc, p0 + m);
    bool ok = true;
    if (check_packed) {
        ok &= check_pack(rk, rv, k_cap, packed_k, packed_v, dequant_cache(packed_k, packed_v, k_cap));
    }

    std::vector<double> qr(static_cast<std::size_t>(m) * k_hq * k_d),
        rl(static_cast<std::size_t>(m) * k_hq * k_ext);
    for (int mi = 0; mi < m; ++mi) {
        const int p = p0 + mi;
        const double tau = 1.0 + 0.1 * std::log(std::max((p + 1) / 8192.0, 1.0));
        std::vector<double> qm(k_hq * k_d), rm(k_hq * k_drel);
        for (int i = 0; i < k_hq * k_d; ++i) {
            qm[i] = proj[static_cast<std::size_t>(mi) * k_r + i] * q_scale[i];
        }
        for (int i = 0; i < k_hq * k_drel; ++i) {
            rm[i] = proj[static_cast<std::size_t>(mi) * k_r + k_off_rel + i] * r_scale[i];
        }
        clip_rows(qm, k_hq, k_d, k_qk_clip);
        clip_rows(rm, k_hq, k_drel, k_rel_clip);
        for (double& v : qm) v = rbf(rbf(v) * tau);
        for (double& v : rm) v = rbf(rbf(v) * tau);
        for (int h = 0; h < k_hq; ++h) {
            const auto y = rot_f64(&qm[static_cast<std::size_t>(h) * k_d]);
            for (int d = 0; d < k_d; ++d) {
                qr[(static_cast<std::size_t>(mi) * k_hq + h) * k_d + d] =
                    f16_to_f32(f32_to_f16(static_cast<float>(y[d])));
            }
            for (int d = 0; d < k_ext; ++d) {
                double s = 0.0;
                for (int j = 0; j < k_drel; ++j) {
                    s += rm[static_cast<std::size_t>(h) * k_drel + j] *
                         rbf(rel_proj[static_cast<std::size_t>(j) * k_ext + d]);
                }
                rl[(static_cast<std::size_t>(mi) * k_hq + h) * k_ext + d] = rbf(s);
            }
        }
    }

    std::vector<double> exact(static_cast<std::size_t>(m) * k_hq * k_d), spec(exact.size());
    for (int mi = 0; mi < m; ++mi) {
        for (int h = 0; h < k_hq; ++h) {
            auto bias = [&](int d) {
                return d < k_ext ? rl[(static_cast<std::size_t>(mi) * k_hq + h) * k_ext + d] : 0.0;
            };
            const double sink = proj[static_cast<std::size_t>(mi) * k_r + k_off_sink + h];
            const auto o = attend_deq(q, &qr[(static_cast<std::size_t>(mi) * k_hq + h) * k_d],
                                      h / 3, p0 + mi, sink, bias);
            for (int d = 0; d < k_d; ++d) {
                const std::size_t i = (static_cast<std::size_t>(mi) * k_hq + h) * k_d + d;
                const double gate =
                    1.0 / (1.0 + std::exp(-static_cast<double>(
                                     proj[static_cast<std::size_t>(mi) * k_r + k_off_gate +
                                          h * k_d + d])));
                exact[i] = o[d] * gate;
                spec[i] = rbf(rbf(o[d]) * gate);
            }
        }
    }
    char what[96];
    std::snprintf(what, sizeof(what), "int8 decode p0=%d M=%d", p0, m);
    ok &= OracleCheck{what, 1.0 / 128.0, 2e-3, 0.05}(bf16_to_f32_vec(out_first), exact, &spec);

    const int kb = block_bytes_of(k_fmt, true);
    const int vb = block_bytes_of(k_fmt, false);
    const int first = (p0 + m + k_blk - 1) / k_blk;
    std::vector<uint8_t> k2 = kc, v2 = vc;
    for (std::size_t i = static_cast<std::size_t>(first) * k_hkv * kb; i < k2.size(); ++i) {
        k2[i] = static_cast<uint8_t>(rng.next());
    }
    for (std::size_t i = static_cast<std::size_t>(first) * k_hkv * vb; i < v2.size(); ++i) {
        v2[i] = static_cast<uint8_t>(rng.next());
    }
    dk.upload(k2);
    dv.upload(v2);
    dck.upload(ck0);
    dcv.upload(cv0);
    attn::decode(a, ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();
    ok &= (dout.download() == out_first);
    return ok;
}

bool run_prefill_lb(const GpuContext& ctx, Rng& rng, int pos0, int tokens,
                    const gpu::Facts* facts_override = nullptr) {
    constexpr kv::Format k_fmt = kv::Format::int8;
    const gpu::Facts& facts = facts_override ? *facts_override : ctx.facts;
    const int l_len = pos0 + tokens;
    std::vector<float> rk, rv;
    make_cache_rows(rng, l_len, rk, rv);
    const std::vector<float> qv =
        randn_bf16(rng, static_cast<std::size_t>(tokens) * k_hq * k_d, 1.5);
    const std::vector<float> rel =
        randn_bf16(rng, static_cast<std::size_t>(tokens) * k_hq * k_ext, 1.0);
    const std::vector<float> pj = randn_bf16(rng, static_cast<std::size_t>(tokens) * k_r, 1.0);

    DeviceArray<uint16_t> drk(to_bf16(rk)), drv(to_bf16(rv)), dq(to_bf16(qv)),
        drel(to_bf16(rel)), dpj(to_bf16(pj)), dout(static_cast<std::size_t>(tokens) * k_hq * k_d);
    const ModelConfig kv_cfg = ModelConfig::inkling2_mini();
    DeviceArray<uint8_t> dk(kv::k_bytes(k_fmt, l_len, kv_cfg)),
        dv(kv::v_bytes(k_fmt, l_len, kv_cfg));
    dk.zero(ctx.stream.get());
    dv.zero(ctx.stream.get());

    kv::CacheView view{};
    view.k[0] = dk.get();
    view.v[0] = dv.get();
    view.capacity_tokens = l_len;
    view.format = k_fmt;
    attn::pack_kv(view, 0, drk.get(), drv.get(), tokens + pos0, 0, ctx.stream.get());

    attn::Prefill pf{};
    pf.q = dq.get();
    pf.k = dk.get();
    pf.v = dv.get();
    pf.format = k_fmt;
    pf.kv_len = l_len;
    pf.tokens = tokens;
    pf.pos0 = pos0;
    pf.window = 0;
    pf.rel = drel.get();
    pf.proj = dpj.get();
    pf.proj_ld = k_r;
    pf.out = dout.get();
    attn::prefill(pf, facts, ctx.paths, ctx.stream.get());
    ctx.sync();

    const Deq q = dequant_cache(dk.download(), dv.download(), l_len);
    std::vector<double> exact(static_cast<std::size_t>(tokens) * k_hq * k_d), spec(exact.size());
    for (int t = 0; t < tokens; ++t) {
        for (int h = 0; h < k_hq; ++h) {
            std::vector<double> qd(k_d);
            for (int d = 0; d < k_d; ++d) {
                qd[d] = qv[(static_cast<std::size_t>(t) * k_hq + h) * k_d + d];
            }
            auto qr = rot_f64(qd.data());
            for (double& x : qr) x = f16_to_f32(f32_to_f16(static_cast<float>(x)));
            const auto o = attend_deq(
                q, qr.data(), h / 3, pos0 + t, pj[static_cast<std::size_t>(t) * k_r + k_off_sink + h],
                [&](int d) {
                    return d < k_ext
                               ? static_cast<double>(
                                     rel[(static_cast<std::size_t>(t) * k_hq + h) * k_ext + d])
                               : 0.0;
                });
            for (int d = 0; d < k_d; ++d) {
                const std::size_t i = (static_cast<std::size_t>(t) * k_hq + h) * k_d + d;
                const double gate =
                    1.0 / (1.0 + std::exp(-static_cast<double>(
                                     pj[static_cast<std::size_t>(t) * k_r + k_off_gate + h * k_d +
                                        d])));
                exact[i] = o[d] * gate;
                spec[i] = rbf(rbf(o[d]) * gate);
            }
        }
    }
    char what[96];
    std::snprintf(what, sizeof(what), "int8 prefill pos0=%d T=%d sms=%d", pos0, tokens, facts.sms);
    return OracleCheck{what, 1.0 / 128.0, 2e-3, 0.05}(bf16_download(dout), exact, &spec);
}

}  // namespace

int main(int argc, char** argv) {
    if (!require_gpu()) return seppia::test::k_skip_code;
    bool fast = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") fast = true;
    }
    return seppia::test::run("kernels_attn_lb", [fast] {
        GpuContext ctx;
        Rng rng(4243);
        bool ok = true;

        const std::vector<int> p0s = fast ? std::vector<int>{3000} : std::vector<int>{0, 3000, 9005};
        const std::vector<int> ms = fast ? std::vector<int>{1, 4} : std::vector<int>{1, 2, 4, 8};
        for (int p0 : p0s) {
            for (int m : ms) {
                const bool check_packed = (p0 == p0s.front() && m == 1);
                ok &= run_decode_lb(ctx, rng, m, p0, check_packed);
            }
        }
        if (!fast) ok &= run_decode_lb(ctx, rng, 3, 4637, false);
        ok &= run_prefill_lb(ctx, rng, 0, 77);
        if (!fast) ok &= run_prefill_lb(ctx, rng, 1500, 256);
        {
            gpu::Facts amp_facts = ctx.facts;
            amp_facts.cc_major = 8;
            amp_facts.cc_minor = 6;
            amp_facts.sms = 82;
            ok &= run_prefill_lb(ctx, rng, 0, 512, &amp_facts);
        }

        SEPPIA_TEST_CHECK(ok);
    });
}
