#include "l0_common.h"

#include "models/inkling2/kernels/draft/draft.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace kd = seppia::kernels::draft;

namespace {

constexpr int k_h = kd::k_hidden;
constexpr int k_d = kd::k_head_dim;

std::vector<double> rms_row_f64(const float* x, int n, const float* w) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
    const double rs = 1.0 / std::sqrt(ss / n + kd::k_eps);
    std::vector<double> y(n);
    for (int i = 0; i < n; ++i) y[i] = rbf(x[i] * rs * w[i]);
    return y;
}

std::vector<double> rope_f64(const std::vector<double>& y, int pos) {
    std::vector<double> o(k_d);
    for (int i = 0; i < k_d / 2; ++i) {
        const double inv = std::pow(static_cast<double>(kd::k_rope_theta), (-2.0 * i) / k_d);
        const double ang = static_cast<double>(pos) * inv;
        const double c = std::cos(ang);
        const double s = std::sin(ang);
        o[i] = rbf(y[i] * c - y[i + k_d / 2] * s);
        o[i + k_d / 2] = rbf(y[i + k_d / 2] * c + y[i] * s);
    }
    return o;
}

std::vector<double> norm_rope_f64(const float* x, const float* w, int pos) {
    return rope_f64(rms_row_f64(x, k_d, w), pos);
}

void set_params(const GpuContext& ctx, kd::Params* p, int anchor, int pos, float temp, int start,
                uint64_t seed) {
    kd::set_seed(p, seed, ctx.stream.get());
    kd::set_inputs(p, anchor, pos, temp, ctx.stream.get());
    kd::set_commit_start(p, start, ctx.stream.get());
    ctx.sync();
}

bool test_mix_rmsnorm(const GpuContext& ctx, Rng& rng) {
    const int rows = 5;
    const auto feats = randn_bf16(rng, static_cast<std::size_t>(rows) * 4 * k_h, 1.0);
    const auto alpha = randn_bf16(rng, 4, 0.5);
    const auto w = randn_bf16(rng, k_h, 0.3);
    DeviceArray<uint16_t> d_feats(to_bf16(feats)), d_alpha(to_bf16(alpha)), d_w(to_bf16(w)),
        d_out(static_cast<std::size_t>(rows) * k_h);

    kd::mix_rmsnorm(d_feats.get(), rows, d_alpha.get(), d_w.get(), d_out.get(), ctx.stream.get());
    ctx.sync();

    std::vector<double> ref;
    for (int i = 0; i < rows; ++i) {
        std::vector<float> m(k_h);
        const float* fr = feats.data() + static_cast<std::size_t>(i) * 4 * k_h;
        for (int d = 0; d < k_h; ++d) {
            m[d] = ((fr[d] * alpha[0] + fr[k_h + d] * alpha[1]) + fr[2 * k_h + d] * alpha[2]) +
                   fr[3 * k_h + d] * alpha[3];
        }
        auto y = rms_row_f64(m.data(), k_h, w.data());
        ref.insert(ref.end(), y.begin(), y.end());
    }
    return OracleCheck{"draft::mix_rmsnorm", 1.0 / 64.0, 2e-3, 0.02}(bf16_download(d_out), ref, &ref);
}

bool test_qkv_rope(const GpuContext& ctx, Rng& rng) {
    const int p_pos = 37;
    const int ctx_slots = 64;
    const auto qkv = randn_bf16(rng, static_cast<std::size_t>(kd::k_block_tokens) * kd::k_qkv_rows, 1.0);
    const auto qn = randn_bf16(rng, k_d, 0.5);
    const auto kn = randn_bf16(rng, k_d, 0.5);
    DeviceArray<float> d_qkv(qkv);
    DeviceArray<uint16_t> d_qn(to_bf16(qn)), d_kn(to_bf16(kn)),
        d_q(static_cast<std::size_t>(kd::k_block_tokens) * kd::k_q_dim);
    DeviceArray<kd::Params> p(1);
    set_params(ctx, p.get(), 0, p_pos, 0.0f, 0, 1);

    bool ok = true;
    struct Case {
        bool local;
        bool fp8;
        const char* label;
    };
    for (const Case cs : {Case{true, false, "local bf16"}, Case{false, false, "global bf16"},
                          Case{false, true, "global fp8"}}) {
        const int slots = cs.local ? (kd::k_window + kd::k_block_tokens) : ctx_slots;
        DeviceArray<uint8_t> dk(static_cast<std::size_t>(slots) * kd::k_kv_dim * (cs.fp8 ? 1 : 2));
        DeviceArray<uint8_t> dv(static_cast<std::size_t>(slots) * kd::k_kv_dim * (cs.fp8 ? 1 : 2));
        kd::qkv_rope(d_qkv.get(), d_qn.get(), d_kn.get(), p.get(), d_q.get(), dk.get(), dv.get(),
                     cs.fp8, cs.local, ctx_slots, ctx.stream.get());
        ctx.sync();

        std::vector<double> ref_q(static_cast<std::size_t>(kd::k_block_tokens) * kd::k_q_dim);
        std::vector<double> ref_k(static_cast<std::size_t>(slots) * kd::k_kv_dim, 0.0);
        std::vector<double> ref_v(static_cast<std::size_t>(slots) * kd::k_kv_dim, 0.0);
        for (int i = 0; i < kd::k_block_tokens; ++i) {
            const float* row = qkv.data() + static_cast<std::size_t>(i) * kd::k_qkv_rows;
            for (int h = 0; h < kd::k_q_heads; ++h) {
                auto q = norm_rope_f64(row + h * k_d, qn.data(), p_pos + i);
                std::copy(q.begin(), q.end(), ref_q.begin() + (static_cast<std::size_t>(i) * kd::k_q_heads + h) * k_d);
            }
            const int slot = cs.local ? (kd::k_window + i) : ((p_pos + i) % ctx_slots);
            for (int g = 0; g < kd::k_kv_heads; ++g) {
                auto k = norm_rope_f64(row + kd::k_q_dim + g * k_d, kn.data(), p_pos + i);
                for (int d = 0; d < k_d; ++d) {
                    const std::size_t at = (static_cast<std::size_t>(slot) * kd::k_kv_heads + g) * k_d + d;
                    ref_k[at] = cs.fp8 ? fp8_e4m3_to_f32(f32_to_e4m3(static_cast<float>(k[d]))) : k[d];
                    const float vv = row[kd::k_q_dim + kd::k_kv_dim + g * k_d + d];
                    ref_v[at] = cs.fp8 ? fp8_e4m3_to_f32(f32_to_e4m3(vv)) : vv;
                }
            }
        }
        auto decode_buf = [&](const DeviceArray<uint8_t>& buf) {
            const auto raw = buf.download();
            std::vector<float> out(cs.fp8 ? raw.size() : raw.size() / 2);
            for (std::size_t i = 0; i < out.size(); ++i) {
                if (cs.fp8) out[i] = fp8_e4m3_to_f32(raw[i]);
                else {
                    uint16_t b = 0;
                    std::memcpy(&b, &raw[2 * i], 2);
                    out[i] = bf16_to_f32(b);
                }
            }
            return out;
        };
        const double k_tol_rel = cs.fp8 ? (1.0 / 8.0) : (1.0 / 64.0);
        ok &= OracleCheck{cs.label, k_tol_rel, 2e-2, 0.03}(bf16_download(d_q), ref_q);
        ok &= OracleCheck{cs.label, k_tol_rel, 2e-2, 0.03}(decode_buf(dk), ref_k);
        ok &= OracleCheck{cs.label, cs.fp8 ? (1.0 / 8.0) : 0.0, 1e-6, 0.01}(decode_buf(dv), ref_v);
    }
    return ok;
}

bool test_block_attention(const GpuContext& ctx, Rng& rng) {
    struct Case {
        bool local;
        int nkeys;
        int p_pos;
        bool fp8;
        const char* name;
    };
    const Case cases[] = {
        {true, kd::k_window + kd::k_block_tokens, 1500, false, "block_attention local wrapped"},
        {true, kd::k_window + kd::k_block_tokens, 0, false, "block_attention local empty"},
        {false, 1536, 1300, false, "block_attention global bf16"},
        {false, 8192, 7000, false, "block_attention global 8k bf16"},
        {false, 1536, 1300, true, "block_attention global fp8"},
    };
    DeviceArray<kd::Params> p(1);
    bool ok = true;
    for (const Case& c : cases) {
        set_params(ctx, p.get(), 0, c.p_pos, 0.0f, 0, 1);
        const auto q = randn_bf16(rng, static_cast<std::size_t>(kd::k_block_tokens) * kd::k_q_dim, 1.0);
        auto kf = randn_bf16(rng, static_cast<std::size_t>(c.nkeys) * kd::k_kv_dim, 1.0);
        auto vf = randn_bf16(rng, static_cast<std::size_t>(c.nkeys) * kd::k_kv_dim, 1.0);
        auto encode_kv = [&](std::vector<float>& vals) {
            std::vector<uint8_t> raw(vals.size() * (c.fp8 ? 1 : 2));
            for (std::size_t i = 0; i < vals.size(); ++i) {
                if (c.fp8) {
                    raw[i] = f32_to_e4m3(vals[i]);
                    vals[i] = fp8_e4m3_to_f32(raw[i]);
                } else {
                    const uint16_t b = f32_to_bf16(vals[i]);
                    std::memcpy(&raw[2 * i], &b, 2);
                }
            }
            return raw;
        };
        const auto kb = encode_kv(kf);
        const auto vb = encode_kv(vf);
        std::vector<int32_t> cpos(kd::k_window);
        for (int j = 0; j < kd::k_window; ++j) {
            const int pos = (c.p_pos - 1) - (((c.p_pos - 1 - j) % kd::k_window + kd::k_window) % kd::k_window);
            cpos[j] = (pos >= 0 && rng.uniform() > 0.05) ? pos : -1;
        }
        DeviceArray<uint16_t> dq(to_bf16(q)), dout(static_cast<std::size_t>(kd::k_block_tokens) * kd::k_q_dim);
        DeviceArray<uint8_t> dk(kb), dv(vb);
        DeviceArray<int32_t> dcpos(cpos);
        DeviceArray<float> ws(kd::attention_workspace_floats(c.nkeys));

        kd::block_attention(dq.get(), dk.get(), dv.get(), c.nkeys, c.local ? dcpos.get() : nullptr,
                            c.fp8, p.get(), ws.get(), dout.get(), ctx.stream.get());
        ctx.sync();

        const auto got = bf16_download(dout);
        double worst = 0.0;
        for (int h = 0; h < kd::k_q_heads; ++h) {
            const int g = h / 3;
            for (int i = 0; i < kd::k_block_tokens; ++i) {
                std::vector<double> s(c.nkeys, -INFINITY);
                double m = -INFINITY;
                for (int j = 0; j < c.nkeys; ++j) {
                    const bool valid = c.local
                                           ? (j >= kd::k_window || (cpos[j] >= 0 && cpos[j] < c.p_pos && cpos[j] >= c.p_pos - kd::k_window))
                                           : (j < c.p_pos + kd::k_block_tokens);
                    if (!valid) continue;
                    double dot = 0.0;
                    for (int d = 0; d < k_d; ++d) {
                        dot += static_cast<double>(q[(static_cast<std::size_t>(i) * kd::k_q_heads + h) * k_d + d]) *
                               kf[(static_cast<std::size_t>(j) * kd::k_kv_heads + g) * k_d + d];
                    }
                    s[j] = dot / std::sqrt(static_cast<double>(k_d));
                    m = std::max(m, s[j]);
                }
                double l = 0.0;
                std::vector<double> o(k_d, 0.0), oa(k_d, 0.0);
                for (int j = 0; j < c.nkeys; ++j) {
                    if (s[j] == -INFINITY) continue;
                    const double e = std::exp(s[j] - m);
                    l += e;
                    for (int d = 0; d < k_d; ++d) {
                        const double v = vf[(static_cast<std::size_t>(j) * kd::k_kv_heads + g) * k_d + d];
                        o[d] += e * v;
                        oa[d] += e * std::fabs(v);
                    }
                }
                for (int d = 0; d < k_d; ++d) {
                    const double ref = rbf(o[d] / l);
                    const double tol = std::ldexp(oa[d] / l, -8) + std::ldexp(std::fabs(ref), -7) + 1e-6;
                    const std::size_t idx = static_cast<std::size_t>(i) * kd::k_q_dim + h * k_d + d;
                    worst = std::max(worst, std::fabs(got[idx] - ref) / tol);
                }
            }
        }
        const bool pass = (worst <= 1.0);
        std::printf("%s %s: worst=%.3f\n", pass ? "PASS" : "FAIL", c.name, worst);
        ok &= pass;
    }
    return ok;
}

bool test_markov_and_accept(const GpuContext& ctx, Rng& rng) {
    const int v_len = 2048;
    const auto rnn_w = randn_bf16(rng, static_cast<std::size_t>(kd::k_rnn_out) * kd::k_rnn_in, 0.02);
    const auto rnn_b = randn_bf16(rng, kd::k_rnn_out, 0.5);
    const auto w1 = randn_bf16(rng, static_cast<std::size_t>(v_len) * kd::k_rank, 1.0);
    const auto fold_w = randn_bf16(rng, static_cast<std::size_t>(v_len) * kd::k_rank, 0.2);
    const auto fold_b = randn_bf16(rng, v_len, 1.0);
    const auto h = randn_bf16(rng, static_cast<std::size_t>(kd::k_gamma) * k_h, 1.0);
    const auto f_rnn = randn_bf16(rng, k_h, 1.0);
    std::vector<float> base(static_cast<std::size_t>(kd::k_gamma) * v_len);
    for (float& x : base) x = round_bf16_f32(static_cast<float>(rng.normal() * 5.0));

    DeviceArray<uint16_t> d_rnn_w(to_bf16(rnn_w)), d_rnn_b(to_bf16(rnn_b)), d_w1(to_bf16(w1)),
        d_fw(to_bf16(fold_w)), d_fb(to_bf16(fold_b)), d_h(to_bf16(h)), d_f(to_bf16(f_rnn)),
        d_state(static_cast<std::size_t>(kd::k_gamma + 1) * kd::k_rank), d_latent(kd::k_rank);
    DeviceArray<float> d_base(base), d_val(static_cast<std::size_t>(kd::k_gamma) * kd::k_candidates),
        d_part(static_cast<std::size_t>(kd::k_gamma) * kd::k_rnn_out),
        d_logits(static_cast<std::size_t>(kd::k_gamma) * kd::k_candidates),
        d_draft(std::vector<float>(static_cast<std::size_t>(kd::k_gamma) * v_len, -INFINITY)),
        d_conf(kd::k_gamma), d_qstats(2 * kd::k_gamma);
    DeviceArray<int32_t> d_idx(static_cast<std::size_t>(kd::k_gamma) * kd::k_candidates),
        d_row(static_cast<std::size_t>(kd::k_gamma) * kd::k_candidates),
        d_prev(static_cast<std::size_t>(kd::k_gamma) * kd::k_candidates), d_tokens(kd::k_gamma);
    DeviceArray<uint64_t> d_picks(kd::k_gamma);
    DeviceArray<kd::Params> p(1);
    DeviceArray<uint8_t> topk_ws(kd::topk_workspace_bytes(kd::k_gamma));

    kd::topk_candidates(d_base.get(), kd::k_gamma, v_len, nullptr, d_val.get(), d_idx.get(),
                        d_row.get(), topk_ws.get(), ctx.stream.get());
    kd::markov_pre(d_rnn_w.get(), d_h.get(), d_f.get(), d_part.get(), ctx.stream.get());
    ctx.sync();

    const auto cand_val = d_val.download();
    const auto cand_idx = d_idx.download();
    const auto part = d_part.download();

    std::vector<uint8_t> fq_bytes(static_cast<std::size_t>(v_len) * kd::k_rank);
    std::vector<float> fs(v_len), fq_vals(static_cast<std::size_t>(v_len) * kd::k_rank);
    for (int r = 0; r < v_len; ++r) {
        float amax = 0.0f;
        for (int c = 0; c < kd::k_rank; ++c) amax = std::max(amax, std::fabs(fold_w[static_cast<std::size_t>(r) * kd::k_rank + c]));
        fs[r] = amax / 127.0f;
        for (int c = 0; c < kd::k_rank; c += 4) {
            int q[4];
            for (int j = 0; j < 4; ++j) {
                q[j] = fs[r] > 0.0f ? std::clamp(static_cast<int>(std::nearbyint(fold_w[static_cast<std::size_t>(r) * kd::k_rank + c + j] / fs[r])), -127, 127) : 0;
                fq_vals[static_cast<std::size_t>(r) * kd::k_rank + c + j] = static_cast<float>(q[j]);
            }
            pack_int8_sm(q, &fq_bytes[static_cast<std::size_t>(r) * kd::k_rank + c]);
        }
    }
    DeviceArray<uint8_t> d_fq(fq_bytes);
    DeviceArray<float> d_fs(fs), d_logits8(static_cast<std::size_t>(kd::k_gamma) * kd::k_candidates);
    DeviceArray<uint64_t> d_picks8(kd::k_gamma);

    bool ok = true;
    for (const float temp : {0.0f, 0.7f}) {
        set_params(ctx, p.get(), 123, 100, temp, 0, 42);
        d_state.zero(ctx.stream.get());
        d_picks.zero(ctx.stream.get());
        d_picks8.zero(ctx.stream.get());
        ctx.sync();
        for (int i = 0; i < kd::k_gamma; ++i) {
            kd::markov_step(i, d_rnn_w.get(), d_rnn_b.get(), d_w1.get(), d_w1.get(), d_part.get(),
                            d_picks.get(), d_idx.get(), p.get(), d_state.get(), d_latent.get(),
                            ctx.stream.get());
            kd::markov_logits(i, d_fw.get(), nullptr, d_fb.get(), d_val.get(), d_idx.get(),
                              d_latent.get(), p.get(), d_logits.get(), d_picks.get(), ctx.stream.get());
            kd::markov_logits(i, d_fq.get(), d_fs.get(), d_fb.get(), d_val.get(), d_idx.get(),
                              d_latent.get(), p.get(), d_logits8.get(), d_picks8.get(), ctx.stream.get());
            ctx.sync();

            const auto lat = bf16_download(d_latent);
            const auto logits = d_logits.download();
            const auto logits8 = d_logits8.download();
            std::vector<double> ref(kd::k_candidates), ref8(kd::k_candidates);
            std::vector<float> got(kd::k_candidates), got8(kd::k_candidates);
            for (int k = 0; k < kd::k_candidates; ++k) {
                const int c = cand_idx[static_cast<std::size_t>(i) * kd::k_candidates + k];
                double dot = 0.0, dot8 = 0.0;
                for (int e = 0; e < kd::k_rank; ++e) {
                    dot += static_cast<double>(fold_w[static_cast<std::size_t>(c) * kd::k_rank + e]) * lat[e];
                    dot8 += static_cast<double>(fq_vals[static_cast<std::size_t>(c) * kd::k_rank + e]) * lat[e];
                }
                const float b = round_bf16_f32(fold_b[c] + round_bf16_f32(static_cast<float>(dot)));
                const float t = round_bf16_f32(cand_val[static_cast<std::size_t>(i) * kd::k_candidates + k] + b);
                ref[k] = rbf(30.0 * std::tanh(t / 30.0));
                got[k] = logits[static_cast<std::size_t>(i) * kd::k_candidates + k];

                const float b8 = round_bf16_f32(fold_b[c] + round_bf16_f32(static_cast<float>(dot8 * fs[c])));
                const float t8 = round_bf16_f32(cand_val[static_cast<std::size_t>(i) * kd::k_candidates + k] + b8);
                ref8[k] = rbf(30.0 * std::tanh(t8 / 30.0));
                got8[k] = logits8[static_cast<std::size_t>(i) * kd::k_candidates + k];
            }
            ok &= OracleCheck{"markov_logits bf16", 1.0 / 64.0, 2e-2, 0.03}(got, ref, &ref);
            ok &= OracleCheck{"markov_logits int8", 1.0 / 64.0, 2e-2, 0.03}(got8, ref8, &ref8);
        }
        kd::markov_finish(d_idx.get(), d_logits.get(), d_picks.get(), d_prev.get(), d_draft.get(),
                          v_len, d_tokens.get(), d_conf.get(), d_qstats.get(), p.get(), ctx.stream.get());
        ctx.sync();
    }

    {
        DeviceArray<int32_t> dtgt(std::vector<int32_t>{10, 20, 30, 40}),
            ddraft(std::vector<int32_t>{10, 20, 99});
        DeviceArray<kd::AcceptResult> dout(1);
        kd::greedy_accept(dtgt.get(), ddraft.get(), 3, dout.get(), ctx.stream.get());
        ctx.sync();
        const auto res = dout.download()[0];
        ok &= (res.accepted == 2 && res.next == 30);
    }

    {
        const int v = 16;
        const int n = 2;
        const float temp = 0.9f;
        std::vector<float> probs((n + 1) * v), dl(n * v, -INFINITY);
        for (int r = 0; r <= n; ++r) {
            double s = 0.0;
            for (int x = 0; x < v; ++x) {
                probs[r * v + x] = static_cast<float>(rng.uniform(0.1, 1.0));
                s += probs[r * v + x];
            }
            for (int x = 0; x < v; ++x) probs[r * v + x] = static_cast<float>(probs[r * v + x] / s);
        }
        std::vector<float> qstats(2 * n);
        for (int r = 0; r < n; ++r) {
            float m = -INFINITY, s = 0.0f;
            for (int x = 0; x < v; ++x) {
                dl[r * v + x] = static_cast<float>(rng.normal() * 1.5);
                m = std::max(m, dl[r * v + x] / temp);
            }
            for (int x = 0; x < v; ++x) s += std::exp(dl[r * v + x] / temp - m);
            qstats[2 * r] = m;
            qstats[2 * r + 1] = s;
        }
        const std::vector<int32_t> drafts = {4, 6};
        DeviceArray<float> dp(probs), ddl(dl), dq(qstats), du(std::vector<float>{0.3f, 0.5f}),
            dws(kd::sampled_accept_workspace_floats(v)), dresid(v);
        DeviceArray<int32_t> ddrafts(drafts);
        DeviceArray<kd::AcceptResult> dout(1);

        kd::sampled_accept(dp.get(), ddl.get(), v, v, ddrafts.get(), n, temp, dq.get(), du.get(),
                           dws.get(), dresid.get(), dout.get(), ctx.stream.get());
        ctx.sync();

        int acc = 0;
        std::vector<std::vector<double>> q(n, std::vector<double>(v));
        for (int r = 0; r < n; ++r) {
            double s = 0.0;
            for (int x = 0; x < v; ++x) {
                q[r][x] = std::exp(dl[r * v + x] / temp - qstats[2 * r]) / qstats[2 * r + 1];
                s += q[r][x];
            }
            (void)s;
        }
        const std::vector<float> u = {0.3f, 0.5f};
        while (acc < n && u[acc] * q[acc][drafts[acc]] < probs[acc * v + drafts[acc]]) ++acc;
        ok &= (dout.download()[0].accepted == acc);
        const auto resid = dresid.download();
        for (int x = 0; x < v; ++x) {
            const double ref = acc < n ? std::max(static_cast<double>(probs[acc * v + x]) - q[acc][x], 0.0)
                                       : probs[n * v + x];
            ok &= (std::fabs(resid[x] - ref) <= 1e-6);
        }
    }
    return ok;
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_draft_block", [] {
        GpuContext ctx;
        Rng rng(999);
        bool ok = true;
        ok &= test_mix_rmsnorm(ctx, rng);
        ok &= test_qkv_rope(ctx, rng);
        ok &= test_block_attention(ctx, rng);
        ok &= test_markov_and_accept(ctx, rng);
        {
            kd::TreeProposal host_tp{};
            host_tp.tokens[0] = 42;
            host_tp.mask[0] = 1u;
            host_tp.pos_delta[0] = 0;
            host_tp.parent[0] = -1;
            host_tp.reach_prob[0] = 1.0f;
            for (int i = 1; i < kd::k_block_tokens; ++i) {
                host_tp.tokens[i] = 100 + i;
                host_tp.mask[i] = static_cast<uint8_t>((1u << (i + 1)) - 1u);
                host_tp.pos_delta[i] = static_cast<int8_t>(i);
                host_tp.parent[i] = static_cast<int8_t>(i - 1);
                host_tp.reach_prob[i] = 0.5f;
            }
            host_tp.selected_m = 2;
            host_tp.is_tree = 0;

            kd::SuffixGraft sg{};
            sg.tokens[0] = 101;
            sg.tokens[1] = 500;
            sg.tokens[2] = 501;
            sg.tokens[3] = 502;
            sg.tokens[4] = 503;
            sg.tokens[5] = 504;
            sg.count = 6;
            sg.match_len = 8;
            sg.strong_upgrade = 1;

            DeviceArray<kd::TreeProposal> dtp(std::vector<kd::TreeProposal>{host_tp});
            kd::tree_graft_suffix(dtp.get(), sg, ctx.stream.get(), false);
            ctx.sync();
            const kd::TreeProposal got = dtp.download()[0];
            int32_t scratch[kd::k_gamma]{};
            const bool ref_ok = kd::graft_suffix_plan(host_tp, sg, scratch);
            ok &= ref_ok && (got.selected_m == 8) && (got.is_tree == 1) &&
                  (got.tokens[1] == 101) && (got.tokens[2] == 102) &&
                  (got.tokens[3] == 500) && (got.parent[3] == 1) &&
                  (got.pos_delta[3] == 2) && (got.mask[3] == static_cast<uint8_t>((1u << 0) | (1u << 1) | (1u << 3)));
        }
        SEPPIA_TEST_CHECK(ok);
    });
}
