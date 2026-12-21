#include "l0_common.h"

#include "kernels/attn/attn.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include "models/inkling2/arch.h"

using namespace seppia;
using namespace seppia::test::l0;
namespace attn = seppia::kernels::attn;

namespace {

constexpr int k_hq = seppia::models::inkling2::k_q_heads;
constexpr int k_hk = seppia::models::inkling2::k_kv_heads;
constexpr int k_d = seppia::models::inkling2::k_head_dim;
constexpr int k_rel = attn::k_rel_extent;
constexpr int k_w = attn::k_window;
constexpr int k_proj_ld = attn::k_proj_cols_full;
constexpr int k_gate_off = 3072;
constexpr int k_sink_off = 6528;

struct PrefillInputs {
    int tokens = 0;
    int pos0 = 0;
    std::vector<uint16_t> q;
    std::vector<uint16_t> rel;
    std::vector<uint16_t> proj;
};

PrefillInputs make_inputs(Rng& rng, int tokens, int pos0) {
    PrefillInputs in;
    in.tokens = tokens;
    in.pos0 = pos0;
    in.q.resize(static_cast<std::size_t>(tokens) * k_hq * k_d);
    for (uint16_t& x : in.q) x = f32_to_bf16(static_cast<float>(rng.normal() * 1.2));
    in.rel.resize(static_cast<std::size_t>(tokens) * k_hq * k_rel);
    for (uint16_t& x : in.rel) x = f32_to_bf16(static_cast<float>(rng.normal() * 1.5));
    in.proj.assign(static_cast<std::size_t>(tokens) * k_proj_ld, 0);
    for (int t = 0; t < tokens; ++t) {
        for (int c = 0; c < k_hq * k_d; ++c) {
            in.proj[static_cast<std::size_t>(t) * k_proj_ld + k_gate_off + c] =
                f32_to_bf16(static_cast<float>(rng.normal()));
        }
        for (int h = 0; h < k_hq; ++h) {
            in.proj[static_cast<std::size_t>(t) * k_proj_ld + k_sink_off + h] =
                f32_to_bf16(static_cast<float>(rng.normal() * 2.0));
        }
    }
    return in;
}

void make_kv_row(Rng& rng, float* k, float* v) {
    for (int h = 0; h < k_hk; ++h) {
        double ss = 0.0;
        for (int d = 0; d < k_d; ++d) {
            k[h * k_d + d] = round_bf16_f32(static_cast<float>(rng.normal() * 1.4));
            const double x = rng.normal();
            v[h * k_d + d] = static_cast<float>(x);
            ss += x * x;
        }
        const double r = 1.0 / std::sqrt(ss / k_d + 1e-6);
        for (int d = 0; d < k_d; ++d) {
            v[h * k_d + d] = round_bf16_f32(static_cast<float>(v[h * k_d + d] * r));
        }
    }
}

std::vector<double> prefill_oracle(const PrefillInputs& in, const std::vector<float>& K,
                                   const std::vector<float>& V, const std::vector<int>& kpos,
                                   int window, int stride, std::vector<std::size_t>& index) {
    std::vector<double> out;
    const int l_len = static_cast<int>(kpos.size());
    std::vector<double> s(l_len);
    for (int t = 0; t < in.tokens; t += stride) {
        const int qp = in.pos0 + t;
        for (int h = 0; h < k_hq; ++h) {
            const int g = h / 3;
            const uint16_t* q = &in.q[(static_cast<std::size_t>(t) * k_hq + h) * k_d];
            double mx = -INFINITY;
            for (int j = 0; j < l_len; ++j) {
                const int d = qp - kpos[j];
                const bool valid = kpos[j] >= 0 && d >= 0 && (window == 0 || d < window);
                if (!valid) {
                    s[j] = -INFINITY;
                    continue;
                }
                double dot = 0.0;
                const float* k = &K[(static_cast<std::size_t>(j) * k_hk + g) * k_d];
                for (int e = 0; e < k_d; ++e) dot += static_cast<double>(bf16_to_f32(q[e])) * k[e];
                s[j] = dot / std::sqrt(128.0) +
                       (d < k_rel ? static_cast<double>(bf16_to_f32(in.rel[(static_cast<std::size_t>(t) * k_hq + h) * k_rel + d]))
                                  : 0.0);
                mx = std::max(mx, s[j]);
            }
            const double sink = bf16_to_f32(in.proj[static_cast<std::size_t>(t) * k_proj_ld + k_sink_off + h]);
            double z = 0.0;
            std::vector<double> o(k_d, 0.0);
            for (int j = 0; j < l_len; ++j) {
                if (s[j] == -INFINITY) continue;
                const double p = std::exp(s[j] - mx);
                z += p;
                const double pf =
                    static_cast<double>(f16_to_f32(f32_to_f16(static_cast<float>(p * 32768.0)))) *
                    (1.0 / 32768.0);
                const float* v = &V[(static_cast<std::size_t>(j) * k_hk + g) * k_d];
                for (int e = 0; e < k_d; ++e) o[e] += pf * v[e];
            }
            const double lse = mx + std::log(z);
            const double factor = 1.0 / (1.0 + std::exp(sink - lse));
            for (int e = 0; e < k_d; ++e) {
                const double a = rbf(o[e] / z * factor);
                const double gate = bf16_to_f32(in.proj[static_cast<std::size_t>(t) * k_proj_ld + k_gate_off + h * k_d + e]);
                out.push_back(a / (1.0 + std::exp(-gate)));
                index.push_back((static_cast<std::size_t>(t) * k_hq + h) * k_d + e);
            }
        }
    }
    return out;
}

bool run_full_prefill(const GpuContext& ctx, Rng& rng, bool fp8, int pos0, int tokens) {
    const int l_len = pos0 + tokens;
    const int rows = l_len + 37;
    std::vector<float> K(static_cast<std::size_t>(rows) * k_hk * k_d), V(K.size());
    for (int j = 0; j < rows; ++j) make_kv_row(rng, &K[static_cast<std::size_t>(j) * k_hk * k_d], &V[static_cast<std::size_t>(j) * k_hk * k_d]);

    DeviceArray<uint8_t> kd(K.size() * (fp8 ? 1 : 2)), vd(K.size() * (fp8 ? 1 : 2));
    if (fp8) {
        std::vector<uint8_t> kb(K.size()), vb(K.size());
        for (std::size_t i = 0; i < K.size(); ++i) {
            kb[i] = f32_to_e4m3(K[i]);
            vb[i] = f32_to_e4m3(V[i]);
            K[i] = fp8_e4m3_to_f32(kb[i]);
            V[i] = fp8_e4m3_to_f32(vb[i]);
        }
        kd.upload(kb);
        vd.upload(vb);
    } else {
        std::vector<uint16_t> kb(K.size()), vb(K.size());
        for (std::size_t i = 0; i < K.size(); ++i) {
            kb[i] = f32_to_bf16(K[i]);
            vb[i] = f32_to_bf16(V[i]);
        }
        std::vector<uint8_t> kbytes(K.size() * 2), vbytes(K.size() * 2);
        std::memcpy(kbytes.data(), kb.data(), kbytes.size());
        std::memcpy(vbytes.data(), vb.data(), vbytes.size());
        kd.upload(kbytes);
        vd.upload(vbytes);
    }
    std::vector<int> kpos(l_len);
    for (int j = 0; j < l_len; ++j) kpos[j] = j;
    const PrefillInputs in = make_inputs(rng, tokens, pos0);
    DeviceArray<uint16_t> dq(in.q), drel(in.rel), dproj(in.proj), dout(static_cast<std::size_t>(tokens) * k_hq * k_d);

    attn::Prefill p{};
    p.q = dq.get();
    p.k = kd.get();
    p.v = vd.get();
    p.format = fp8 ? kv::Format::fp8 : kv::Format::bf16;
    p.kv_len = l_len;
    p.tokens = tokens;
    p.pos0 = pos0;
    p.window = 0;
    p.rel = drel.get();
    p.proj = dproj.get();
    p.proj_ld = k_proj_ld;
    p.out = dout.get();
    attn::prefill(p, ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();

    const auto got_bits = dout.download();
    std::vector<std::size_t> index;
    const auto ref = prefill_oracle(in, K, V, kpos, 0, 1, index);
    std::vector<float> got(index.size());
    for (std::size_t i = 0; i < index.size(); ++i) got[i] = bf16_to_f32(got_bits[index[i]]);
    char what[64];
    std::snprintf(what, sizeof(what), "prefill full %s pos0=%d T=%d", fp8 ? "fp8" : "bf16", pos0, tokens);
    return OracleCheck{what, 1.2e-2, 2e-4, 1.0}(got, ref);
}

bool run_sliding_prefill(const GpuContext& ctx, Rng& rng, int pos0, int tokens, bool stale,
                         int stride, bool check_split_parity) {
    std::vector<float> ring_k(static_cast<std::size_t>(k_w) * k_hk * k_d), ring_v(ring_k.size());
    std::vector<int64_t> ring_pos(k_w, -1);
    for (int s = 0; s < k_w; ++s) {
        make_kv_row(rng, &ring_k[static_cast<std::size_t>(s) * k_hk * k_d],
                    &ring_v[static_cast<std::size_t>(s) * k_hk * k_d]);
    }
    for (int p = std::max(0, pos0 - k_w); p < pos0; ++p) ring_pos[p % k_w] = p;
    if (stale) ring_pos[(pos0 + 5) % k_w] = pos0 + 5;

    std::vector<uint16_t> rk(ring_k.size()), rv(ring_k.size());
    for (std::size_t i = 0; i < rk.size(); ++i) {
        rk[i] = f32_to_bf16(ring_k[i]);
        rv[i] = f32_to_bf16(ring_v[i]);
    }

    const int l_len = k_w + tokens;
    const int kpos_rows = ((l_len + 63) / 64) * 64;
    std::vector<float> K(static_cast<std::size_t>(l_len) * k_hk * k_d), V(K.size());
    std::vector<int> kpos(l_len);
    for (int i = 0; i < k_w; ++i) {
        const int slot = (pos0 + i) % k_w;
        std::copy_n(&ring_k[static_cast<std::size_t>(slot) * k_hk * k_d], k_hk * k_d,
                     &K[static_cast<std::size_t>(i) * k_hk * k_d]);
        std::copy_n(&ring_v[static_cast<std::size_t>(slot) * k_hk * k_d], k_hk * k_d,
                     &V[static_cast<std::size_t>(i) * k_hk * k_d]);
        kpos[i] = static_cast<int>(ring_pos[slot]);
    }
    std::vector<uint16_t> rows_k(static_cast<std::size_t>(l_len) * k_hk * k_d, 0), rows_v(rows_k.size(), 0);
    for (int t = 0; t < tokens; ++t) {
        float* k = &K[static_cast<std::size_t>(k_w + t) * k_hk * k_d];
        float* v = &V[static_cast<std::size_t>(k_w + t) * k_hk * k_d];
        make_kv_row(rng, k, v);
        for (int c = 0; c < k_hk * k_d; ++c) {
            rows_k[static_cast<std::size_t>(k_w + t) * k_hk * k_d + c] = f32_to_bf16(k[c]);
            rows_v[static_cast<std::size_t>(k_w + t) * k_hk * k_d + c] = f32_to_bf16(v[c]);
        }
        kpos[k_w + t] = pos0 + t;
    }

    DeviceArray<uint16_t> drk(rk), drv(rv), dkr(rows_k), dvr(rows_v);
    DeviceArray<int64_t> drpos(ring_pos);
    DeviceArray<int32_t> dkp(kpos_rows);
    DeviceArray<int32_t> dbounds(static_cast<std::size_t>(kpos_rows / 64) * 4);

    attn::ring_gather(drk.get(), drv.get(), drpos.get(), pos0, tokens, dkr.get(), dvr.get(),
                      dkp.get(), kpos_rows, ctx.stream.get());
    attn::key_tile_bounds(dkp.get(), l_len, dbounds.get(), ctx.stream.get());
    ctx.sync();

    bool ok = true;
    {
        const auto gk = dkp.download();
        const auto gr = dkr.download();
        std::size_t bad = 0;
        for (int i = 0; i < kpos_rows; ++i) {
            if (gk[i] != (i < l_len ? kpos[i] : -1)) ++bad;
        }
        for (std::size_t i = 0; i < static_cast<std::size_t>(k_w) * k_hk * k_d; ++i) {
            if (gr[i] != f32_to_bf16(K[i])) ++bad;
        }
        ok &= (bad == 0);
    }

    const PrefillInputs in = make_inputs(rng, tokens, pos0);
    DeviceArray<uint16_t> dq(in.q), drel(in.rel), dproj(in.proj),
        dout_whole(static_cast<std::size_t>(tokens) * k_hq * k_d),
        dout_split(static_cast<std::size_t>(tokens) * k_hq * k_d);

    auto run_path = [&](gpu::SlidingPrefillPath spath, uint16_t* out_ptr) {
        gpu::Paths paths = ctx.paths;
        paths.sliding_prefill = spath;
        attn::Prefill p{};
        p.q = dq.get();
        p.k = dkr.get();
        p.v = dvr.get();
        p.format = kv::Format::bf16;
        p.kpos = dkp.get();
        p.bounds = dbounds.get();
        p.kv_len = l_len;
        p.tokens = tokens;
        p.pos0 = pos0;
        p.window = k_w;
        p.rel = drel.get();
        p.proj = dproj.get();
        p.proj_ld = k_proj_ld;
        p.out = out_ptr;
        attn::prefill(p, ctx.facts, paths, ctx.stream.get());
        ctx.sync();
    };

    run_path(gpu::SlidingPrefillPath::whole_chunk, dout_whole.get());
    const auto whole_bits = dout_whole.download();
    std::vector<std::size_t> index;
    const auto ref = prefill_oracle(in, K, V, kpos, k_w, stride, index);
    std::vector<float> got_whole(index.size());
    for (std::size_t i = 0; i < index.size(); ++i) got_whole[i] = bf16_to_f32(whole_bits[index[i]]);
    char what[64];
    std::snprintf(what, sizeof(what), "prefill sliding whole pos0=%d T=%d%s", pos0, tokens, stale ? " stale" : "");
    ok &= OracleCheck{what, 1.2e-2, 2e-4, 1.0}(got_whole, ref);

    if (check_split_parity) {
        run_path(gpu::SlidingPrefillPath::split_1024_l2, dout_split.get());
        const auto split_bits = dout_split.download();
        std::vector<float> got_split(index.size());
        for (std::size_t i = 0; i < index.size(); ++i) got_split[i] = bf16_to_f32(split_bits[index[i]]);
        std::snprintf(what, sizeof(what), "prefill sliding split_1024_l2 pos0=%d T=%d", pos0, tokens);
        ok &= OracleCheck{what, 1.2e-2, 2e-4, 1.0}(got_split, ref);
        ok &= (split_bits == whole_bits);
    }

    attn::ring_update(dkr.get(), dvr.get(), pos0, tokens, drk.get(), drv.get(), drpos.get(), ctx.stream.get());
    ctx.sync();
    auto exp_pos = ring_pos;
    auto exp_k = rk;
    const int n = std::min(tokens, k_w);
    for (int c = tokens - n; c < tokens; ++c) {
        const int slot = (pos0 + c) % k_w;
        exp_pos[slot] = pos0 + c;
        std::copy_n(&rows_k[static_cast<std::size_t>(k_w + c) * k_hk * k_d], k_hk * k_d,
                     &exp_k[static_cast<std::size_t>(slot) * k_hk * k_d]);
    }
    ok &= (drpos.download() == exp_pos);
    ok &= (drk.download() == exp_k);
    return ok;
}

bool test_rel_logits(const GpuContext& ctx, Rng& rng) {
    const int tokens = 16;
    const auto rel = randn_bf16(rng, static_cast<std::size_t>(tokens) * k_hq * attn::k_rel_dim, 1.0);
    const auto rel_proj = randn_bf16(rng, attn::k_rel_dim * k_rel, 0.5);
    DeviceArray<uint16_t> drel(to_bf16(rel)), dout(static_cast<std::size_t>(tokens) * k_hq * k_rel);
    DeviceArray<float> dproj(rel_proj);
    attn::rel_logits(drel.get(), dproj.get(), tokens, dout.get(), ctx.stream.get());
    ctx.sync();

    const auto got = bf16_download(dout);
    std::vector<double> ref(got.size()), rnd(got.size());
    for (int t = 0; t < tokens; ++t) {
        for (int h = 0; h < k_hq; ++h) {
            for (int d = 0; d < k_rel; ++d) {
                double s = 0.0;
                for (int j = 0; j < attn::k_rel_dim; ++j) {
                    s += static_cast<double>(rel[(static_cast<std::size_t>(t) * k_hq + h) * attn::k_rel_dim + j]) *
                         rel_proj[static_cast<std::size_t>(j) * k_rel + d];
                }
                const std::size_t o = (static_cast<std::size_t>(t) * k_hq + h) * k_rel + d;
                ref[o] = s;
                rnd[o] = rbf(s);
            }
        }
    }
    return OracleCheck{"attn::rel_logits", 1.0 / 128.0, 1e-4, 0.02}(got, ref, &rnd);
}

}  // namespace

int main(int argc, char** argv) {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    bool fast = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") fast = true;
    }
    return seppia::test::run("kernels_attn_prefill", [fast] {
        GpuContext ctx;
        Rng rng(1234);
        bool ok = true;

        ok &= run_full_prefill(ctx, rng, false, 0, 45);
        if (!fast) {
            ok &= run_full_prefill(ctx, rng, false, 1200, 77);
            ok &= run_full_prefill(ctx, rng, true, 1200, 77);
        }
        ok &= run_full_prefill(ctx, rng, true, 3, 130);

        ok &= run_sliding_prefill(ctx, rng, 0, 50, false, 1, false);
        if (fast) {
            ok &= run_sliding_prefill(ctx, rng, 700, 128, true, 11, true);
        } else {
            ok &= run_sliding_prefill(ctx, rng, 700, 300, false, 3, false);
            ok &= run_sliding_prefill(ctx, rng, 5000, 1500, true, 11, true);
        }

        ok &= test_rel_logits(ctx, rng);

        SEPPIA_TEST_CHECK(ok);
    });
}
