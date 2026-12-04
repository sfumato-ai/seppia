#include "l0_common.h"

#include "kernels/gdn/gdn.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace gdn = seppia::kernels::gdn;

namespace {

double sigmoid_f64(double x) noexcept { return 1.0 / (1.0 + std::exp(-x)); }
double silu_f64(double x) noexcept { return x / (1.0 + std::exp(-x)); }
double softplus_f64(double x) noexcept { return x > 20.0 ? x : std::log1p(std::exp(x)); }

struct ConvRef {
    std::vector<double> out;
    std::vector<double> state;
};

ConvRef conv1d_silu_ref(const std::vector<float>& x, const std::vector<float>& w,
                        const std::vector<float>* state_in, int tokens, int channels, int conv_k) {
    ConvRef r;
    r.out.resize(static_cast<std::size_t>(tokens) * channels);
    r.state.assign(static_cast<std::size_t>(conv_k - 1) * channels, 0.0);
    std::vector<double> hist(static_cast<std::size_t>(conv_k - 1) * channels, 0.0);
    if (state_in) {
        for (std::size_t i = 0; i < hist.size(); ++i) hist[i] = static_cast<double>((*state_in)[i]);
    }
    for (int t = 0; t < tokens; ++t) {
        for (int c = 0; c < channels; ++c) {
            const double xt = static_cast<double>(x[static_cast<std::size_t>(t) * channels + c]);
            double acc = 0.0;
            for (int j = 0; j < conv_k - 1; ++j) {
                acc += static_cast<double>(w[static_cast<std::size_t>(c) * conv_k + j]) *
                       hist[static_cast<std::size_t>(j) * channels + c];
            }
            acc += static_cast<double>(w[static_cast<std::size_t>(c) * conv_k + (conv_k - 1)]) * xt;
            r.out[static_cast<std::size_t>(t) * channels + c] = silu_f64(acc);
            for (int j = 0; j < conv_k - 2; ++j) {
                hist[static_cast<std::size_t>(j) * channels + c] =
                    hist[static_cast<std::size_t>(j + 1) * channels + c];
            }
            hist[static_cast<std::size_t>(conv_k - 2) * channels + c] = xt;
        }
    }
    r.state = std::move(hist);
    return r;
}

struct DeltaRef {
    std::vector<double> out;
    std::vector<double> state;
};

DeltaRef delta_rule_ref(const gdn::Shape& s, const std::vector<float>& qkv, int stride,
                        int q_off, int k_off, int v_off, const std::vector<float>& g,
                        const std::vector<float>& beta, const std::vector<float>* state_in,
                        int tokens) {
    const int d = s.head_dim;
    const int hv = s.v_heads;
    const int hk_count = s.k_heads;
    const int v_per_k = s.v_per_k();
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(d));

    DeltaRef r;
    r.out.resize(static_cast<std::size_t>(tokens) * hv * d, 0.0);
    r.state.assign(s.recurrent_state_elems(), 0.0);
    if (state_in) {
        for (std::size_t i = 0; i < r.state.size(); ++i) r.state[i] = static_cast<double>((*state_in)[i]);
    }

    std::vector<double> q_norm(static_cast<std::size_t>(hk_count) * d);
    std::vector<double> k_norm(static_cast<std::size_t>(hk_count) * d);

    for (int t = 0; t < tokens; ++t) {
        const std::size_t row = static_cast<std::size_t>(t) * stride;
        for (int hk = 0; hk < hk_count; ++hk) {
            double qss = 0.0;
            double kss = 0.0;
            for (int i = 0; i < d; ++i) {
                const double qv = static_cast<double>(qkv[row + q_off + hk * d + i]);
                const double kv = static_cast<double>(qkv[row + k_off + hk * d + i]);
                qss += qv * qv;
                kss += kv * kv;
            }
            const double qinv = inv_sqrt_d / std::sqrt(qss + static_cast<double>(s.rms_eps));
            const double kinv = 1.0 / std::sqrt(kss + static_cast<double>(s.rms_eps));
            for (int i = 0; i < d; ++i) {
                q_norm[static_cast<std::size_t>(hk) * d + i] =
                    static_cast<double>(qkv[row + q_off + hk * d + i]) * qinv;
                k_norm[static_cast<std::size_t>(hk) * d + i] =
                    static_cast<double>(qkv[row + k_off + hk * d + i]) * kinv;
            }
        }

        for (int h = 0; h < hv; ++h) {
            const int hk = (s.head_map == gdn::HeadMap::tiled) ? (h % hk_count) : (h / v_per_k);
            const double decay = std::exp(static_cast<double>(g[static_cast<std::size_t>(t) * hv + h]));
            const double bt = static_cast<double>(beta[static_cast<std::size_t>(t) * hv + h]);
            const std::size_t sh = static_cast<std::size_t>(h) * d * d;
            for (int j = 0; j < d; ++j) {
                const std::size_t sj = sh + static_cast<std::size_t>(j) * d;
                double kv_mem = 0.0;
                for (int i = 0; i < d; ++i) {
                    r.state[sj + i] *= decay;
                    kv_mem += r.state[sj + i] * k_norm[static_cast<std::size_t>(hk) * d + i];
                }
                const double vj = static_cast<double>(qkv[row + v_off + h * d + j]);
                const double delta = (vj - kv_mem) * bt;
                double o_val = 0.0;
                for (int i = 0; i < d; ++i) {
                    r.state[sj + i] += k_norm[static_cast<std::size_t>(hk) * d + i] * delta;
                    o_val += r.state[sj + i] * q_norm[static_cast<std::size_t>(hk) * d + i];
                }
                r.out[(static_cast<std::size_t>(t) * hv + h) * d + j] = o_val;
            }
        }
    }
    return r;
}

bool test_conv1d(GpuContext& ctx, Rng& rng) {
    bool ok = true;
    constexpr int k_tokens = 37;
    constexpr int k_channels = 8192;
    constexpr int k_conv = 4;

    const std::vector<float> x_f32 = randn_bf16(rng, static_cast<std::size_t>(k_tokens) * k_channels, 0.7);
    const std::vector<float> w_f32 = randn(rng, static_cast<std::size_t>(k_channels) * k_conv, 0.5);
    const std::vector<float> s0_f32 = randn(rng, static_cast<std::size_t>(k_conv - 1) * k_channels, 0.6);

    const ConvRef ref = conv1d_silu_ref(x_f32, w_f32, &s0_f32, k_tokens, k_channels, k_conv);

    DeviceArray<uint16_t> d_x(to_bf16(x_f32));
    DeviceArray<float> d_w(w_f32);
    DeviceArray<float> d_s_prefill(s0_f32);
    DeviceArray<uint16_t> d_out_prefill(x_f32.size());

    gdn::conv1d_silu(reinterpret_cast<const __nv_bfloat16*>(d_x.get()), d_w.get(),
                     d_s_prefill.get(), d_s_prefill.get(),
                     reinterpret_cast<__nv_bfloat16*>(d_out_prefill.get()), k_tokens, k_channels,
                     k_conv, ctx.stream.get());
    ctx.sync();

    const std::vector<uint16_t> h_out_prefill_u16 = d_out_prefill.download();
    const std::vector<float> h_s_prefill = d_s_prefill.download();
    ok &= OracleCheck{"conv1d prefill T=37 out", 1.2e-2, 1.5e-2, 1.0}(
        bf16_to_f32_vec(h_out_prefill_u16), ref.out);
    ok &= OracleCheck{"conv1d prefill T=37 state", 1e-5, 1e-5, 1.0}(h_s_prefill, ref.state);

    DeviceArray<float> d_s_dec(s0_f32);
    DeviceArray<uint16_t> d_out_dec(x_f32.size());
    for (int t = 0; t < k_tokens; ++t) {
        gdn::conv1d_silu(
            reinterpret_cast<const __nv_bfloat16*>(d_x.get() + static_cast<std::size_t>(t) * k_channels),
            d_w.get(), d_s_dec.get(), d_s_dec.get(),
            reinterpret_cast<__nv_bfloat16*>(d_out_dec.get() + static_cast<std::size_t>(t) * k_channels),
            1, k_channels, k_conv, ctx.stream.get());
    }
    ctx.sync();

    const std::vector<uint16_t> h_out_dec_u16 = d_out_dec.download();
    const std::vector<float> h_s_dec = d_s_dec.download();
    const bool out_exact = (h_out_dec_u16 == h_out_prefill_u16);
    const bool state_exact = (std::memcmp(h_s_dec.data(), h_s_prefill.data(),
                                          h_s_dec.size() * sizeof(float)) == 0);
    std::printf("%s conv1d decode M=1 vs prefill bit-exact: out=%d state=%d\n",
                (out_exact && state_exact) ? "PASS" : "FAIL", int(out_exact), int(state_exact));
    ok &= out_exact && state_exact;

    constexpr int k_spec_m = 8;
    constexpr int k_commit = 3;
    DeviceArray<float> d_s_spec(s0_f32);
    DeviceArray<uint16_t> d_out_spec(static_cast<std::size_t>(k_spec_m) * k_channels);
    DeviceArray<float> d_snaps(static_cast<std::size_t>(k_spec_m) * (k_conv - 1) * k_channels);

    gdn::conv1d_silu(reinterpret_cast<const __nv_bfloat16*>(d_x.get()), d_w.get(), d_s_spec.get(),
                     d_s_spec.get(), reinterpret_cast<__nv_bfloat16*>(d_out_spec.get()), k_spec_m,
                     k_channels, k_conv, ctx.stream.get(), d_snaps.get(), k_commit);
    ctx.sync();

    const std::vector<uint16_t> h_out_spec = d_out_spec.download();
    const std::vector<float> h_s_commit = d_s_spec.download();
    const std::vector<float> h_snaps = d_snaps.download();
    const bool spec_out_exact = std::equal(h_out_spec.begin(), h_out_spec.end(),
                                           h_out_prefill_u16.begin());
    const std::size_t s_elems = static_cast<std::size_t>(k_conv - 1) * k_channels;
    const bool snap_commit_exact =
        std::memcmp(h_s_commit.data(), h_snaps.data() + (k_commit - 1) * s_elems,
                    s_elems * sizeof(float)) == 0;
    const ConvRef ref_c3 = conv1d_silu_ref(x_f32, w_f32, &s0_f32, k_commit, k_channels, k_conv);
    ok &= OracleCheck{"conv1d spec M=8 commit=3 state", 1e-5, 1e-5, 1.0}(h_s_commit, ref_c3.state);
    std::printf("%s conv1d spec M=8 bit-exact: out=%d snap_commit=%d\n",
                (spec_out_exact && snap_commit_exact) ? "PASS" : "FAIL", int(spec_out_exact),
                int(snap_commit_exact));
    ok &= spec_out_exact && snap_commit_exact;

    const std::vector<float> w_bf16_f32 = randn_bf16(rng, w_f32.size(), 0.5);
    const ConvRef ref_bf16 = conv1d_silu_ref(x_f32, w_bf16_f32, nullptr, k_tokens, k_channels, k_conv);
    DeviceArray<uint16_t> d_w_bf16(to_bf16(w_bf16_f32));
    DeviceArray<float> d_s_bf16(s_elems);
    DeviceArray<uint16_t> d_out_bf16(x_f32.size());
    gdn::conv1d_silu(reinterpret_cast<const __nv_bfloat16*>(d_x.get()),
                     reinterpret_cast<const __nv_bfloat16*>(d_w_bf16.get()), nullptr,
                     d_s_bf16.get(), reinterpret_cast<__nv_bfloat16*>(d_out_bf16.get()), k_tokens,
                     k_channels, k_conv, ctx.stream.get());
    ctx.sync();
    ok &= OracleCheck{"conv1d bf16 weight zero-init T=37", 1.2e-2, 1.5e-2, 1.0}(
        bf16_download(d_out_bf16), ref_bf16.out);
    return ok;
}

bool test_gates_and_recurrent(GpuContext& ctx, Rng& rng, gdn::HeadMap head_map) {
    bool ok = true;
    gdn::Shape s{};
    s.head_map = head_map;
    const char* map_tag = (head_map == gdn::HeadMap::tiled) ? "tiled" : "grouped";
    constexpr int k_tokens = 8;

    const std::vector<float> qkv_f32 =
        randn_bf16(rng, static_cast<std::size_t>(k_tokens) * s.qkv_dim(), 0.5);
    const std::vector<float> a_f32 =
        randn_bf16(rng, static_cast<std::size_t>(k_tokens) * s.v_heads, 0.8);
    const std::vector<float> b_f32 =
        randn_bf16(rng, static_cast<std::size_t>(k_tokens) * s.v_heads, 1.0);
    const std::vector<float> a_log = randn(rng, s.v_heads, 0.7, -1.0);
    const std::vector<float> dt_bias = randn(rng, s.v_heads, 0.5, 0.2);
    const std::vector<float> s0 = randn(rng, s.recurrent_state_elems(), 0.2);

    std::vector<double> g_ref(static_cast<std::size_t>(k_tokens) * s.v_heads);
    std::vector<double> beta_ref(static_cast<std::size_t>(k_tokens) * s.v_heads);
    std::vector<float> g_f32(g_ref.size());
    std::vector<float> beta_f32(beta_ref.size());
    for (int t = 0; t < k_tokens; ++t) {
        for (int h = 0; h < s.v_heads; ++h) {
            const std::size_t i = static_cast<std::size_t>(t) * s.v_heads + h;
            g_ref[i] = -std::exp(static_cast<double>(a_log[h])) *
                       softplus_f64(static_cast<double>(a_f32[i]) + static_cast<double>(dt_bias[h]));
            beta_ref[i] = sigmoid_f64(static_cast<double>(b_f32[i]));
            g_f32[i] = static_cast<float>(g_ref[i]);
            beta_f32[i] = static_cast<float>(beta_ref[i]);
        }
    }

    DeviceArray<uint16_t> d_a(to_bf16(a_f32));
    DeviceArray<uint16_t> d_b(to_bf16(b_f32));
    DeviceArray<float> d_a_log(a_log);
    DeviceArray<float> d_dt(dt_bias);
    DeviceArray<float> d_g(g_ref.size());
    DeviceArray<float> d_beta(beta_ref.size());

    gdn::compute_gates(reinterpret_cast<const __nv_bfloat16*>(d_a.get()),
                       reinterpret_cast<const __nv_bfloat16*>(d_b.get()), d_a_log.get(), d_dt.get(),
                       k_tokens, s.v_heads, d_g.get(), d_beta.get(), ctx.stream.get(), false);
    ctx.sync();
    ok &= OracleCheck{"compute_gates g", 1e-5, 1e-5, 1.0}(d_g.download(), g_ref);
    ok &= OracleCheck{"compute_gates beta", 1e-5, 1e-5, 1.0}(d_beta.download(), beta_ref);

    std::vector<float> neg_exp_a(s.v_heads);
    for (int h = 0; h < s.v_heads; ++h) neg_exp_a[h] = -std::exp(a_log[h]);
    DeviceArray<float> d_neg_exp_a(neg_exp_a);
    DeviceArray<float> d_g_gguf(g_ref.size());
    DeviceArray<float> d_beta_gguf(beta_ref.size());
    gdn::compute_gates(reinterpret_cast<const __nv_bfloat16*>(d_a.get()),
                       reinterpret_cast<const __nv_bfloat16*>(d_b.get()), d_neg_exp_a.get(),
                       d_dt.get(), k_tokens, s.v_heads, d_g_gguf.get(), d_beta_gguf.get(),
                       ctx.stream.get(), true);
    ctx.sync();
    ok &= OracleCheck{"compute_gates gguf neg_exp g", 1e-5, 1e-5, 1.0}(d_g_gguf.download(), g_ref);

    const DeltaRef ref = delta_rule_ref(s, qkv_f32, s.qkv_dim(), 0, s.key_dim(), 2 * s.key_dim(),
                                        g_f32, beta_f32, &s0, k_tokens);

    DeviceArray<uint16_t> d_qkv(to_bf16(qkv_f32));
    const auto* q_ptr = reinterpret_cast<const __nv_bfloat16*>(d_qkv.get());
    const auto* k_ptr = q_ptr + s.key_dim();
    const auto* v_ptr = q_ptr + 2 * s.key_dim();

    DeviceArray<float> d_s_seq(s0);
    DeviceArray<float> d_out_seq(static_cast<std::size_t>(k_tokens) * s.value_dim());
    for (int t = 0; t < k_tokens; ++t) {
        const std::size_t row_off = static_cast<std::size_t>(t) * s.qkv_dim();
        gdn::recurrent_step(s, q_ptr + row_off, k_ptr + row_off, v_ptr + row_off, s.qkv_dim(),
                            s.qkv_dim(), s.qkv_dim(), d_g.get() + t * s.v_heads,
                            d_beta.get() + t * s.v_heads, d_s_seq.get(), d_s_seq.get(),
                            d_out_seq.get() + static_cast<std::size_t>(t) * s.value_dim(), 1,
                            ctx.stream.get());
    }
    ctx.sync();
    std::printf("checking recurrent M=1 (%s)\n", map_tag);
    ok &= OracleCheck{"recurrent M=1 out", 1e-4, 1e-4, 1.0}(d_out_seq.download(), ref.out);
    ok &= OracleCheck{"recurrent M=1 state", 1e-4, 1e-4, 1.0}(d_s_seq.download(), ref.state);

    constexpr int k_commit = 3;
    DeviceArray<float> d_s_batch(s0);
    DeviceArray<float> d_out_batch(static_cast<std::size_t>(k_tokens) * s.value_dim());
    DeviceArray<float> d_snaps(static_cast<std::size_t>(k_tokens) * s.recurrent_state_elems());
    gdn::recurrent_step_fused(s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(), s.qkv_dim(),
                              reinterpret_cast<const __nv_bfloat16*>(d_a.get()),
                              reinterpret_cast<const __nv_bfloat16*>(d_b.get()), d_a_log.get(),
                              d_dt.get(), false, d_s_batch.get(), d_s_batch.get(),
                              d_out_batch.get(), k_tokens, ctx.stream.get(), d_snaps.get(),
                              k_commit);
    ctx.sync();

    ok &= OracleCheck{"recurrent_fused M=8 out", 1e-4, 1e-4, 1.0}(d_out_batch.download(), ref.out);
    const std::vector<float> h_snaps = d_snaps.download();
    const std::vector<float> h_s_commit = d_s_batch.download();
    const std::size_t st_elems = s.recurrent_state_elems();
    const std::vector<float> h_snap_last(h_snaps.begin() + (k_tokens - 1) * st_elems, h_snaps.end());
    ok &= OracleCheck{"recurrent_fused M=8 last snap", 1e-4, 1e-4, 1.0}(h_snap_last, ref.state);
    const DeltaRef ref_c3 = delta_rule_ref(s, qkv_f32, s.qkv_dim(), 0, s.key_dim(), 2 * s.key_dim(),
                                           g_f32, beta_f32, &s0, k_commit);
    ok &= OracleCheck{"recurrent_fused M=8 commit=3 state", 1e-4, 1e-4, 1.0}(h_s_commit, ref_c3.state);

    std::vector<uint16_t> h_snap16_init(static_cast<std::size_t>(k_tokens) * st_elems, 0x7C00u);
    DeviceArray<uint16_t> d_snaps16(h_snap16_init);
    DeviceArray<float> d_s_batch16(s0);
    DeviceArray<float> d_out_batch16(static_cast<std::size_t>(k_tokens) * s.value_dim());
    gdn::recurrent_step_fused_snap16(
        s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(), s.qkv_dim(),
        reinterpret_cast<const __nv_bfloat16*>(d_a.get()),
        reinterpret_cast<const __nv_bfloat16*>(d_b.get()), d_a_log.get(), d_dt.get(), false,
        d_s_batch16.get(), d_s_batch16.get(), d_out_batch16.get(), k_tokens, ctx.stream.get(),
        reinterpret_cast<__half*>(d_snaps16.get()), -1, k_tokens - 1);
    ctx.sync();
    const std::vector<uint16_t> h_snap16 = d_snaps16.download();
    std::vector<float> h_snap16_c3(st_elems);
    for (std::size_t i = 0; i < st_elems; ++i) {
        __half_raw raw{};
        raw.x = h_snap16[(k_commit - 1) * st_elems + i];
        h_snap16_c3[i] = __half2float(__half(raw));
    }
    ok &= OracleCheck{"recurrent_fused_snap16 commit=3 snap", 2e-3, 1e-3, 1.0}(h_snap16_c3,
                                                                               ref_c3.state);
    bool skipped_last = true;
    for (std::size_t i = 0; i < st_elems; ++i) {
        if (h_snap16[(k_tokens - 1) * st_elems + i] != 0x7C00u) {
            skipped_last = false;
            break;
        }
    }
    SEPPIA_TEST_CHECK(skipped_last);
    return ok;
}

bool test_prefill(GpuContext& ctx, Rng& rng, gdn::HeadMap head_map) {
    bool ok = true;
    gdn::Shape s{};
    s.head_map = head_map;
    const char* map_tag = (head_map == gdn::HeadMap::tiled) ? "tiled" : "grouped";
    constexpr int k_tokens = 130;

    const std::vector<float> qkv_f32 =
        randn_bf16(rng, static_cast<std::size_t>(k_tokens) * s.qkv_dim(), 0.5);
    std::vector<float> g_f32(static_cast<std::size_t>(k_tokens) * s.v_heads);
    std::vector<float> beta_f32(static_cast<std::size_t>(k_tokens) * s.v_heads);
    for (std::size_t i = 0; i < g_f32.size(); ++i) {
        g_f32[i] = static_cast<float>(-rng.uniform(0.01, 0.35));
        beta_f32[i] = static_cast<float>(rng.uniform(0.05, 0.95));
    }
    const std::vector<float> s0 = randn(rng, s.recurrent_state_elems(), 0.15);

    DeviceArray<uint16_t> d_qkv(to_bf16(qkv_f32));
    DeviceArray<float> d_g(g_f32);
    DeviceArray<float> d_beta(beta_f32);
    const auto* q_ptr = reinterpret_cast<const __nv_bfloat16*>(d_qkv.get());
    const auto* k_ptr = q_ptr + s.key_dim();
    const auto* v_ptr = q_ptr + 2 * s.key_dim();

    DeviceArray<float> d_s_seq(s0);
    DeviceArray<float> d_out_seq(static_cast<std::size_t>(k_tokens) * s.value_dim());
    for (int t = 0; t < k_tokens; ++t) {
        const std::size_t row_off = static_cast<std::size_t>(t) * s.qkv_dim();
        gdn::recurrent_step(s, q_ptr + row_off, k_ptr + row_off, v_ptr + row_off, s.qkv_dim(),
                            s.qkv_dim(), s.qkv_dim(), d_g.get() + t * s.v_heads,
                            d_beta.get() + t * s.v_heads, d_s_seq.get(), d_s_seq.get(),
                            d_out_seq.get() + static_cast<std::size_t>(t) * s.value_dim(), 1,
                            ctx.stream.get());
    }

    DeviceArray<float> d_s_pre(s0);
    DeviceArray<float> d_out_pre(static_cast<std::size_t>(k_tokens) * s.value_dim());
    gdn::prefill(s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(), s.qkv_dim(), d_g.get(),
                 d_beta.get(), d_s_pre.get(), d_s_pre.get(), d_out_pre.get(), k_tokens,
                 ctx.stream.get());
    ctx.sync();

    const std::vector<float> h_out_seq = d_out_seq.download();
    const std::vector<float> h_s_seq = d_s_seq.download();
    const std::vector<float> h_out_pre = d_out_pre.download();
    const std::vector<float> h_s_pre = d_s_pre.download();

    std::vector<double> out_seq_f64(h_out_seq.begin(), h_out_seq.end());
    std::vector<double> s_seq_f64(h_s_seq.begin(), h_s_seq.end());

    std::printf("checking prefill T=130 (%s)\n", map_tag);
    ok &= OracleCheck{"prefill T=130 vs seq M=1 out", 1e-3, 1e-3, 1.0}(h_out_pre, out_seq_f64);
    ok &= OracleCheck{"prefill T=130 vs seq M=1 state", 1e-3, 1e-3, 1.0}(h_s_pre, s_seq_f64);

    if (head_map == gdn::HeadMap::grouped) {
        const DeltaRef ref = delta_rule_ref(s, qkv_f32, s.qkv_dim(), 0, s.key_dim(),
                                            2 * s.key_dim(), g_f32, beta_f32, &s0, k_tokens);
        ok &= OracleCheck{"prefill T=130 vs f64 out", 1e-3, 1e-3, 1.0}(h_out_pre, ref.out);
        ok &= OracleCheck{"prefill T=130 vs f64 state", 1e-3, 1e-3, 1.0}(h_s_pre, ref.state);
    }

    DeviceArray<float> d_s_pre_bf16(s0);
    DeviceArray<uint16_t> d_out_pre_bf16(static_cast<std::size_t>(k_tokens) * s.value_dim());
    gdn::prefill(s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(), s.qkv_dim(), d_g.get(),
                 d_beta.get(), d_s_pre_bf16.get(), d_s_pre_bf16.get(),
                 reinterpret_cast<__nv_bfloat16*>(d_out_pre_bf16.get()), k_tokens,
                 ctx.stream.get());
    ctx.sync();
    ok &= OracleCheck{"prefill T=130 bf16 out", 1.5e-2, 1.5e-2, 1.0}(
        bf16_download(d_out_pre_bf16), out_seq_f64);
    return ok;
}

bool test_rms_norm_gated_sigmoid(GpuContext& ctx, Rng& rng) {
    bool ok = true;
    constexpr int k_rows = 8 * 32;
    constexpr int k_head_dim = 128;
    constexpr float k_eps = 1e-6f;

    const std::vector<float> x_f32 = randn(rng, static_cast<std::size_t>(k_rows) * k_head_dim, 0.8);
    const std::vector<float> z_f32 = randn_bf16(rng, static_cast<std::size_t>(k_rows) * k_head_dim, 1.5);
    const std::vector<float> w_f32 = randn(rng, k_head_dim, 0.4, 1.0);

    std::vector<double> ref(x_f32.size());
    for (int r = 0; r < k_rows; ++r) {
        double ss = 0.0;
        for (int d = 0; d < k_head_dim; ++d) {
            const double v = static_cast<double>(x_f32[static_cast<std::size_t>(r) * k_head_dim + d]);
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / k_head_dim + static_cast<double>(k_eps));
        for (int d = 0; d < k_head_dim; ++d) {
            const std::size_t idx = static_cast<std::size_t>(r) * k_head_dim + d;
            ref[idx] = static_cast<double>(x_f32[idx]) * inv * static_cast<double>(w_f32[d]) *
                       sigmoid_f64(static_cast<double>(z_f32[idx]));
        }
    }

    DeviceArray<float> d_x(x_f32);
    DeviceArray<uint16_t> d_z(to_bf16(z_f32));
    DeviceArray<float> d_w(w_f32);
    DeviceArray<uint16_t> d_out(x_f32.size());

    gdn::rms_norm_gated_sigmoid(d_x.get(), reinterpret_cast<const __nv_bfloat16*>(d_z.get()),
                                d_w.get(), k_rows, k_head_dim, k_eps,
                                reinterpret_cast<__nv_bfloat16*>(d_out.get()), ctx.stream.get());
    ctx.sync();
    ok &= OracleCheck{"rms_norm_gated_sigmoid f32", 1.2e-2, 1.2e-2, 1.0}(bf16_download(d_out), ref);

    const std::vector<float> x_bf16 = randn_bf16(rng, x_f32.size(), 0.8);
    const std::vector<float> w_bf16 = randn_bf16(rng, k_head_dim, 0.4);
    std::vector<double> ref_bf16(x_f32.size());
    for (int r = 0; r < k_rows; ++r) {
        double ss = 0.0;
        for (int d = 0; d < k_head_dim; ++d) {
            const double v = static_cast<double>(x_bf16[static_cast<std::size_t>(r) * k_head_dim + d]);
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / k_head_dim + static_cast<double>(k_eps));
        for (int d = 0; d < k_head_dim; ++d) {
            const std::size_t idx = static_cast<std::size_t>(r) * k_head_dim + d;
            ref_bf16[idx] = static_cast<double>(x_bf16[idx]) * inv *
                            static_cast<double>(w_bf16[d]) *
                            sigmoid_f64(static_cast<double>(z_f32[idx]));
        }
    }
    DeviceArray<uint16_t> d_x_bf16(to_bf16(x_bf16));
    DeviceArray<uint16_t> d_w_bf16(to_bf16(w_bf16));
    gdn::rms_norm_gated_sigmoid(reinterpret_cast<const __nv_bfloat16*>(d_x_bf16.get()),
                                reinterpret_cast<const __nv_bfloat16*>(d_z.get()),
                                reinterpret_cast<const __nv_bfloat16*>(d_w_bf16.get()), k_rows,
                                k_head_dim, k_eps, reinterpret_cast<__nv_bfloat16*>(d_out.get()),
                                ctx.stream.get());
    ctx.sync();
    ok &= OracleCheck{"rms_norm_gated_sigmoid bf16", 1.2e-2, 1.2e-2, 1.0}(
        bf16_download(d_out), ref_bf16);
    return ok;
}

}  // namespace

std::vector<uint16_t> to_f16_bits(const std::vector<float>& v) {
    std::vector<uint16_t> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        const __half h = __float2half_rn(v[i]);
        const __half_raw r = h;
        out[i] = r.x;
    }
    return out;
}

std::vector<float> from_f16_bits(const std::vector<uint16_t>& v) {
    std::vector<float> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        __half_raw r{};
        r.x = v[i];
        out[i] = __half2float(__half(r));
    }
    return out;
}

bool test_recurrent_fp16_and_strided_ba(GpuContext& ctx, Rng& rng, gdn::HeadMap head_map) {
    bool ok = true;
    gdn::Shape s{};
    s.head_map = head_map;
    constexpr int k_tokens = 8;
    constexpr int k_commit = 3;

    const std::vector<float> qkv_f32 =
        randn_bf16(rng, static_cast<std::size_t>(k_tokens) * s.qkv_dim(), 0.5);
    const std::vector<float> a_f32 =
        randn_bf16(rng, static_cast<std::size_t>(k_tokens) * s.v_heads, 0.8);
    const std::vector<float> b_f32 =
        randn_bf16(rng, static_cast<std::size_t>(k_tokens) * s.v_heads, 1.0);
    const std::vector<float> a_log = randn(rng, s.v_heads, 0.7, -1.0);
    const std::vector<float> dt_bias = randn(rng, s.v_heads, 0.5, 0.2);
    const std::vector<float> s0_raw = randn(rng, s.recurrent_state_elems(), 0.2);
    const std::vector<uint16_t> s0_f16 = to_f16_bits(s0_raw);
    const std::vector<float> s0 = from_f16_bits(s0_f16);

    std::vector<float> g_f32(static_cast<std::size_t>(k_tokens) * s.v_heads);
    std::vector<float> beta_f32(static_cast<std::size_t>(k_tokens) * s.v_heads);
    std::vector<uint16_t> ba_merged(static_cast<std::size_t>(k_tokens) * 2 * s.v_heads);
    for (int t = 0; t < k_tokens; ++t) {
        for (int h = 0; h < s.v_heads; ++h) {
            const std::size_t i = static_cast<std::size_t>(t) * s.v_heads + h;
            g_f32[i] = static_cast<float>(
                -std::exp(static_cast<double>(a_log[h])) *
                softplus_f64(static_cast<double>(a_f32[i]) + static_cast<double>(dt_bias[h])));
            beta_f32[i] = static_cast<float>(sigmoid_f64(static_cast<double>(b_f32[i])));
            ba_merged[static_cast<std::size_t>(t) * 2 * s.v_heads + h] = f32_to_bf16(b_f32[i]);
            ba_merged[static_cast<std::size_t>(t) * 2 * s.v_heads + s.v_heads + h] =
                f32_to_bf16(a_f32[i]);
        }
    }

    const DeltaRef ref = delta_rule_ref(s, qkv_f32, s.qkv_dim(), 0, s.key_dim(), 2 * s.key_dim(),
                                        g_f32, beta_f32, &s0, k_tokens);
    const DeltaRef ref_c3 = delta_rule_ref(s, qkv_f32, s.qkv_dim(), 0, s.key_dim(), 2 * s.key_dim(),
                                           g_f32, beta_f32, &s0, k_commit);

    DeviceArray<uint16_t> d_qkv(to_bf16(qkv_f32));
    DeviceArray<uint16_t> d_ba(ba_merged);
    DeviceArray<float> d_a_log(a_log);
    DeviceArray<float> d_dt(dt_bias);
    DeviceArray<uint16_t> d_s_f16(s0_f16);
    DeviceArray<float> d_out(static_cast<std::size_t>(k_tokens) * s.value_dim());
    DeviceArray<uint16_t> d_snaps(static_cast<std::size_t>(k_tokens) * s.recurrent_state_elems());

    const auto* q_ptr = reinterpret_cast<const __nv_bfloat16*>(d_qkv.get());
    const auto* k_ptr = q_ptr + s.key_dim();
    const auto* v_ptr = q_ptr + 2 * s.key_dim();
    const auto* ba_ptr = reinterpret_cast<const __nv_bfloat16*>(d_ba.get());

    gdn::recurrent_step_fused_snap16(
        s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(), s.qkv_dim(), ba_ptr + s.v_heads, ba_ptr,
        d_a_log.get(), d_dt.get(), false, reinterpret_cast<const __half*>(d_s_f16.get()),
        reinterpret_cast<__half*>(d_s_f16.get()), d_out.get(), k_tokens, ctx.stream.get(),
        reinterpret_cast<__half*>(d_snaps.get()), k_commit, k_tokens - 1, 2 * s.v_heads);
    ctx.sync();

    ok &= OracleCheck{"recurrent fp16+strided_ba M=8 out", 2e-4, 2e-4, 1.0}(d_out.download(), ref.out);
    ok &= OracleCheck{"recurrent fp16+strided_ba commit=3 state", 2e-3, 1e-3, 1.0}(
        from_f16_bits(d_s_f16.download()), ref_c3.state);
    return ok;
}

bool test_prefill_fp16_and_odd(GpuContext& ctx, Rng& rng, gdn::HeadMap head_map) {
    bool ok = true;
    gdn::Shape s{};
    s.head_map = head_map;
    constexpr int k_tokens = 130;

    const std::vector<float> qkv_f32 =
        randn_bf16(rng, static_cast<std::size_t>(k_tokens) * s.qkv_dim(), 0.5);
    std::vector<float> g_f32(static_cast<std::size_t>(k_tokens) * s.v_heads);
    std::vector<float> beta_f32(static_cast<std::size_t>(k_tokens) * s.v_heads);
    for (std::size_t i = 0; i < g_f32.size(); ++i) {
        g_f32[i] = static_cast<float>(-rng.uniform(0.01, 0.35));
        beta_f32[i] = static_cast<float>(rng.uniform(0.05, 0.95));
    }
    const std::vector<float> s0_raw = randn(rng, s.recurrent_state_elems(), 0.15);
    const std::vector<uint16_t> s0_f16 = to_f16_bits(s0_raw);
    const std::vector<float> s0 = from_f16_bits(s0_f16);
    const DeltaRef ref = delta_rule_ref(s, qkv_f32, s.qkv_dim(), 0, s.key_dim(), 2 * s.key_dim(),
                                        g_f32, beta_f32, &s0, k_tokens);

    DeviceArray<uint16_t> d_qkv(to_bf16(qkv_f32));
    DeviceArray<float> d_g(g_f32);
    DeviceArray<float> d_beta(beta_f32);
    DeviceArray<uint16_t> d_s_f16(s0_f16);
    DeviceArray<float> d_out(static_cast<std::size_t>(k_tokens) * s.value_dim());
    const auto* q_ptr = reinterpret_cast<const __nv_bfloat16*>(d_qkv.get());
    const auto* k_ptr = q_ptr + s.key_dim();
    const auto* v_ptr = q_ptr + 2 * s.key_dim();

    const std::size_t ws_bytes = gdn::prefill_workspace_bytes(s, k_tokens);
    DeviceArray<uint8_t> d_ws(ws_bytes);
    gdn::prefill(s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(), s.qkv_dim(), d_g.get(),
                 d_beta.get(), reinterpret_cast<const __half*>(d_s_f16.get()),
                 reinterpret_cast<__half*>(d_s_f16.get()), d_out.get(), k_tokens,
                 ctx.stream.get(), d_ws.get(), ws_bytes);
    ctx.sync();
    ok &= OracleCheck{"prefill 2-stage fp16 T=130 out", 1.5e-3, 1.5e-3, 1.0}(d_out.download(), ref.out);
    ok &= OracleCheck{"prefill 2-stage fp16 T=130 state", 3e-3, 2e-3, 1.0}(
        from_f16_bits(d_s_f16.download()), ref.state);
    return ok;
}

void run_bench(GpuContext& ctx) {
    gdn::Shape s{};
    constexpr int k_layers = 30;
    constexpr int k_iters = 20;
    const std::size_t st_elems = s.recurrent_state_elems();

    auto time_ms = [&](auto fn) {
        cudaEvent_t t0, t1;
        CUDA_CHECK(cudaEventCreate(&t0));
        CUDA_CHECK(cudaEventCreate(&t1));
        for (int i = 0; i < 4; ++i) fn();
        ctx.sync();
        CUDA_CHECK(cudaEventRecord(t0, ctx.stream.get()));
        for (int i = 0; i < k_iters; ++i) fn();
        CUDA_CHECK(cudaEventRecord(t1, ctx.stream.get()));
        CUDA_CHECK(cudaEventSynchronize(t1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        CUDA_CHECK(cudaEventDestroy(t0));
        CUDA_CHECK(cudaEventDestroy(t1));
        return static_cast<double>(ms) / k_iters;
    };

    DeviceArray<uint16_t> d_qkv(std::size_t{2048} * s.qkv_dim());
    DeviceArray<uint16_t> d_ba(std::size_t{8} * 2 * s.v_heads);
    DeviceArray<float> d_a_log(s.v_heads);
    DeviceArray<float> d_dt(s.v_heads);
    DeviceArray<float> d_g(std::size_t{2048} * s.v_heads);
    DeviceArray<float> d_beta(std::size_t{2048} * s.v_heads);
    DeviceArray<uint16_t> d_out(std::size_t{2048} * s.value_dim());
    DeviceArray<float> d_s_f32(std::size_t{k_layers} * st_elems);
    DeviceArray<uint16_t> d_s_f16(std::size_t{k_layers} * st_elems);
    DeviceArray<uint16_t> d_snaps(std::size_t{k_layers} * 7 * st_elems);

    const auto* q_ptr = reinterpret_cast<const __nv_bfloat16*>(d_qkv.get());
    const auto* k_ptr = q_ptr + s.key_dim();
    const auto* v_ptr = q_ptr + 2 * s.key_dim();
    const auto* ba_ptr = reinterpret_cast<const __nv_bfloat16*>(d_ba.get());
    auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(d_out.get());
    auto* snaps_ptr = reinterpret_cast<__half*>(d_snaps.get());

    const double m1_f32 = time_ms([&] {
        for (int l = 0; l < k_layers; ++l) {
            float* sl = d_s_f32.get() + static_cast<std::size_t>(l) * st_elems;
            gdn::recurrent_step_fused_snap16(s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(),
                                             s.qkv_dim(), ba_ptr + s.v_heads, ba_ptr, d_a_log.get(),
                                             d_dt.get(), true, sl, sl, out_ptr, 1, ctx.stream.get(),
                                             nullptr, -1, 0, 2 * s.v_heads);
        }
    });
    const double m1_f16 = time_ms([&] {
        for (int l = 0; l < k_layers; ++l) {
            auto* sl = reinterpret_cast<__half*>(d_s_f16.get()) +
                       static_cast<std::size_t>(l) * st_elems;
            gdn::recurrent_step_fused_snap16(s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(),
                                             s.qkv_dim(), ba_ptr + s.v_heads, ba_ptr, d_a_log.get(),
                                             d_dt.get(), true, sl, sl, out_ptr, 1, ctx.stream.get(),
                                             nullptr, -1, 0, 2 * s.v_heads);
        }
    });
    const double m8_f32 = time_ms([&] {
        for (int l = 0; l < k_layers; ++l) {
            float* sl = d_s_f32.get() + static_cast<std::size_t>(l) * st_elems;
            __half* sn = snaps_ptr + static_cast<std::size_t>(l) * 7 * st_elems;
            gdn::recurrent_step_fused_snap16(s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(),
                                             s.qkv_dim(), ba_ptr + s.v_heads, ba_ptr, d_a_log.get(),
                                             d_dt.get(), true, sl, sl, out_ptr, 8, ctx.stream.get(),
                                             sn, -1, 7, 2 * s.v_heads);
        }
    });
    const double m8_f16 = time_ms([&] {
        for (int l = 0; l < k_layers; ++l) {
            auto* sl = reinterpret_cast<__half*>(d_s_f16.get()) +
                       static_cast<std::size_t>(l) * st_elems;
            __half* sn = snaps_ptr + static_cast<std::size_t>(l) * 7 * st_elems;
            gdn::recurrent_step_fused_snap16(s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(),
                                             s.qkv_dim(), ba_ptr + s.v_heads, ba_ptr, d_a_log.get(),
                                             d_dt.get(), true, sl, sl, out_ptr, 8, ctx.stream.get(),
                                             sn, -1, 7, 2 * s.v_heads);
        }
    });
    std::printf("BENCH recurrent 30L: M=1 f32=%.3f ms (%.1f GB/s) f16=%.3f ms (%.1f GB/s) | "
                "M=8+snap7 f32=%.3f ms f16=%.3f ms\n",
                m1_f32, 125.829 / m1_f32, m1_f16, 62.915 / m1_f16, m8_f32, m8_f16);

    const std::size_t max_ws = gdn::prefill_workspace_bytes(s, 2048);
    DeviceArray<uint8_t> d_ws(max_ws);
    for (int tok : {512, 1024, 2048}) {
        const double pf1_ms = time_ms([&] {
            for (int l = 0; l < k_layers; ++l) {
                auto* sl = reinterpret_cast<__half*>(d_s_f16.get()) +
                           static_cast<std::size_t>(l) * st_elems;
                gdn::prefill(s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(), s.qkv_dim(),
                             d_g.get(), d_beta.get(), sl, sl, out_ptr, tok, ctx.stream.get());
            }
        });
        const double pf2_ms = time_ms([&] {
            for (int l = 0; l < k_layers; ++l) {
                auto* sl = reinterpret_cast<__half*>(d_s_f16.get()) +
                           static_cast<std::size_t>(l) * st_elems;
                gdn::prefill(s, q_ptr, k_ptr, v_ptr, s.qkv_dim(), s.qkv_dim(), s.qkv_dim(),
                             d_g.get(), d_beta.get(), sl, sl, out_ptr, tok, ctx.stream.get(),
                             d_ws.get(), max_ws);
            }
        });
        std::printf("BENCH prefill 30L T=%d: 1-stage=%.3f ms (%.3f/L) | 2-stage=%.3f ms (%.3f/L) speedup=%.2fx\n",
                    tok, pf1_ms, pf1_ms / k_layers, pf2_ms, pf2_ms / k_layers, pf1_ms / pf2_ms);
    }
}

int main(int argc, char** argv) {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
    }
    return seppia::test::run("kernels_gdn", [bench] {
        GpuContext ctx;
        Rng rng(20261204);
        bool ok = true;
        ok &= test_conv1d(ctx, rng);
        ok &= test_gates_and_recurrent(ctx, rng, gdn::HeadMap::grouped);
        ok &= test_gates_and_recurrent(ctx, rng, gdn::HeadMap::tiled);
        ok &= test_recurrent_fp16_and_strided_ba(ctx, rng, gdn::HeadMap::grouped);
        ok &= test_recurrent_fp16_and_strided_ba(ctx, rng, gdn::HeadMap::tiled);
        ok &= test_prefill(ctx, rng, gdn::HeadMap::grouped);
        ok &= test_prefill(ctx, rng, gdn::HeadMap::tiled);
        ok &= test_prefill_fp16_and_odd(ctx, rng, gdn::HeadMap::grouped);
        ok &= test_prefill_fp16_and_odd(ctx, rng, gdn::HeadMap::tiled);
        ok &= test_rms_norm_gated_sigmoid(ctx, rng);
        SEPPIA_TEST_CHECK(ok);
        if (bench) run_bench(ctx);
    });
}
