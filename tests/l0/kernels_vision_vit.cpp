#include "l0_harness.h"

#include "models/inkling2/kernels/vision/vision.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace vk = seppia::models::inkling2::kernels;

namespace {

void patch_position(int p, int cols, int& row, int& col) noexcept {
    const int tile = p / 4;
    const int in = p % 4;
    row = (tile / cols) * 2 + in / 2;
    col = (tile % cols) * 2 + in % 2;
}

bool test_patchify(const GpuContext& ctx, Rng& rng, int height, int width) {
    const int rows = (height + (2 * vk::k_vis_patch_px) - 1) / (2 * vk::k_vis_patch_px);
    const int cols = (width + (2 * vk::k_vis_patch_px) - 1) / (2 * vk::k_vis_patch_px);
    const int patches = 4 * rows * cols;
    const int out_rows = patches + 5;
    std::vector<uint8_t> rgb(static_cast<std::size_t>(height) * width * 3);
    for (uint8_t& v : rgb) v = static_cast<uint8_t>(rng.next() & 0xFFu);
    for (std::size_t v = 0; v < 256 && v < rgb.size(); ++v) rgb[v] = static_cast<uint8_t>(v);

    DeviceArray<uint8_t> d_rgb(rgb);
    DeviceArray<uint16_t> d_out(
        std::vector<uint16_t>(static_cast<std::size_t>(out_rows) * vk::k_vis_patch_dim, 0xFFFFu));
    vk::patchify(d_rgb.get(), height, width, rows, cols, d_out.get(), out_rows, ctx.stream.get());
    ctx.sync();

    const auto got = d_out.download();
    std::size_t wrong = 0;
    for (int p = 0; p < out_rows; ++p) {
        int row = 0, col = 0;
        if (p < patches) patch_position(p, cols, row, col);
        for (int e = 0; e < vk::k_vis_patch_dim; ++e) {
            uint16_t want = 0;
            if (p < patches) {
                const int y = row * vk::k_vis_patch_px + e / 60;
                const int x = col * vk::k_vis_patch_px + (e / 3) % vk::k_vis_patch_px;
                const int c = e % 3;
                const float v =
                    (y < height && x < width)
                        ? static_cast<float>(rgb[(static_cast<std::size_t>(y) * width + x) * 3 + c])
                        : -1.0f;
                want = f32_to_bf16((v - 127.5f) / 127.5f);
            }
            if (got[static_cast<std::size_t>(p) * vk::k_vis_patch_dim + e] != want) ++wrong;
        }
    }
    std::printf("%s patchify %dx%d: %zu mismatches\n", wrong == 0 ? "PASS" : "FAIL", width, height,
                wrong);
    return wrong == 0;
}

bool test_embed_assemble(const GpuContext& ctx, Rng& rng, int rows, int cols) {
    const int patches = 4 * rows * cols;
    const int s_len = patches + 1;
    const int out_rows = ((s_len + 63) / 64) * 64;
    const auto x = randn(rng, static_cast<std::size_t>(patches) * vk::k_vis_hidden, 1.0);
    const auto table =
        randn(rng, static_cast<std::size_t>(vk::k_vis_pos_grid) * vk::k_vis_pos_grid * vk::k_vis_hidden, 0.5);
    const auto cls = randn(rng, vk::k_vis_hidden, 1.0);
    DeviceArray<float> d_x(x), d_table(table), d_cls(cls),
        d_h(std::vector<float>(static_cast<std::size_t>(out_rows) * vk::k_vis_hidden, 7.0f));
    vk::embed_assemble(d_x.get(), d_table.get(), d_cls.get(), rows, cols, d_h.get(), out_rows,
                       ctx.stream.get());
    ctx.sync();

    const auto got = d_h.download();
    std::vector<double> ref(got.size(), 0.0);
    for (int c = 0; c < vk::k_vis_hidden; ++c) ref[c] = cls[c];
    auto taps = [](int index, int size, int& t0, int& t1, double& w1) {
        const double src = (index + 0.5) * vk::k_vis_pos_grid / size - 0.5;
        const double low = std::floor(src);
        w1 = src - low;
        t0 = std::clamp(static_cast<int>(low), 0, vk::k_vis_pos_grid - 1);
        t1 = std::clamp(static_cast<int>(low) + 1, 0, vk::k_vis_pos_grid - 1);
    };
    for (int p = 0; p < patches; ++p) {
        int row = 0, col = 0, r0 = 0, r1 = 0, c0 = 0, c1 = 0;
        double wr = 0.0, wc = 0.0;
        patch_position(p, cols, row, col);
        taps(row, rows * 2, r0, r1, wr);
        taps(col, cols * 2, c0, c1, wc);
        for (int c = 0; c < vk::k_vis_hidden; ++c) {
            auto e = [&](int r, int cc) -> double {
                return table[(static_cast<std::size_t>(r) * vk::k_vis_pos_grid + cc) * vk::k_vis_hidden + c];
            };
            ref[(static_cast<std::size_t>(p) + 1) * vk::k_vis_hidden + c] =
                x[static_cast<std::size_t>(p) * vk::k_vis_hidden + c] +
                (1.0 - wr) * (1.0 - wc) * e(r0, c0) + (1.0 - wr) * wc * e(r0, c1) +
                wr * (1.0 - wc) * e(r1, c0) + wr * wc * e(r1, c1);
        }
    }
    return OracleCheck{"vision::embed_assemble", 1e-5, 1e-5, 1.0}(got, ref);
}

bool test_layernorm(const GpuContext& ctx, Rng& rng) {
    const int m = 37;
    auto x = randn(rng, static_cast<std::size_t>(m) * vk::k_vis_hidden, 1.0);
    for (int mi = 0; mi < m; ++mi) {
        const float scale = static_cast<float>(std::exp(rng.uniform(-3.0, 3.0)));
        const float offset = static_cast<float>(rng.normal() * 3.0);
        for (int c = 0; c < vk::k_vis_hidden; ++c) {
            x[static_cast<std::size_t>(mi) * vk::k_vis_hidden + c] =
                x[static_cast<std::size_t>(mi) * vk::k_vis_hidden + c] * scale + offset;
        }
    }
    const auto w = randn(rng, vk::k_vis_hidden, 0.3, 1.0);
    const auto b = randn(rng, vk::k_vis_hidden, 0.3);
    DeviceArray<float> d_x(x), d_w(w), d_b(b), out32(x.size());
    DeviceArray<uint16_t> out16(x.size());

    vk::layernorm(d_x.get(), d_w.get(), d_b.get(), m, out32.get(), true, ctx.stream.get());
    vk::layernorm(d_x.get(), d_w.get(), d_b.get(), m, out16.get(), false, ctx.stream.get());
    ctx.sync();

    const auto got32 = out32.download();
    const auto got16 = out16.download();
    std::vector<double> ref(x.size());
    for (int mi = 0; mi < m; ++mi) {
        double mean = 0.0, var = 0.0;
        for (int c = 0; c < vk::k_vis_hidden; ++c)
            mean += x[static_cast<std::size_t>(mi) * vk::k_vis_hidden + c];
        mean /= vk::k_vis_hidden;
        for (int c = 0; c < vk::k_vis_hidden; ++c) {
            const double d = x[static_cast<std::size_t>(mi) * vk::k_vis_hidden + c] - mean;
            var += d * d;
        }
        var /= vk::k_vis_hidden;
        for (int c = 0; c < vk::k_vis_hidden; ++c) {
            ref[static_cast<std::size_t>(mi) * vk::k_vis_hidden + c] =
                (x[static_cast<std::size_t>(mi) * vk::k_vis_hidden + c] - mean) /
                    std::sqrt(var + vk::k_vis_ln_eps) * w[c] +
                b[c];
        }
    }
    bool ok = OracleCheck{"vision::layernorm f32", 5e-6, 5e-6, 1.0}(got32, ref);
    for (std::size_t i = 0; i < got32.size(); ++i) {
        if (got16[i] != f32_to_bf16(got32[i])) ok = false;
    }

    const int dr = 16;
    const int dc = vk::k_vis_weight_group;
    std::vector<uint8_t> qi8(static_cast<std::size_t>(dr) * dc);
    std::vector<float> sc(static_cast<std::size_t>(dr));
    std::vector<double> dref(qi8.size());
    for (int r = 0; r < dr; ++r) {
        sc[static_cast<std::size_t>(r)] = 0.01f * static_cast<float>(r + 1);
        for (int c = 0; c < dc; ++c) {
            const int8_t v = static_cast<int8_t>((static_cast<int>(rng.next() % 255)) - 127);
            qi8[static_cast<std::size_t>(r) * dc + c] = static_cast<uint8_t>(v);
            dref[static_cast<std::size_t>(r) * dc + c] =
                static_cast<double>(v) * sc[static_cast<std::size_t>(r)];
        }
    }
    DeviceArray<uint8_t> d_qi8(qi8);
    DeviceArray<float> d_sc(sc);
    DeviceArray<uint16_t> d_deq(qi8.size());
    vk::dequant_weights(d_qi8.get(), d_sc.get(), dr, dc, weights::QuantFormat::int8, d_deq.get(),
                        ctx.stream.get());
    ctx.sync();
    ok &= OracleCheck{"vision::dequant_weights int8", 1.0 / 128.0, 1e-6, 1.0}(
        bf16_download(d_deq), dref);

    vk::layernorm(d_x.get(), d_w.get(), d_b.get(), m, d_x.get(), true, ctx.stream.get());
    ctx.sync();
    ok &= (d_x.download() == got32);
    return ok;
}

bool test_qkv_post(const GpuContext& ctx, Rng& rng, int rows, int cols) {
    const int s_len = 1 + 4 * rows * cols;
    const int sp = ((s_len + 63) / 64) * 64;
    const auto qkv = randn(rng, static_cast<std::size_t>(sp) * 3 * vk::k_vis_hidden, 1.0);
    const auto bias = randn(rng, 3 * vk::k_vis_hidden, 0.5);
    std::vector<float> inv_freq(vk::k_vis_rope_freqs);
    for (int i = 0; i < vk::k_vis_rope_freqs; ++i) {
        inv_freq[i] = static_cast<float>(1.0 / std::pow(10000.0, (2.0 * i) / 32.0));
    }
    const std::size_t n = static_cast<std::size_t>(vk::k_vis_heads) * sp * vk::k_vis_head_dim;
    DeviceArray<float> d_qkv(qkv), d_bias(bias), d_freq(inv_freq);
    DeviceArray<uint16_t> dq(std::vector<uint16_t>(n, 0xFFFFu)),
        dk(std::vector<uint16_t>(n, 0xFFFFu)), dv(std::vector<uint16_t>(n, 0xFFFFu));

    vk::qkv_post(d_qkv.get(), d_bias.get(), d_freq.get(), rows, cols, 0, sp, sp, dq.get(), dk.get(),
                 dv.get(), ctx.stream.get());
    ctx.sync();

    const auto gq = dq.download();
    const auto gk = dk.download();
    const auto gv = dv.download();
    std::vector<double> rq(n, 0.0), rk(n, 0.0), rv(n, 0.0);
    for (int t = 0; t < s_len; ++t) {
        int row = -1, col = -1;
        if (t > 0) patch_position(t - 1, cols, row, col);
        for (int h = 0; h < vk::k_vis_heads; ++h) {
            for (int j = 0; j < 32; ++j) {
                const double pos = (j < 16) ? (col + 1) : (row + 1);
                const double angle = pos * inv_freq[static_cast<std::size_t>(j % 16)];
                const double cs = std::cos(angle);
                const double sn = std::sin(angle);
                const int c = h * 64 + 2 * j;
                auto in = [&](int part, int cc) -> double {
                    return static_cast<double>(qkv[static_cast<std::size_t>(t) * 3 * vk::k_vis_hidden +
                                                   part * vk::k_vis_hidden + cc]) +
                           bias[static_cast<std::size_t>(part) * vk::k_vis_hidden + cc];
                };
                const std::size_t o = (static_cast<std::size_t>(h) * sp + t) * 64 + 2 * j;
                rq[o] = in(0, c) * cs - in(0, c + 1) * sn;
                rq[o + 1] = in(0, c + 1) * cs + in(0, c) * sn;
                rk[o] = in(1, c) * cs - in(1, c + 1) * sn;
                rk[o + 1] = in(1, c + 1) * cs + in(1, c) * sn;
                rv[o] = in(2, c);
                rv[o + 1] = in(2, c + 1);
            }
        }
    }
    bool ok = OracleCheck{"vision::qkv_post q", 1.0 / 128.0, 2e-5, 1.0}(bf16_to_f32_vec(gq), rq);
    ok &= OracleCheck{"vision::qkv_post k", 1.0 / 128.0, 2e-5, 1.0}(bf16_to_f32_vec(gk), rk);
    ok &= OracleCheck{"vision::qkv_post v", 1.0 / 128.0, 2e-5, 1.0}(bf16_to_f32_vec(gv), rv);
    for (int h = 0; h < vk::k_vis_heads; ++h) {
        for (int t = s_len; t < sp; ++t) {
            for (int d = 0; d < 64; ++d) {
                const std::size_t o = (static_cast<std::size_t>(h) * sp + t) * 64 + d;
                if (gq[o] != 0 || gk[o] != 0 || gv[o] != 0) ok = false;
            }
        }
    }
    return ok;
}

bool test_flash_attention(const GpuContext& ctx, Rng& rng, int seq_valid) {
    const int sp = ((seq_valid + 63) / 64) * 64;
    const std::size_t qkv_n = static_cast<std::size_t>(vk::k_vis_heads) * sp * vk::k_vis_head_dim;
    auto to_bf16 = [](const std::vector<float>& v) {
        std::vector<uint16_t> out(v.size());
        for (std::size_t i = 0; i < v.size(); ++i) out[i] = f32_to_bf16(v[i]);
        return out;
    };
    const auto qf = randn(rng, qkv_n, 1.0);
    const auto kf = randn(rng, qkv_n, 1.0);
    const auto vf = randn(rng, qkv_n, 1.0);
    const auto qb = to_bf16(qf);
    const auto kb = to_bf16(kf);
    const auto vb = to_bf16(vf);

    DeviceArray<uint16_t> dq(qb), dk(kb), dv(vb);
    DeviceArray<uint16_t> dout(
        std::vector<uint16_t>(static_cast<std::size_t>(sp) * vk::k_vis_hidden, 0xFFFFu));
    vk::flash_attention(dq.get(), dk.get(), dv.get(), seq_valid, sp, dout.get(), ctx.stream.get());
    ctx.sync();

    const auto got = dout.download();
    std::vector<double> ref(static_cast<std::size_t>(sp) * vk::k_vis_hidden, 0.0);
    const double scale = 1.0 / std::sqrt(static_cast<double>(vk::k_vis_head_dim));
    for (int h = 0; h < vk::k_vis_heads; ++h) {
        const std::size_t hb = static_cast<std::size_t>(h) * sp * vk::k_vis_head_dim;
        for (int i = 0; i < seq_valid; ++i) {
            std::vector<double> sc(static_cast<std::size_t>(seq_valid));
            double mx = -INFINITY;
            for (int j = 0; j < seq_valid; ++j) {
                double dot = 0.0;
                for (int d = 0; d < vk::k_vis_head_dim; ++d) {
                    dot += static_cast<double>(bf16_to_f32(qb[hb + static_cast<std::size_t>(i) * 64 + d])) *
                           static_cast<double>(bf16_to_f32(kb[hb + static_cast<std::size_t>(j) * 64 + d]));
                }
                sc[static_cast<std::size_t>(j)] = dot * scale;
                mx = std::max(mx, sc[static_cast<std::size_t>(j)]);
            }
            double sum = 0.0;
            for (int j = 0; j < seq_valid; ++j) {
                sc[static_cast<std::size_t>(j)] = std::exp(sc[static_cast<std::size_t>(j)] - mx);
                sum += sc[static_cast<std::size_t>(j)];
            }
            for (int d = 0; d < vk::k_vis_head_dim; ++d) {
                double acc = 0.0;
                for (int j = 0; j < seq_valid; ++j) {
                    acc += (sc[static_cast<std::size_t>(j)] / sum) *
                           static_cast<double>(bf16_to_f32(vb[hb + static_cast<std::size_t>(j) * 64 + d]));
                }
                ref[static_cast<std::size_t>(i) * vk::k_vis_hidden + h * 64 + d] = acc;
            }
        }
    }
    bool pad_zero = true;
    for (int i = seq_valid; i < sp; ++i) {
        for (int c = 0; c < vk::k_vis_hidden; ++c) {
            if (got[static_cast<std::size_t>(i) * vk::k_vis_hidden + c] != 0) pad_zero = false;
        }
    }
    return OracleCheck{"vision::flash_attention", 2.0 / 128.0, 2e-3, 1.0}(bf16_to_f32_vec(got),
                                                                          ref) &&
           pad_zero;
}

bool test_bias_act_and_merge(const GpuContext& ctx, Rng& rng) {
    const int m = 13;
    const int n = vk::k_vis_mlp_dim;
    const auto x = randn(rng, static_cast<std::size_t>(m) * n, 2.0);
    const auto bias = randn(rng, n, 0.5);
    DeviceArray<float> d_x(x), d_bias(bias);
    DeviceArray<uint16_t> d_out(x.size());

    vk::bias_act(d_x.get(), d_bias.get(), m, n, true, d_out.get(), ctx.stream.get());
    ctx.sync();
    std::vector<double> ref(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double v = static_cast<double>(x[i]) + bias[i % n];
        ref[i] = 0.5 * v * (1.0 + std::erf(v / std::sqrt(2.0)));
    }
    bool ok = OracleCheck{"vision::bias_act gelu", 1.0 / 128.0, 2e-6, 1.0}(bf16_download(d_out), ref);

    vk::bias_act(d_x.get(), nullptr, m, n, false, d_out.get(), ctx.stream.get());
    ctx.sync();
    const auto plain = d_out.download();
    for (std::size_t i = 0; i < x.size(); ++i) ok &= (plain[i] == f32_to_bf16(x[i]));

    const int rm = 29;
    const auto y = randn(rng, static_cast<std::size_t>(rm) * vk::k_vis_hidden, 3.0);
    const auto h = randn(rng, static_cast<std::size_t>(rm) * vk::k_vis_hidden, 1.0);
    const auto rb = randn(rng, vk::k_vis_hidden, 0.5);
    const auto rg = randn(rng, vk::k_vis_hidden, 0.1);
    DeviceArray<float> d_y(y), d_h(h), d_rb(rb), d_rg(rg);
    vk::bias_scale_residual(d_y.get(), d_rb.get(), d_rg.get(), rm, d_h.get(), ctx.stream.get());
    ctx.sync();
    std::vector<double> rref(h.size());
    for (std::size_t i = 0; i < h.size(); ++i) {
        rref[i] = static_cast<double>(h[i]) +
                  static_cast<double>(rg[i % vk::k_vis_hidden]) * (y[i] + rb[i % vk::k_vis_hidden]);
    }
    ok &= OracleCheck{"vision::bias_scale_residual", 1e-6, 1e-6, 1.0}(d_h.download(), rref);

    const int tiles = 6;
    const int out_rows = 16;
    const auto mh = randn(rng, (static_cast<std::size_t>(tiles) * 4 + 1) * vk::k_vis_hidden, 2.0);
    DeviceArray<float> d_mh(mh);
    DeviceArray<uint16_t> d_mout(
        std::vector<uint16_t>(static_cast<std::size_t>(out_rows) * vk::k_vis_merged, 0xFFFFu));
    vk::merge_rows(d_mh.get(), tiles, 0, out_rows, d_mout.get(), ctx.stream.get());
    ctx.sync();
    const auto got_m = d_mout.download();
    std::size_t bad = 0;
    for (int t = 0; t < out_rows; ++t) {
        for (int c = 0; c < vk::k_vis_merged; ++c) {
            const uint16_t want =
                (t < tiles)
                    ? f32_to_bf16(mh[(static_cast<std::size_t>(1) + 4 * t) * vk::k_vis_hidden + c])
                    : 0;
            if (got_m[static_cast<std::size_t>(t) * vk::k_vis_merged + c] != want) ++bad;
        }
    }
    std::printf("%s vision::merge_rows: %zu mismatches\n", bad == 0 ? "PASS" : "FAIL", bad);
    ok &= (bad == 0);
    return ok;
}

}  // namespace

int main() {
    if (!require_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_vision_vit", [] {
        GpuContext ctx;
        Rng rng(20261122);
        bool ok = true;
        ok &= test_patchify(ctx, rng, 40, 40);
        ok &= test_patchify(ctx, rng, 97, 131);
        ok &= test_patchify(ctx, rng, 1, 1);
        ok &= test_embed_assemble(ctx, rng, 1, 1);
        ok &= test_embed_assemble(ctx, rng, 3, 5);
        ok &= test_layernorm(ctx, rng);
        ok &= test_qkv_post(ctx, rng, 1, 1);
        ok &= test_qkv_post(ctx, rng, 3, 5);
        ok &= test_flash_attention(ctx, rng, 5);
        ok &= test_flash_attention(ctx, rng, 137);
        ok &= test_bias_act_and_merge(ctx, rng);
        SEPPIA_TEST_CHECK(ok);
    });
}
