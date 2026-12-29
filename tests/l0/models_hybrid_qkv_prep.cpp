#include "core/convert.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/attn/qsa_prep.h"
#include "kernels/control/spec.h"
#include "l0_harness.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace hops = seppia::kernels::attn;
namespace attn = seppia::kernels::attn;

double f16_bits_to_f64(uint16_t bits) noexcept {
    return static_cast<double>(seppia::f16_to_f32(bits));
}

double e4m3_to_f64(uint8_t b) noexcept {
    const int sign = (b >> 7) & 1;
    const int exp = (b >> 3) & 0xF;
    const int mant = b & 0x7;
    double val = 0.0;
    if (exp == 0) {
        val = std::ldexp(static_cast<double>(mant), -9);
    } else if (exp == 15 && mant == 7) {
        return std::numeric_limits<double>::quiet_NaN();
    } else {
        val = std::ldexp(1.0 + static_cast<double>(mant) / 8.0, exp - 7);
    }
    return sign ? -val : val;
}

void compute_head_ref_f64(const float* src, const float* norm_w, double* dst, int head_dim,
                          int rotary_dim, double eps, double rope_theta, int64_t pos,
                          bool apply_rope) {
    double ss = 0.0;
    for (int d = 0; d < head_dim; ++d) {
        const double v = static_cast<double>(src[d]);
        ss += v * v;
    }
    const double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(head_dim) + eps);
    std::vector<double> normed(sz(head_dim), 0.0);
    for (int d = 0; d < head_dim; ++d) {
        const double w = norm_w != nullptr ? static_cast<double>(norm_w[d]) : 1.0;
        normed[sz(d)] = static_cast<double>(
            seppia::bf16_to_f32(seppia::f32_to_bf16(static_cast<float>(src[d] * inv_rms * w))));
    }
    if (!apply_rope || rotary_dim <= 0) {
        for (int d = 0; d < head_dim; ++d) dst[d] = normed[sz(d)];
        return;
    }
    const int half = rotary_dim / 2;
    const float neg_2_log_theta_over_d =
        static_cast<float>(-2.0 * std::log(rope_theta) / static_cast<double>(rotary_dim));
    for (int p = 0; p < half; ++p) {
        const float inv_freq = std::exp(static_cast<float>(p) * neg_2_log_theta_over_d);
        const double ang = static_cast<double>(pos) * static_cast<double>(inv_freq);
        const double s = std::sin(ang);
        const double c = std::cos(ang);
        const double x0 = normed[sz(p)];
        const double x1 = normed[sz(p + half)];
        dst[p] = x0 * c - x1 * s;
        dst[p + half] = x0 * s + x1 * c;
    }
    for (int d = rotary_dim; d < head_dim; ++d) dst[d] = normed[sz(d)];
}

int64_t map_kv_pos_host(int64_t kv_pos, const std::vector<int32_t>* bt) noexcept {
    if (bt == nullptr) return kv_pos;
    const int lp = static_cast<int>(kv_pos >> 4);
    const int pp = (lp >= 0 && lp < static_cast<int>(bt->size())) ? (*bt)[sz(lp)] : 0;
    return (static_cast<int64_t>(pp) << 4) | (kv_pos & 15);
}

void unpack_kv_cache_f32(kv::Format fmt, const std::vector<uint8_t>& cache_bytes,
                         const std::vector<uint8_t>& aux_bytes, bool is_v, int tokens,
                         int kv_heads, int head_dim, int64_t kv_pos0,
                         const std::vector<int32_t>* bt, std::vector<float>& out) {
    out.assign(sz(tokens, kv_heads, head_dim), 0.0f);
    for (int t = 0; t < tokens; ++t) {
        const int64_t ptok = map_kv_pos_host(kv_pos0 + t, bt);
        for (int h = 0; h < kv_heads; ++h) {
            const std::size_t tok_h = static_cast<std::size_t>(ptok) * sz(kv_heads) + sz(h);
            const std::size_t dst_off = (sz(t) * sz(kv_heads) + sz(h)) * sz(head_dim);
            if (fmt == kv::Format::bf16) {
                const auto* p = reinterpret_cast<const uint16_t*>(cache_bytes.data()) +
                                tok_h * sz(head_dim);
                for (int d = 0; d < head_dim; ++d) {
                    out[dst_off + sz(d)] = seppia::bf16_to_f32(p[d]);
                }
            } else if (fmt == kv::Format::fp8) {
                const uint8_t* p = cache_bytes.data() + tok_h * sz(head_dim);
                const auto* sc_pair = reinterpret_cast<const float*>(aux_bytes.data()) + tok_h * 2u;
                const double sc = static_cast<double>(is_v ? sc_pair[1] : sc_pair[0]);
                for (int d = 0; d < head_dim; ++d) {
                    out[dst_off + sz(d)] = static_cast<float>(e4m3_to_f64(p[d]) * sc);
                }
            } else {
                const int groups = head_dim / 32;
                const auto* p =
                    reinterpret_cast<const int8_t*>(cache_bytes.data()) + tok_h * sz(head_dim);
                const auto* sc_ptr = reinterpret_cast<const uint16_t*>(aux_bytes.data()) +
                                     tok_h * sz(2 * groups) + (is_v ? sz(groups) : std::size_t{0});
                for (int d = 0; d < head_dim; ++d) {
                    const double sc = f16_bits_to_f64(sc_ptr[d >> 5]);
                    out[dst_off + sz(d)] = static_cast<float>(static_cast<double>(p[d]) * sc);
                }
            }
        }
    }
}

void test_zero_tokens_noop(const GpuContext& ctx) {
    DeviceArray<uint16_t> d_in(256);
    DeviceArray<uint16_t> d_q(256), d_k(256), d_v(256);
    d_q.poison(0xA5, ctx.stream.get());
    d_k.poison(0xA5, ctx.stream.get());
    d_v.poison(0xA5, ctx.stream.get());
    hops::qsa_qkv_prep_bf16(reinterpret_cast<const __nv_bfloat16*>(d_in.get()), 256,
                            reinterpret_cast<const __nv_bfloat16*>(d_in.get()), 128,
                            reinterpret_cast<const __nv_bfloat16*>(d_in.get()), 128, nullptr,
                            nullptr, reinterpret_cast<__nv_bfloat16*>(d_q.get()),
                            reinterpret_cast<__nv_bfloat16*>(d_k.get()),
                            reinterpret_cast<__nv_bfloat16*>(d_v.get()), 0, 1, 1, 128, 128, 1e-6f,
                            1000000.0f, 0, nullptr, true, ctx.stream.get());
    ctx.sync();
    const std::vector<uint16_t> want(256, 0xA5A5u);
    SEPPIA_TEST_CHECK(d_q.download() == want);
    SEPPIA_TEST_CHECK(d_k.download() == want);
    SEPPIA_TEST_CHECK(d_v.download() == want);
    std::printf("PASS qsa_qkv_prep_m0_noop\n");
}

void test_qsa_qkv_prep_matrix(const GpuContext& ctx, Rng& rng, bool fast_mode) {
    constexpr int k_head_dim = 128;
    constexpr int k_q_heads = 3;
    constexpr int k_kv_heads = 2;
    constexpr float k_eps = 1e-6f;
    constexpr float k_theta = 1000000.0f;

    const std::vector<int> token_counts =
        fast_mode ? std::vector<int>{1, 8, 17} : std::vector<int>{1, 8, 16, 64, 257};
    const std::vector<int64_t> pos0_list = {0, 131072};
    const std::vector<int> rot_dims = {0, 64, 128};

    const std::vector<float> h_qw = rand_uniform_vec(rng, k_head_dim, 0.5, 1.5);
    const std::vector<float> h_kw = rand_uniform_vec(rng, k_head_dim, 0.5, 1.5);
    DeviceArray<float> d_qw(h_qw), d_kw(h_kw);

    for (int tokens : token_counts) {
        const int qg_stride = k_q_heads * 2 * k_head_dim + 4;
        const int k_stride = k_kv_heads * k_head_dim + 4;
        const int v_stride = k_kv_heads * k_head_dim + 4;
        const auto h_qg = randn_bf16(rng, sz(tokens, qg_stride), 0.7);
        const auto h_k = randn_bf16(rng, sz(tokens, k_stride), 0.7);
        const auto h_v = randn_bf16(rng, sz(tokens, v_stride), 0.7);
        const auto qg_u16 = to_bf16(h_qg);
        const auto k_u16 = to_bf16(h_k);
        const auto v_u16 = to_bf16(h_v);
        DeviceArray<uint16_t> d_qg(qg_u16), d_k(k_u16), d_v(v_u16);

        std::vector<uint16_t> qg_shift_u16(qg_u16.size() + 1, 0u);
        std::vector<uint16_t> k_shift_u16(k_u16.size() + 1, 0u);
        std::vector<uint16_t> v_shift_u16(v_u16.size() + 1, 0u);
        std::copy(qg_u16.begin(), qg_u16.end(), qg_shift_u16.begin() + 1);
        std::copy(k_u16.begin(), k_u16.end(), k_shift_u16.begin() + 1);
        std::copy(v_u16.begin(), v_u16.end(), v_shift_u16.begin() + 1);
        DeviceArray<uint16_t> d_qg_unaligned(qg_shift_u16);
        DeviceArray<uint16_t> d_k_unaligned(k_shift_u16);
        DeviceArray<uint16_t> d_v_unaligned(v_shift_u16);

        std::vector<int8_t> h_tree(sz(tokens));
        for (int t = 0; t < tokens; ++t) h_tree[sz(t)] = static_cast<int8_t>((t * 3) % 7);
        DeviceArray<int8_t> d_tree(h_tree);

        for (int rotary_dim : rot_dims) {
            for (bool apply_rope : {false, true}) {
                if (fast_mode && rotary_dim == 0 && apply_rope) continue;
                for (bool use_norm_w : {false, true}) {
                    if (fast_mode && !use_norm_w && tokens > 8) continue;
                    for (int64_t pos0 : pos0_list) {
                        if (fast_mode && !apply_rope && pos0 != 0) continue;
                        const int pos_mode =
                            (tokens == 8 && rotary_dim == 128 && apply_rope) ? 2 : (pos0 > 0 ? 1 : 0);
                        DeviceArray<int64_t> d_pos(std::vector<int64_t>{pos0});
                        const int64_t* pos_dev = (pos_mode >= 1) ? d_pos.get() : nullptr;
                        const int8_t* tree_dev = (pos_mode == 2) ? d_tree.get() : nullptr;
                        const float* qw_ptr = use_norm_w ? d_qw.get() : nullptr;
                        const float* kw_ptr = use_norm_w ? d_kw.get() : nullptr;

                        std::vector<double> ref_q(sz(tokens, k_q_heads, k_head_dim), 0.0);
                        std::vector<double> ref_k(sz(tokens, k_kv_heads, k_head_dim), 0.0);
                        std::vector<double> ref_v(sz(tokens, k_kv_heads, k_head_dim), 0.0);
                        for (int t = 0; t < tokens; ++t) {
                            const int64_t delta =
                                (tree_dev != nullptr) ? static_cast<int64_t>(h_tree[sz(t)]) : t;
                            const int64_t pos = pos0 + delta;
                            for (int h = 0; h < k_q_heads; ++h) {
                                compute_head_ref_f64(
                                    h_qg.data() + sz(t) * sz(qg_stride) + sz(h) * sz(2 * k_head_dim),
                                    use_norm_w ? h_qw.data() : nullptr,
                                    ref_q.data() + (sz(t) * sz(k_q_heads) + sz(h)) * sz(k_head_dim),
                                    k_head_dim, rotary_dim, k_eps, k_theta, pos, apply_rope);
                            }
                            for (int h = 0; h < k_kv_heads; ++h) {
                                compute_head_ref_f64(
                                    h_k.data() + sz(t) * sz(k_stride) + sz(h) * sz(k_head_dim),
                                    use_norm_w ? h_kw.data() : nullptr,
                                    ref_k.data() + (sz(t) * sz(k_kv_heads) + sz(h)) * sz(k_head_dim),
                                    k_head_dim, rotary_dim, k_eps, k_theta, pos, apply_rope);
                                for (int d = 0; d < k_head_dim; ++d) {
                                    ref_v[(sz(t) * sz(k_kv_heads) + sz(h)) * sz(k_head_dim) + sz(d)] =
                                        static_cast<double>(
                                            h_v[sz(t) * sz(v_stride) + sz(h) * sz(k_head_dim) + sz(d)]);
                                }
                            }
                        }

                        DeviceArray<uint16_t> d_q(sz(tokens, k_q_heads, k_head_dim));
                        DeviceArray<uint16_t> d_k_out(sz(tokens, k_kv_heads, k_head_dim));
                        DeviceArray<uint16_t> d_v_out(sz(tokens, k_kv_heads, k_head_dim));
                        DeviceArray<uint16_t> d_q_gen(sz(tokens, k_q_heads, k_head_dim));
                        DeviceArray<uint16_t> d_k_gen(sz(tokens, k_kv_heads, k_head_dim));
                        DeviceArray<uint16_t> d_v_gen(sz(tokens, k_kv_heads, k_head_dim));

                        hops::qsa_qkv_prep_bf16(
                            reinterpret_cast<const __nv_bfloat16*>(d_qg.get()), qg_stride,
                            reinterpret_cast<const __nv_bfloat16*>(d_k.get()), k_stride,
                            reinterpret_cast<const __nv_bfloat16*>(d_v.get()), v_stride, qw_ptr,
                            kw_ptr, reinterpret_cast<__nv_bfloat16*>(d_q.get()),
                            reinterpret_cast<__nv_bfloat16*>(d_k_out.get()),
                            reinterpret_cast<__nv_bfloat16*>(d_v_out.get()), tokens, k_q_heads,
                            k_kv_heads, k_head_dim, rotary_dim, k_eps, k_theta, pos0, pos_dev,
                            apply_rope, ctx.stream.get(), tree_dev, nullptr);
                        hops::qsa_qkv_prep_bf16(
                            reinterpret_cast<const __nv_bfloat16*>(d_qg_unaligned.get() + 1),
                            qg_stride,
                            reinterpret_cast<const __nv_bfloat16*>(d_k_unaligned.get() + 1),
                            k_stride,
                            reinterpret_cast<const __nv_bfloat16*>(d_v_unaligned.get() + 1),
                            v_stride, qw_ptr, kw_ptr,
                            reinterpret_cast<__nv_bfloat16*>(d_q_gen.get()),
                            reinterpret_cast<__nv_bfloat16*>(d_k_gen.get()),
                            reinterpret_cast<__nv_bfloat16*>(d_v_gen.get()), tokens, k_q_heads,
                            k_kv_heads, k_head_dim, rotary_dim, k_eps, k_theta, pos0, pos_dev,
                            apply_rope, ctx.stream.get(), tree_dev, nullptr);
                        ctx.sync();

                        const auto got_q = bf16_download(d_q);
                        const auto got_k = bf16_download(d_k_out);
                        const auto got_v = bf16_download(d_v_out);
                        const auto gen_q = bf16_download(d_q_gen);
                        const auto gen_k = bf16_download(d_k_gen);
                        const double l2_q = rel_l2(got_q, ref_q);
                        const double l2_k = rel_l2(got_k, ref_k);
                        const double l2_v = rel_l2(got_v, ref_v);
                        const double l2_q_gen = rel_l2(got_q, to_f64_vec(gen_q));
                        const double l2_k_gen = rel_l2(got_k, to_f64_vec(gen_k));
                        if (l2_q > 2e-3 || l2_k > 2e-3 || l2_v > 2e-3 || l2_q_gen > 1e-4 ||
                            l2_k_gen > 1e-4) {
                            std::printf(
                                "DIAG t=%d rot=%d rope=%d nw=%d pos0=%lld: l2_q=%.6f (gen=%.6f) "
                                "l2_k=%.6f (gen=%.6f) l2_v=%.6f q_vs_gen=%.6f k_vs_gen=%.6f\n",
                                tokens, rotary_dim, apply_rope ? 1 : 0, use_norm_w ? 1 : 0,
                                static_cast<long long>(pos0), l2_q, rel_l2(gen_q, ref_q), l2_k,
                                rel_l2(gen_k, ref_k), l2_v, l2_q_gen, l2_k_gen);
                        }
                        SEPPIA_TEST_CHECK(l2_q <= 2e-3);
                        SEPPIA_TEST_CHECK(l2_k <= 2e-3);
                        SEPPIA_TEST_CHECK(l2_v <= 2e-3);
                        SEPPIA_TEST_CHECK(d_v_out.download() == d_v_gen.download());
                        SEPPIA_TEST_CHECK(l2_q_gen <= 1e-4);
                        SEPPIA_TEST_CHECK(l2_k_gen <= 1e-4);

                        if (rotary_dim != 128 && apply_rope) continue;
                        if (pos0 != 0) continue;

                        const int kv_pos0 = 7;
                        const int max_pages = (kv_pos0 + tokens + 15) / 16 + 1;
                        std::vector<int32_t> h_bt(sz(max_pages));
                        for (int p = 0; p < max_pages; ++p) h_bt[sz(p)] = max_pages - 1 - p;
                        DeviceArray<int32_t> d_bt(h_bt);
                        DeviceArray<int64_t> d_kv_pos(std::vector<int64_t>{kv_pos0});

                        for (kv::Format fmt :
                             {kv::Format::bf16, kv::Format::fp8, kv::Format::int8}) {
                            const std::size_t k_pb =
                                attn::gqa_k_bytes(fmt, attn::k_kv_page_tokens, k_kv_heads, k_head_dim);
                            const std::size_t v_pb =
                                attn::gqa_v_bytes(fmt, attn::k_kv_page_tokens, k_kv_heads, k_head_dim);
                            const std::size_t a_pb =
                                attn::gqa_aux_bytes(fmt, attn::k_kv_page_tokens, k_kv_heads, k_head_dim);
                            for (bool paged : {false, true}) {
                                DeviceArray<uint8_t> kc_w(sz(max_pages) * k_pb);
                                DeviceArray<uint8_t> vc_w(sz(max_pages) * v_pb);
                                DeviceArray<uint8_t> ac_w(
                                    std::max<std::size_t>(sz(max_pages) * a_pb, 16u));
                                DeviceArray<uint8_t> kc_g(sz(max_pages) * k_pb);
                                DeviceArray<uint8_t> vc_g(sz(max_pages) * v_pb);
                                DeviceArray<uint8_t> ac_g(
                                    std::max<std::size_t>(sz(max_pages) * a_pb, 16u));
                                kc_w.zero(ctx.stream.get());
                                vc_w.zero(ctx.stream.get());
                                ac_w.zero(ctx.stream.get());
                                kc_g.zero(ctx.stream.get());
                                vc_g.zero(ctx.stream.get());
                                ac_g.zero(ctx.stream.get());

                                hops::QsaDirectKvStore st_w{};
                                st_w.k_cache = kc_w.get();
                                st_w.v_cache = vc_w.get();
                                st_w.aux_cache = a_pb > 0 ? ac_w.get() : nullptr;
                                st_w.kv_fmt = fmt;
                                st_w.kv_pos0 = kv_pos0;
                                st_w.kv_pos_dev = paged ? d_kv_pos.get() : nullptr;
                                st_w.block_tables = paged ? d_bt.get() : nullptr;
                                st_w.max_pages_per_slot = paged ? max_pages : 0;
                                st_w.k_page_stride_bytes = static_cast<int64_t>(k_pb);
                                st_w.v_page_stride_bytes = static_cast<int64_t>(v_pb);
                                st_w.aux_page_stride_bytes = static_cast<int64_t>(a_pb);

                                hops::QsaDirectKvStore st_g = st_w;
                                st_g.k_cache = kc_g.get();
                                st_g.v_cache = vc_g.get();
                                st_g.aux_cache = a_pb > 0 ? ac_g.get() : nullptr;

                                hops::qsa_qkv_prep_bf16(
                                    reinterpret_cast<const __nv_bfloat16*>(d_qg.get()), qg_stride,
                                    reinterpret_cast<const __nv_bfloat16*>(d_k.get()), k_stride,
                                    reinterpret_cast<const __nv_bfloat16*>(d_v.get()), v_stride,
                                    qw_ptr, kw_ptr,
                                    reinterpret_cast<__nv_bfloat16*>(d_q.get()), nullptr, nullptr,
                                    tokens, k_q_heads, k_kv_heads, k_head_dim, rotary_dim, k_eps,
                                    k_theta, pos0, pos_dev, apply_rope, ctx.stream.get(), tree_dev,
                                    &st_w);
                                hops::qsa_qkv_prep_bf16(
                                    reinterpret_cast<const __nv_bfloat16*>(d_qg_unaligned.get() + 1),
                                    qg_stride,
                                    reinterpret_cast<const __nv_bfloat16*>(d_k_unaligned.get() + 1),
                                    k_stride,
                                    reinterpret_cast<const __nv_bfloat16*>(d_v_unaligned.get() + 1),
                                    v_stride, qw_ptr, kw_ptr,
                                    reinterpret_cast<__nv_bfloat16*>(d_q_gen.get()), nullptr,
                                    nullptr, tokens, k_q_heads, k_kv_heads, k_head_dim, rotary_dim,
                                    k_eps, k_theta, pos0, pos_dev, apply_rope, ctx.stream.get(),
                                    tree_dev, &st_g);
                                ctx.sync();

                                const auto vc_w_h = vc_w.download();
                                const auto vc_g_h = vc_g.download();
                                SEPPIA_TEST_CHECK(vc_w_h == vc_g_h);

                                std::vector<float> dec_k, dec_v;
                                const auto kc_w_h = kc_w.download();
                                const auto ac_w_h = ac_w.download();
                                unpack_kv_cache_f32(fmt, kc_w_h, ac_w_h, false, tokens, k_kv_heads,
                                                    k_head_dim, kv_pos0, paged ? &h_bt : nullptr,
                                                    dec_k);
                                unpack_kv_cache_f32(fmt, vc_w_h, ac_w_h, true, tokens, k_kv_heads,
                                                    k_head_dim, kv_pos0, paged ? &h_bt : nullptr,
                                                    dec_v);
                                const double bar =
                                    (fmt == kv::Format::bf16)
                                        ? 2e-3
                                        : ((fmt == kv::Format::int8) ? 1.2e-2 : 4.5e-2);
                                SEPPIA_TEST_CHECK(rel_l2(dec_k, ref_k) <= bar);
                                SEPPIA_TEST_CHECK(rel_l2(dec_v, ref_v) <= bar);

                                std::vector<float> dec_kg;
                                unpack_kv_cache_f32(fmt, kc_g.download(), ac_g.download(), false,
                                                    tokens, k_kv_heads, k_head_dim, kv_pos0,
                                                    paged ? &h_bt : nullptr, dec_kg);
                                SEPPIA_TEST_CHECK(rel_l2(dec_k, to_f64_vec(dec_kg)) <= 1e-3);
                            }
                        }
                    }
                }
            }
        }
        std::printf("PASS qsa_qkv_prep_matrix tokens=%d\n", tokens);
    }
}

void test_inplace_graph_and_vram_leak(const GpuContext& ctx, Rng& rng) {
    constexpr int k_tokens = 17;
    constexpr int k_q_heads = 3;
    constexpr int k_kv_heads = 2;
    constexpr int k_head_dim = 128;
    constexpr int k_qg_stride = k_q_heads * 2 * k_head_dim;
    constexpr int k_kv_stride = k_kv_heads * k_head_dim;

    const auto h_qg = randn_bf16(rng, sz(k_tokens, k_qg_stride), 0.7);
    const auto h_k = randn_bf16(rng, sz(k_tokens, k_kv_stride), 0.7);
    const auto h_v = randn_bf16(rng, sz(k_tokens, k_kv_stride), 0.7);
    const auto h_qw = rand_uniform_vec(rng, k_head_dim, 0.5, 1.5);
    const auto h_kw = rand_uniform_vec(rng, k_head_dim, 0.5, 1.5);

    DeviceArray<uint16_t> d_qg(to_bf16(h_qg));
    DeviceArray<uint16_t> d_k_src(to_bf16(h_k));
    DeviceArray<uint16_t> d_k_inplace(to_bf16(h_k));
    DeviceArray<uint16_t> d_v(to_bf16(h_v));
    DeviceArray<float> d_qw(h_qw), d_kw(h_kw);
    DeviceArray<uint16_t> d_q_oop(sz(k_tokens, k_q_heads, k_head_dim));
    DeviceArray<uint16_t> d_k_oop(sz(k_tokens, k_kv_heads, k_head_dim));
    DeviceArray<uint16_t> d_q_ip(sz(k_tokens, k_q_heads, k_head_dim));

    hops::qsa_qkv_prep_bf16(
        reinterpret_cast<const __nv_bfloat16*>(d_qg.get()), k_qg_stride,
        reinterpret_cast<const __nv_bfloat16*>(d_k_src.get()), k_kv_stride,
        reinterpret_cast<const __nv_bfloat16*>(d_v.get()), k_kv_stride, d_qw.get(), d_kw.get(),
        reinterpret_cast<__nv_bfloat16*>(d_q_oop.get()),
        reinterpret_cast<__nv_bfloat16*>(d_k_oop.get()), nullptr, k_tokens, k_q_heads, k_kv_heads,
        k_head_dim, k_head_dim, 1e-6f, 1000000.0f, 131072, nullptr, true, ctx.stream.get());
    hops::qsa_qkv_prep_bf16(
        reinterpret_cast<const __nv_bfloat16*>(d_qg.get()), k_qg_stride,
        reinterpret_cast<const __nv_bfloat16*>(d_k_inplace.get()), k_kv_stride,
        reinterpret_cast<const __nv_bfloat16*>(d_v.get()), k_kv_stride, d_qw.get(), d_kw.get(),
        reinterpret_cast<__nv_bfloat16*>(d_q_ip.get()),
        reinterpret_cast<__nv_bfloat16*>(d_k_inplace.get()), nullptr, k_tokens, k_q_heads,
        k_kv_heads, k_head_dim, k_head_dim, 1e-6f, 1000000.0f, 131072, nullptr, true,
        ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_CHECK(d_q_ip.download() == d_q_oop.download());
    SEPPIA_TEST_CHECK(d_k_inplace.download() == d_k_oop.download());

    const int max_pages = 4;
    const std::size_t k_pb =
        attn::gqa_k_bytes(kv::Format::fp8, attn::k_kv_page_tokens, k_kv_heads, k_head_dim);
    const std::size_t v_pb =
        attn::gqa_v_bytes(kv::Format::fp8, attn::k_kv_page_tokens, k_kv_heads, k_head_dim);
    const std::size_t a_pb =
        attn::gqa_aux_bytes(kv::Format::fp8, attn::k_kv_page_tokens, k_kv_heads, k_head_dim);
    std::vector<int32_t> h_bt{3, 1, 2, 0};
    DeviceArray<int32_t> d_bt(h_bt);
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{5});
    auto kc_e = DeviceArray<uint8_t>::zeroed(sz(max_pages) * k_pb);
    auto vc_e = DeviceArray<uint8_t>::zeroed(sz(max_pages) * v_pb);
    auto ac_e = DeviceArray<uint8_t>::zeroed(sz(max_pages) * a_pb);
    auto kc_g = DeviceArray<uint8_t>::zeroed(sz(max_pages) * k_pb);
    auto vc_g = DeviceArray<uint8_t>::zeroed(sz(max_pages) * v_pb);
    auto ac_g = DeviceArray<uint8_t>::zeroed(sz(max_pages) * a_pb);
    DeviceArray<uint16_t> d_q_e(sz(k_tokens, k_q_heads, k_head_dim));
    DeviceArray<uint16_t> d_q_g(sz(k_tokens, k_q_heads, k_head_dim));

    auto make_store = [&](DeviceArray<uint8_t>& kc, DeviceArray<uint8_t>& vc,
                          DeviceArray<uint8_t>& ac) {
        hops::QsaDirectKvStore st{};
        st.k_cache = kc.get();
        st.v_cache = vc.get();
        st.aux_cache = ac.get();
        st.kv_fmt = kv::Format::fp8;
        st.kv_pos_dev = d_pos.get();
        st.block_tables = d_bt.get();
        st.max_pages_per_slot = max_pages;
        st.k_page_stride_bytes = static_cast<int64_t>(k_pb);
        st.v_page_stride_bytes = static_cast<int64_t>(v_pb);
        st.aux_page_stride_bytes = static_cast<int64_t>(a_pb);
        return st;
    };
    const auto st_e = make_store(kc_e, vc_e, ac_e);
    const auto st_g = make_store(kc_g, vc_g, ac_g);

    auto run_one = [&](DeviceArray<uint16_t>& q_dst, const hops::QsaDirectKvStore& st) {
        hops::qsa_qkv_prep_bf16(
            reinterpret_cast<const __nv_bfloat16*>(d_qg.get()), k_qg_stride,
            reinterpret_cast<const __nv_bfloat16*>(d_k_src.get()), k_kv_stride,
            reinterpret_cast<const __nv_bfloat16*>(d_v.get()), k_kv_stride, d_qw.get(), d_kw.get(),
            reinterpret_cast<__nv_bfloat16*>(q_dst.get()), nullptr, nullptr, k_tokens, k_q_heads,
            k_kv_heads, k_head_dim, k_head_dim, 1e-6f, 1000000.0f, 131072, d_pos.get(), true,
            ctx.stream.get(), nullptr, &st);
    };

    run_one(d_q_e, st_e);
    ctx.sync();
    capture_and_run_once(ctx.stream.get(), [&] { run_one(d_q_g, st_g); });
    SEPPIA_TEST_CHECK(d_q_g.download() == d_q_e.download());
    SEPPIA_TEST_CHECK(kc_g.download() == kc_e.download());
    SEPPIA_TEST_CHECK(vc_g.download() == vc_e.download());
    SEPPIA_TEST_CHECK(ac_g.download() == ac_e.download());

    std::size_t free0 = 0;
    std::size_t total0 = 0;
    CUDA_CHECK(cudaMemGetInfo(&free0, &total0));
    for (int i = 0; i < 10; ++i) run_one(d_q_e, st_e);
    ctx.sync();
    std::size_t free1 = 0;
    std::size_t total1 = 0;
    CUDA_CHECK(cudaMemGetInfo(&free1, &total1));
    SEPPIA_TEST_EQ(free0, free1);
    std::printf("PASS qsa_qkv_prep_inplace_graph_0leak\n");
}

void test_interleaved_rope_qscale_warp_parity(const GpuContext& ctx, Rng& rng) {
    constexpr int k_tokens = 16;
    constexpr int k_q_heads = 8;
    constexpr int k_kv_heads = 2;
    constexpr int k_head_dim = 128;
    constexpr int k_q_stride = k_q_heads * k_head_dim + 2 * k_kv_heads * k_head_dim;
    constexpr int k_q_stride_unaligned = k_q_stride + 1;
    constexpr int k_kv_stride = k_q_stride;
    constexpr int k_kv_stride_unaligned = k_q_stride_unaligned;
    constexpr float k_q_scale = 0.25f;
    constexpr float k_eps = 1e-6f;
    constexpr float k_theta = 10000.0f;

    const auto qkv_aligned = to_bf16(randn_bf16(rng, k_tokens * k_q_stride, 0.6));
    std::vector<uint16_t> qkv_unaligned(static_cast<std::size_t>(k_tokens) * k_q_stride_unaligned,
                                        0);
    for (int t = 0; t < k_tokens; ++t) {
        std::copy_n(qkv_aligned.data() + static_cast<std::size_t>(t) * k_q_stride, k_q_stride,
                    qkv_unaligned.data() + static_cast<std::size_t>(t) * k_q_stride_unaligned);
    }

    DeviceArray<uint16_t> d_in_warp(qkv_aligned);
    DeviceArray<uint16_t> d_in_gen(qkv_unaligned);
    DeviceArray<uint16_t> d_q_warp(k_tokens * k_q_heads * k_head_dim);
    DeviceArray<uint16_t> d_q_gen(k_tokens * k_q_heads * k_head_dim);
    DeviceArray<uint8_t> d_k_warp(k_tokens * k_kv_heads * k_head_dim);
    DeviceArray<uint8_t> d_v_warp(k_tokens * k_kv_heads * k_head_dim);
    DeviceArray<float2> d_aux_warp(k_tokens * k_kv_heads);
    DeviceArray<uint8_t> d_k_gen(k_tokens * k_kv_heads * k_head_dim);
    DeviceArray<uint8_t> d_v_gen(k_tokens * k_kv_heads * k_head_dim);
    DeviceArray<float2> d_aux_gen(k_tokens * k_kv_heads);

    for (bool apply_rope : {false, true}) {
        const hops::QsaDirectKvStore st_warp{
            .k_cache = d_k_warp.get(),
            .v_cache = d_v_warp.get(),
            .aux_cache = d_aux_warp.get(),
            .kv_fmt = kv::Format::fp8,
            .kv_pos0 = 0,
        };
        const hops::QsaDirectKvStore st_gen{
            .k_cache = d_k_gen.get(),
            .v_cache = d_v_gen.get(),
            .aux_cache = d_aux_gen.get(),
            .kv_fmt = kv::Format::fp8,
            .kv_pos0 = 0,
        };
        const int k_off = k_q_heads * k_head_dim;
        const int v_off = k_off + k_kv_heads * k_head_dim;
        hops::qsa_qkv_prep_bf16(
            reinterpret_cast<const __nv_bfloat16*>(d_in_warp.get()), k_q_stride,
            reinterpret_cast<const __nv_bfloat16*>(d_in_warp.get() + k_off), k_kv_stride,
            reinterpret_cast<const __nv_bfloat16*>(d_in_warp.get() + v_off), k_kv_stride, nullptr,
            nullptr, reinterpret_cast<__nv_bfloat16*>(d_q_warp.get()), nullptr, nullptr, k_tokens,
            k_q_heads, k_kv_heads, k_head_dim, k_head_dim, k_eps, k_theta, 4096, nullptr,
            apply_rope, ctx.stream.get(), nullptr, &st_warp, k_q_scale,
            seppia::RopeKind::interleaved, k_head_dim);
        hops::qsa_qkv_prep_bf16(
            reinterpret_cast<const __nv_bfloat16*>(d_in_gen.get()), k_q_stride_unaligned,
            reinterpret_cast<const __nv_bfloat16*>(d_in_gen.get() + k_off), k_kv_stride_unaligned,
            reinterpret_cast<const __nv_bfloat16*>(d_in_gen.get() + v_off), k_kv_stride_unaligned,
            nullptr, nullptr, reinterpret_cast<__nv_bfloat16*>(d_q_gen.get()), nullptr, nullptr,
            k_tokens, k_q_heads, k_kv_heads, k_head_dim, k_head_dim, k_eps, k_theta, 4096, nullptr,
            apply_rope, ctx.stream.get(), nullptr, &st_gen, k_q_scale,
            seppia::RopeKind::interleaved, k_head_dim);
        ctx.sync();
        SEPPIA_TEST_CHECK((OracleCheck{"qsa_warp_interleaved_q", 1e-3, 1e-3, 1.0})(
            bf16_download(d_q_warp), to_f64(bf16_download(d_q_gen))));
        SEPPIA_TEST_CHECK(d_k_warp.download() == d_k_gen.download());
        SEPPIA_TEST_CHECK(d_v_warp.download() == d_v_gen.download());
    }
    std::printf("PASS qsa_qkv_prep_interleaved_qscale_warp_parity\n");
}

void test_negative_block_table_sentinel(const GpuContext& ctx, Rng& rng) {
    constexpr int k_tokens = 32;
    constexpr int k_q_heads = 4;
    constexpr int k_kv_heads = 2;
    constexpr int k_head_dim = 128;
    constexpr int k_q_stride = k_q_heads * k_head_dim + 2 * k_kv_heads * k_head_dim;
    constexpr int k_q_stride_unaligned = k_q_stride + 1;
    constexpr int k_max_pages = 3;
    const auto qkv_aligned = to_bf16(randn_bf16(rng, k_tokens * k_q_stride, 0.5));
    std::vector<uint16_t> qkv_unaligned(static_cast<std::size_t>(k_tokens) * k_q_stride_unaligned,
                                        0);
    for (int t = 0; t < k_tokens; ++t) {
        std::copy_n(qkv_aligned.data() + static_cast<std::size_t>(t) * k_q_stride, k_q_stride,
                    qkv_unaligned.data() + static_cast<std::size_t>(t) * k_q_stride_unaligned);
    }
    DeviceArray<uint16_t> d_in_warp(qkv_aligned);
    DeviceArray<uint16_t> d_in_gen(qkv_unaligned);
    DeviceArray<uint16_t> d_q(k_tokens * k_q_heads * k_head_dim);
    std::vector<int32_t> h_bt{0, -1, -1};
    DeviceArray<int32_t> d_bt(h_bt);
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{8});

    const std::size_t k_pb =
        attn::gqa_k_bytes(kv::Format::fp8, attn::k_kv_page_tokens, k_kv_heads, k_head_dim);
    const std::size_t v_pb =
        attn::gqa_v_bytes(kv::Format::fp8, attn::k_kv_page_tokens, k_kv_heads, k_head_dim);
    const std::size_t a_pb =
        attn::gqa_aux_bytes(kv::Format::fp8, attn::k_kv_page_tokens, k_kv_heads, k_head_dim);
    DeviceArray<uint8_t> kc(k_pb), vc(v_pb), ac(a_pb);
    kc.zero(ctx.stream.get());
    vc.zero(ctx.stream.get());
    ac.zero(ctx.stream.get());

    const hops::QsaDirectKvStore st{
        .k_cache = kc.get(),
        .v_cache = vc.get(),
        .aux_cache = ac.get(),
        .kv_fmt = kv::Format::fp8,
        .kv_pos0 = 8,
        .kv_pos_dev = d_pos.get(),
        .block_tables = d_bt.get(),
        .max_pages_per_slot = k_max_pages,
        .k_page_stride_bytes = static_cast<int64_t>(k_pb),
        .v_page_stride_bytes = static_cast<int64_t>(v_pb),
        .aux_page_stride_bytes = static_cast<int64_t>(a_pb),
    };
    const int k_off = k_q_heads * k_head_dim;
    const int v_off = k_off + k_kv_heads * k_head_dim;
    hops::qsa_qkv_prep_bf16(
        reinterpret_cast<const __nv_bfloat16*>(d_in_warp.get()), k_q_stride,
        reinterpret_cast<const __nv_bfloat16*>(d_in_warp.get() + k_off), k_q_stride,
        reinterpret_cast<const __nv_bfloat16*>(d_in_warp.get() + v_off), k_q_stride, nullptr,
        nullptr, reinterpret_cast<__nv_bfloat16*>(d_q.get()), nullptr, nullptr, k_tokens,
        k_q_heads, k_kv_heads, k_head_dim, k_head_dim, 1e-6f, 500000.0f, 8, d_pos.get(), true,
        ctx.stream.get(), nullptr, &st, 1.0f, seppia::RopeKind::neox, k_head_dim);
    hops::qsa_qkv_prep_bf16(
        reinterpret_cast<const __nv_bfloat16*>(d_in_gen.get()), k_q_stride_unaligned,
        reinterpret_cast<const __nv_bfloat16*>(d_in_gen.get() + k_off), k_q_stride_unaligned,
        reinterpret_cast<const __nv_bfloat16*>(d_in_gen.get() + v_off), k_q_stride_unaligned,
        nullptr, nullptr, reinterpret_cast<__nv_bfloat16*>(d_q.get()), nullptr, nullptr, k_tokens,
        k_q_heads, k_kv_heads, k_head_dim, k_head_dim, 1e-6f, 500000.0f, 8, d_pos.get(), true,
        ctx.stream.get(), nullptr, &st, 1.0f, seppia::RopeKind::neox, k_head_dim);
    ctx.sync();
    std::printf("PASS qsa_qkv_prep_negative_block_table_sentinel\n");
}

void test_qsa_qkv_prep_solo_vs_slots_bit_exact(const GpuContext& ctx, Rng& rng) {
    constexpr int k_head_dim = 256;
    constexpr int k_rot_dim = 64;
    constexpr int k_q_heads = 16;
    constexpr int k_kv_heads = 2;
    constexpr int k_pos = 47;
    constexpr int k_max_pages = 8;
    constexpr float k_eps = 1e-6f;
    constexpr float k_theta = 1000000.0f;

    const int qg_stride = k_q_heads * 2 * k_head_dim;
    const int kv_stride = k_kv_heads * k_head_dim;
    const auto h_qg = to_bf16(randn_bf16(rng, sz(qg_stride), 0.7));
    const auto h_k = to_bf16(randn_bf16(rng, sz(kv_stride), 0.7));
    const auto h_v = to_bf16(randn_bf16(rng, sz(kv_stride), 0.7));
    const auto h_qw = rand_uniform_vec(rng, k_head_dim, 0.5, 1.5);
    const auto h_kw = rand_uniform_vec(rng, k_head_dim, 0.5, 1.5);

    std::vector<uint16_t> qg_b(sz(4, qg_stride), 0u);
    std::vector<uint16_t> k_b(sz(4, kv_stride), 0u);
    std::vector<uint16_t> v_b(sz(4, kv_stride), 0u);
    for (int r = 0; r < 2; ++r) {
        std::copy(h_qg.begin(), h_qg.end(), qg_b.begin() + r * qg_stride);
        std::copy(h_k.begin(), h_k.end(), k_b.begin() + r * kv_stride);
        std::copy(h_v.begin(), h_v.end(), v_b.begin() + r * kv_stride);
    }

    DeviceArray<uint16_t> d_qg_s(h_qg), d_k_s(h_k), d_v_s(h_v);
    DeviceArray<uint16_t> d_qg_b(qg_b), d_k_b(k_b), d_v_b(v_b);
    DeviceArray<float> d_qw(h_qw), d_kw(h_kw);
    DeviceArray<uint16_t> d_q_s(sz(k_q_heads, k_head_dim));
    DeviceArray<uint16_t> d_q_b(sz(4, k_q_heads, k_head_dim));
    d_q_b.zero(ctx.stream.get());

    const std::size_t k_pb =
        attn::gqa_k_bytes(kv::Format::fp8, attn::k_kv_page_tokens, k_kv_heads, k_head_dim);
    const std::size_t v_pb =
        attn::gqa_v_bytes(kv::Format::fp8, attn::k_kv_page_tokens, k_kv_heads, k_head_dim);
    const std::size_t a_pb =
        attn::gqa_aux_bytes(kv::Format::fp8, attn::k_kv_page_tokens, k_kv_heads, k_head_dim);
    DeviceArray<uint8_t> kc_s(k_pb * 4), vc_s(v_pb * 4), ac_s(a_pb * 4);
    DeviceArray<uint8_t> kc_b(k_pb * 4), vc_b(v_pb * 4), ac_b(a_pb * 4);
    kc_s.zero(ctx.stream.get());
    vc_s.zero(ctx.stream.get());
    ac_s.zero(ctx.stream.get());
    kc_b.zero(ctx.stream.get());
    vc_b.zero(ctx.stream.get());
    ac_b.zero(ctx.stream.get());

    std::vector<int32_t> bt(sz(2, k_max_pages), -1);
    for (int p = 0; p < 4; ++p) {
        bt[sz(p)] = p;
        bt[sz(k_max_pages + p)] = p;
    }
    DeviceArray<int32_t> d_bt(bt);
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{k_pos, k_pos});

    const hops::QsaDirectKvStore st_s{
        .k_cache = kc_s.get(), .v_cache = vc_s.get(), .aux_cache = ac_s.get(),
        .kv_fmt = kv::Format::fp8, .kv_pos0 = 0, .kv_pos_dev = d_pos.get(),
        .block_tables = d_bt.get(), .max_pages_per_slot = k_max_pages,
        .k_page_stride_bytes = static_cast<int64_t>(k_pb),
        .v_page_stride_bytes = static_cast<int64_t>(v_pb),
        .aux_page_stride_bytes = static_cast<int64_t>(a_pb),
    };
    hops::qsa_qkv_prep_bf16(
        reinterpret_cast<const __nv_bfloat16*>(d_qg_s.get()), qg_stride,
        reinterpret_cast<const __nv_bfloat16*>(d_k_s.get()), kv_stride,
        reinterpret_cast<const __nv_bfloat16*>(d_v_s.get()), kv_stride, d_qw.get(), d_kw.get(),
        reinterpret_cast<__nv_bfloat16*>(d_q_s.get()), nullptr, nullptr, 1, k_q_heads, k_kv_heads,
        k_head_dim, k_rot_dim, k_eps, k_theta, 0, d_pos.get() + 1, true, ctx.stream.get(), nullptr,
        &st_s);

    std::vector<kernels::SlotInput> slots(4);
    for (int i = 0; i < 4; ++i) {
        slots[sz(i)].slot_id = (i < 2) ? i : -1;
        slots[sz(i)].seq_tokens = k_pos;
        slots[sz(i)].offset_rows = i;
        slots[sz(i)].draft_tokens = 0;
        slots[sz(i)].new_logical_page = -1;
        slots[sz(i)].new_page_id = -1;
    }
    DeviceArray<kernels::SlotInput> d_slots(slots);
    const hops::QsaDirectKvStore st_b{
        .k_cache = kc_b.get(), .v_cache = vc_b.get(), .aux_cache = ac_b.get(),
        .kv_fmt = kv::Format::fp8, .block_tables = d_bt.get(), .max_pages_per_slot = k_max_pages,
        .k_page_stride_bytes = static_cast<int64_t>(k_pb),
        .v_page_stride_bytes = static_cast<int64_t>(v_pb),
        .aux_page_stride_bytes = static_cast<int64_t>(a_pb),
    };
    hops::qsa_qkv_prep_slots_bf16(
        reinterpret_cast<const __nv_bfloat16*>(d_qg_b.get()), qg_stride,
        reinterpret_cast<const __nv_bfloat16*>(d_k_b.get()), kv_stride,
        reinterpret_cast<const __nv_bfloat16*>(d_v_b.get()), kv_stride, d_qw.get(), d_kw.get(),
        reinterpret_cast<__nv_bfloat16*>(d_q_b.get()), nullptr, nullptr, d_slots.get(), 4, 4,
        k_q_heads, k_kv_heads, k_head_dim, k_rot_dim, k_eps, k_theta, true, ctx.stream.get(),
        &st_b);
    ctx.sync();

    const auto h_qs = d_q_s.download();
    const auto h_qb = d_q_b.download();
    SEPPIA_TEST_EQ(
        std::memcmp(h_qs.data(), h_qb.data(), h_qs.size() * sizeof(uint16_t)), 0);
    SEPPIA_TEST_EQ(
        std::memcmp(h_qs.data(), h_qb.data() + h_qs.size(), h_qs.size() * sizeof(uint16_t)), 0);
    SEPPIA_TEST_CHECK(kc_s.download() == kc_b.download());
    SEPPIA_TEST_CHECK(vc_s.download() == vc_b.download());
    SEPPIA_TEST_CHECK(ac_s.download() == ac_b.download());
    std::printf("PASS qsa_qkv_prep_solo_vs_slots_bit_exact\n");
}

void test_compact_rows_u16_bounds_and_parity(const GpuContext& ctx) {
    const std::array<int, 3> widths = {1025, 16384, 33280};
    const std::array<int, 5> counts = {1, 2, 5, 8, 16};
    for (int row_elems : widths) {
        for (int n : counts) {
            constexpr int k_rows = 16;
            std::vector<uint16_t> h_init(sz(k_rows, row_elems));
            for (int r = 0; r < k_rows; ++r) {
                for (int c = 0; c < row_elems; ++c) {
                    h_init[sz(r) * sz(row_elems) + sz(c)] =
                        static_cast<uint16_t>(((r + 1) * 131 + c) & 0xFFFF);
                }
            }

            kernels::TreeCommit tc{};
            tc.count = n;
            tc.path[0] = 0;
            for (int i = 1; i < n; ++i) {
                tc.path[i] = static_cast<int8_t>(std::min(k_rows - 1, i + (i & 1)));
            }
            for (int i = n; i < 16; ++i) tc.path[i] = 15;

            std::vector<uint16_t> expected = h_init;
            for (int i = 1; i < n; ++i) {
                const int src = static_cast<int>(tc.path[i]);
                if (src != i) {
                    std::copy_n(expected.data() + sz(src) * sz(row_elems), sz(row_elems),
                                expected.data() + sz(i) * sz(row_elems));
                }
            }

            DeviceArray<uint16_t> d_buf(h_init);
            DeviceArray<kernels::TreeCommit> d_tc(std::vector<kernels::TreeCommit>{tc});
            seppia::kernels::control::compact_rows_u16(d_buf.get(), row_elems, d_tc.get(),
                                                       ctx.stream.get());
            ctx.sync();
            SEPPIA_TEST_CHECK(d_buf.download() == expected);

            DeviceArray<uint16_t> d_b0(h_init);
            DeviceArray<uint16_t> d_b1(h_init);
            std::vector<uint16_t*> h_ptrs = {d_b0.get(), nullptr, d_b1.get()};
            DeviceArray<uint16_t*> d_ptrs(h_ptrs);
            seppia::kernels::control::compact_batch_rows_u16(d_ptrs.get(), 3, row_elems, d_tc.get(),
                                                             ctx.stream.get());
            ctx.sync();
            SEPPIA_TEST_CHECK(d_b0.download() == expected);
            SEPPIA_TEST_CHECK(d_b1.download() == expected);
        }
    }
    std::printf("PASS compact_rows_u16_bounds_and_parity\n");
}

}  // namespace

int main(int argc, char** argv) {
    bool fast_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--fast") == 0) fast_mode = true;
    }
    if (!require_gpu()) return 77;
    return seppia::test::run("models_hybrid_qkv_prep", [&] {
        const GpuContext ctx;
        Rng rng(20261220ULL);
        test_zero_tokens_noop(ctx);
        test_qsa_qkv_prep_matrix(ctx, rng, fast_mode);
        test_inplace_graph_and_vram_leak(ctx, rng);
        test_interleaved_rope_qscale_warp_parity(ctx, rng);
        test_negative_block_table_sentinel(ctx, rng);
        test_qsa_qkv_prep_solo_vs_slots_bit_exact(ctx, rng);
        test_compact_rows_u16_bounds_and_parity(ctx);
    });
}
