#include "core/convert.h"
#include "core/memory.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "kernels/dense/dense.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "kernels/norm/norm.h"
#include "l0_common.h"
#include "l0_q8.h"
#include "models/nemochonk/kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace knc = seppia::models::nemochonk::kernels_nc;

template <class T>
cuda::DeviceBuffer upload(const std::vector<T>& v) {
    cuda::DeviceBuffer buf(v.size() * sizeof(T));
    if (!v.empty()) CUDA_CHECK(cudaMemcpy(buf.data(), v.data(), buf.bytes(), cudaMemcpyHostToDevice));
    return buf;
}

template <class T>
std::vector<T> download(const cuda::DeviceBuffer& buf, std::size_t count) {
    std::vector<T> out(count);
    if (count > 0) CUDA_CHECK(cudaMemcpy(out.data(), buf.data(), count * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
}

std::vector<uint16_t> to_bf16_vec(const std::vector<float>& src) {
    std::vector<uint16_t> out(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) out[i] = seppia::f32_to_bf16(src[i]);
    return out;
}

std::vector<float> from_bf16_vec(const std::vector<uint16_t>& src) {
    std::vector<float> out(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) out[i] = seppia::bf16_to_f32(src[i]);
    return out;
}

float softplus_f(float x) noexcept {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

float sigmoid_f(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }

void test_wide_residual_kernels(bool fast_mode, Stream stream) {
    Rng rng(101);
    const std::vector<int> dims = fast_mode ? std::vector<int>{256, 6656}
                                            : std::vector<int>{256, 3072, 6656};
    for (int dim : dims) {
        const int tokens = 3;
        std::vector<float> emb_f(static_cast<std::size_t>(tokens) * dim);
        std::vector<float> upd_f(static_cast<std::size_t>(tokens) * dim);
        std::vector<float> ext_f(static_cast<std::size_t>(tokens) * dim);
        std::vector<float> norm_w(static_cast<std::size_t>(dim));
        std::vector<float> steer_f(static_cast<std::size_t>(dim));
        for (float& v : emb_f) v = static_cast<float>(0.5 * rng.normal());
        for (float& v : upd_f) v = static_cast<float>(0.2 * rng.normal());
        for (float& v : ext_f) v = static_cast<float>(0.2 * rng.normal());
        for (float& v : norm_w) v = 0.8f + static_cast<float>(0.2 * rng.normal());
        for (float& v : steer_f) v = static_cast<float>(0.1 * rng.normal());

        const auto emb_b = to_bf16_vec(emb_f);
        const auto upd_b = to_bf16_vec(upd_f);
        const auto ext_b = to_bf16_vec(ext_f);
        const std::array<float, 3> read_w{0.4f, 0.35f, 0.25f};
        const std::array<float, 3> mix_w{0.92f, 0.95f, 0.98f};
        const std::array<float, 3> write_w{0.7f, 1.1f, 0.5f};

        auto d_emb = upload(emb_b);
        auto d_upd = upload(upd_b);
        auto d_ext = upload(ext_b);
        auto d_nw = upload(norm_w);
        auto d_st = upload(steer_f);
        auto d_rw = upload(std::vector<float>(read_w.begin(), read_w.end()));
        auto d_mw = upload(std::vector<float>(mix_w.begin(), mix_w.end()));
        auto d_ww = upload(std::vector<float>(write_w.begin(), write_w.end()));
        cuda::DeviceBuffer d_streams(static_cast<std::size_t>(tokens) * 3u * dim * sizeof(float));
        cuda::DeviceBuffer d_out(static_cast<std::size_t>(tokens) * dim * sizeof(uint16_t));

        knc::wide_res_init(d_emb.data(), static_cast<float*>(d_streams.data()), tokens, dim,
                           stream);
        knc::wide_res_write_mix(static_cast<float*>(d_streams.data()),
                                static_cast<const float*>(d_mw.data()),
                                static_cast<const float*>(d_ww.data()), d_upd.data(), d_ext.data(),
                                tokens, dim, stream, static_cast<const float*>(d_st.data()));
        knc::wide_res_read_norm(static_cast<const float*>(d_streams.data()),
                                static_cast<const float*>(d_rw.data()),
                                static_cast<const float*>(d_nw.data()), d_out.data(), tokens, dim,
                                1e-5f, stream);
        CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));

        const auto got_streams =
            download<float>(d_streams, static_cast<std::size_t>(tokens) * 3u * dim);
        const auto got_out =
            from_bf16_vec(download<uint16_t>(d_out, static_cast<std::size_t>(tokens) * dim));

        const auto emb_q = from_bf16_vec(emb_b);
        const auto upd_q = from_bf16_vec(upd_b);
        const auto ext_q = from_bf16_vec(ext_b);

        for (int t = 0; t < tokens; ++t) {
            std::vector<double> agg(static_cast<std::size_t>(dim), 0.0);
            double ss = 0.0;
            for (int c = 0; c < dim; ++c) {
                const std::size_t idx = static_cast<std::size_t>(t) * dim + c;
                const double u = static_cast<double>(upd_q[idx]) + static_cast<double>(ext_q[idx]) +
                                 static_cast<double>(steer_f[static_cast<std::size_t>(c)]);
                double a = 0.0;
                for (int s = 0; s < 3; ++s) {
                    const double st_val =
                        mix_w[static_cast<std::size_t>(s)] * emb_q[idx] +
                        write_w[static_cast<std::size_t>(s)] * u;
                    const std::size_t soff =
                        (static_cast<std::size_t>(t) * 3u + static_cast<std::size_t>(s)) * dim + c;
                    SEPPIA_TEST_NEAR(got_streams[soff], static_cast<float>(st_val), 1e-4f);
                    a += read_w[static_cast<std::size_t>(s)] * st_val;
                }
                agg[static_cast<std::size_t>(c)] = a;
                ss += a * a;
            }
            const double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(dim) + 1e-5);
            for (int c = 0; c < dim; ++c) {
                const float ref = static_cast<float>(
                    agg[static_cast<std::size_t>(c)] * inv_rms *
                    norm_w[static_cast<std::size_t>(c)]);
                SEPPIA_TEST_NEAR(got_out[static_cast<std::size_t>(t) * dim + c], ref, 3e-2f);
            }
        }
    }
}

void test_gdp_decode_prefill_and_commit(bool fast_mode, Stream stream) {
    Rng rng(202);
    const knc::GdpShape sh{
        .heads = fast_mode ? 2 : 4,
        .qk_dim = 128,
        .v_dim = 64,
        .num_updates = 3,
        .conv_k = 4,
        .rms_eps = 1e-5f,
        .decay_min = 0.0f,
    };
    const int tokens = fast_mode ? 41 : 73;
    const int ch = sh.channels();
    const int out_dim = sh.out_dim();

    std::vector<float> qkv_f(static_cast<std::size_t>(tokens) * ch);
    std::vector<float> a_f(static_cast<std::size_t>(tokens) * sh.heads);
    std::vector<float> b_f(static_cast<std::size_t>(tokens) * sh.num_updates * sh.heads);
    std::vector<float> neg_exp_a(static_cast<std::size_t>(sh.heads));
    std::vector<float> dt_bias(static_cast<std::size_t>(sh.heads));
    std::vector<float> init_state(static_cast<std::size_t>(sh.heads) * sh.v_dim * sh.qk_dim);

    for (float& v : qkv_f) v = static_cast<float>(0.3 * rng.normal());
    for (float& v : a_f) v = static_cast<float>(0.5 * rng.normal());
    for (float& v : b_f) v = static_cast<float>(0.5 * rng.normal());
    for (float& v : neg_exp_a) v = -0.3f - std::fabs(static_cast<float>(0.2 * rng.normal()));
    for (float& v : dt_bias) v = static_cast<float>(0.2 * rng.normal());
    for (float& v : init_state) v = static_cast<float>(0.1 * rng.normal());

    const auto qkv_b = to_bf16_vec(qkv_f);
    const auto a_b = to_bf16_vec(a_f);
    const auto b_b = to_bf16_vec(b_f);

    auto d_qkv = upload(qkv_b);
    auto d_a = upload(a_b);
    auto d_b = upload(b_b);
    auto d_neg_a = upload(neg_exp_a);
    auto d_dt = upload(dt_bias);

    auto d_st_dec = upload(init_state);
    auto d_st_wy = upload(init_state);
    cuda::DeviceBuffer d_out_dec(static_cast<std::size_t>(tokens) * out_dim * sizeof(uint16_t));
    cuda::DeviceBuffer d_out_wy(static_cast<std::size_t>(tokens) * out_dim * sizeof(uint16_t));

    const std::size_t wy_ws_b =
        knc::gdp_prefill_wy_scratch_bytes(std::min(tokens, knc::k_wy_strip_tokens), sh);
    cuda::DeviceBuffer d_wy_ws(std::max<std::size_t>(wy_ws_b, 256u));

    knc::gdp_decode(d_qkv.data(), d_a.data(), d_b.data(),
                    static_cast<const float*>(d_neg_a.data()),
                    static_cast<const float*>(d_dt.data()), static_cast<float*>(d_st_dec.data()),
                    d_out_dec.data(), tokens, sh, true, nullptr, stream);
    knc::gdp_prefill_wy(d_qkv.data(), d_a.data(), d_b.data(),
                        static_cast<const float*>(d_neg_a.data()),
                        static_cast<const float*>(d_dt.data()), static_cast<float*>(d_st_wy.data()),
                        d_out_wy.data(), tokens, sh, d_wy_ws.data(), d_wy_ws.bytes(), stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));

    const auto out_dec =
        from_bf16_vec(download<uint16_t>(d_out_dec, static_cast<std::size_t>(tokens) * out_dim));
    const auto out_wy =
        from_bf16_vec(download<uint16_t>(d_out_wy, static_cast<std::size_t>(tokens) * out_dim));
    const auto st_dec = download<float>(d_st_dec, init_state.size());
    const auto st_wy = download<float>(d_st_wy, init_state.size());

    double max_o_diff = 0.0;
    for (std::size_t i = 0; i < out_dec.size(); ++i) {
        max_o_diff = std::max(max_o_diff, static_cast<double>(std::fabs(out_dec[i] - out_wy[i])));
    }
    double max_s_diff = 0.0;
    for (std::size_t i = 0; i < st_dec.size(); ++i) {
        max_s_diff = std::max(max_s_diff, static_cast<double>(std::fabs(st_dec[i] - st_wy[i])));
    }
    SEPPIA_TEST_CHECK(max_o_diff < 5e-2);
    SEPPIA_TEST_CHECK(max_s_diff < 2e-2);

    const int accept_n = 3;
    auto d_st_ref = upload(init_state);
    auto d_st_def = upload(init_state);
    knc::gdp_decode(d_qkv.data(), d_a.data(), d_b.data(),
                    static_cast<const float*>(d_neg_a.data()),
                    static_cast<const float*>(d_dt.data()), static_cast<float*>(d_st_ref.data()),
                    d_out_dec.data(), accept_n, sh, true, nullptr, stream);
    knc::gdp_decode(d_qkv.data(), d_a.data(), d_b.data(),
                    static_cast<const float*>(d_neg_a.data()),
                    static_cast<const float*>(d_dt.data()), static_cast<float*>(d_st_def.data()),
                    d_out_wy.data(), 5, sh, false, nullptr, stream);
    kernels::TreeCommit tc{};
    tc.count = accept_n;
    for (int i = 0; i < accept_n; ++i) tc.path[i] = static_cast<int16_t>(i);
    auto d_tc = upload(std::vector<kernels::TreeCommit>{tc});
    knc::GdpCommitLayerArgs desc{
        .a_stash = d_a.data(),
        .b_stash = d_b.data(),
        .conv_in_stash = d_qkv.data(),
        .conv_w = nullptr,
        .neg_exp_a = static_cast<const float*>(d_neg_a.data()),
        .dt_bias = static_cast<const float*>(d_dt.data()),
        .conv_state = nullptr,
        .rec_state = static_cast<float*>(d_st_def.data()),
        .a_stride = sh.heads,
        .b_stride = sh.num_updates * sh.heads,
    };
    auto d_desc = upload(std::vector<knc::GdpCommitLayerArgs>{desc});
    knc::gdp_commit_all_layers(static_cast<const knc::GdpCommitLayerArgs*>(d_desc.data()), 1,
                               static_cast<const kernels::TreeCommit*>(d_tc.data()), sh, stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    const auto st_ref = download<float>(d_st_ref, init_state.size());
    const auto st_def = download<float>(d_st_def, init_state.size());
    for (std::size_t i = 0; i < st_ref.size(); ++i) {
        SEPPIA_TEST_NEAR(st_def[i], st_ref[i], 1e-4f);
    }

    const int conv_slots = sh.conv_k - 1;
    std::vector<float> conv_w(static_cast<std::size_t>(ch) * sh.conv_k);
    std::vector<float> init_conv(static_cast<std::size_t>(conv_slots) * ch);
    for (float& v : conv_w) v = static_cast<float>(0.25 * rng.normal());
    for (float& v : init_conv) v = static_cast<float>(0.3 * rng.normal());
    auto d_cw = upload(conv_w);
    auto d_conv_ref = upload(init_conv);
    auto d_conv_def = upload(init_conv);
    auto d_st_conv_ref = upload(init_state);
    auto d_st_conv_def = upload(init_state);
    cuda::DeviceBuffer d_qkv_conv(static_cast<std::size_t>(accept_n) * ch * sizeof(uint16_t));
    kernels::gdn::conv1d_silu(static_cast<const __nv_bfloat16*>(d_qkv.data()),
                              static_cast<const float*>(d_cw.data()),
                              static_cast<const float*>(d_conv_ref.data()),
                              static_cast<float*>(d_conv_ref.data()),
                              static_cast<__nv_bfloat16*>(d_qkv_conv.data()), accept_n, ch,
                              sh.conv_k, static_cast<cudaStream_t>(stream));
    knc::gdp_decode(d_qkv_conv.data(), d_a.data(), d_b.data(),
                    static_cast<const float*>(d_neg_a.data()),
                    static_cast<const float*>(d_dt.data()),
                    static_cast<float*>(d_st_conv_ref.data()), d_out_wy.data(), accept_n, sh, true,
                    nullptr, stream);
    knc::GdpCommitLayerArgs desc_conv{
        .a_stash = d_a.data(),
        .b_stash = d_b.data(),
        .conv_in_stash = d_qkv.data(),
        .conv_w = static_cast<const float*>(d_cw.data()),
        .neg_exp_a = static_cast<const float*>(d_neg_a.data()),
        .dt_bias = static_cast<const float*>(d_dt.data()),
        .conv_state = static_cast<float*>(d_conv_def.data()),
        .rec_state = static_cast<float*>(d_st_conv_def.data()),
        .a_stride = sh.heads,
        .b_stride = sh.num_updates * sh.heads,
    };
    auto d_desc_conv = upload(std::vector<knc::GdpCommitLayerArgs>{desc_conv});
    knc::gdp_commit_all_layers(static_cast<const knc::GdpCommitLayerArgs*>(d_desc_conv.data()), 1,
                               static_cast<const kernels::TreeCommit*>(d_tc.data()), sh, stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    const auto st_conv_ref = download<float>(d_st_conv_ref, init_state.size());
    const auto st_conv_def = download<float>(d_st_conv_def, init_state.size());
    const auto conv_ref = download<float>(d_conv_ref, init_conv.size());
    const auto conv_def = download<float>(d_conv_def, init_conv.size());
    for (std::size_t i = 0; i < st_conv_ref.size(); ++i) {
        SEPPIA_TEST_NEAR(st_conv_def[i], st_conv_ref[i], 2e-3f);
    }
    for (std::size_t i = 0; i < conv_ref.size(); ++i) {
        SEPPIA_TEST_NEAR(conv_def[i], conv_ref[i], 1e-4f);
    }

    std::vector<float> z_f(static_cast<std::size_t>(tokens) * out_dim);
    std::vector<float> nw_f(static_cast<std::size_t>(out_dim));
    for (float& v : z_f) v = static_cast<float>(0.5 * rng.normal());
    for (float& v : nw_f) v = 0.9f + static_cast<float>(0.1 * rng.normal());
    const auto z_b = to_bf16_vec(z_f);
    auto d_z = upload(z_b);
    auto d_nw = upload(nw_f);
    cuda::DeviceBuffer d_gated(static_cast<std::size_t>(tokens) * out_dim * sizeof(uint16_t));
    knc::gdp_mamba2_norm_gate(d_out_dec.data(), d_z.data(), static_cast<const float*>(d_nw.data()),
                              d_gated.data(), tokens, sh.heads, sh.v_dim, 1e-5f, stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    const auto got_g =
        from_bf16_vec(download<uint16_t>(d_gated, static_cast<std::size_t>(tokens) * out_dim));
    const auto z_q = from_bf16_vec(z_b);
    for (int t = 0; t < tokens; ++t) {
        for (int h = 0; h < sh.heads; ++h) {
            const std::size_t hbase = (static_cast<std::size_t>(t) * sh.heads + h) * sh.v_dim;
            const std::size_t wbase = static_cast<std::size_t>(h) * sh.v_dim;
            double ss = 0.0;
            for (int c = 0; c < sh.v_dim; ++c) {
                const float zv = z_q[hbase + c];
                const double g = out_dec[hbase + c] *
                                 (static_cast<double>(zv) * sigmoid_f(zv));
                ss += g * g;
            }
            const double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(sh.v_dim) + 1e-5);
            for (int c = 0; c < sh.v_dim; ++c) {
                const std::size_t idx = hbase + c;
                const float zv = z_q[idx];
                const double g = out_dec[idx] * (static_cast<double>(zv) * sigmoid_f(zv));
                const float ref = static_cast<float>(g * inv_rms * nw_f[wbase + c]);
                SEPPIA_TEST_NEAR(got_g[idx], ref, 3e-2f);
            }
        }
    }

    (void)softplus_f(0.0f);
}

void test_aux_kernels(Stream stream) {
    const int rows = 3;
    const int dim = 16;
    std::vector<uint16_t> a(static_cast<std::size_t>(rows) * dim);
    std::vector<uint16_t> b(static_cast<std::size_t>(rows) * dim);
    for (std::size_t i = 0; i < a.size(); ++i) {
        a[i] = seppia::f32_to_bf16(static_cast<float>(i));
        b[i] = seppia::f32_to_bf16(static_cast<float>(100 + i));
    }
    auto d_a = upload(a);
    auto d_b = upload(b);
    cuda::DeviceBuffer d_cat(static_cast<std::size_t>(rows) * 2u * dim * sizeof(uint16_t));
    knc::concat_bf16_rows(d_a.data(), d_b.data(), d_cat.data(), rows, dim, stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    const auto got_cat = download<uint16_t>(d_cat, static_cast<std::size_t>(rows) * 2u * dim);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < dim; ++c) {
            SEPPIA_TEST_EQ(got_cat[static_cast<std::size_t>(r) * 2u * dim + c],
                           a[static_cast<std::size_t>(r) * dim + c]);
            SEPPIA_TEST_EQ(got_cat[static_cast<std::size_t>(r) * 2u * dim + dim + c],
                           b[static_cast<std::size_t>(r) * dim + c]);
        }
    }

    std::vector<float> logits{-10.0f, -1.0f, 0.0f, 2.5f, 50.0f};
    auto d_log = upload(logits);
    kernels::head::apply_logit_softcap(static_cast<float*>(d_log.data()), logits.size(), 1.0f,
                                       30.0f, stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    const auto got_log = download<float>(d_log, logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) {
        SEPPIA_TEST_NEAR(got_log[i], 30.0f * std::tanh(logits[i] / 30.0f), 1e-5f);
    }
}

void test_nemochonk_dsa_indexer_2048(GpuContext& gpu, uint64_t seed) {
    namespace attn = seppia::kernels::attn;
    constexpr int k_qsa_d = attn::k_qsa_head_dim;
    Rng rng(seed);
    constexpr int k_n = 2560;
    constexpr int k_m = 2;
    constexpr int k_qh = 4;
    constexpr int k_budget = 2048;
    constexpr float k_eps = 1e-5f;
    const float score_scale = 1.0f / std::sqrt(512.0f);

    const auto k_raw = randn_bf16(rng, static_cast<std::size_t>(k_n) * k_qsa_d, 0.7);
    const auto k_nw = randn(rng, k_qsa_d, 0.25, 1.0);
    const auto k_nb = randn(rng, k_qsa_d, 0.25, 0.0);
    const auto q_idx = randn_bf16(rng, static_cast<std::size_t>(k_m) * k_qh * k_qsa_d, 0.6);
    const auto q_w = randn_bf16(rng, static_cast<std::size_t>(k_m) * k_qh, 0.5);

    DeviceArray<uint16_t> d_k(to_bf16(k_raw)), d_q(to_bf16(q_idx)), d_qw(to_bf16(q_w));
    DeviceArray<float> d_nw(k_nw), d_nb(k_nb);
    DeviceArray<uint8_t> d_pool(static_cast<std::size_t>(k_n) * k_qsa_d);
    DeviceArray<uint8_t> d_pool_batch(static_cast<std::size_t>(k_n) * k_qsa_d);

    attn::QsaIndexAppend app{};
    app.k_raw = d_k.get();
    app.k_norm_weight = d_nw.get();
    app.k_norm_bias = d_nb.get();
    app.norm_eps = k_eps;
    app.rotary_dim = 0;
    app.rope_theta = 10000.0f;
    app.head_dim = k_qsa_d;
    app.compress_ratio = 1;
    app.tokens = k_n;
    app.pos0 = 0;
    app.k_raw_tail = nullptr;
    app.k_pool_fp8 = d_pool.get();
    app.save_tail = false;
    attn::qsa_index_append(app, gpu.stream.get());

    attn::QsaIndexAppendBatch bapp{};
    bapp.layers = 1;
    bapp.k_raw[0] = d_k.get();
    bapp.k_norm_weight[0] = d_nw.get();
    bapp.k_norm_bias[0] = d_nb.get();
    bapp.k_raw_tail[0] = nullptr;
    bapp.k_pool_fp8[0] = d_pool_batch.get();
    bapp.norm_eps = k_eps;
    bapp.rotary_dim = 0;
    bapp.rope_theta = 10000.0f;
    bapp.head_dim = k_qsa_d;
    bapp.compress_ratio = 1;
    bapp.tokens = k_n;
    bapp.pos0 = 0;
    attn::qsa_index_append_batch(bapp, gpu.stream.get());

    const std::size_t ws_b = attn::qsa_index_select_scratch_bytes(k_m, k_n);
    DeviceArray<uint8_t> d_ws(ws_b);
    DeviceArray<int32_t> d_sel_sorted(k_m * k_budget), d_sel_unsorted(k_m * k_budget);
    DeviceArray<int32_t> d_cnt(k_m);

    auto run_sel = [&](bool sort_out, DeviceArray<int32_t>& dst) {
        attn::QsaIndexSelect sel{};
        sel.q_idx = d_q.get();
        sel.k_pool_fp8 = d_pool.get();
        sel.m = k_m;
        sel.q_heads = k_qh;
        sel.head_dim = k_qsa_d;
        sel.compress_ratio = 1;
        sel.budget_tokens = k_budget;
        sel.pos0 = k_n - k_m;
        sel.max_blocks = k_n;
        sel.scratch = d_ws.get();
        sel.scratch_bytes = ws_b;
        sel.selected_blocks = dst.get();
        sel.selected_counts = d_cnt.get();
        sel.sort_output = sort_out;
        sel.q_weights_bf16 = d_qw.get();
        sel.score_scale = score_scale;
        attn::qsa_index_select(sel, gpu.stream.get());
    };
    run_sel(true, d_sel_sorted);
    run_sel(false, d_sel_unsorted);
    gpu.sync();

    const auto got_pool = d_pool.download();
    const auto got_pool_b = d_pool_batch.download();
    SEPPIA_TEST_CHECK(got_pool == got_pool_b);

    std::vector<std::array<double, k_qsa_d>> ref_pool(k_n);
    double max_pool_diff = 0.0;
    for (int t = 0; t < k_n; ++t) {
        const std::size_t off = static_cast<std::size_t>(t) * k_qsa_d;
        double mean = 0.0;
        for (int d = 0; d < k_qsa_d; ++d) mean += k_raw[off + d];
        mean /= k_qsa_d;
        double var = 0.0;
        for (int d = 0; d < k_qsa_d; ++d) {
            const double diff = k_raw[off + d] - mean;
            var += diff * diff;
        }
        const double inv = 1.0 / std::sqrt(var / k_qsa_d + k_eps);
        for (int d = 0; d < k_qsa_d; ++d) {
            const float ln_val = static_cast<float>((k_raw[off + d] - mean) * inv * k_nw[d] + k_nb[d]);
            const float bf_val = __bfloat162float(__float2bfloat16_rn(ln_val));
            const double ev = fp8_e4m3_to_f32(f32_to_e4m3(bf_val));
            const double gv = fp8_e4m3_to_f32(got_pool[off + d]);
            max_pool_diff = std::max(max_pool_diff, std::abs(gv - ev));
            ref_pool[static_cast<std::size_t>(t)][static_cast<std::size_t>(d)] = gv;
        }
    }
    SEPPIA_TEST_CHECK(max_pool_diff < 5e-2);

    const auto got_cnt = d_cnt.download();
    const auto got_sorted = d_sel_sorted.download();
    const auto got_unsorted = d_sel_unsorted.download();
    for (int mi = 0; mi < k_m; ++mi) {
        const int n_vis = (k_n - k_m) + mi + 1;
        SEPPIA_TEST_EQ(got_cnt[mi], k_budget);
        std::vector<std::pair<double, int>> scored;
        scored.reserve(static_cast<std::size_t>(n_vis));
        for (int b = 0; b < n_vis; ++b) {
            double total = 0.0;
            for (int h = 0; h < k_qh; ++h) {
                const std::size_t q_off = (static_cast<std::size_t>(mi) * k_qh + h) * k_qsa_d;
                double dot = 0.0;
                for (int d = 0; d < k_qsa_d; ++d) {
                    dot += static_cast<double>(q_idx[q_off + d]) * ref_pool[static_cast<std::size_t>(b)][static_cast<std::size_t>(d)];
                }
                if (dot > 0.0) {
                    total += dot * static_cast<double>(q_w[static_cast<std::size_t>(mi) * k_qh + h]);
                }
            }
            scored.emplace_back(total * static_cast<double>(score_scale), b);
        }
        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        std::vector<int> ref_set(k_budget);
        for (int i = 0; i < k_budget; ++i) ref_set[static_cast<std::size_t>(i)] = scored[static_cast<std::size_t>(i)].second;
        std::sort(ref_set.begin(), ref_set.end());

        std::vector<int> got_s(got_sorted.begin() + mi * k_budget, got_sorted.begin() + (mi + 1) * k_budget);
        std::vector<int> got_u(got_unsorted.begin() + mi * k_budget, got_unsorted.begin() + (mi + 1) * k_budget);
        std::sort(got_s.begin(), got_s.end());
        std::sort(got_u.begin(), got_u.end());
        int overlap_s = 0;
        int overlap_u = 0;
        for (int idx : got_s) {
            SEPPIA_TEST_CHECK(idx >= 0 && idx < n_vis);
            if (std::binary_search(ref_set.begin(), ref_set.end(), idx)) ++overlap_s;
        }
        for (int idx : got_u) {
            SEPPIA_TEST_CHECK(idx >= 0 && idx < n_vis);
            if (std::binary_search(ref_set.begin(), ref_set.end(), idx)) ++overlap_u;
        }
        SEPPIA_TEST_CHECK(overlap_s >= k_budget - 8);
        SEPPIA_TEST_CHECK(overlap_u >= k_budget - 8);
    }
}

void test_pass2_fused_wide_res_gdp_and_q8(Stream stream) {
    Rng rng(505);
    const int dim = 256;
    const int tokens = 3;
    std::vector<float> emb_f(static_cast<std::size_t>(tokens) * dim);
    std::vector<float> upd_f(static_cast<std::size_t>(tokens) * dim);
    std::vector<float> ext_f(static_cast<std::size_t>(tokens) * dim);
    std::vector<float> norm0_w(static_cast<std::size_t>(dim));
    std::vector<float> norm1_w(static_cast<std::size_t>(dim));
    for (float& v : emb_f) v = static_cast<float>(rng.normal());
    for (float& v : upd_f) v = static_cast<float>(0.4 * rng.normal());
    for (float& v : ext_f) v = static_cast<float>(0.2 * rng.normal());
    for (float& v : norm0_w) v = 0.8f + static_cast<float>(0.2 * rng.normal());
    for (float& v : norm1_w) v = 1.1f + static_cast<float>(0.2 * rng.normal());

    const std::vector<float> mix_w{0.9f, 0.85f, 1.05f};
    const std::vector<float> write_w{0.4f, -0.25f, 0.6f};
    const std::vector<float> read0_w{0.5f, 0.3f, 0.2f};
    const std::vector<float> read1_w{0.1f, 0.7f, 0.2f};

    auto d_emb = upload(to_bf16_vec(emb_f));
    auto d_upd = upload(to_bf16_vec(upd_f));
    auto d_ext = upload(to_bf16_vec(ext_f));
    auto d_mw = upload(mix_w);
    auto d_ww = upload(write_w);
    auto d_r0 = upload(read0_w);
    auto d_r1 = upload(read1_w);
    auto d_n0 = upload(norm0_w);
    auto d_n1 = upload(norm1_w);

    const std::size_t st_bytes = static_cast<std::size_t>(tokens) * 3u * dim * sizeof(float);
    cuda::DeviceBuffer d_st_ref(st_bytes);
    cuda::DeviceBuffer d_st_fus(st_bytes);
    cuda::DeviceBuffer d_o0_ref(static_cast<std::size_t>(tokens) * dim * sizeof(uint16_t));
    cuda::DeviceBuffer d_o1_ref(static_cast<std::size_t>(tokens) * dim * sizeof(uint16_t));
    cuda::DeviceBuffer d_o0_fus(static_cast<std::size_t>(tokens) * dim * sizeof(uint16_t));
    cuda::DeviceBuffer d_o1_fus(static_cast<std::size_t>(tokens) * dim * sizeof(uint16_t));

    knc::wide_res_init(d_emb.data(), static_cast<float*>(d_st_ref.data()), tokens, dim, stream);
    knc::wide_res_init(d_emb.data(), static_cast<float*>(d_st_fus.data()), tokens, dim, stream);

    knc::wide_res_write_mix(static_cast<float*>(d_st_ref.data()), static_cast<const float*>(d_mw.data()),
                            static_cast<const float*>(d_ww.data()), d_upd.data(), d_ext.data(),
                            tokens, dim, stream);
    knc::wide_res_read_norm(static_cast<const float*>(d_st_ref.data()),
                            static_cast<const float*>(d_r0.data()),
                            static_cast<const float*>(d_n0.data()), d_o0_ref.data(), tokens, dim,
                            1e-5f, stream);
    knc::wide_res_read_norm(static_cast<const float*>(d_st_ref.data()),
                            static_cast<const float*>(d_r1.data()),
                            static_cast<const float*>(d_n1.data()), d_o1_ref.data(), tokens, dim,
                            1e-5f, stream);

    const std::size_t q8_b = kernels::dense::q8_1_scratch_bytes(tokens, dim);
    cuda::DeviceBuffer d_q8_fus(q8_b);
    const kernels::dense::Q8Scratch q8_fus =
        kernels::dense::bind_q8_1_scratch(d_q8_fus.data(), q8_b, tokens, dim);
    const knc::WideResOutSpec o0{
        .read_w3 = static_cast<const float*>(d_r0.data()),
        .norm_w = static_cast<const float*>(d_n0.data()),
        .out_bf16 = d_o0_fus.data(),
        .q8_qs = q8_fus.qs,
        .q8_ds = q8_fus.ds,
        .q8_needs_sum = true,
    };
    const knc::WideResOutSpec o1{
        .read_w3 = static_cast<const float*>(d_r1.data()),
        .norm_w = static_cast<const float*>(d_n1.data()),
        .out_bf16 = d_o1_fus.data(),
    };
    knc::wide_res_write_mix_read_norm(
        static_cast<float*>(d_st_fus.data()), static_cast<const float*>(d_mw.data()),
        static_cast<const float*>(d_ww.data()), d_upd.data(), d_ext.data(), nullptr, o0, &o1,
        tokens, dim, 1e-5f, stream);

    kernels::dense::prepare_q8_1(d_o0_ref.data(), tokens, dim, true, stream, 0);
    const kernels::dense::Q8Scratch q8_ref = kernels::dense::q8_1_scratch(0);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));

    const auto o0_ref_h = download<uint16_t>(d_o0_ref, static_cast<std::size_t>(tokens) * dim);
    const auto o0_fus_h = download<uint16_t>(d_o0_fus, static_cast<std::size_t>(tokens) * dim);
    const auto o1_ref_h = download<uint16_t>(d_o1_ref, static_cast<std::size_t>(tokens) * dim);
    const auto o1_fus_h = download<uint16_t>(d_o1_fus, static_cast<std::size_t>(tokens) * dim);
    for (std::size_t i = 0; i < o0_ref_h.size(); ++i) {
        SEPPIA_TEST_EQ(o0_fus_h[i], o0_ref_h[i]);
        SEPPIA_TEST_EQ(o1_fus_h[i], o1_ref_h[i]);
    }
    const std::size_t nblks = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(dim >> 5);
    std::vector<int32_t> ref_qs(nblks * 8u);
    std::vector<int32_t> fus_qs(nblks * 8u);
    std::vector<float> ref_ds(nblks * 2u);
    std::vector<float> fus_ds(nblks * 2u);
    CUDA_CHECK(cudaMemcpy(ref_qs.data(), q8_ref.qs, ref_qs.size() * sizeof(int32_t),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(fus_qs.data(), q8_fus.qs, fus_qs.size() * sizeof(int32_t),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_ds.data(), q8_ref.ds, ref_ds.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(fus_ds.data(), q8_fus.ds, fus_ds.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < ref_qs.size(); ++i) SEPPIA_TEST_EQ(fus_qs[i], ref_qs[i]);
    for (std::size_t i = 0; i < ref_ds.size(); ++i) SEPPIA_TEST_NEAR(fus_ds[i], ref_ds[i], 1e-6f);

    const knc::GdpShape sh{.heads = 4, .qk_dim = 128, .v_dim = 64, .num_updates = 3, .conv_k = 4};
    const int ch = sh.channels();
    const int odim = sh.out_dim();
    std::vector<float> qkv_f(static_cast<std::size_t>(ch));
    std::vector<float> a_f(static_cast<std::size_t>(sh.heads));
    std::vector<float> b_f(static_cast<std::size_t>(sh.num_updates * sh.heads));
    std::vector<float> neg_a(static_cast<std::size_t>(sh.heads), -0.4f);
    std::vector<float> dt_b(static_cast<std::size_t>(sh.heads), 0.1f);
    std::vector<float> z_f(static_cast<std::size_t>(odim));
    std::vector<float> on_f(static_cast<std::size_t>(odim), 1.0f);
    std::vector<float> cw_f(static_cast<std::size_t>(ch) * 4u);
    std::vector<float> cstate_f(static_cast<std::size_t>(3) * ch);
    std::vector<float> rstate_f(static_cast<std::size_t>(sh.heads) * 64u * 128u);
    for (float& v : qkv_f) v = static_cast<float>(0.3 * rng.normal());
    for (float& v : a_f) v = static_cast<float>(0.5 * rng.normal());
    for (float& v : b_f) v = static_cast<float>(0.5 * rng.normal());
    for (float& v : z_f) v = static_cast<float>(0.5 * rng.normal());
    for (float& v : cw_f) v = static_cast<float>(0.25 * rng.normal());
    for (float& v : cstate_f) v = static_cast<float>(0.3 * rng.normal());
    for (float& v : rstate_f) v = static_cast<float>(0.1 * rng.normal());

    auto d_qkv = upload(to_bf16_vec(qkv_f));
    auto d_a = upload(to_bf16_vec(a_f));
    auto d_b = upload(to_bf16_vec(b_f));
    auto d_na = upload(neg_a);
    auto d_dt = upload(dt_b);
    auto d_z = upload(to_bf16_vec(z_f));
    auto d_on = upload(on_f);
    auto d_cw = upload(cw_f);
    auto d_cs_ref = upload(cstate_f);
    auto d_cs_fus = upload(cstate_f);
    auto d_rs_ref = upload(rstate_f);
    auto d_rs_fus = upload(rstate_f);
    cuda::DeviceBuffer d_qkv_conv(static_cast<std::size_t>(ch) * sizeof(uint16_t));
    cuda::DeviceBuffer d_o_ref(static_cast<std::size_t>(odim) * sizeof(uint16_t));
    cuda::DeviceBuffer d_g_ref(static_cast<std::size_t>(odim) * sizeof(uint16_t));
    cuda::DeviceBuffer d_g_fus(static_cast<std::size_t>(odim) * sizeof(uint16_t));
    const std::size_t gq8_b = kernels::dense::q8_1_scratch_bytes(1, odim);
    cuda::DeviceBuffer d_gq8_fus(gq8_b);
    const kernels::dense::Q8Scratch gq8_fus =
        kernels::dense::bind_q8_1_scratch(d_gq8_fus.data(), gq8_b, 1, odim);

    kernels::gdn::conv1d_silu(static_cast<const __nv_bfloat16*>(d_qkv.data()),
                              static_cast<const float*>(d_cw.data()),
                              static_cast<const float*>(d_cs_ref.data()),
                              static_cast<float*>(d_cs_ref.data()),
                              static_cast<__nv_bfloat16*>(d_qkv_conv.data()), 1, ch, 4,
                              static_cast<cudaStream_t>(stream));
    knc::gdp_decode(d_qkv_conv.data(), d_a.data(), d_b.data(),
                    static_cast<const float*>(d_na.data()), static_cast<const float*>(d_dt.data()),
                    static_cast<float*>(d_rs_ref.data()), d_o_ref.data(), 1, sh, true, nullptr,
                    stream);
    knc::gdp_mamba2_norm_gate(d_o_ref.data(), d_z.data(), static_cast<const float*>(d_on.data()),
                              d_g_ref.data(), 1, sh.heads, sh.v_dim, sh.rms_eps, stream);

    const knc::GdpFusedDecodeArgs fargs{
        .z_bf16 = d_z.data(),
        .o_norm = static_cast<const float*>(d_on.data()),
        .conv_w = static_cast<const float*>(d_cw.data()),
        .conv_state = static_cast<float*>(d_cs_fus.data()),
        .q8_qs = gq8_fus.qs,
        .q8_ds = gq8_fus.ds,
        .q8_needs_sum = true,
    };
    knc::gdp_decode(d_qkv.data(), d_a.data(), d_b.data(), static_cast<const float*>(d_na.data()),
                    static_cast<const float*>(d_dt.data()), static_cast<float*>(d_rs_fus.data()),
                    d_g_fus.data(), 1, sh, true, nullptr, stream, &fargs);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));

    const auto g_ref_h = from_bf16_vec(download<uint16_t>(d_g_ref, static_cast<std::size_t>(odim)));
    const auto g_fus_h = from_bf16_vec(download<uint16_t>(d_g_fus, static_cast<std::size_t>(odim)));
    const auto cs_ref_h = download<float>(d_cs_ref, cstate_f.size());
    const auto cs_fus_h = download<float>(d_cs_fus, cstate_f.size());
    const auto rs_ref_h = download<float>(d_rs_ref, rstate_f.size());
    const auto rs_fus_h = download<float>(d_rs_fus, rstate_f.size());
    for (std::size_t i = 0; i < g_ref_h.size(); ++i) SEPPIA_TEST_NEAR(g_fus_h[i], g_ref_h[i], 2e-2f);
    for (std::size_t i = 0; i < cs_ref_h.size(); ++i) SEPPIA_TEST_NEAR(cs_fus_h[i], cs_ref_h[i], 1e-5f);
    for (std::size_t i = 0; i < rs_ref_h.size(); ++i) SEPPIA_TEST_NEAR(rs_fus_h[i], rs_ref_h[i], 1e-3f);

    auto d_act_ref = upload(to_bf16_vec(emb_f));
    auto d_act_fus = upload(to_bf16_vec(emb_f));
    kernels::norm::squared_relu_tanh(static_cast<__nv_bfloat16*>(d_act_ref.data()),
                                     static_cast<std::size_t>(tokens) * dim, 10.0f,
                                     static_cast<cudaStream_t>(stream));
    kernels::dense::prepare_q8_1(d_act_ref.data(), tokens, dim, true, stream, 0);
    kernels::norm::squared_relu_tanh_to_q8_1(
        static_cast<__nv_bfloat16*>(d_act_fus.data()), tokens, dim, 10.0f, q8_fus.qs, q8_fus.ds,
        true, static_cast<cudaStream_t>(stream));
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    CUDA_CHECK(cudaMemcpy(ref_qs.data(), q8_ref.qs, ref_qs.size() * sizeof(int32_t),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(fus_qs.data(), q8_fus.qs, fus_qs.size() * sizeof(int32_t),
                          cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < ref_qs.size(); ++i) SEPPIA_TEST_EQ(fus_qs[i], ref_qs[i]);
}

void test_gdp_prefill_exact_fp32_parity(bool fast_mode, Stream stream) {
    Rng rng(707);
    const knc::GdpShape sh{
        .heads = fast_mode ? 2 : 4,
        .qk_dim = 128,
        .v_dim = 64,
        .num_updates = 3,
        .conv_k = 4,
        .rms_eps = 1e-5f,
        .decay_min = -4.0f,
    };
    const int ch = sh.channels();
    const int out_dim = sh.out_dim();
    const std::size_t state_elems =
        static_cast<std::size_t>(sh.heads) * static_cast<std::size_t>(sh.v_dim) *
        static_cast<std::size_t>(sh.qk_dim);

    std::vector<float> neg_exp_a(static_cast<std::size_t>(sh.heads));
    std::vector<float> dt_bias(static_cast<std::size_t>(sh.heads));
    std::vector<float> init_state(state_elems);
    for (float& v : neg_exp_a) v = -0.3f - std::fabs(static_cast<float>(0.2 * rng.normal()));
    for (float& v : dt_bias) v = static_cast<float>(0.2 * rng.normal());
    for (float& v : init_state) v = static_cast<float>(0.15 * rng.normal());
    auto d_neg_a = upload(neg_exp_a);
    auto d_dt = upload(dt_bias);

    const std::vector<int> lens =
        fast_mode ? std::vector<int>{1, 15, 16, 17, 31, 63, 128, 512}
                  : std::vector<int>{1, 15, 16, 17, 31, 32, 33, 63, 64, 128, 512, 2048, 4096};

    double worst_o_max = 0.0;
    double worst_o_mean = 0.0;
    double worst_s_max = 0.0;
    double worst_s_mean = 0.0;

    for (int tokens : lens) {
        std::vector<uint16_t> qkv_b(static_cast<std::size_t>(tokens) * ch);
        std::vector<uint16_t> a_b(static_cast<std::size_t>(tokens) * sh.heads);
        std::vector<uint16_t> b_b(static_cast<std::size_t>(tokens) * sh.num_updates * sh.heads);
        for (uint16_t& v : qkv_b) v = seppia::f32_to_bf16(static_cast<float>(0.3 * rng.normal()));
        for (uint16_t& v : a_b) v = seppia::f32_to_bf16(static_cast<float>(0.5 * rng.normal()));
        for (uint16_t& v : b_b) v = seppia::f32_to_bf16(static_cast<float>(0.5 * rng.normal()));

        auto d_qkv = upload(qkv_b);
        auto d_a = upload(a_b);
        auto d_b = upload(b_b);
        auto d_st_ref = upload(init_state);
        auto d_st_got = upload(init_state);
        cuda::DeviceBuffer d_out_ref(static_cast<std::size_t>(tokens) * out_dim * sizeof(uint16_t));
        cuda::DeviceBuffer d_out_got(static_cast<std::size_t>(tokens) * out_dim * sizeof(uint16_t));

        const std::size_t ws_b =
            knc::gdp_prefill_wy_scratch_bytes(std::min(tokens, knc::k_wy_strip_tokens), sh);
        cuda::DeviceBuffer d_ws(std::max<std::size_t>(ws_b, 256u));

        knc::gdp_decode(d_qkv.data(), d_a.data(), d_b.data(),
                        static_cast<const float*>(d_neg_a.data()),
                        static_cast<const float*>(d_dt.data()),
                        static_cast<float*>(d_st_ref.data()), d_out_ref.data(), tokens, sh, true,
                        nullptr, stream);
        knc::gdp_prefill_wy(d_qkv.data(), d_a.data(), d_b.data(),
                            static_cast<const float*>(d_neg_a.data()),
                            static_cast<const float*>(d_dt.data()),
                            static_cast<float*>(d_st_got.data()), d_out_got.data(), tokens, sh,
                            d_ws.data(), d_ws.bytes(), stream);
        CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));

        const auto out_ref =
            from_bf16_vec(download<uint16_t>(d_out_ref, static_cast<std::size_t>(tokens) * out_dim));
        const auto out_got =
            from_bf16_vec(download<uint16_t>(d_out_got, static_cast<std::size_t>(tokens) * out_dim));
        const auto st_ref = download<float>(d_st_ref, state_elems);
        const auto st_got = download<float>(d_st_got, state_elems);

        double o_max = 0.0;
        double o_sum = 0.0;
        for (std::size_t i = 0; i < out_ref.size(); ++i) {
            const double d = std::fabs(static_cast<double>(out_ref[i]) - static_cast<double>(out_got[i]));
            o_max = std::max(o_max, d);
            o_sum += d;
        }
        const double o_mean = o_sum / static_cast<double>(out_ref.size());

        double s_max = 0.0;
        double s_sum = 0.0;
        for (std::size_t i = 0; i < st_ref.size(); ++i) {
            const double d = std::fabs(static_cast<double>(st_ref[i]) - static_cast<double>(st_got[i]));
            s_max = std::max(s_max, d);
            s_sum += d;
        }
        const double s_mean = s_sum / static_cast<double>(st_ref.size());

        worst_o_max = std::max(worst_o_max, o_max);
        worst_o_mean = std::max(worst_o_mean, o_mean);
        worst_s_max = std::max(worst_s_max, s_max);
        worst_s_mean = std::max(worst_s_mean, s_mean);

        SEPPIA_TEST_CHECK(s_max <= 1e-4);
        SEPPIA_TEST_CHECK(s_mean <= 1e-5);
        SEPPIA_TEST_CHECK(o_max <= 2e-2);
        SEPPIA_TEST_CHECK(o_mean <= 1e-4);
    }

    {
        const int t1 = 137;
        const int t2 = 199;
        const int total = t1 + t2;
        std::vector<uint16_t> qkv_b(static_cast<std::size_t>(total) * ch);
        std::vector<uint16_t> a_b(static_cast<std::size_t>(total) * sh.heads);
        std::vector<uint16_t> b_b(static_cast<std::size_t>(total) * sh.num_updates * sh.heads);
        for (uint16_t& v : qkv_b) v = seppia::f32_to_bf16(static_cast<float>(0.3 * rng.normal()));
        for (uint16_t& v : a_b) v = seppia::f32_to_bf16(static_cast<float>(0.5 * rng.normal()));
        for (uint16_t& v : b_b) v = seppia::f32_to_bf16(static_cast<float>(0.5 * rng.normal()));

        auto d_qkv = upload(qkv_b);
        auto d_a = upload(a_b);
        auto d_b = upload(b_b);
        auto d_st_full = upload(init_state);
        auto d_st_split = upload(init_state);
        cuda::DeviceBuffer d_out_full(static_cast<std::size_t>(total) * out_dim * sizeof(uint16_t));
        cuda::DeviceBuffer d_out_split(static_cast<std::size_t>(total) * out_dim * sizeof(uint16_t));

        const std::size_t ws_b =
            knc::gdp_prefill_wy_scratch_bytes(std::min(total, knc::k_wy_strip_tokens), sh);
        cuda::DeviceBuffer d_ws(std::max<std::size_t>(ws_b, 256u));

        knc::gdp_prefill_wy(d_qkv.data(), d_a.data(), d_b.data(),
                            static_cast<const float*>(d_neg_a.data()),
                            static_cast<const float*>(d_dt.data()),
                            static_cast<float*>(d_st_full.data()), d_out_full.data(), total, sh,
                            d_ws.data(), d_ws.bytes(), stream);

        knc::gdp_prefill_wy(d_qkv.data(), d_a.data(), d_b.data(),
                            static_cast<const float*>(d_neg_a.data()),
                            static_cast<const float*>(d_dt.data()),
                            static_cast<float*>(d_st_split.data()), d_out_split.data(), t1, sh,
                            d_ws.data(), d_ws.bytes(), stream);
        knc::gdp_prefill_wy(
            static_cast<const uint16_t*>(d_qkv.data()) + static_cast<std::size_t>(t1) * ch,
            static_cast<const uint16_t*>(d_a.data()) + static_cast<std::size_t>(t1) * sh.heads,
            static_cast<const uint16_t*>(d_b.data()) +
                static_cast<std::size_t>(t1) * sh.num_updates * sh.heads,
            static_cast<const float*>(d_neg_a.data()), static_cast<const float*>(d_dt.data()),
            static_cast<float*>(d_st_split.data()),
            static_cast<uint16_t*>(d_out_split.data()) + static_cast<std::size_t>(t1) * out_dim, t2,
            sh, d_ws.data(), d_ws.bytes(), stream);
        CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));

        const auto out_full =
            from_bf16_vec(download<uint16_t>(d_out_full, static_cast<std::size_t>(total) * out_dim));
        const auto out_split = from_bf16_vec(
            download<uint16_t>(d_out_split, static_cast<std::size_t>(total) * out_dim));
        const auto st_full = download<float>(d_st_full, state_elems);
        const auto st_split = download<float>(d_st_split, state_elems);

        double split_s_max = 0.0;
        double split_s_sum = 0.0;
        for (std::size_t i = 0; i < st_full.size(); ++i) {
            const double d = std::fabs(static_cast<double>(st_full[i]) - static_cast<double>(st_split[i]));
            split_s_max = std::max(split_s_max, d);
            split_s_sum += d;
        }
        double split_o_max = 0.0;
        for (std::size_t i = 0; i < out_full.size(); ++i) {
            split_o_max =
                std::max(split_o_max,
                         std::fabs(static_cast<double>(out_full[i]) - static_cast<double>(out_split[i])));
        }
        SEPPIA_TEST_CHECK(split_s_max <= 1e-4);
        SEPPIA_TEST_CHECK((split_s_sum / static_cast<double>(st_full.size())) <= 1e-5);
        SEPPIA_TEST_CHECK(split_o_max <= 2e-2);
        std::printf(
            "[parity] worst_state_max=%.3e worst_state_mean=%.3e worst_out_max=%.3e "
            "worst_out_mean=%.3e split_s_max=%.3e split_o_max=%.3e\n",
            worst_s_max, worst_s_mean, worst_o_max, worst_o_mean, split_s_max, split_o_max);
    }

    if (!fast_mode) {
        const knc::GdpShape sh_wide{
            .heads = 36,
            .qk_dim = 128,
            .v_dim = 64,
            .num_updates = 3,
            .conv_k = 4,
            .rms_eps = 1e-5f,
            .decay_min = -4.0f,
        };
        const int w_tok = 64;
        const int w_ch = sh_wide.channels();
        const int w_out = sh_wide.out_dim();
        const std::size_t w_st = static_cast<std::size_t>(sh_wide.heads) * 64u * 128u;
        std::vector<uint16_t> qkv_w(static_cast<std::size_t>(w_tok) * w_ch);
        std::vector<uint16_t> a_w(static_cast<std::size_t>(w_tok) * sh_wide.heads);
        std::vector<uint16_t> b_w(static_cast<std::size_t>(w_tok) * sh_wide.num_updates *
                                  sh_wide.heads);
        std::vector<float> na_w(static_cast<std::size_t>(sh_wide.heads), -0.4f);
        std::vector<float> dt_w(static_cast<std::size_t>(sh_wide.heads), 0.1f);
        std::vector<float> st_w(w_st);
        for (uint16_t& v : qkv_w) v = seppia::f32_to_bf16(static_cast<float>(0.3 * rng.normal()));
        for (uint16_t& v : a_w) v = seppia::f32_to_bf16(static_cast<float>(0.5 * rng.normal()));
        for (uint16_t& v : b_w) v = seppia::f32_to_bf16(static_cast<float>(0.5 * rng.normal()));
        for (float& v : st_w) v = static_cast<float>(0.1 * rng.normal());

        auto d_qkv = upload(qkv_w);
        auto d_a = upload(a_w);
        auto d_b = upload(b_w);
        auto d_na = upload(na_w);
        auto d_dt_w = upload(dt_w);
        auto d_st_r = upload(st_w);
        auto d_st_g = upload(st_w);
        cuda::DeviceBuffer d_out_r(static_cast<std::size_t>(w_tok) * w_out * sizeof(uint16_t));
        cuda::DeviceBuffer d_out_g(static_cast<std::size_t>(w_tok) * w_out * sizeof(uint16_t));
        const std::size_t ws_b = knc::gdp_prefill_wy_scratch_bytes(w_tok, sh_wide);
        cuda::DeviceBuffer d_ws(std::max<std::size_t>(ws_b, 256u));

        knc::gdp_decode(d_qkv.data(), d_a.data(), d_b.data(),
                        static_cast<const float*>(d_na.data()),
                        static_cast<const float*>(d_dt_w.data()), static_cast<float*>(d_st_r.data()),
                        d_out_r.data(), w_tok, sh_wide, true, nullptr, stream);
        knc::gdp_prefill_wy(d_qkv.data(), d_a.data(), d_b.data(),
                            static_cast<const float*>(d_na.data()),
                            static_cast<const float*>(d_dt_w.data()),
                            static_cast<float*>(d_st_g.data()), d_out_g.data(), w_tok, sh_wide,
                            d_ws.data(), d_ws.bytes(), stream);
        CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));

        const auto st_r = download<float>(d_st_r, w_st);
        const auto st_g = download<float>(d_st_g, w_st);
        double smax = 0.0;
        for (std::size_t i = 0; i < w_st; ++i) {
            smax = std::max(smax, static_cast<double>(std::fabs(st_r[i] - st_g[i])));
        }
        SEPPIA_TEST_CHECK(smax <= 1e-4);
    }

    {
        constexpr int k_slots = 4;
        const std::array<int, k_slots> slot_toks{1, 4, 2, 5};
        int total_rows = 0;
        std::vector<kernels::SlotInput> slots_h(k_slots);
        for (int i = 0; i < k_slots; ++i) {
            slots_h[static_cast<std::size_t>(i)] = kernels::SlotInput{
                .slot_id = i,
                .draft_tokens = slot_toks[static_cast<std::size_t>(i)] - 1,
                .offset_rows = total_rows,
            };
            total_rows += slot_toks[static_cast<std::size_t>(i)];
        }
        std::vector<uint16_t> qkv_s(static_cast<std::size_t>(total_rows) * ch);
        std::vector<uint16_t> a_s(static_cast<std::size_t>(total_rows) * sh.heads);
        std::vector<uint16_t> b_s(static_cast<std::size_t>(total_rows) * sh.num_updates * sh.heads);
        for (uint16_t& v : qkv_s) v = seppia::f32_to_bf16(static_cast<float>(0.3 * rng.normal()));
        for (uint16_t& v : a_s) v = seppia::f32_to_bf16(static_cast<float>(0.5 * rng.normal()));
        for (uint16_t& v : b_s) v = seppia::f32_to_bf16(static_cast<float>(0.5 * rng.normal()));

        std::vector<float> states_h(static_cast<std::size_t>(k_slots) * state_elems);
        for (float& v : states_h) v = static_cast<float>(0.1 * rng.normal());

        auto d_qkv = upload(qkv_s);
        auto d_a = upload(a_s);
        auto d_b = upload(b_s);
        auto d_slots = upload(slots_h);
        auto d_st_ref = upload(states_h);
        auto d_st_bat = upload(states_h);
        cuda::DeviceBuffer d_out_ref(static_cast<std::size_t>(total_rows) * out_dim *
                                     sizeof(uint16_t));
        cuda::DeviceBuffer d_out_bat(static_cast<std::size_t>(total_rows) * out_dim *
                                     sizeof(uint16_t));

        for (int i = 0; i < k_slots; ++i) {
            const int off = slots_h[static_cast<std::size_t>(i)].offset_rows;
            const int n = slot_toks[static_cast<std::size_t>(i)];
            knc::gdp_decode(
                static_cast<const uint16_t*>(d_qkv.data()) + static_cast<std::size_t>(off) * ch,
                static_cast<const uint16_t*>(d_a.data()) + static_cast<std::size_t>(off) * sh.heads,
                static_cast<const uint16_t*>(d_b.data()) +
                    static_cast<std::size_t>(off) * sh.num_updates * sh.heads,
                static_cast<const float*>(d_neg_a.data()), static_cast<const float*>(d_dt.data()),
                static_cast<float*>(d_st_ref.data()) +
                    static_cast<std::size_t>(i) * state_elems,
                static_cast<uint16_t*>(d_out_ref.data()) + static_cast<std::size_t>(off) * out_dim,
                n, sh, true, nullptr, stream);
        }
        knc::gdp_decode_slots(d_qkv.data(), d_a.data(), d_b.data(),
                              static_cast<const float*>(d_neg_a.data()),
                              static_cast<const float*>(d_dt.data()),
                              static_cast<float*>(d_st_bat.data()),
                              static_cast<int64_t>(state_elems),
                              static_cast<const kernels::SlotInput*>(d_slots.data()), k_slots,
                              d_out_bat.data(), sh, true, stream);
        CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));

        const auto st_ref = download<float>(d_st_ref, states_h.size());
        const auto st_bat = download<float>(d_st_bat, states_h.size());
        const auto out_ref =
            download<uint16_t>(d_out_ref, static_cast<std::size_t>(total_rows) * out_dim);
        const auto out_bat =
            download<uint16_t>(d_out_bat, static_cast<std::size_t>(total_rows) * out_dim);
        for (std::size_t i = 0; i < st_ref.size(); ++i) {
            SEPPIA_TEST_NEAR(st_bat[i], st_ref[i], 1e-6f);
        }
        for (std::size_t i = 0; i < out_ref.size(); ++i) {
            SEPPIA_TEST_EQ(out_bat[i], out_ref[i]);
        }
    }

    {
        const std::array<int, 3> stress_lens{29, 32, 512};
        double stress_s_max = 0.0;
        double stress_s_rel = 0.0;
        double stress_o_max = 0.0;
        double stress_o_rel = 0.0;
        for (int s_tok : stress_lens) {
            knc::GdpShape sh_s = sh;
            sh_s.decay_min = (s_tok == 29) ? 0.0f : -4.0f;
            std::vector<float> base_k(static_cast<std::size_t>(sh_s.heads) * sh_s.qk_dim);
            for (float& v : base_k) v = static_cast<float>(rng.normal());

            std::vector<uint16_t> qkv_s(static_cast<std::size_t>(s_tok) * ch);
            std::vector<uint16_t> a_s(static_cast<std::size_t>(s_tok) * sh_s.heads);
            std::vector<uint16_t> b_s(static_cast<std::size_t>(s_tok) * sh_s.num_updates *
                                      sh_s.heads);
            const int k_off_b = sh_s.heads * sh_s.qk_dim;
            const int v_off_b = (1 + sh_s.num_updates) * sh_s.heads * sh_s.qk_dim;
            for (int t = 0; t < s_tok; ++t) {
                const float scale = (t % 7 == 0) ? 50.0f : ((t % 5 == 0) ? 1e-3f : 2.5f);
                for (int h = 0; h < sh_s.heads; ++h) {
                    const float a_val = (s_tok == 29 && t == 11)
                                            ? 12.0f
                                            : (-3.0f + static_cast<float>(0.4 * rng.normal()));
                    a_s[static_cast<std::size_t>(t) * sh_s.heads + h] = seppia::f32_to_bf16(a_val);
                    for (int d = 0; d < sh_s.qk_dim; ++d) {
                        const float qv =
                            scale * (0.7f * base_k[static_cast<std::size_t>(h) * sh_s.qk_dim + d] +
                                     0.3f * static_cast<float>(rng.normal()));
                        qkv_s[static_cast<std::size_t>(t) * ch +
                              static_cast<std::size_t>(h) * sh_s.qk_dim + d] =
                            seppia::f32_to_bf16(qv);
                    }
                    for (int j = 0; j < sh_s.num_updates; ++j) {
                        b_s[static_cast<std::size_t>(t) * sh_s.num_updates * sh_s.heads +
                            j * sh_s.heads + h] =
                            seppia::f32_to_bf16(2.5f + static_cast<float>(0.6 * rng.normal()));
                        for (int d = 0; d < sh_s.qk_dim; ++d) {
                            const float kv =
                                scale *
                                (0.85f * base_k[static_cast<std::size_t>(h) * sh_s.qk_dim + d] +
                                 0.15f * static_cast<float>(rng.normal()));
                            qkv_s[static_cast<std::size_t>(t) * ch + k_off_b +
                                  static_cast<std::size_t>(j * sh_s.heads + h) * sh_s.qk_dim + d] =
                                seppia::f32_to_bf16(kv);
                        }
                        for (int d = 0; d < sh_s.v_dim; ++d) {
                            const float v_scale =
                                (d % 16 == 0) ? 45.0f : ((d % 16 == 1) ? 1e-3f : 3.0f);
                            const float vv = v_scale * static_cast<float>(rng.normal());
                            qkv_s[static_cast<std::size_t>(t) * ch + v_off_b +
                                  static_cast<std::size_t>(j * sh_s.heads + h) * sh_s.v_dim + d] =
                                seppia::f32_to_bf16(vv);
                        }
                    }
                }
            }

            std::vector<float> st_init(state_elems, 0.0f);
            if (s_tok != 29) {
                for (std::size_t i = 0; i < state_elems; ++i) {
                    st_init[i] = ((i % 31 == 0) ? 35.0f : 1.0f) * static_cast<float>(rng.normal());
                }
            }
            auto d_qkv = upload(qkv_s);
            auto d_a = upload(a_s);
            auto d_b = upload(b_s);
            auto d_st_ref = upload(st_init);
            auto d_st_got = upload(st_init);
            cuda::DeviceBuffer d_out_ref(static_cast<std::size_t>(s_tok) * out_dim *
                                         sizeof(uint16_t));
            cuda::DeviceBuffer d_out_got(static_cast<std::size_t>(s_tok) * out_dim *
                                         sizeof(uint16_t));
            const std::size_t ws_b =
                knc::gdp_prefill_wy_scratch_bytes(std::min(s_tok, knc::k_wy_strip_tokens), sh_s);
            cuda::DeviceBuffer d_ws(std::max<std::size_t>(ws_b, 256u));

            knc::gdp_decode(d_qkv.data(), d_a.data(), d_b.data(),
                            static_cast<const float*>(d_neg_a.data()),
                            static_cast<const float*>(d_dt.data()),
                            static_cast<float*>(d_st_ref.data()), d_out_ref.data(), s_tok, sh_s,
                            true, nullptr, stream);
            knc::gdp_prefill_wy(d_qkv.data(), d_a.data(), d_b.data(),
                                static_cast<const float*>(d_neg_a.data()),
                                static_cast<const float*>(d_dt.data()),
                                static_cast<float*>(d_st_got.data()), d_out_got.data(), s_tok, sh_s,
                                d_ws.data(), d_ws.bytes(), stream);
            CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));

            const auto st_ref = download<float>(d_st_ref, state_elems);
            const auto st_got = download<float>(d_st_got, state_elems);
            const auto out_ref = from_bf16_vec(
                download<uint16_t>(d_out_ref, static_cast<std::size_t>(s_tok) * out_dim));
            const auto out_got = from_bf16_vec(
                download<uint16_t>(d_out_got, static_cast<std::size_t>(s_tok) * out_dim));

            double s_norm = 0.0;
            double s_err2 = 0.0;
            for (std::size_t i = 0; i < state_elems; ++i) {
                const double d =
                    std::fabs(static_cast<double>(st_ref[i]) - static_cast<double>(st_got[i]));
                stress_s_max = std::max(stress_s_max, d);
                s_err2 += d * d;
                s_norm += static_cast<double>(st_ref[i]) * static_cast<double>(st_ref[i]);
            }
            stress_s_rel = std::max(stress_s_rel, std::sqrt(s_err2 / std::max(s_norm, 1e-12)));

            double o_norm = 0.0;
            double o_err2 = 0.0;
            for (std::size_t i = 0; i < out_ref.size(); ++i) {
                const double d =
                    std::fabs(static_cast<double>(out_ref[i]) - static_cast<double>(out_got[i]));
                stress_o_max = std::max(stress_o_max, d);
                o_err2 += d * d;
                o_norm += static_cast<double>(out_ref[i]) * static_cast<double>(out_ref[i]);
            }
            stress_o_rel = std::max(stress_o_rel, std::sqrt(o_err2 / std::max(o_norm, 1e-12)));
        }
        std::printf(
            "[stress] state_max=%.3e state_rel_l2=%.3e out_max=%.3e out_rel_l2=%.3e\n",
            stress_s_max, stress_s_rel, stress_o_max, stress_o_rel);
        SEPPIA_TEST_CHECK(stress_s_rel <= 2e-6);
        SEPPIA_TEST_CHECK(stress_o_rel <= 1e-4);
    }
}

void bench_gdp_prefill_and_decode(Stream stream) {
    Rng rng(909);
    const knc::GdpShape sh{
        .heads = 24,
        .qk_dim = 128,
        .v_dim = 64,
        .num_updates = 3,
        .conv_k = 4,
        .rms_eps = 1e-5f,
        .decay_min = -4.0f,
    };
    const int ch = sh.channels();
    const int out_dim = sh.out_dim();
    const std::size_t state_elems =
        static_cast<std::size_t>(sh.heads) * static_cast<std::size_t>(sh.v_dim) *
        static_cast<std::size_t>(sh.qk_dim);

    std::vector<float> neg_exp_a(static_cast<std::size_t>(sh.heads));
    std::vector<float> dt_bias(static_cast<std::size_t>(sh.heads));
    std::vector<float> init_state(state_elems);
    for (float& v : neg_exp_a) v = -0.3f - std::fabs(static_cast<float>(0.2 * rng.normal()));
    for (float& v : dt_bias) v = static_cast<float>(0.2 * rng.normal());
    for (float& v : init_state) v = static_cast<float>(0.1 * rng.normal());
    auto d_neg_a = upload(neg_exp_a);
    auto d_dt = upload(dt_bias);

    auto cs = static_cast<cudaStream_t>(stream);
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    const std::array<int, 4> lens{128, 512, 2048, 4096};
    for (int tokens : lens) {
        const std::size_t io_bytes_per_call =
            static_cast<std::size_t>(tokens) *
                (static_cast<std::size_t>(ch + sh.heads + sh.num_updates * sh.heads + out_dim) *
                 sizeof(uint16_t)) +
            2u * state_elems * sizeof(float);
        const int slots = std::max(2, static_cast<int>((160ull << 20) / io_bytes_per_call) + 1);
        const int capped_slots = std::min(slots, 32);

        std::vector<uint16_t> qkv_h(static_cast<std::size_t>(tokens) * ch);
        std::vector<uint16_t> a_h(static_cast<std::size_t>(tokens) * sh.heads);
        std::vector<uint16_t> b_h(static_cast<std::size_t>(tokens) * sh.num_updates * sh.heads);
        for (uint16_t& v : qkv_h) v = seppia::f32_to_bf16(static_cast<float>(0.3 * rng.normal()));
        for (uint16_t& v : a_h) v = seppia::f32_to_bf16(static_cast<float>(0.5 * rng.normal()));
        for (uint16_t& v : b_h) v = seppia::f32_to_bf16(static_cast<float>(0.5 * rng.normal()));

        std::vector<cuda::DeviceBuffer> qkvs;
        std::vector<cuda::DeviceBuffer> as;
        std::vector<cuda::DeviceBuffer> bs;
        std::vector<cuda::DeviceBuffer> outs;
        std::vector<cuda::DeviceBuffer> states;
        qkvs.reserve(static_cast<std::size_t>(capped_slots));
        as.reserve(static_cast<std::size_t>(capped_slots));
        bs.reserve(static_cast<std::size_t>(capped_slots));
        outs.reserve(static_cast<std::size_t>(capped_slots));
        states.reserve(static_cast<std::size_t>(capped_slots));
        for (int s = 0; s < capped_slots; ++s) {
            qkvs.push_back(upload(qkv_h));
            as.push_back(upload(a_h));
            bs.push_back(upload(b_h));
            outs.emplace_back(static_cast<std::size_t>(tokens) * out_dim * sizeof(uint16_t));
            states.push_back(upload(init_state));
        }

        const std::size_t ws_b =
            knc::gdp_prefill_wy_scratch_bytes(std::min(tokens, knc::k_wy_strip_tokens), sh);
        cuda::DeviceBuffer d_ws(std::max<std::size_t>(ws_b, 256u));

        for (int w = 0; w < 5; ++w) {
            const int si = w % capped_slots;
            knc::gdp_prefill_wy(qkvs[si].data(), as[si].data(), bs[si].data(),
                                static_cast<const float*>(d_neg_a.data()),
                                static_cast<const float*>(d_dt.data()),
                                static_cast<float*>(states[si].data()), outs[si].data(), tokens, sh,
                                d_ws.data(), d_ws.bytes(), stream);
        }
        CUDA_CHECK(cudaStreamSynchronize(cs));

        const int iters = (tokens >= 2048) ? 16 : 32;
        CUDA_CHECK(cudaEventRecord(ev0, cs));
        for (int it = 0; it < iters; ++it) {
            const int si = it % capped_slots;
            knc::gdp_prefill_wy(qkvs[si].data(), as[si].data(), bs[si].data(),
                                static_cast<const float*>(d_neg_a.data()),
                                static_cast<const float*>(d_dt.data()),
                                static_cast<float*>(states[si].data()), outs[si].data(), tokens, sh,
                                d_ws.data(), d_ws.bytes(), stream);
        }
        CUDA_CHECK(cudaEventRecord(ev1, cs));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float total_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, ev0, ev1));
        const double us = (static_cast<double>(total_ms) * 1000.0) / static_cast<double>(iters);
        const double gbps = (static_cast<double>(io_bytes_per_call) / 1e9) / (us * 1e-6);
        std::printf(
            "[bench] gdp_prefill_wy L=%4d H=%d ws=%zuB slots=%d: %8.2f us  (%6.1f GB/s eff)\n",
            tokens, sh.heads, ws_b, capped_slots, us, gbps);
    }

    const std::array<int, 3> ms{1, 4, 8};
    for (int m : ms) {
        std::vector<uint16_t> qkv_h(static_cast<std::size_t>(m) * ch);
        std::vector<uint16_t> a_h(static_cast<std::size_t>(m) * sh.heads);
        std::vector<uint16_t> b_h(static_cast<std::size_t>(m) * sh.num_updates * sh.heads);
        for (uint16_t& v : qkv_h) v = seppia::f32_to_bf16(static_cast<float>(0.3 * rng.normal()));
        for (uint16_t& v : a_h) v = seppia::f32_to_bf16(static_cast<float>(0.5 * rng.normal()));
        for (uint16_t& v : b_h) v = seppia::f32_to_bf16(static_cast<float>(0.5 * rng.normal()));
        auto d_qkv = upload(qkv_h);
        auto d_a = upload(a_h);
        auto d_b = upload(b_h);
        auto d_st = upload(init_state);
        cuda::DeviceBuffer d_out(static_cast<std::size_t>(m) * out_dim * sizeof(uint16_t));
        for (int w = 0; w < 20; ++w) {
            knc::gdp_decode(d_qkv.data(), d_a.data(), d_b.data(),
                            static_cast<const float*>(d_neg_a.data()),
                            static_cast<const float*>(d_dt.data()),
                            static_cast<float*>(d_st.data()), d_out.data(), m, sh, true, nullptr,
                            stream);
        }
        CUDA_CHECK(cudaStreamSynchronize(cs));
        constexpr int k_iters = 200;
        CUDA_CHECK(cudaEventRecord(ev0, cs));
        for (int it = 0; it < k_iters; ++it) {
            knc::gdp_decode(d_qkv.data(), d_a.data(), d_b.data(),
                            static_cast<const float*>(d_neg_a.data()),
                            static_cast<const float*>(d_dt.data()),
                            static_cast<float*>(d_st.data()), d_out.data(), m, sh, true, nullptr,
                            stream);
        }
        CUDA_CHECK(cudaEventRecord(ev1, cs));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float total_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, ev0, ev1));
        const double us = (static_cast<double>(total_ms) * 1000.0) / k_iters;
        std::printf("[bench] gdp_decode M=%d H=%d: %7.2f us\n", m, sh.heads, us);
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
}

int bf16_ulp_dist(uint16_t a, uint16_t b) noexcept {
    if (a == b) return 0;
    const auto to_ord = [](uint16_t u) -> int32_t {
        return (u & 0x8000u) ? -static_cast<int32_t>(u & 0x7FFFu) : static_cast<int32_t>(u);
    };
    return std::abs(to_ord(a) - to_ord(b));
}

void test_wide_residual_c4_cluster_and_graph(const GpuContext& gpu) {
    Rng rng(3101);
    const Stream stream = gpu.stream.get();
    const bool enable_pdl = gpu.facts.has_pdl;
    const bool expect_cluster_hw = (gpu.facts.cc() >= 90 && gpu.facts.max_cluster_size >= 4);

    struct Cell {
        const char* tag;
        int dim;
        int tokens;
        bool has_write;
        bool dual_out;
        bool emit_q8;
        bool has_tap;
        bool with_extra;
        bool with_steer;
        bool req_cluster;
    };

    const Cell cells[] = {
        {"c4_t1_rw_single", 3072, 1, true, false, false, false, true, true, true},
        {"c4_t1_rw_dual", 3072, 1, true, true, false, false, true, true, true},
        {"c4_t4_rw_dual", 3072, 4, true, true, false, false, true, false, true},
        {"c4_t8_rw_single", 3072, 8, true, false, false, false, false, true, true},
        {"c4_t1_ro_single", 3072, 1, false, false, false, false, false, false, true},
        {"c4_t4_ro_dual", 3072, 4, false, true, false, false, false, false, true},
        {"fb_t9_rw_dual", 3072, 9, true, true, false, false, true, true, true},
        {"fb_q8_rw_dual", 3072, 4, true, true, true, false, true, false, true},
        {"fb_tap_rw_single", 3072, 4, true, false, false, true, false, true, true},
        {"fb_dim256_rw_dual", 256, 4, true, true, false, false, true, true, true},
    };

    auto expect_supported = [](const gpu::Facts& facts, const Cell& c) -> bool {
        return facts.cc() >= 90 && facts.max_cluster_size >= 4 && c.req_cluster && c.dim == 3072 &&
               c.tokens <= 8 && !c.emit_q8 && !c.has_tap;
    };

    for (const Cell& c : cells) {
        const bool exp_c4 = expect_supported(gpu.facts, c);
        SEPPIA_TEST_EQ(exp_c4, (expect_cluster_hw && c.req_cluster && c.dim == 3072 &&
                                c.tokens <= 8 && !c.emit_q8 && !c.has_tap));

        const std::size_t td = static_cast<std::size_t>(c.tokens) * static_cast<std::size_t>(c.dim);
        std::vector<float> emb_f(td), upd_f(td), ext_f(td), norm0_w(static_cast<std::size_t>(c.dim)),
            norm1_w(static_cast<std::size_t>(c.dim)), steer_f(static_cast<std::size_t>(c.dim));
        for (float& v : emb_f) v = static_cast<float>(0.5 * rng.normal());
        for (float& v : upd_f) v = static_cast<float>(0.3 * rng.normal());
        for (float& v : ext_f) v = static_cast<float>(0.2 * rng.normal());
        for (float& v : norm0_w) v = 0.85f + static_cast<float>(0.2 * rng.normal());
        for (float& v : norm1_w) v = 1.05f + static_cast<float>(0.2 * rng.normal());
        for (float& v : steer_f) v = static_cast<float>(0.15 * rng.normal());

        const auto emb_b = to_bf16_vec(emb_f);
        const auto upd_b = to_bf16_vec(upd_f);
        const auto ext_b = to_bf16_vec(ext_f);
        const std::array<float, 3> mix_w{0.91f, 0.87f, 1.04f};
        const std::array<float, 3> write_w{0.45f, -0.35f, 0.72f};
        const std::array<float, 3> read0_w{0.52f, 0.31f, 0.17f};
        const std::array<float, 3> read1_w{0.15f, 0.65f, 0.20f};

        auto d_emb = upload(emb_b);
        auto d_upd = upload(upd_b);
        auto d_ext = upload(ext_b);
        auto d_mw = upload(std::vector<float>(mix_w.begin(), mix_w.end()));
        auto d_ww = upload(std::vector<float>(write_w.begin(), write_w.end()));
        auto d_r0 = upload(std::vector<float>(read0_w.begin(), read0_w.end()));
        auto d_r1 = upload(std::vector<float>(read1_w.begin(), read1_w.end()));
        auto d_n0 = upload(norm0_w);
        auto d_n1 = upload(norm1_w);
        auto d_steer = upload(steer_f);

        const std::size_t st_elems = static_cast<std::size_t>(c.tokens) * 3u * c.dim;
        cuda::DeviceBuffer d_st_eager(st_elems * sizeof(float));
        cuda::DeviceBuffer d_st_graph(st_elems * sizeof(float));
        cuda::DeviceBuffer d_o0_eager(td * sizeof(uint16_t));
        cuda::DeviceBuffer d_o1_eager(td * sizeof(uint16_t));
        cuda::DeviceBuffer d_o0_graph(td * sizeof(uint16_t));
        cuda::DeviceBuffer d_o1_graph(td * sizeof(uint16_t));
        cuda::DeviceBuffer d_tap_eager(td * sizeof(uint16_t));
        cuda::DeviceBuffer d_tap_graph(td * sizeof(uint16_t));
        const std::size_t q8_b = kernels::dense::q8_1_scratch_bytes(c.tokens, c.dim);
        cuda::DeviceBuffer d_q8_eager(std::max<std::size_t>(q8_b, 256u));
        cuda::DeviceBuffer d_q8_graph(std::max<std::size_t>(q8_b, 256u));
        const kernels::dense::Q8Scratch q8_e =
            kernels::dense::bind_q8_1_scratch(d_q8_eager.data(), q8_b, c.tokens, c.dim);
        const kernels::dense::Q8Scratch q8_g =
            kernels::dense::bind_q8_1_scratch(d_q8_graph.data(), q8_b, c.tokens, c.dim);

        auto invoke = [&](float* st_p, void* o0_p, void* o1_p, void* tap_p,
                          const kernels::dense::Q8Scratch& q8_s) {
            knc::wide_res_init(d_emb.data(), st_p, c.tokens, c.dim, stream);
            const knc::WideResOutSpec o0{
                .read_w3 = static_cast<const float*>(d_r0.data()),
                .norm_w = static_cast<const float*>(d_n0.data()),
                .out_bf16 = o0_p,
                .q8_qs = c.emit_q8 ? q8_s.qs : nullptr,
                .q8_ds = c.emit_q8 ? q8_s.ds : nullptr,
                .q8_needs_sum = c.emit_q8,
                .tap_bf16 = c.has_tap ? tap_p : nullptr,
                .tap_stride_elems = c.has_tap ? c.dim : 0,
            };
            const knc::WideResOutSpec o1{
                .read_w3 = static_cast<const float*>(d_r1.data()),
                .norm_w = static_cast<const float*>(d_n1.data()),
                .out_bf16 = o1_p,
            };
            if (c.has_write) {
                knc::wide_res_write_mix_read_norm(
                    st_p, static_cast<const float*>(d_mw.data()),
                    static_cast<const float*>(d_ww.data()), d_upd.data(),
                    c.with_extra ? d_ext.data() : nullptr,
                    c.with_steer ? static_cast<const float*>(d_steer.data()) : nullptr, o0,
                    c.dual_out ? &o1 : nullptr, c.tokens, c.dim, 1e-5f, stream, enable_pdl,
                    c.req_cluster);
            } else if (c.dual_out) {
                knc::wide_res_read_norm_dual(st_p, o0, o1, c.tokens, c.dim, 1e-5f, stream,
                                             enable_pdl, c.req_cluster);
            } else {
                knc::wide_res_read_norm(st_p, o0.read_w3, o0.norm_w, o0.out_bf16, c.tokens, c.dim,
                                        1e-5f, stream, o0.q8_qs, o0.q8_ds, o0.q8_needs_sum,
                                        enable_pdl, c.req_cluster);
            }
        };

        invoke(static_cast<float*>(d_st_eager.data()), d_o0_eager.data(), d_o1_eager.data(),
               d_tap_eager.data(), q8_e);
        CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));

        cuda::Graph graph;
        graph.capture(static_cast<cudaStream_t>(stream), [&] {
            invoke(static_cast<float*>(d_st_graph.data()), d_o0_graph.data(), d_o1_graph.data(),
                   d_tap_graph.data(), q8_g);
        });
        graph.instantiate(static_cast<cudaStream_t>(stream));
        graph.launch(static_cast<cudaStream_t>(stream));
        CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));

        const auto st_e = download<float>(d_st_eager, st_elems);
        const auto st_g = download<float>(d_st_graph, st_elems);
        const auto o0_e = download<uint16_t>(d_o0_eager, td);
        const auto o0_g = download<uint16_t>(d_o0_graph, td);
        SEPPIA_TEST_CHECK(st_e == st_g);
        SEPPIA_TEST_CHECK(o0_e == o0_g);
        if (c.dual_out) {
            SEPPIA_TEST_CHECK(download<uint16_t>(d_o1_eager, td) ==
                              download<uint16_t>(d_o1_graph, td));
        }
        if (c.has_tap) {
            SEPPIA_TEST_CHECK(download<uint16_t>(d_tap_eager, td) ==
                              download<uint16_t>(d_tap_graph, td));
        }

        const auto emb_q = from_bf16_vec(emb_b);
        const auto upd_q = from_bf16_vec(upd_b);
        const auto ext_q = from_bf16_vec(ext_b);
        const auto o1_e = c.dual_out ? download<uint16_t>(d_o1_eager, td) : std::vector<uint16_t>{};
        const auto tap_e =
            c.has_tap ? download<uint16_t>(d_tap_eager, td) : std::vector<uint16_t>{};

        double num0 = 0.0, den0 = 0.0, num1 = 0.0, den1 = 0.0;
        int max_ulp0 = 0, max_ulp1 = 0;
        for (int t = 0; t < c.tokens; ++t) {
            std::vector<double> agg0(static_cast<std::size_t>(c.dim), 0.0);
            std::vector<double> agg1(static_cast<std::size_t>(c.dim), 0.0);
            double ss0 = 0.0, ss1 = 0.0;
            for (int col = 0; col < c.dim; ++col) {
                const std::size_t idx = static_cast<std::size_t>(t) * c.dim + col;
                const double u =
                    static_cast<double>(upd_q[idx]) +
                    (c.with_extra ? static_cast<double>(ext_q[idx]) : 0.0) +
                    (c.with_steer ? static_cast<double>(steer_f[static_cast<std::size_t>(col)])
                                  : 0.0);
                double a0 = 0.0, a1 = 0.0;
                for (int s = 0; s < 3; ++s) {
                    const double st_ref =
                        c.has_write
                            ? (mix_w[static_cast<std::size_t>(s)] * emb_q[idx] +
                               write_w[static_cast<std::size_t>(s)] * u)
                            : static_cast<double>(emb_q[idx]);
                    const std::size_t soff =
                        (static_cast<std::size_t>(t) * 3u + static_cast<std::size_t>(s)) * c.dim +
                        col;
                    SEPPIA_TEST_NEAR(st_e[soff], static_cast<float>(st_ref), 1e-4f);
                    a0 += read0_w[static_cast<std::size_t>(s)] * st_ref;
                    if (c.dual_out) a1 += read1_w[static_cast<std::size_t>(s)] * st_ref;
                }
                agg0[static_cast<std::size_t>(col)] = a0;
                ss0 += a0 * a0;
                if (c.has_tap) {
                    const uint16_t ref_tap = seppia::f32_to_bf16(static_cast<float>(a0));
                    SEPPIA_TEST_CHECK(bf16_ulp_dist(tap_e[idx], ref_tap) <= 1);
                }
                if (c.dual_out) {
                    agg1[static_cast<std::size_t>(col)] = a1;
                    ss1 += a1 * a1;
                }
            }
            const double inv0 = 1.0 / std::sqrt(ss0 / static_cast<double>(c.dim) + 1e-5);
            const double inv1 =
                c.dual_out ? (1.0 / std::sqrt(ss1 / static_cast<double>(c.dim) + 1e-5)) : 0.0;
            for (int col = 0; col < c.dim; ++col) {
                const std::size_t idx = static_cast<std::size_t>(t) * c.dim + col;
                const float r0 = static_cast<float>(agg0[static_cast<std::size_t>(col)] * inv0 *
                                                    norm0_w[static_cast<std::size_t>(col)]);
                const uint16_t r0_b = seppia::f32_to_bf16(r0);
                const float r0_q = seppia::bf16_to_f32(r0_b);
                const float g0 = seppia::bf16_to_f32(o0_e[idx]);
                max_ulp0 = std::max(max_ulp0, bf16_ulp_dist(o0_e[idx], r0_b));
                num0 += static_cast<double>(g0 - r0_q) * static_cast<double>(g0 - r0_q);
                den0 += static_cast<double>(r0_q) * static_cast<double>(r0_q);
                if (c.dual_out) {
                    const float r1 = static_cast<float>(agg1[static_cast<std::size_t>(col)] * inv1 *
                                                        norm1_w[static_cast<std::size_t>(col)]);
                    const uint16_t r1_b = seppia::f32_to_bf16(r1);
                    const float r1_q = seppia::bf16_to_f32(r1_b);
                    const float g1 = seppia::bf16_to_f32(o1_e[idx]);
                    max_ulp1 = std::max(max_ulp1, bf16_ulp_dist(o1_e[idx], r1_b));
                    num1 += static_cast<double>(g1 - r1_q) * static_cast<double>(g1 - r1_q);
                    den1 += static_cast<double>(r1_q) * static_cast<double>(r1_q);
                }
            }
        }
        const double rel0 = den0 > 0.0 ? std::sqrt(num0 / den0) : 0.0;
        const double rel1 = den1 > 0.0 ? std::sqrt(num1 / den1) : 0.0;
        std::printf("  wide_res_c4[%s] dim=%d T=%d exp_c4=%d ulp0=%d rel0=%.2e ulp1=%d rel1=%.2e\n",
                    c.tag, c.dim, c.tokens, int(exp_c4), max_ulp0, rel0, max_ulp1, rel1);
        SEPPIA_TEST_CHECK(max_ulp0 <= 1);
        SEPPIA_TEST_CHECK(rel0 <= 1e-4);
        if (c.dual_out) {
            SEPPIA_TEST_CHECK(max_ulp1 <= 1);
            SEPPIA_TEST_CHECK(rel1 <= 1e-4);
        }
    }
}

void test_gdp_commit_fused_all_704_channels(Stream stream) {
    Rng rng(3202);
    const knc::GdpShape sh{
        .heads = 4,
        .qk_dim = 128,
        .v_dim = 64,
        .num_updates = 3,
        .conv_k = 4,
        .rms_eps = 1e-5f,
        .decay_min = -4.0f,
    };
    const int num_layers = 4;
    const int stash_rows = 8;
    const int ch = sh.channels();
    SEPPIA_TEST_EQ(ch, sh.heads * 704);

    {
        knc::GdpShape bad = sh;
        bad.conv_k = 3;
        kernels::TreeCommit dummy_tc{};
        auto d_tc = upload(std::vector<kernels::TreeCommit>{dummy_tc});
        knc::GdpCommitLayerArgs dummy_d{};
        auto d_desc = upload(std::vector<knc::GdpCommitLayerArgs>{dummy_d});
        SEPPIA_TEST_THROWS(
            knc::gdp_commit_all_layers(static_cast<const knc::GdpCommitLayerArgs*>(d_desc.data()),
                                       1, static_cast<const kernels::TreeCommit*>(d_tc.data()), bad,
                                       stream),
            std::runtime_error);
        kernels::SlotInput dummy_slot{};
        auto d_slot = upload(std::vector<kernels::SlotInput>{dummy_slot});
        SEPPIA_TEST_THROWS(
            knc::gdp_commit_slots_all_layers(
                static_cast<const knc::GdpCommitLayerArgs*>(d_desc.data()), 1,
                static_cast<const kernels::SlotInput*>(d_slot.data()), nullptr, nullptr, 1, bad,
                stream),
            std::runtime_error);
    }

    const std::array<std::pair<int, std::array<int16_t, 6>>, 5> cases{{
        {0, {0, 0, 0, 0, 0, 0}},
        {1, {5, 0, 0, 0, 0, 0}},
        {2, {2, 7, 0, 0, 0, 0}},
        {4, {0, 2, 5, 7, 0, 0}},
        {6, {0, 2, 5, 7, 1, 4}},
    }};

    for (const auto& [cnt, path] : cases) {
        std::vector<std::vector<uint16_t>> cin_h(num_layers);
        std::vector<std::vector<uint16_t>> a_h(num_layers);
        std::vector<std::vector<uint16_t>> b_h(num_layers);
        std::vector<std::vector<float>> neg_a_h(num_layers);
        std::vector<std::vector<float>> dt_b_h(num_layers);
        std::vector<std::vector<float>> cw_h(num_layers);
        std::vector<std::vector<float>> cs_init(num_layers);
        std::vector<std::vector<float>> rs_init(num_layers);

        std::vector<cuda::DeviceBuffer> d_cin, d_a, d_b, d_na, d_dt, d_cw, d_cs, d_rs;
        std::vector<knc::GdpCommitLayerArgs> descs(num_layers);

        for (int l = 0; l < num_layers; ++l) {
            std::vector<float> cf(static_cast<std::size_t>(stash_rows) * ch);
            std::vector<float> af(static_cast<std::size_t>(stash_rows) * sh.heads);
            std::vector<float> bf(static_cast<std::size_t>(stash_rows) * sh.num_updates * sh.heads);
            for (float& v : cf) v = static_cast<float>(0.35 * rng.normal());
            for (float& v : af) v = static_cast<float>(0.5 * rng.normal());
            for (float& v : bf) v = static_cast<float>(0.5 * rng.normal());
            cin_h[l] = to_bf16_vec(cf);
            a_h[l] = to_bf16_vec(af);
            b_h[l] = to_bf16_vec(bf);
            neg_a_h[l].resize(static_cast<std::size_t>(sh.heads));
            dt_b_h[l].resize(static_cast<std::size_t>(sh.heads));
            for (float& v : neg_a_h[l]) v = -0.25f - std::fabs(static_cast<float>(0.2 * rng.normal()));
            for (float& v : dt_b_h[l]) v = static_cast<float>(0.2 * rng.normal());
            cw_h[l].resize(static_cast<std::size_t>(ch) * 4u);
            for (float& v : cw_h[l]) v = static_cast<float>(0.25 * rng.normal());
            cs_init[l].resize(static_cast<std::size_t>(3) * ch);
            for (float& v : cs_init[l]) v = static_cast<float>(0.3 * rng.normal());
            rs_init[l].resize(static_cast<std::size_t>(sh.heads) * sh.v_dim * sh.qk_dim);
            for (float& v : rs_init[l]) v = static_cast<float>(0.15 * rng.normal());

            d_cin.push_back(upload(cin_h[l]));
            d_a.push_back(upload(a_h[l]));
            d_b.push_back(upload(b_h[l]));
            d_na.push_back(upload(neg_a_h[l]));
            d_dt.push_back(upload(dt_b_h[l]));
            d_cw.push_back(upload(cw_h[l]));
            d_cs.push_back(upload(cs_init[l]));
            d_rs.push_back(upload(rs_init[l]));

            const bool use_cs = (l != 2);
            const bool use_cw = (l == 0);
            const bool use_rs = (l != 3);
            descs[l] = knc::GdpCommitLayerArgs{
                .a_stash = use_rs ? d_a[l].data() : nullptr,
                .b_stash = use_rs ? d_b[l].data() : nullptr,
                .conv_in_stash = d_cin[l].data(),
                .conv_w = use_cw ? static_cast<const float*>(d_cw[l].data()) : nullptr,
                .neg_exp_a = use_rs ? static_cast<const float*>(d_na[l].data()) : nullptr,
                .dt_bias = use_rs ? static_cast<const float*>(d_dt[l].data()) : nullptr,
                .conv_state = use_cs ? static_cast<float*>(d_cs[l].data()) : nullptr,
                .rec_state = use_rs ? static_cast<float*>(d_rs[l].data()) : nullptr,
                .a_stride = sh.heads,
                .b_stride = sh.num_updates * sh.heads,
            };
        }

        kernels::TreeCommit tc{};
        tc.count = cnt;
        for (int s = 0; s < cnt; ++s) tc.path[s] = path[static_cast<std::size_t>(s)];
        auto d_tc = upload(std::vector<kernels::TreeCommit>{tc});
        auto d_descs = upload(descs);

        knc::gdp_commit_all_layers(static_cast<const knc::GdpCommitLayerArgs*>(d_descs.data()),
                                   num_layers, static_cast<const kernels::TreeCommit*>(d_tc.data()),
                                   sh, stream);
        CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));

        for (int l = 0; l < num_layers; ++l) {
            const bool use_cs = (l != 2);
            const bool use_cw = (l == 0);
            const bool use_rs = (l != 3);

            std::vector<double> ref_cs(cs_init[l].begin(), cs_init[l].end());
            std::vector<double> ref_rs(rs_init[l].begin(), rs_init[l].end());
            const auto cin_f = from_bf16_vec(cin_h[l]);
            const auto a_f = from_bf16_vec(a_h[l]);
            const auto b_f = from_bf16_vec(b_h[l]);

            for (int s = 0; s < cnt; ++s) {
                const int row = static_cast<int>(path[static_cast<std::size_t>(s)]);
                std::vector<double> step_qkv(static_cast<std::size_t>(ch));
                for (int c = 0; c < ch; ++c) {
                    const double x = cin_f[static_cast<std::size_t>(row) * ch + c];
                    if (use_cs && use_cw) {
                        const double acc =
                            cw_h[l][static_cast<std::size_t>(c) * 4u + 0u] * ref_cs[c] +
                            cw_h[l][static_cast<std::size_t>(c) * 4u + 1u] *
                                ref_cs[static_cast<std::size_t>(ch) + c] +
                            cw_h[l][static_cast<std::size_t>(c) * 4u + 2u] *
                                ref_cs[2u * static_cast<std::size_t>(ch) + c] +
                            cw_h[l][static_cast<std::size_t>(c) * 4u + 3u] * x;
                        const double sv = acc / (1.0 + std::exp(-acc));
                        step_qkv[static_cast<std::size_t>(c)] =
                            seppia::bf16_to_f32(seppia::f32_to_bf16(static_cast<float>(sv)));
                    } else {
                        step_qkv[static_cast<std::size_t>(c)] = x;
                    }
                    if (use_cs) {
                        ref_cs[c] = ref_cs[static_cast<std::size_t>(ch) + c];
                        ref_cs[static_cast<std::size_t>(ch) + c] =
                            ref_cs[2u * static_cast<std::size_t>(ch) + c];
                        ref_cs[2u * static_cast<std::size_t>(ch) + c] = x;
                    }
                }
                if (use_rs) {
                    const std::size_t k_off_base = static_cast<std::size_t>(sh.heads) * sh.qk_dim;
                    const std::size_t v_off_base =
                        static_cast<std::size_t>(1 + sh.num_updates) * sh.heads * sh.qk_dim;
                    for (int h = 0; h < sh.heads; ++h) {
                        const double a_raw = a_f[static_cast<std::size_t>(row) * sh.heads + h];
                        double g = static_cast<double>(neg_a_h[l][h]) *
                                   static_cast<double>(
                                       softplus_f(static_cast<float>(a_raw + dt_b_h[l][h])));
                        if (sh.decay_min < 0.0f) g = std::min(std::max(g, double(sh.decay_min)), 0.0);
                        const double dec = std::exp(g);
                        for (int vr = 0; vr < sh.v_dim; ++vr) {
                            const std::size_t rbase =
                                (static_cast<std::size_t>(h) * sh.v_dim + vr) * sh.qk_dim;
                            for (int d = 0; d < sh.qk_dim; ++d) ref_rs[rbase + d] *= dec;
                        }
                        for (int j = 0; j < sh.num_updates; ++j) {
                            const std::size_t kb =
                                k_off_base + static_cast<std::size_t>(j * sh.heads + h) * sh.qk_dim;
                            double nsq = 0.0;
                            for (int d = 0; d < sh.qk_dim; ++d) {
                                nsq += step_qkv[kb + d] * step_qkv[kb + d];
                            }
                            const double inv = 1.0 / std::sqrt(nsq + 1e-6);
                            const double beta = sigmoid_f(
                                b_f[static_cast<std::size_t>(row) * sh.num_updates * sh.heads +
                                    j * sh.heads + h]);
                            const std::size_t vb =
                                v_off_base + static_cast<std::size_t>(j * sh.heads + h) * sh.v_dim;
                            for (int vr = 0; vr < sh.v_dim; ++vr) {
                                const std::size_t rbase =
                                    (static_cast<std::size_t>(h) * sh.v_dim + vr) * sh.qk_dim;
                                double pred = 0.0;
                                for (int d = 0; d < sh.qk_dim; ++d) {
                                    pred += ref_rs[rbase + d] * (step_qkv[kb + d] * inv);
                                }
                                const double delta = beta * (step_qkv[vb + vr] - pred);
                                for (int d = 0; d < sh.qk_dim; ++d) {
                                    ref_rs[rbase + d] += delta * (step_qkv[kb + d] * inv);
                                }
                            }
                        }
                    }
                }
            }

            const auto got_cs = download<float>(d_cs[l], cs_init[l].size());
            const auto got_rs = download<float>(d_rs[l], rs_init[l].size());
            if (cnt == 0) {
                SEPPIA_TEST_CHECK(got_cs == cs_init[l]);
                SEPPIA_TEST_CHECK(got_rs == rs_init[l]);
            } else {
                for (std::size_t i = 0; i < ref_cs.size(); ++i) {
                    SEPPIA_TEST_NEAR(got_cs[i], static_cast<float>(ref_cs[i]), 1e-5f);
                }
                for (std::size_t i = 0; i < ref_rs.size(); ++i) {
                    SEPPIA_TEST_NEAR(got_rs[i], static_cast<float>(ref_rs[i]), 2e-3f);
                }
            }
        }
        std::printf("  gdp_commit_fused_704ch count=%d layers=%d: PASS\n", cnt, num_layers);
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool fast_mode = false;
    bool bench_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--fast") == 0) fast_mode = true;
        if (std::strcmp(argv[i], "--bench") == 0) bench_mode = true;
    }
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_nemochonk_gdp", [&] {
        GpuContext gpu;
        TestQ8Workspace q8_ws(gpu.stream.get());
        if (bench_mode) {
            bench_gdp_prefill_and_decode(gpu.stream.get());
            return;
        }
        test_wide_residual_kernels(fast_mode, gpu.stream.get());
        test_wide_residual_c4_cluster_and_graph(gpu);
        test_gdp_decode_prefill_and_commit(fast_mode, gpu.stream.get());
        test_gdp_commit_fused_all_704_channels(gpu.stream.get());
        test_gdp_prefill_exact_fp32_parity(fast_mode, gpu.stream.get());
        test_aux_kernels(gpu.stream.get());
        test_nemochonk_dsa_indexer_2048(gpu, 447);
        test_pass2_fused_wide_res_gdp_and_q8(gpu.stream.get());
    });
}
