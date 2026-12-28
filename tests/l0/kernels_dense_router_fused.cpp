#include "l0_harness.h"

#include "kernels/dense/dense.h"
#include "kernels/moe/moe.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace kdense = seppia::kernels::dense;
namespace kmoe = seppia::kernels::moe;

double sigmoid_f64(double x) noexcept { return 1.0 / (1.0 + std::exp(-x)); }

double softplus_sqrt_f64(double x) noexcept {
    const double sp = x > 20.0 ? x : std::log1p(std::exp(x));
    return std::sqrt(sp);
}

void ref_topk_row(const float* logits, const float* bias, int experts, int top_k,
                  RouterScore score, float scale, std::vector<int32_t>& out_idx,
                  std::vector<float>& out_wts) {
    std::vector<double> key(static_cast<std::size_t>(experts));
    std::vector<double> raw_w(static_cast<std::size_t>(experts));
    if (score == RouterScore::softmax) {
        double mx = -std::numeric_limits<double>::infinity();
        for (int e = 0; e < experts; ++e) {
            if (std::isfinite(logits[e])) mx = std::max(mx, static_cast<double>(logits[e]));
        }
        double tot = 0.0;
        for (int e = 0; e < experts; ++e) {
            if (std::isfinite(logits[e]) && std::isfinite(mx)) {
                const double p = std::exp(static_cast<double>(logits[e]) - mx);
                raw_w[e] = std::isfinite(p) ? p : 0.0;
                tot += raw_w[e];
            } else {
                raw_w[e] = 0.0;
            }
        }
        const double inv = (tot > 0.0 && std::isfinite(tot)) ? (1.0 / tot) : 0.0;
        for (int e = 0; e < experts; ++e) {
            if (std::isfinite(logits[e]) && std::isfinite(mx)) {
                raw_w[e] *= inv;
                key[e] = raw_w[e];
            } else {
                raw_w[e] = 0.0;
                key[e] = std::numeric_limits<double>::quiet_NaN();
            }
        }
    } else {
        for (int e = 0; e < experts; ++e) {
            const double l = static_cast<double>(logits[e]);
            const double b = bias != nullptr ? static_cast<double>(bias[e]) : 0.0;
            const double raw_s =
                (score == RouterScore::softplus_sqrt) ? softplus_sqrt_f64(l) : sigmoid_f64(l);
            const bool valid_s = !std::isnan(l) && std::isfinite(raw_s);
            const double s = valid_s ? raw_s : 0.0;
            const double sel =
                (score == RouterScore::normalized_sigmoid_logit_bias) ? l : s;
            const double k = sel + b;
            key[e] = (valid_s && !std::isnan(k)) ? k : std::numeric_limits<double>::quiet_NaN();
            raw_w[e] = s;
        }
    }

    std::vector<int> order(static_cast<std::size_t>(experts));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        const bool na = std::isnan(key[a]);
        const bool nb = std::isnan(key[b]);
        if (na != nb) return !na;
        if (na && nb) return a < b;
        if (key[a] != key[b]) return key[a] > key[b];
        return a < b;
    });

    out_idx.resize(static_cast<std::size_t>(top_k));
    out_wts.resize(static_cast<std::size_t>(top_k));
    double sum = 0.0;
    for (int k = 0; k < top_k; ++k) {
        out_idx[k] = order[k];
        sum += raw_w[out_idx[k]];
    }
    double mult = 0.0;
    if (score == RouterScore::softmax) {
        mult = sum > 0.0 ? (static_cast<double>(scale) / sum) : 0.0;
    } else if (score == RouterScore::sigmoid) {
        mult = (static_cast<double>(top_k) * static_cast<double>(scale)) / (sum + 1e-20);
    } else {
        mult = static_cast<double>(scale) / (sum + 1e-20);
    }
    for (int k = 0; k < top_k; ++k) {
        out_wts[k] = static_cast<float>(raw_w[out_idx[k]] * mult);
    }
}

void test_standalone_topk_edge_cases(const GpuContext& ctx) {
    const RouterScore scores[] = {
        RouterScore::sigmoid,
        RouterScore::softmax,
        RouterScore::softplus_sqrt,
        RouterScore::normalized_sigmoid_score_bias,
        RouterScore::normalized_sigmoid_logit_bias,
    };
    for (RouterScore sc : scores) {
        for (int experts : {13, 128, 250, 512, 1024}) {
            const int top_k = std::min(10, experts);
            const int m = 4;
            LockGen gen(0x709C0001ULL ^ static_cast<uint64_t>(experts * 31 + static_cast<int>(sc)));
            std::vector<float> h_logits(static_cast<std::size_t>(m) * experts);
            std::vector<float> h_bias(static_cast<std::size_t>(experts));
            for (int e = 0; e < experts; ++e) h_bias[e] = 0.15f * gen.unit();
            for (int r = 0; r < m; ++r) {
                for (int e = 0; e < experts; ++e) {
                    h_logits[static_cast<std::size_t>(r) * experts + e] = 2.0f * gen.unit();
                }
            }
            if (experts >= 512) {
                h_logits[0 * experts + 7] = 5.0f;
                h_logits[0 * experts + 263] = 5.0f;
                h_bias[7] = 0.0f;
                h_bias[263] = 0.0f;
                h_logits[1 * experts + 0] = std::numeric_limits<float>::quiet_NaN();
                h_logits[1 * experts + 256] = -0.0f;
                h_logits[1 * experts + 511] = +0.0f;
                for (int e = 0; e < experts; ++e) {
                    h_logits[2 * experts + e] = -5.0f - 0.001f * static_cast<float>(e);
                }
                h_logits[3 * experts + 11] = std::numeric_limits<float>::infinity();
                h_logits[3 * experts + 267] = -std::numeric_limits<float>::infinity();
            }

            DeviceArray<float> d_logits(h_logits);
            DeviceArray<float> d_bias(h_bias);
            DeviceArray<int32_t> d_idx(static_cast<std::size_t>(m) * top_k);
            DeviceArray<float> d_wts(static_cast<std::size_t>(m) * top_k);
            DeviceArray<int32_t> d_cnt(static_cast<std::size_t>(experts));
            d_cnt.zero(ctx.stream.get());

            kmoe::Shape shape{};
            shape.hidden = 256;
            shape.inter = 256;
            shape.experts = experts;
            shape.top_k = top_k;
            const float* bias_ptr = (sc == RouterScore::softmax) ? nullptr : d_bias.get();
            const float* h_bias_ptr = (sc == RouterScore::softmax) ? nullptr : h_bias.data();
            const float scale = (sc == RouterScore::normalized_sigmoid_score_bias) ? 2.5f : 1.0f;
            kmoe::topk(d_logits.get(), bias_ptr, m, d_idx.get(), d_wts.get(), d_cnt.get(),
                       ctx.stream.get(), shape, sc, scale);
            ctx.sync();

            const auto got_idx = d_idx.download();
            const auto got_wts = d_wts.download();
            for (int r = 0; r < m; ++r) {
                std::vector<int32_t> ref_i;
                std::vector<float> ref_w;
                ref_topk_row(h_logits.data() + static_cast<std::size_t>(r) * experts, h_bias_ptr,
                             experts, top_k, sc, scale, ref_i, ref_w);
                for (int k = 0; k < top_k; ++k) {
                    SEPPIA_TEST_EQ(got_idx[static_cast<std::size_t>(r) * top_k + k], ref_i[k]);
                    SEPPIA_TEST_NEAR(got_wts[static_cast<std::size_t>(r) * top_k + k], ref_w[k],
                                     2e-5);
                }
            }
        }
    }
}

void test_fused_router_and_graph_28_calls(const GpuContext& ctx) {
    const RouterScore scores[] = {
        RouterScore::sigmoid,
        RouterScore::softmax,
        RouterScore::softplus_sqrt,
        RouterScore::normalized_sigmoid_score_bias,
        RouterScore::normalized_sigmoid_logit_bias,
    };

    for (int hidden : {768, 6144}) {
        const int experts = 512;
        const int top_k = 10;
        LockGen gen(0xA0B10001ULL ^ static_cast<uint64_t>(hidden));
        const auto h_wf = gen.vec_bf16(static_cast<std::size_t>(experts) * hidden, 0.25f);
        std::vector<uint16_t> h_wb(h_wf.size());
        for (std::size_t i = 0; i < h_wf.size(); ++i) h_wb[i] = f32_to_bf16(h_wf[i]);
        std::vector<float> h_bias(experts);
        for (int e = 0; e < experts; ++e) h_bias[e] = 0.05f * gen.unit();

        DeviceArray<uint16_t> d_w(h_wb);
        DeviceArray<float> d_bias(h_bias);
        DeviceArray<float> d_ws_logits(static_cast<std::size_t>(8) * experts);
        DeviceArray<uint32_t> d_ws_cnt(16);
        d_ws_cnt.zero(ctx.stream.get());

        for (int m : {1, 2, 4, 8}) {
            const auto h_xf = gen.vec_bf16(static_cast<std::size_t>(m) * hidden, 0.5f);
            std::vector<uint16_t> h_xb(h_xf.size());
            for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
            DeviceArray<uint16_t> d_x(h_xb);
            DeviceArray<int32_t> d_idx(static_cast<std::size_t>(m) * top_k);
            DeviceArray<float> d_wts(static_cast<std::size_t>(m) * top_k);

            std::vector<float> ref_logits(static_cast<std::size_t>(m) * experts, 0.0f);
            for (int r = 0; r < m; ++r) {
                for (int e = 0; e < experts; ++e) {
                    double acc = 0.0;
                    for (int h = 0; h < hidden; ++h) {
                        acc += static_cast<double>(h_xf[static_cast<std::size_t>(r) * hidden + h]) *
                               static_cast<double>(h_wf[static_cast<std::size_t>(e) * hidden + h]);
                    }
                    ref_logits[static_cast<std::size_t>(r) * experts + e] = static_cast<float>(acc);
                }
            }

            for (RouterScore sc : scores) {
                if (hidden == 6144 && m != 1 && sc != RouterScore::normalized_sigmoid_score_bias) {
                    continue;
                }
                kdense::Router args{};
                args.x_bf16 = d_x.get();
                args.m = m;
                args.w_bf16 = d_w.get();
                args.bias = (sc == RouterScore::softmax) ? nullptr : d_bias.get();
                args.idx = d_idx.get();
                args.wts = d_wts.get();
                args.hidden = hidden;
                args.experts = experts;
                args.top_k = top_k;
                args.workspace = kdense::Workspace{
                    d_ws_logits.get(), d_ws_logits.bytes(), d_ws_cnt.get(), d_ws_cnt.bytes()};
                args.score = sc;
                args.routed_scaling_factor = 1.5f;

                kdense::router(args, ctx.facts, ctx.paths, ctx.stream.get());
                ctx.sync();

                const auto got_idx = d_idx.download();
                const auto got_wts = d_wts.download();
                for (int r = 0; r < m; ++r) {
                    std::vector<int32_t> ref_i;
                    std::vector<float> ref_w;
                    ref_topk_row(ref_logits.data() + static_cast<std::size_t>(r) * experts,
                                 h_bias.data(), experts, top_k, sc, 1.5f, ref_i, ref_w);
                    for (int k = 0; k < top_k; ++k) {
                        SEPPIA_TEST_EQ(got_idx[static_cast<std::size_t>(r) * top_k + k], ref_i[k]);
                        SEPPIA_TEST_NEAR(got_wts[static_cast<std::size_t>(r) * top_k + k], ref_w[k],
                                         5e-4);
                    }
                }
            }
        }
    }

    const int hidden = 768;
    const int experts = 512;
    const int top_k = 10;
    LockGen gen(0x28282828ULL);
    const auto h_wf = gen.vec_bf16(static_cast<std::size_t>(experts) * hidden, 0.25f);
    std::vector<uint16_t> h_wb(h_wf.size());
    for (std::size_t i = 0; i < h_wf.size(); ++i) h_wb[i] = f32_to_bf16(h_wf[i]);
    const auto h_xf = gen.vec_bf16(hidden, 0.5f);
    std::vector<uint16_t> h_xb(hidden);
    for (int i = 0; i < hidden; ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
    std::vector<float> h_bias(experts, 0.0f);

    DeviceArray<uint16_t> d_w(h_wb), d_x(h_xb);
    DeviceArray<float> d_bias(h_bias);
    DeviceArray<float> d_ws_logits(experts);
    DeviceArray<uint32_t> d_ws_cnt(1);
    d_ws_cnt.zero(ctx.stream.get());
    DeviceArray<int32_t> d_idx(static_cast<std::size_t>(28) * top_k);
    DeviceArray<float> d_wts(static_cast<std::size_t>(28) * top_k);

    cuda::Graph graph;
    graph.capture(ctx.stream.get(), [&] {
        for (int l = 0; l < 28; ++l) {
            kdense::Router args{};
            args.x_bf16 = d_x.get();
            args.m = 1;
            args.w_bf16 = d_w.get();
            args.bias = d_bias.get();
            args.idx = d_idx.get() + l * top_k;
            args.wts = d_wts.get() + l * top_k;
            args.hidden = hidden;
            args.experts = experts;
            args.top_k = top_k;
            args.workspace = kdense::Workspace{
                d_ws_logits.get(), d_ws_logits.bytes(), d_ws_cnt.get(), d_ws_cnt.bytes()};
            args.score = RouterScore::normalized_sigmoid_score_bias;
            args.routed_scaling_factor = 1.0f;
            kdense::router(args, ctx.facts, ctx.paths, ctx.stream.get());
        }
    });
    graph.instantiate(ctx.stream.get());
    for (int rep = 0; rep < 3; ++rep) {
        graph.launch(ctx.stream.get());
        ctx.sync();
        const auto got_idx = d_idx.download();
        const auto got_wts = d_wts.download();
        for (int l = 1; l < 28; ++l) {
            for (int k = 0; k < top_k; ++k) {
                SEPPIA_TEST_EQ(got_idx[l * top_k + k], got_idx[k]);
                SEPPIA_TEST_NEAR(got_wts[l * top_k + k], got_wts[k], 1e-6);
            }
        }
    }
    const auto final_cnt = d_ws_cnt.download();
    SEPPIA_TEST_EQ(final_cnt[0], 0u);
}

void test_exhaustive_topk_bit_exact(const GpuContext& ctx) {
    const int expert_counts[] = {1, 13, 31, 32, 64, 128, 256, 512, 768, 1024, 1025, 2048};
    const int top_ks[] = {1, 2, 4, 6, 8, 10, 16, 24, 32};
    const int ms[] = {1, 4, 16, 128};
    const RouterScore scores[] = {
        RouterScore::normalized_sigmoid_score_bias,
        RouterScore::softmax,
        RouterScore::normalized_sigmoid_logit_bias,
    };

    for (int experts : expert_counts) {
        const std::size_t max_rows = (experts <= 1024) ? 128 : 4;
        for (int top_k : top_ks) {
            if (top_k > experts) continue;
            if (experts > 1024 && top_k != 1 && top_k != 10 && top_k != 16) continue;
            for (int m : ms) {
                if (static_cast<std::size_t>(m) > max_rows) continue;
                if (m == 128 && top_k != 8 && top_k != 10 && top_k != 16) continue;
                const RouterScore sc =
                    scores[(static_cast<std::size_t>(experts) + static_cast<std::size_t>(top_k) +
                            static_cast<std::size_t>(m)) %
                           3];
                const bool zero_bias_case = ((experts + top_k) & 1) == 0;
                LockGen gen(0xBEEF0001ULL ^ static_cast<uint64_t>(experts * 131 + top_k * 17 + m));
                std::vector<float> h_logits(static_cast<std::size_t>(m) * experts);
                std::vector<float> h_bias(static_cast<std::size_t>(experts), 0.0f);
                if (!zero_bias_case) {
                    for (int e = 0; e < experts; ++e) {
                        h_bias[e] = (e % 5 == 0) ? 0.0f : 0.125f * gen.unit();
                    }
                }
                const int tie_ids[] = {0, 3, 31, 32, 35, experts - 1};
                for (int idx : tie_ids) {
                    if (idx >= 0 && idx < experts) h_bias[idx] = 0.0f;
                }
                for (int r = 0; r < m; ++r) {
                    float* row = h_logits.data() + static_cast<std::size_t>(r) * experts;
                    if (r == 1) {
                        for (int e = 0; e < experts; ++e) {
                            row[e] = zero_bias_case ? ((e & 1) == 0 ? -0.0f : +0.0f) : 1.25f;
                        }
                    } else if (r == 2) {
                        for (int e = 0; e < experts; ++e) {
                            const int tag = e & 7;
                            if (tag == 0) row[e] = -1e30f;
                            else if (tag == 1) row[e] = 1e30f;
                            else if (tag == 2) row[e] = -0.0f;
                            else if (tag == 3) row[e] = +0.0f;
                            else if (tag == 4) row[e] = -std::numeric_limits<float>::infinity();
                            else if (tag == 5) row[e] = std::numeric_limits<float>::infinity();
                            else if (tag == 6) row[e] = std::numeric_limits<float>::quiet_NaN();
                            else row[e] = -2.5f;
                        }
                    } else if (r == 3) {
                        std::fill(row, row + experts, std::numeric_limits<float>::quiet_NaN());
                    } else {
                        for (int e = 0; e < experts; ++e) {
                            row[e] = std::round(gen.unit() * 16.0f) * 0.25f;
                        }
                        for (int idx : tie_ids) {
                            if (idx >= 0 && idx < experts) row[idx] = 6.0f;
                        }
                    }
                }

                DeviceArray<float> d_logits(h_logits);
                DeviceArray<float> d_bias(h_bias);
                DeviceArray<int32_t> d_idx(static_cast<std::size_t>(m) * top_k);
                DeviceArray<float> d_wts(static_cast<std::size_t>(m) * top_k);
                DeviceArray<int32_t> d_cnt(static_cast<std::size_t>(experts));
                d_cnt.zero(ctx.stream.get());

                kmoe::Shape shape{};
                shape.hidden = 256;
                shape.inter = 256;
                shape.experts = experts;
                shape.top_k = top_k;
                const float* bias_ptr = (sc == RouterScore::softmax) ? nullptr : d_bias.get();
                const float* h_bias_ptr = (sc == RouterScore::softmax) ? nullptr : h_bias.data();
                const float scale = (sc == RouterScore::normalized_sigmoid_score_bias) ? 1.75f : 1.0f;
                kmoe::topk(d_logits.get(), bias_ptr, m, d_idx.get(), d_wts.get(), d_cnt.get(),
                           ctx.stream.get(), shape, sc, scale);
                ctx.sync();

                const auto got_idx = d_idx.download();
                const auto got_wts = d_wts.download();
                const auto got_cnt = d_cnt.download();
                std::vector<int32_t> ref_cnt(static_cast<std::size_t>(experts), 0);
                for (int r = 0; r < m; ++r) {
                    std::vector<int32_t> ref_i;
                    std::vector<float> ref_w;
                    ref_topk_row(h_logits.data() + static_cast<std::size_t>(r) * experts,
                                 h_bias_ptr, experts, top_k, sc, scale, ref_i, ref_w);
                    for (int k = 0; k < top_k; ++k) {
                        const int32_t gi = got_idx[static_cast<std::size_t>(r) * top_k + k];
                        SEPPIA_TEST_EQ(gi, ref_i[k]);
                        SEPPIA_TEST_NEAR(got_wts[static_cast<std::size_t>(r) * top_k + k], ref_w[k],
                                         2e-5);
                        ref_cnt[static_cast<std::size_t>(ref_i[k])] += 1;
                    }
                }
                for (int e = 0; e < experts; ++e) {
                    SEPPIA_TEST_EQ(got_cnt[static_cast<std::size_t>(e)],
                                   ref_cnt[static_cast<std::size_t>(e)]);
                }
            }
        }
    }

    DeviceArray<float> d_dummy_logits(std::vector<float>(8, 0.0f));
    DeviceArray<int32_t> d_dummy_idx(8);
    DeviceArray<float> d_dummy_wts(8);
    kmoe::Shape invalid_shape{};
    invalid_shape.hidden = 256;
    invalid_shape.inter = 256;
    invalid_shape.experts = 4;
    for (int bad_top_k : {0, 5}) {
        invalid_shape.top_k = bad_top_k;
        bool threw = false;
        try {
            kmoe::topk(d_dummy_logits.get(), nullptr, 1, d_dummy_idx.get(), d_dummy_wts.get(),
                       nullptr, ctx.stream.get(), invalid_shape, RouterScore::softmax, 1.0f);
        } catch (const std::exception&) {
            threw = true;
        }
        SEPPIA_TEST_CHECK(threw);
    }
}

void test_small_sm_gates_router_occupancy_guard(const GpuContext& ctx) {
    constexpr int k_h = 2304;
    constexpr int k_rank = 64;
    constexpr int k_experts = 128;
    constexpr int k_top_k = 8;
    constexpr int k_max_m = 8;
    constexpr int k_max_g = 3;

    auto to_bf16_vec = [](const std::vector<float>& src) {
        std::vector<uint16_t> out(src.size());
        for (std::size_t i = 0; i < src.size(); ++i) out[i] = f32_to_bf16(src[i]);
        return out;
    };
    auto from_bf16_vec = [](const std::vector<uint16_t>& src) {
        std::vector<float> out(src.size());
        for (std::size_t i = 0; i < src.size(); ++i) out[i] = bf16_to_f32(src[i]);
        return out;
    };
    auto prefix_rel_l2 = [](const std::vector<float>& got, const std::vector<float>& ref,
                            std::size_t n) {
        std::vector<float> g(got.begin(), got.begin() + static_cast<std::ptrdiff_t>(n));
        std::vector<double> r = to_f64(std::span<const float>(ref).first(n));
        return rel_l2(g, r);
    };

    LockGen gen(0x53700002ULL);
    auto h_in = gen.vec(static_cast<std::size_t>(k_max_g) * k_max_m * k_h, 0.5f);
    auto msg_in = gen.vec(static_cast<std::size_t>(k_max_g) * k_max_m * k_h, 0.5f);
    auto norm_w = gen.vec(static_cast<std::size_t>(k_max_g) * k_h, 0.25f, 0.75f);

    auto w_down_f = gen.vec(static_cast<std::size_t>(k_max_g) * k_rank * 2 * k_h, 0.08f);
    auto w_forget_f = gen.vec(static_cast<std::size_t>(k_max_g) * k_h * k_rank, 0.08f);
    auto w_gain_f = gen.vec(static_cast<std::size_t>(k_max_g) * k_h * k_rank, 0.08f);

    DeviceArray<float> d_h(h_in);
    DeviceArray<float> d_msg(msg_in);
    DeviceArray<float> d_norm(norm_w);
    DeviceArray<uint16_t> d_wd_bf16(to_bf16_vec(w_down_f));
    DeviceArray<uint16_t> d_wf_bf16(to_bf16_vec(w_forget_f));
    DeviceArray<uint16_t> d_wg_bf16(to_bf16_vec(w_gain_f));

    const int wd_rows = k_max_g * k_rank;
    const int wf_rows = k_max_g * k_h;
    DeviceArray<uint8_t> d_wd_i8(static_cast<std::size_t>(wd_rows) * 2 * k_h);
    DeviceArray<float> d_wd_i8_sc(wd_rows);
    DeviceArray<uint8_t> d_wf_i8(static_cast<std::size_t>(wf_rows) * k_rank);
    DeviceArray<float> d_wf_i8_sc(wf_rows);
    DeviceArray<uint8_t> d_wg_i8(static_cast<std::size_t>(wf_rows) * k_rank);
    DeviceArray<float> d_wg_i8_sc(wf_rows);
    kdense::quantize_int8_rows(d_wd_bf16.get(), wd_rows, 2 * k_h, d_wd_i8.get(), d_wd_i8_sc.get(),
                               ctx.stream.get());
    kdense::quantize_int8_rows(d_wf_bf16.get(), wf_rows, k_rank, d_wf_i8.get(), d_wf_i8_sc.get(),
                               ctx.stream.get());
    kdense::quantize_int8_rows(d_wg_bf16.get(), wf_rows, k_rank, d_wg_i8.get(), d_wg_i8_sc.get(),
                               ctx.stream.get());

    DeviceArray<uint8_t> d_wd_fp8(static_cast<std::size_t>(wd_rows) * 2 * k_h);
    DeviceArray<float> d_wd_fp8_sc(wd_rows);
    DeviceArray<uint8_t> d_wf_fp8(static_cast<std::size_t>(wf_rows) * k_rank);
    DeviceArray<float> d_wf_fp8_sc(wf_rows);
    DeviceArray<uint8_t> d_wg_fp8(static_cast<std::size_t>(wf_rows) * k_rank);
    DeviceArray<float> d_wg_fp8_sc(wf_rows);
    if (ctx.facts.has_fp8) {
        kdense::quantize_fp8_rows(d_wd_bf16.get(), wd_rows, 2 * k_h, d_wd_fp8.get(),
                                  d_wd_fp8_sc.get(), ctx.stream.get());
        kdense::quantize_fp8_rows(d_wf_bf16.get(), wf_rows, k_rank, d_wf_fp8.get(),
                                  d_wf_fp8_sc.get(), ctx.stream.get());
        kdense::quantize_fp8_rows(d_wg_bf16.get(), wf_rows, k_rank, d_wg_fp8.get(),
                                  d_wg_fp8_sc.get(), ctx.stream.get());
    }
    ctx.sync();

    const auto wb = kdense::workspace_bytes(ctx.facts, ctx.paths, k_max_m, k_experts);
    DeviceArray<uint8_t> d_scratch(wb.scratch_bytes);
    DeviceArray<uint32_t> d_counters(wb.counter_bytes / sizeof(uint32_t));
    d_counters.zero(ctx.stream.get());
    DeviceArray<uint16_t> d_out_bf16(static_cast<std::size_t>(k_max_g) * k_max_m * k_h);
    DeviceArray<float> d_out_f32(static_cast<std::size_t>(k_max_g) * k_max_m * k_h);

    std::vector<weights::QuantFormat> fmts = {weights::QuantFormat::bf16,
                                              weights::QuantFormat::int8};
    if (ctx.facts.has_fp8) fmts.push_back(weights::QuantFormat::fp8);

    const std::vector<int> sms_list = {1, 8, 16, 28, 34, 46, 48, ctx.facts.sms};
    const std::vector<gpu::GatesRouterPath> modes = {gpu::GatesRouterPath::non_coop,
                                                     gpu::GatesRouterPath::coop_grid};

    for (weights::QuantFormat fmt : fmts) {
        auto bind_weights = [&](kdense::Gates& g) {
            g.weight_format = fmt;
            if (fmt == weights::QuantFormat::bf16) {
                g.w_down = d_wd_bf16.get();
                g.w_forget = d_wf_bf16.get();
                g.w_gain = d_wg_bf16.get();
            } else if (fmt == weights::QuantFormat::int8) {
                g.w_down = d_wd_i8.get();
                g.w_forget = d_wf_i8.get();
                g.w_gain = d_wg_i8.get();
                g.w_down_scales = d_wd_i8_sc.get();
                g.w_forget_scales = d_wf_i8_sc.get();
                g.w_gain_scales = d_wg_i8_sc.get();
            } else {
                g.w_down = d_wd_fp8.get();
                g.w_forget = d_wf_fp8.get();
                g.w_gain = d_wg_fp8.get();
                g.w_down_scales = d_wd_fp8_sc.get();
                g.w_forget_scales = d_wf_fp8_sc.get();
                g.w_gain_scales = d_wg_fp8_sc.get();
            }
        };

        for (int num_gates : {1, 3}) {
            for (int m = 1; m <= k_max_m; ++m) {
                const std::size_t elems = static_cast<std::size_t>(num_gates) * m * k_h;
                kdense::Gates g{};
                g.h = d_h.get();
                g.h_shared = (num_gates == 3 && (m & 1) == 0);
                g.msg = d_msg.get();
                g.num_gates = num_gates;
                g.m = m;
                g.hidden = k_h;
                g.norm_w = d_norm.get();
                g.out_bf16 = d_out_bf16.get();
                g.out_f32 = (m & 1) ? d_out_f32.get() : nullptr;
                g.workspace = {d_scratch.get(), wb.scratch_bytes, d_counters.get(),
                               wb.counter_bytes};
                bind_weights(g);

                gpu::Facts ref_facts = ctx.facts;
                ref_facts.has_clusters = false;
                gpu::Paths ref_paths = ctx.paths;
                ref_paths.gates_router = gpu::GatesRouterPath::non_coop;
                kdense::gates(g, ref_facts, ref_paths, ctx.stream.get());
                ctx.sync();
                const std::vector<float> ref_bf16 = from_bf16_vec(d_out_bf16.download());
                const std::vector<float> ref_f32 = g.out_f32 ? d_out_f32.download()
                                                             : std::vector<float>{};

                for (int sim_sms : sms_list) {
                    if (m > 2 && m < 8 && sim_sms != 1 && sim_sms != 34 &&
                        sim_sms != ctx.facts.sms) {
                        continue;
                    }
                    for (gpu::GatesRouterPath mode : modes) {
                        gpu::Facts f = ctx.facts;
                        f.sms = sim_sms;
                        f.has_clusters = false;
                        gpu::Paths p = ctx.paths;
                        p.gates_router = mode;
                        d_out_bf16.zero(ctx.stream.get());
                        if (g.out_f32) d_out_f32.zero(ctx.stream.get());
                        kdense::gates(g, f, p, ctx.stream.get());
                        ctx.sync();
                        const std::vector<float> got_bf16 = from_bf16_vec(d_out_bf16.download());
                        SEPPIA_TEST_CHECK(prefix_rel_l2(got_bf16, ref_bf16, elems) < 5e-3);
                        if (g.out_f32) {
                            const std::vector<float> got_f32 = d_out_f32.download();
                            SEPPIA_TEST_CHECK(prefix_rel_l2(got_f32, ref_f32, elems) < 5e-4);
                        }
                    }
                }
            }
        }
    }

    auto x_rt_f = gen.vec(static_cast<std::size_t>(k_max_m) * k_h, 0.5f);
    auto w_rt_f = gen.vec(static_cast<std::size_t>(k_experts) * k_h, 0.1f);
    auto b_rt = gen.vec(k_experts, 0.2f);
    DeviceArray<uint16_t> d_x_rt(to_bf16_vec(x_rt_f));
    DeviceArray<uint16_t> d_w_rt(to_bf16_vec(w_rt_f));
    DeviceArray<float> d_b_rt(b_rt);
    DeviceArray<int32_t> d_idx_ref(static_cast<std::size_t>(k_max_m) * k_top_k);
    DeviceArray<float> d_wts_ref(static_cast<std::size_t>(k_max_m) * k_top_k);
    DeviceArray<int32_t> d_idx_got(static_cast<std::size_t>(k_max_m) * k_top_k);
    DeviceArray<float> d_wts_got(static_cast<std::size_t>(k_max_m) * k_top_k);

    for (int m : {1, 2, 4, 8}) {
        kdense::Router r{};
        r.x_bf16 = d_x_rt.get();
        r.m = m;
        r.w_bf16 = d_w_rt.get();
        r.bias = d_b_rt.get();
        r.idx = d_idx_ref.get();
        r.wts = d_wts_ref.get();
        r.workspace = {d_scratch.get(), wb.scratch_bytes, d_counters.get(), wb.counter_bytes};
        gpu::Facts rf = ctx.facts;
        rf.has_clusters = false;
        gpu::Paths rp = ctx.paths;
        rp.gates_router = gpu::GatesRouterPath::non_coop;
        kdense::router(r, rf, rp, ctx.stream.get());
        ctx.sync();
        const auto ref_idx = d_idx_ref.download();
        const auto ref_wts = d_wts_ref.download();

        for (int sim_sms : {1, 4, 8, 16, 34, ctx.facts.sms}) {
            for (bool with_counters : {true, false}) {
                for (gpu::GatesRouterPath mode : modes) {
                    if (mode == gpu::GatesRouterPath::non_coop && !with_counters) continue;
                    kdense::Router rg = r;
                    rg.idx = d_idx_got.get();
                    rg.wts = d_wts_got.get();
                    rg.workspace = {d_scratch.get(), wb.scratch_bytes,
                                    with_counters ? d_counters.get() : nullptr,
                                    with_counters ? wb.counter_bytes : 0u};
                    gpu::Facts f = ctx.facts;
                    f.sms = sim_sms;
                    f.has_clusters = false;
                    gpu::Paths p = ctx.paths;
                    p.gates_router = mode;
                    d_idx_got.zero(ctx.stream.get());
                    d_wts_got.zero(ctx.stream.get());
                    kdense::router(rg, f, p, ctx.stream.get());
                    ctx.sync();
                    const auto got_idx = d_idx_got.download();
                    const auto got_wts = d_wts_got.download();
                    for (int i = 0; i < m * k_top_k; ++i) {
                        SEPPIA_TEST_EQ(got_idx[static_cast<std::size_t>(i)],
                                       ref_idx[static_cast<std::size_t>(i)]);
                        SEPPIA_TEST_NEAR(got_wts[static_cast<std::size_t>(i)],
                                         ref_wts[static_cast<std::size_t>(i)], 2e-3);
                    }
                }
            }
        }
    }

    auto blk0_h = gen.vec(static_cast<std::size_t>(k_max_m) * k_h, 0.4f);
    auto blk1_h = gen.vec(static_cast<std::size_t>(k_max_m) * k_h, 0.4f);
    auto base_h = gen.vec(static_cast<std::size_t>(k_max_m) * k_h, 0.4f);
    auto write_h = gen.vec(static_cast<std::size_t>(k_max_m) * k_h, 0.4f);
    auto q_mix = gen.vec(4u * k_h, 0.3f);
    DeviceArray<float> d_blk0(blk0_h);
    DeviceArray<float> d_blk1(blk1_h);
    DeviceArray<float> d_base(base_h);
    DeviceArray<float> d_write(write_h);
    DeviceArray<float> d_qmix(q_mix);
    std::vector<const float*> h_ptrs = {d_blk0.get(), d_blk1.get()};
    DeviceArray<const float*> d_ptrs(h_ptrs);
    DeviceArray<float> d_part(static_cast<std::size_t>(k_max_m) * k_h);
    DeviceArray<float> d_mix_h(static_cast<std::size_t>(k_max_g) * k_max_m * k_h);
    DeviceArray<float> d_mix_msg(static_cast<std::size_t>(4) * k_max_m * k_h);
    DeviceArray<uint16_t> d_mix_bf16(static_cast<std::size_t>(k_max_m) * k_h);

    for (int m : {1, 4, 8}) {
        kdense::Mix mp{};
        mp.blocks = d_ptrs.get();
        mp.nblocks = 2;
        mp.base = d_base.get();
        mp.write = d_write.get();
        mp.partial_out = d_part.get();
        mp.queries = d_qmix.get();
        mp.queries_count = 1;
        mp.m = m;
        mp.out_f32 = d_mix_h.get();

        kdense::Mix mm = mp;
        mm.nblocks = 1;
        mm.partial_out = nullptr;
        mm.queries_count = 4;
        mm.out_f32 = d_mix_msg.get();

        kdense::Gates g3{};
        g3.h = d_mix_h.get();
        g3.h_shared = true;
        g3.msg = d_mix_msg.get();
        g3.num_gates = 3;
        g3.m = m;
        g3.hidden = k_h;
        g3.w_down = d_wd_bf16.get();
        g3.w_forget = d_wf_bf16.get();
        g3.w_gain = d_wg_bf16.get();
        g3.weight_format = weights::QuantFormat::bf16;
        g3.norm_w = d_norm.get();
        g3.out_bf16 = d_out_bf16.get();
        g3.workspace = {d_scratch.get(), wb.scratch_bytes, d_counters.get(), wb.counter_bytes};

        kdense::Gates g1 = g3;
        g1.h_shared = false;
        g1.num_gates = 1;
        g1.out_bf16 = d_mix_bf16.get();

        kdense::Router rt{};
        rt.x_bf16 = d_mix_bf16.get();
        rt.m = m;
        rt.w_bf16 = d_w_rt.get();
        rt.bias = d_b_rt.get();
        rt.idx = d_idx_got.get();
        rt.wts = d_wts_got.get();
        rt.workspace = {d_scratch.get(), wb.scratch_bytes, d_counters.get(), wb.counter_bytes};

        kdense::Mix mp_rt = mp;
        mp_rt.out_f32 = nullptr;
        mp_rt.out_bf16 = d_mix_bf16.get();
        mp_rt.norm_w = d_norm.get();

        gpu::Facts rf = ctx.facts;
        rf.has_clusters = false;
        gpu::Paths rp = ctx.paths;
        rp.gates_router = gpu::GatesRouterPath::non_coop;

        kdense::mix_pair(mp, mm, rp, ctx.stream.get());
        kdense::gates(g3, rf, rp, ctx.stream.get());
        ctx.sync();
        const auto ref_pg = from_bf16_vec(d_out_bf16.download());

        kdense::mix(mp, rp, ctx.stream.get());
        kdense::gates(g1, rf, rp, ctx.stream.get());
        kdense::router(rt, rf, rp, ctx.stream.get());
        ctx.sync();
        const auto ref_mgr_idx = d_idx_got.download();
        const auto ref_mgr_wts = d_wts_got.download();

        kdense::mix(mp_rt, rp, ctx.stream.get());
        kdense::router(rt, rf, rp, ctx.stream.get());
        ctx.sync();
        const auto ref_mr_idx = d_idx_got.download();
        const auto ref_mr_wts = d_wts_got.download();

        const std::size_t g3_elems = static_cast<std::size_t>(3) * m * k_h;
        for (int sim_sms : {1, 16, 34, ctx.facts.sms}) {
            gpu::Facts f = ctx.facts;
            f.sms = sim_sms;
            f.has_clusters = false;

            d_out_bf16.zero(ctx.stream.get());
            kdense::mix_pair_gates(mp, mm, g3, f, rp, ctx.stream.get());
            ctx.sync();
            const auto got_pg = from_bf16_vec(d_out_bf16.download());
            SEPPIA_TEST_CHECK(prefix_rel_l2(got_pg, ref_pg, g3_elems) < 5e-3);

            d_idx_got.zero(ctx.stream.get());
            d_wts_got.zero(ctx.stream.get());
            kdense::mix_gate_router(mp, g1, rt, f, rp, ctx.stream.get());
            ctx.sync();
            const auto got_mgr_idx = d_idx_got.download();
            const auto got_mgr_wts = d_wts_got.download();
            for (int i = 0; i < m * k_top_k; ++i) {
                SEPPIA_TEST_EQ(got_mgr_idx[static_cast<std::size_t>(i)],
                               ref_mgr_idx[static_cast<std::size_t>(i)]);
                SEPPIA_TEST_NEAR(got_mgr_wts[static_cast<std::size_t>(i)],
                                 ref_mgr_wts[static_cast<std::size_t>(i)], 2e-3);
            }

            d_idx_got.zero(ctx.stream.get());
            d_wts_got.zero(ctx.stream.get());
            kdense::mix_router(mp_rt, rt, f, rp, ctx.stream.get());
            ctx.sync();
            const auto got_mr_idx = d_idx_got.download();
            const auto got_mr_wts = d_wts_got.download();
            for (int i = 0; i < m * k_top_k; ++i) {
                SEPPIA_TEST_EQ(got_mr_idx[static_cast<std::size_t>(i)],
                               ref_mr_idx[static_cast<std::size_t>(i)]);
                SEPPIA_TEST_NEAR(got_mr_wts[static_cast<std::size_t>(i)],
                                 ref_mr_wts[static_cast<std::size_t>(i)], 2e-3);
            }
        }
    }
}

}  // namespace

int main() {
    if (!require_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_dense_router_fused", [] {
        GpuContext ctx;
        test_standalone_topk_edge_cases(ctx);
        test_exhaustive_topk_bit_exact(ctx);
        test_fused_router_and_graph_28_calls(ctx);
        test_small_sm_gates_router_occupancy_guard(ctx);
    });
}
