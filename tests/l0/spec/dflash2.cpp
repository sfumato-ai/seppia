#include "core/convert.h"
#include "cuda/graph.h"
#include "core/perf.h"
#include "weights/io/safetensors.h"
#include "dflash2_oracle.h"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/dense/dense.h"
#include "kernels/gdn/tree_plan.h"
#include "kernels/head/head.h"
#include "kernels/norm/norm.h"
#include "kernels/rope/rope.h"
#include "l0_harness.h"
#include "../kernels/l0_q8.h"
#include "spec/dflash2/dflash2.h"
#include "spec/plan/verify.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <numeric>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::spec::dflash2;
using namespace seppia::test::l0;

const __nv_bfloat16* bf16_c(const DeviceArray<uint16_t>& a) {
    return reinterpret_cast<const __nv_bfloat16*>(a.get());
}
__nv_bfloat16* bf16_m(DeviceArray<uint16_t>& a) {
    return reinterpret_cast<__nv_bfloat16*>(a.get());
}

std::vector<double> ref_gemv(const std::vector<float>& x, const std::vector<double>& w, int m,
                             int rows, int cols, const std::vector<float>* init = nullptr,
                             bool add = false) {
    std::vector<double> ref(static_cast<std::size_t>(m) * rows, 0.0);
    for (int mi = 0; mi < m; ++mi) {
        for (int r = 0; r < rows; ++r) {
            double acc = (add && init != nullptr)
                             ? static_cast<double>((*init)[static_cast<std::size_t>(mi) * rows + r])
                             : 0.0;
            for (int c = 0; c < cols; ++c) {
                acc += static_cast<double>(x[static_cast<std::size_t>(mi) * cols + c]) *
                       w[static_cast<std::size_t>(r) * cols + c];
            }
            ref[static_cast<std::size_t>(mi) * rows + r] = acc;
        }
    }
    return ref;
}

[[maybe_unused]] double top1_softmax_prob(const std::vector<double>& scores, int slot, int top_k, double temp) {
    const std::size_t base = static_cast<std::size_t>(slot) * top_k;
    double mx = scores[base];
    for (int c = 1; c < top_k; ++c) mx = std::max(mx, scores[base + c]);
    double z = 0.0;
    for (int c = 0; c < top_k; ++c) z += std::exp((scores[base + c] - mx) / temp);
    return 1.0 / z;
}

void test_grouped_conv(GpuContext& ctx) {
    Rng rng(101);
    const int tokens = 8, hidden = 2304, block_size = 8, taps = 2, group_size = 16;
    const int ng = hidden / group_size, delta_stride = 2 * taps * ng;

    const auto x_f = randn_bf16(rng, tokens * hidden, 0.5);
    const auto d_f = randn_bf16(rng, tokens * delta_stride, 0.25);
    const auto b_f = randn_bf16(rng, 2 * taps * hidden, 0.5);
    const auto res_f = randn_bf16(rng, tokens * hidden, 0.5);

    DeviceArray<uint16_t> x_dev(to_bf16(x_f)), d_dev(to_bf16(d_f)), b_dev(to_bf16(b_f));
    DeviceArray<uint16_t> out_dev(tokens * hidden), res_dev(to_bf16(res_f));

    spec::dflash2::kernels::grouped_conv(bf16_c(x_dev), bf16_c(d_dev), bf16_c(b_dev), bf16_m(out_dev),
                                   tokens, hidden, block_size, taps, group_size, delta_stride, 0,
                                   false, ctx.stream.get());
    spec::dflash2::kernels::grouped_conv(bf16_c(x_dev), bf16_c(d_dev),
                                   bf16_c(b_dev) + static_cast<std::size_t>(taps) * hidden,
                                   bf16_m(res_dev), tokens, hidden, block_size, taps, group_size,
                                   delta_stride, taps * ng, true, ctx.stream.get());
    ctx.sync();

    const auto x_d = to_f64(x_f), d_d = to_f64(d_f);
    const auto ref0 = grouped_conv_ref(x_d, d_d, to_f64(std::vector<float>(b_f.begin(), b_f.begin() + taps * hidden)),
                                       tokens, hidden, block_size, taps, group_size, delta_stride, 0);
    SEPPIA_TEST_CHECK((OracleCheck{"dflash2_grouped_conv_side0", 1e-2, 1e-2, 1.0})(bf16_download(out_dev), ref0));

    auto ref1 = grouped_conv_ref(x_d, d_d, to_f64(std::vector<float>(b_f.begin() + taps * hidden, b_f.end())),
                                 tokens, hidden, block_size, taps, group_size, delta_stride, taps * ng);
    for (std::size_t i = 0; i < ref1.size(); ++i) ref1[i] += static_cast<double>(res_f[i]);
    SEPPIA_TEST_CHECK((OracleCheck{"dflash2_grouped_conv_side1_add", 1.5e-2, 1.5e-2, 1.0})(bf16_download(res_dev), ref1));
}

void test_block_attention(GpuContext& ctx) {
    struct Case { int hd; int64_t prefix; int ring; int win; bool causal; uint64_t seed; const char* label; };
    for (const Case& tc : {
             Case{128, 0, 256, 256, false, 201, "dflash2_attn_d128_empty"},
             {128, 73, 256, 256, false, 202, "dflash2_attn_d128_mid"},
             {128, 619, 256, 256, false, 203, "dflash2_attn_d128_wrap"},
             {64, 150, 128, 128, false, 204, "dflash2_attn_d64_wrap"},
             {128, 0, 256, 256, true, 205, "dflash2_attn_d128_causal_empty"},
             {128, 619, 256, 256, true, 206, "dflash2_attn_d128_causal_wrap"},
             {128, 800, 512, 512, false, 207, "dflash2_attn_d128_win512"},
         }) {
        Rng rng(tc.seed);
        const int bs = 8, qh = 32, kvh = 8, qd = qh * tc.hd, kvd = kvh * tc.hd;
        const auto q_f = randn_bf16(rng, bs * qd, 0.35), kb_f = randn_bf16(rng, bs * kvd, 0.35),
                   vb_f = randn_bf16(rng, bs * kvd, 0.35), kr_f = randn_bf16(rng, tc.ring * kvd, 0.35),
                   vr_f = randn_bf16(rng, tc.ring * kvd, 0.35);
        DeviceArray<uint16_t> q_d(to_bf16(q_f)), kb_d(to_bf16(kb_f)), vb_d(to_bf16(vb_f)),
            kr_d(to_bf16(kr_f)), vr_d(to_bf16(vr_f)), out_d(bs * qd), out_sp_d(bs * qd);
        DeviceArray<int64_t> pos_d(std::vector<int64_t>{tc.prefix});
        const std::size_t ws_b = spec::dflash2::kernels::block_attention_scratch_bytes(bs, qh, kvh, tc.hd);
        DeviceArray<float> ws_d(ws_b / sizeof(float));

        spec::dflash2::kernels::block_attention(bf16_c(q_d), bf16_c(kb_d), bf16_c(vb_d), bf16_c(kr_d), bf16_c(vr_d),
                                          bf16_m(out_d), bs, qh, kvh, tc.hd, pos_d.get(), 0, tc.ring, tc.win,
                                          tc.causal, ctx.stream.get());
        spec::dflash2::kernels::block_attention(bf16_c(q_d), bf16_c(kb_d), bf16_c(vb_d), bf16_c(kr_d), bf16_c(vr_d),
                                          bf16_m(out_sp_d), bs, qh, kvh, tc.hd, pos_d.get(), 0, tc.ring, tc.win,
                                          tc.causal, ctx.stream.get(), ws_d.get(), ws_b);
        ctx.sync();
        const auto ref = block_attention_ref(to_f64(q_f), to_f64(kb_f), to_f64(vb_f), to_f64(kr_f), to_f64(vr_f),
                                             bs, qh, kvh, tc.hd, tc.prefix, tc.ring, tc.win, tc.causal);
        OracleCheck chk{tc.label, 1.5e-2, 1e-2, 1.0};
        SEPPIA_TEST_CHECK(chk(bf16_download(out_d), ref) && chk(bf16_download(out_sp_d), ref));
    }
}

void test_topk_candidates(GpuContext& ctx) {
    Rng rng(301);
    const int rows = 7, valid_vocab = 200058, row_stride = 200064;
    std::vector<float> logits(static_cast<std::size_t>(rows) * row_stride, 0.0f);
    for (int r = 0; r < rows; ++r) {
        const std::size_t base = static_cast<std::size_t>(r) * row_stride;
        for (int c = 0; c < valid_vocab; ++c) logits[base + c] = static_cast<float>(rng.normal() * 4.0);
        logits[base + 100] = 25.0f;
        logits[base + 50000] = 25.0f;
        for (int c = valid_vocab; c < row_stride; ++c) logits[base + c] = 1e6f;
    }
    DeviceArray<float> logits_dev(logits);
    for (int top_k : {1, 16, 24, 32}) {
        DeviceArray<float> sv(static_cast<std::size_t>(rows) * k_topk_chunks * top_k),
            uvals(static_cast<std::size_t>(rows) * top_k);
        DeviceArray<int32_t> si(static_cast<std::size_t>(rows) * k_topk_chunks * top_k),
            cids(static_cast<std::size_t>(rows) * top_k);
        spec::dflash2::kernels::topk_candidates(logits_dev.get(), rows, valid_vocab, row_stride, top_k, 1.0f, 0.0f,
                                          sv.get(), si.get(), cids.get(), uvals.get(), ctx.stream.get());
        ctx.sync();
        const auto got_ids = cids.download();
        const auto got_vals = uvals.download();
        for (int r = 0; r < rows; ++r) {
            std::vector<int32_t> order(static_cast<std::size_t>(valid_vocab));
            std::iota(order.begin(), order.end(), 0);
            const float* rp = logits.data() + static_cast<std::size_t>(r) * row_stride;
            std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [rp](int32_t a, int32_t b) {
                return rp[a] != rp[b] ? rp[a] > rp[b] : a < b;
            });
            for (int k = 0; k < top_k; ++k) {
                const std::size_t idx = static_cast<std::size_t>(r) * top_k + k;
                SEPPIA_TEST_CHECK(got_ids[idx] < valid_vocab);
                SEPPIA_TEST_EQ(got_ids[idx], order[static_cast<std::size_t>(k)]);
                SEPPIA_TEST_NEAR(got_vals[idx], rp[order[static_cast<std::size_t>(k)]], 1e-6);
            }
        }
    }
}

void run_gemv_topk_case(GpuContext& ctx, const DeviceArray<uint16_t>& x_dev, const weights::Dense& w,
                        int m, int k, int valid_vocab, int top_k, float mult, float cap) {
    const int n_blocks = seppia::kernels::dense::gemv_topk_blocks(valid_vocab);
    DeviceArray<float> fsv(static_cast<std::size_t>(m) * n_blocks * top_k),
        fvals(static_cast<std::size_t>(m) * top_k), logits(static_cast<std::size_t>(m) * w.rows),
        rsv(static_cast<std::size_t>(m) * k_topk_chunks * top_k), rvals(static_cast<std::size_t>(m) * top_k);
    DeviceArray<int32_t> fsi(static_cast<std::size_t>(m) * n_blocks * top_k),
        fids(static_cast<std::size_t>(m) * top_k), rsi(static_cast<std::size_t>(m) * k_topk_chunks * top_k),
        rids(static_cast<std::size_t>(m) * top_k);

    TestQ8Workspace q8_ws(ctx.stream.get());
    seppia::kernels::dense::gemv_topk(x_dev.get(), m, k, w, valid_vocab, top_k, fsv.get(), fsi.get(),
                                      ctx.facts, ctx.paths, ctx.stream.get());
    spec::dflash2::kernels::topk_merge(fsv.get(), fsi.get(), m, n_blocks, top_k, mult, cap, fids.get(),
                                 fvals.get(), ctx.stream.get());
    for (int row_off = 0; row_off < m; row_off += 8) {
        const int chunk = std::min(8, m - row_off);
        seppia::kernels::dense::gemv(
            x_dev.get() + static_cast<std::size_t>(row_off) * static_cast<std::size_t>(k), chunk, k,
            w, logits.get() + static_cast<std::size_t>(row_off) * static_cast<std::size_t>(w.rows),
            ctx.facts, ctx.paths, ctx.stream.get(), q8_ws.view());
    }
    spec::dflash2::kernels::topk_candidates(logits.get(), m, valid_vocab, w.rows, top_k, mult, cap, rsv.get(),
                                      rsi.get(), rids.get(), rvals.get(), ctx.stream.get());
    ctx.sync();

    const auto gids = fids.download(), eids = rids.download();
    const auto gvals = fvals.download(), evals = rvals.download();
    for (std::size_t i = 0; i < gids.size(); ++i) {
        SEPPIA_TEST_CHECK(gids[i] >= 0 && gids[i] < valid_vocab);
        SEPPIA_TEST_EQ(gids[i], eids[i]);
        SEPPIA_TEST_NEAR(gvals[i], evals[i], 1e-4);
    }
}

void test_gemv_topk(GpuContext& ctx) {
    Rng rng(351);
    const int k = 2304, padded = 4224, valid = 4150, top_k = 16;
    auto w_f = randn_bf16(rng, padded * k, 0.25);
    for (int r = valid; r < padded; ++r) {
        for (int c = 0; c < k; ++c) w_f[static_cast<std::size_t>(r) * k + c] = (r % 2 == 0) ? 8.0f : -8.0f;
    }
    DeviceArray<uint16_t> w_bf16_dev(to_bf16(w_f));
    DeviceArray<uint8_t> i8_q(static_cast<std::size_t>(padded) * k), fp8_q(static_cast<std::size_t>(padded) * k);
    DeviceArray<float> i8_s(padded), fp8_s(padded);
    seppia::kernels::dense::quantize_int8_rows(w_bf16_dev.get(), padded, k, i8_q.get(), i8_s.get(), ctx.stream.get());
    seppia::kernels::dense::quantize_fp8_rows(w_bf16_dev.get(), padded, k, fp8_q.get(), fp8_s.get(), ctx.stream.get());

    const weights::Dense ws[] = {
        {w_bf16_dev.get(), nullptr, nullptr, nullptr, padded, k, 0, weights::QuantFormat::bf16},
        {i8_q.get(), i8_s.get(), nullptr, nullptr, padded, k, 0, weights::QuantFormat::int8},
        {fp8_q.get(), fp8_s.get(), nullptr, nullptr, padded, k, 0, weights::QuantFormat::fp8},
    };
    for (int m : {7, 14, 28, 32}) {
        const auto x_f = randn_bf16(rng, m * k, 0.3);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        for (float cap : {0.0f, 30.0f}) {
            for (const auto& w : ws) run_gemv_topk_case(ctx, x_dev, w, m, k, valid, top_k, 1.0f, cap);
        }
    }
}

void test_gemv_dflash2_shapes(GpuContext& ctx) {
    Rng rng(361);
    const int m = 8, n = 256;
    for (int k : {4096, 6912}) {
        const auto x_f = randn_bf16(rng, m * k, 0.25), w_f = randn_bf16(rng, n * k, 0.25);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f)), w_dev(to_bf16(w_f)), w_i8_deq(static_cast<std::size_t>(n) * k);
        DeviceArray<uint8_t> w_i8_q(static_cast<std::size_t>(n) * k);
        DeviceArray<float> w_i8_s(n), out_bf16(m * n), out_i8(m * n);

        const weights::Dense wb{w_dev.get(), nullptr, nullptr, nullptr, n, k, 0, weights::QuantFormat::bf16};
        const weights::Dense wi{w_i8_q.get(), w_i8_s.get(), nullptr, nullptr, n, k, 0, weights::QuantFormat::int8};
        TestQ8Workspace q8_ws(ctx.stream.get());
        seppia::kernels::dense::gemv(x_dev.get(), m, k, wb, out_bf16.get(), ctx.facts, ctx.paths,
                                     ctx.stream.get(), q8_ws.view());
        seppia::kernels::dense::quantize_int8_rows(w_dev.get(), n, k, w_i8_q.get(), w_i8_s.get(), ctx.stream.get());
        seppia::kernels::dense::gemv(x_dev.get(), m, k, wi, out_i8.get(), ctx.facts, ctx.paths,
                                     ctx.stream.get(), q8_ws.view());
        seppia::kernels::dense::dequant_rows(wi, w_i8_deq.get(), ctx.stream.get());
        ctx.sync();

        const auto w_i8_d = to_f64(bf16_download(w_i8_deq));
        SEPPIA_TEST_CHECK((OracleCheck{"dflash2_gemv_bf16", 2e-2, 2e-2, 1.0})(
            out_bf16.download(), ref_gemv(x_f, to_f64(w_f), m, n, k)));
        SEPPIA_TEST_CHECK((OracleCheck{"dflash2_gemv_int8", 2e-2, 2e-2, 1.0})(
            out_i8.download(), ref_gemv(x_f, w_i8_d, m, n, k)));
    }
}

void test_selector_walk(GpuContext& ctx) {
    Rng rng(401);
    const int slots = 7, top_k = 16, rank = 256, vocab = 2048;
    const int32_t anchor = 42;
    std::vector<int32_t> cand_ids(slots * top_k);
    for (int i = 0; i < slots * top_k; ++i) cand_ids[i] = static_cast<int32_t>(rng.next() % vocab);
    const auto unary_f = randn(rng, slots * top_k, 3.0);
    const auto h_f = randn_bf16(rng, slots * rank, 0.3), pred_f = randn_bf16(rng, vocab * rank, 0.3),
               succ_f = randn_bf16(rng, vocab * rank, 0.3);

    DeviceArray<int32_t> cand_dev(cand_ids), out_toks(slots), out_cnt(1);
    DeviceArray<float> unary_dev(unary_f), out_conf(slots);
    DeviceArray<uint16_t> h_dev(to_bf16(h_f)), pred_dev(to_bf16(pred_f)), succ_dev(to_bf16(succ_f));
    const weights::Dense pred_bf16{pred_dev.get(), nullptr, nullptr, nullptr, vocab, rank, 0, weights::QuantFormat::bf16};
    const weights::Dense succ_bf16{succ_dev.get(), nullptr, nullptr, nullptr, vocab, rank, 0, weights::QuantFormat::bf16};
    const auto ref_greedy = selector_walk_ref(cand_ids, to_f64(unary_f), to_f64(h_f), to_f64(pred_f),
                                              to_f64(succ_f), anchor, slots, top_k, rank, 30.0, 0.0, 0);

    std::vector<float> conf_t0;
    for (const auto& tc : {std::pair{0.0f, 0.0f}, {0.7f, 0.0f}, {0.0f, 0.35f}}) {
        spec::dflash2::kernels::selector_walk(cand_dev.get(), unary_dev.get(), bf16_c(h_dev), pred_bf16, succ_bf16,
                                        nullptr, anchor, nullptr, tc.first, slots, top_k, rank, 30.0f,
                                        out_toks.get(), out_cnt.get(), out_conf.get(), tc.second, ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_EQ(out_cnt.download()[0], slots);
        SEPPIA_TEST_CHECK(out_toks.download() == ref_greedy.tokens);
        const auto conf = out_conf.download();
        if (tc.second > 0.0f) {
            for (int s = 0; s < slots; ++s) SEPPIA_TEST_EQ(conf[s], conf_t0[s] > tc.second ? 1.0f : 0.0f);
        } else {
            for (int s = 0; s < slots; ++s) {
                const double t =
                    tc.first > 0.0f
                        ? static_cast<double>(tc.first) *
                              std::clamp<double>(static_cast<double>(k_draft_temp_scale) +
                                                     static_cast<double>(s) *
                                                         static_cast<double>(k_slot_tau_slope),
                                                 0.05, 4.0)
                        : 1.0;
                SEPPIA_TEST_NEAR(conf[s], top1_softmax_prob(ref_greedy.scores, s, top_k, t), 1e-3);
            }
            if (tc.first == 0.0f) conf_t0 = conf;
        }
    }

    DeviceArray<uint8_t> pq8(vocab * rank), sq8(vocab * rank);
    DeviceArray<float> ps8(vocab), ss8(vocab), zero_u_dev(std::vector<float>(slots * top_k, 0.0f));
    seppia::kernels::dense::quantize_int8_rows(pred_dev.get(), vocab, rank, pq8.get(), ps8.get(), ctx.stream.get());
    seppia::kernels::dense::quantize_int8_rows(succ_dev.get(), vocab, rank, sq8.get(), ss8.get(), ctx.stream.get());
    const weights::Dense pred_i8{pq8.get(), ps8.get(), nullptr, nullptr, vocab, rank, 0, weights::QuantFormat::int8};
    const weights::Dense succ_i8{sq8.get(), ss8.get(), nullptr, nullptr, vocab, rank, 0, weights::QuantFormat::int8};
    const auto ref_sel_only = selector_walk_ref(cand_ids, std::vector<double>(slots * top_k, 0.0), to_f64(h_f),
                                                to_f64(pred_f), to_f64(succ_f), anchor, slots, top_k, rank, 30.0, 0.0, 0);
    spec::dflash2::kernels::selector_walk(cand_dev.get(), zero_u_dev.get(), bf16_c(h_dev), pred_i8, succ_i8,
                                    nullptr, anchor, nullptr, 0.0f, slots, top_k, rank, 30.0f,
                                    out_toks.get(), out_cnt.get(), nullptr, 0.0f, ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_CHECK(out_toks.download() == ref_sel_only.tokens);

    DeviceArray<uint32_t> pq4(vocab * (rank / 8)), sq4(vocab * (rank / 8));
    DeviceArray<uint16_t> ps4(vocab * (rank / 128)), ss4(vocab * (rank / 128));
    spec::dflash2::kernels::quantize_int4_g128(bf16_c(pred_dev), vocab, rank, pq4.get(), ps4.get(), ctx.stream.get());
    spec::dflash2::kernels::quantize_int4_g128(bf16_c(succ_dev), vocab, rank, sq4.get(), ss4.get(), ctx.stream.get());
    const weights::Dense pred_i4{pq4.get(), ps4.get(), nullptr, nullptr, vocab, rank, 128, weights::QuantFormat::int4};
    const weights::Dense succ_i4{sq4.get(), ss4.get(), nullptr, nullptr, vocab, rank, 128, weights::QuantFormat::int4};
    spec::dflash2::kernels::selector_walk(cand_dev.get(), unary_dev.get(), bf16_c(h_dev), pred_i4, succ_i4,
                                    nullptr, anchor, nullptr, 0.0f, slots, top_k, rank, 30.0f,
                                    out_toks.get(), out_cnt.get(), out_conf.get(), 0.0f, ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_EQ(out_cnt.download()[0], slots);
    SEPPIA_TEST_CHECK(out_toks.download() == ref_greedy.tokens);

    std::vector<int32_t> unique_cands(slots * top_k);
    for (int s = 0; s < slots; ++s) {
        for (int c = 0; c < top_k; ++c) unique_cands[s * top_k + c] = (s * 37 + c * 19 + 3) % vocab;
    }
    DeviceArray<int32_t> ucand_dev(unique_cands), topk_dev(std::vector<int32_t>{10}),
        sp_ids_dev(slots * k_max_top_k);
    DeviceArray<float> temp_dev(std::vector<float>{1.0f}), topp_dev(std::vector<float>{0.90f}),
        sp_probs_dev(slots * k_max_top_k);
    DeviceArray<uint64_t> seed_dev(1);
    const auto pred_d = to_f64(pred_f), succ_d = to_f64(succ_f), h_d = to_f64(h_f), unary_d = to_f64(unary_f);

    std::vector<double> slot0_ref_p(top_k, 0.0);
    std::vector<int32_t> slot0_ref_id(top_k, -1);
    std::vector<long> slot0_counts(top_k, 0);
    const int trials = 2000;
    for (int t = 0; t < trials; ++t) {
        seed_dev.upload(std::vector<uint64_t>{static_cast<uint64_t>(t + 1) * 0x9E3779B97F4A7C15ULL});
        spec::dflash2::kernels::selector_walk(ucand_dev.get(), unary_dev.get(), bf16_c(h_dev), pred_bf16, succ_bf16,
                                        nullptr, anchor, temp_dev.get(), 0.0f, slots, top_k, rank, 30.0f,
                                        out_toks.get(), out_cnt.get(), out_conf.get(), 0.0f, ctx.stream.get(),
                                        topk_dev.get(), topp_dev.get(), seed_dev.get(), sp_ids_dev.get(),
                                        sp_probs_dev.get());
        ctx.sync();
        const auto toks = out_toks.download();
        if (t == 0) {
            const auto sp_ids = sp_ids_dev.download();
            const auto sp_p = sp_probs_dev.download();
            int32_t pred_tok = anchor;
            for (int s = 0; s < slots; ++s) {
                std::vector<std::pair<double, int32_t>> sc(top_k);
                for (int c = 0; c < top_k; ++c) {
                    const int32_t cid = unique_cands[s * top_k + c];
                    double dot = 0.0;
                    for (int r = 0; r < rank; ++r) {
                        dot += h_d[s * rank + r] * pred_d[pred_tok * rank + r] * succ_d[cid * rank + r];
                    }
                    sc[c] = {30.0 * std::tanh((unary_d[s * top_k + c] + dot) / 30.0), cid};
                }
                std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) {
                    return a.first != b.first ? a.first > b.first : a.second < b.second;
                });
                std::vector<double> rp(top_k, 0.0);
                const double t_slot =
                    std::clamp<double>(static_cast<double>(k_draft_temp_scale) +
                                           static_cast<double>(s) *
                                               static_cast<double>(k_slot_tau_slope),
                                       0.05, 4.0);
                double z = 0.0, cdf = 0.0, z2 = 0.0;
                for (int c = 0; c < 10; ++c) {
                    rp[c] = std::exp((sc[c].first - sc[0].first) / t_slot);
                    z += rp[c];
                }
                for (int c = 0; c < 10; ++c) {
                    rp[c] /= z;
                    const bool keep = (c == 0) || (cdf < 0.90);
                    cdf += rp[c];
                    if (!keep) rp[c] = 0.0;
                    z2 += rp[c];
                }
                for (int c = 0; c < 10; ++c) rp[c] /= z2;
                double sum_got = 0.0;
                bool chosen_in_support = false;
                for (int c = 0; c < top_k; ++c) {
                    const std::size_t off = static_cast<std::size_t>(s) * k_max_top_k + c;
                    sum_got += sp_p[off];
                    SEPPIA_TEST_NEAR(sp_p[off], rp[c], 1e-3);
                    const int32_t want_id = (rp[c] > 0.0) ? sc[c].second : -1;
                    SEPPIA_TEST_EQ(sp_ids[off], want_id);
                    if (sp_ids[off] == toks[s] && sp_p[off] > 0.0f) chosen_in_support = true;
                    if (s == 0) { slot0_ref_p[c] = rp[c]; slot0_ref_id[c] = want_id; }
                }
                SEPPIA_TEST_NEAR(sum_got, 1.0, 1e-4);
                SEPPIA_TEST_CHECK(chosen_in_support);
                pred_tok = toks[s];
            }
        }
        bool matched = false;
        for (int c = 0; c < top_k; ++c) {
            if (slot0_ref_id[c] == toks[0] && slot0_ref_p[c] > 0.0) { ++slot0_counts[c]; matched = true; break; }
        }
        SEPPIA_TEST_CHECK(matched);
    }
    for (int c = 0; c < top_k; ++c) {
        if (slot0_ref_p[c] > 0.0) {
            const double freq = static_cast<double>(slot0_counts[c]) / trials;
            const double sd = std::sqrt(slot0_ref_p[c] * (1.0 - slot0_ref_p[c]) / trials + 1e-12);
            SEPPIA_TEST_CHECK(std::fabs(freq - slot0_ref_p[c]) < 5.0 * sd);
        }
    }

    DeviceArray<uint16_t> zero_h_dev(std::vector<uint16_t>(slots * rank, 0u));
    auto run_adaptive = [&](const std::vector<float>& u_logits, float step_cost, float c0, float temp) {
        DeviceArray<float> u_dev(u_logits), t_dev(std::vector<float>{temp}), tp_dev(std::vector<float>{0.95f});
        DeviceArray<int32_t> tk_dev(std::vector<int32_t>{top_k});
        DeviceArray<uint64_t> sd_dev(std::vector<uint64_t>{12345ULL});
        spec::dflash2::kernels::selector_walk(cand_dev.get(), u_dev.get(), bf16_c(zero_h_dev), pred_bf16, succ_bf16,
                                        nullptr, anchor, t_dev.get(), temp, slots, top_k, rank, 0.0f,
                                        out_toks.get(), out_cnt.get(), out_conf.get(), 0.0f, ctx.stream.get(),
                                        tk_dev.get(), tp_dev.get(), sd_dev.get(), sp_ids_dev.get(),
                                        sp_probs_dev.get(), step_cost, c0);
        ctx.sync();
        return out_cnt.download()[0];
    };
    std::vector<float> sharp_u(slots * top_k, 0.0f), flat_u(slots * top_k, 0.0f), decay_u(slots * top_k, 0.0f);
    for (int s = 0; s < slots; ++s) sharp_u[s * top_k] = 12.0f;
    decay_u[0] = 12.0f;
    decay_u[top_k] = 12.0f;
    SEPPIA_TEST_EQ(run_adaptive(sharp_u, 0.095f, 0.80f, 0.0f), slots);
    SEPPIA_TEST_EQ(run_adaptive(flat_u, 0.095f, 0.80f, 0.0f), 0);
    SEPPIA_TEST_EQ(run_adaptive(flat_u, 0.095f, 0.0f, 0.0f), 1);
    SEPPIA_TEST_EQ(run_adaptive(decay_u, 0.095f, 0.80f, 0.0f), 2);
    SEPPIA_TEST_EQ(run_adaptive(decay_u, 0.095f, 0.80f, 0.8f), 2);
}

void test_selector_uva_codebooks(GpuContext& ctx) {
    test::ScopedEnv clear_pin_env("SEPPIA_HOST_PIN_LIMIT_MB", nullptr);
    Rng rng(409);
    const int slots = 7, top_k = 16, rank = 256, vocab = 2048;
    const int32_t anchor = 37;
    std::vector<int32_t> cand_ids(slots * top_k);
    for (int s = 0; s < slots; ++s) {
        for (int c = 0; c < top_k; ++c) cand_ids[s * top_k + c] = (s * 71 + c * 29 + 11) % vocab;
    }
    DeviceArray<int32_t> cand_dev(cand_ids), topk_dev(std::vector<int32_t>{12});
    DeviceArray<float> unary_dev(randn(rng, slots * top_k, 2.5)), temp_dev(std::vector<float>{0.7f}),
        topp_dev(std::vector<float>{0.92f});
    DeviceArray<uint64_t> seed_dev(std::vector<uint64_t>{0x123456789ABCDEF0ULL});
    DeviceArray<uint16_t> h_dev(to_bf16(randn_bf16(rng, slots * rank, 0.35))),
        pred_bf16(to_bf16(randn_bf16(rng, vocab * rank, 0.3))),
        succ_bf16(to_bf16(randn_bf16(rng, vocab * rank, 0.3)));
    DeviceArray<uint8_t> pq8(vocab * rank), sq8(vocab * rank);
    DeviceArray<float> ps8(vocab), ss8(vocab);
    seppia::kernels::dense::quantize_int8_rows(pred_bf16.get(), vocab, rank, pq8.get(), ps8.get(), ctx.stream.get());
    seppia::kernels::dense::quantize_int8_rows(succ_bf16.get(), vocab, rank, sq8.get(), ss8.get(), ctx.stream.get());
    DeviceArray<uint32_t> pq4(vocab * (rank / 8)), sq4(vocab * (rank / 8));
    DeviceArray<uint16_t> ps4(vocab * (rank / 128)), ss4(vocab * (rank / 128));
    spec::dflash2::kernels::quantize_int4_g128(bf16_c(pred_bf16), vocab, rank, pq4.get(), ps4.get(), ctx.stream.get());
    spec::dflash2::kernels::quantize_int4_g128(bf16_c(succ_bf16), vocab, rank, sq4.get(), ss4.get(), ctx.stream.get());
    ctx.sync();

    struct FmtCase { weights::QuantFormat fmt; weights::Dense pv, sv; std::size_t db, sb; };
    const FmtCase cases[] = {
        {weights::QuantFormat::bf16,
         {pred_bf16.get(), nullptr, nullptr, nullptr, vocab, rank, 0, weights::QuantFormat::bf16},
         {succ_bf16.get(), nullptr, nullptr, nullptr, vocab, rank, 0, weights::QuantFormat::bf16},
         pred_bf16.bytes(), 0},
        {weights::QuantFormat::int8,
         {pq8.get(), ps8.get(), nullptr, nullptr, vocab, rank, 0, weights::QuantFormat::int8},
         {sq8.get(), ss8.get(), nullptr, nullptr, vocab, rank, 0, weights::QuantFormat::int8},
         pq8.bytes(), ps8.bytes()},
        {weights::QuantFormat::int4,
         {pq4.get(), ps4.get(), nullptr, nullptr, vocab, rank, 128, weights::QuantFormat::int4},
         {sq4.get(), ss4.get(), nullptr, nullptr, vocab, rank, 128, weights::QuantFormat::int4},
         pq4.bytes(), ps4.bytes()},
    };
    struct WalkOut {
        DeviceArray<int32_t> toks, cnt, sp_ids;
        DeviceArray<float> conf, sp_probs;
        explicit WalkOut(int n) : toks(n), cnt(1), sp_ids(n * k_max_top_k), conf(n), sp_probs(n * k_max_top_k) {}
        void poison(Stream s) {
            toks.poison(0xAA, s); cnt.poison(0xAA, s); conf.poison(0xAA, s);
            sp_ids.poison(0xAA, s); sp_probs.poison(0xAA, s);
        }
    };
    WalkOut ref_w(slots), uva_w(slots);
    DeviceArray<DeviceParams> ref_p(1), uva_p(1);
    SuffixHint hint{};
    hint.match_len = 8; hint.count = 3;
    hint.tokens[0] = cand_ids[0]; hint.tokens[1] = cand_ids[top_k]; hint.tokens[2] = cand_ids[2 * top_k];

    for (const FmtCase& fc : cases) {
        std::size_t cur = 0;
        auto place = [&](std::size_t b) {
            const std::size_t off = cur;
            if (b > 0) cur = math::align_up(cur + b, std::size_t{256});
            return off;
        };
        const std::size_t pdo = place(fc.db), pso = place(fc.sb), sdo = place(fc.db), sso = place(fc.sb);
        auto pinned = cuda::try_pin(cur);
        SEPPIA_TEST_CHECK(pinned.has_value() && pinned->device_ptr() != nullptr);
        std::byte* hb = pinned->data();
        auto* db = static_cast<std::byte*>(pinned->device_ptr());
        CUDA_CHECK(cudaMemcpy(hb + pdo, fc.pv.data, fc.db, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hb + sdo, fc.sv.data, fc.db, cudaMemcpyDeviceToHost));
        if (fc.sb > 0) {
            CUDA_CHECK(cudaMemcpy(hb + pso, fc.pv.scales, fc.sb, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hb + sso, fc.sv.scales, fc.sb, cudaMemcpyDeviceToHost));
        }
        const weights::Dense p_uva{db + pdo, fc.sb > 0 ? db + pso : nullptr, nullptr, nullptr, vocab, rank, fc.pv.group_elems, fc.fmt};
        const weights::Dense s_uva{db + sdo, fc.sb > 0 ? db + sso : nullptr, nullptr, nullptr, vocab, rank, fc.sv.group_elems, fc.fmt};

        for (bool stoch : {false, true}) {
            auto launch = [&](const weights::Dense& p, const weights::Dense& s, WalkOut& o) {
                spec::dflash2::kernels::selector_walk(cand_dev.get(), unary_dev.get(), bf16_c(h_dev), p, s, nullptr, anchor,
                                                stoch ? temp_dev.get() : nullptr, 0.0f, slots, top_k, rank, 30.0f,
                                                o.toks.get(), o.cnt.get(), o.conf.get(), 0.0f, ctx.stream.get(),
                                                stoch ? topk_dev.get() : nullptr, stoch ? topp_dev.get() : nullptr,
                                                stoch ? seed_dev.get() : nullptr, stoch ? o.sp_ids.get() : nullptr,
                                                stoch ? o.sp_probs.get() : nullptr, stoch ? 0.0f : 0.095f, stoch ? 0.0f : 0.80f);
            };
            ref_w.poison(ctx.stream.get());
            launch(fc.pv, fc.sv, ref_w);
            ctx.sync();
            const auto wt = ref_w.toks.download(), wc = ref_w.cnt.download(), wsi = ref_w.sp_ids.download();
            const auto wcf = ref_w.conf.download(), wsp = ref_w.sp_probs.download();
            auto launch_uva = [&] { launch(p_uva, s_uva, uva_w); };
            cuda::Graph g;
            g.capture(ctx.stream.get(), launch_uva);
            g.instantiate(ctx.stream.get());
            for (int mode = 0; mode < 3; ++mode) {
                uva_w.poison(ctx.stream.get());
                if (mode == 0) launch_uva(); else g.launch(ctx.stream.get());
                ctx.sync();
                const auto gcf = uva_w.conf.download();
                SEPPIA_TEST_CHECK(uva_w.cnt.download() == wc && uva_w.toks.download() == wt &&
                                  std::memcmp(gcf.data(), wcf.data(), wcf.size() * sizeof(float)) == 0);
                if (stoch) {
                    const auto gsp = uva_w.sp_probs.download();
                    SEPPIA_TEST_CHECK(uva_w.sp_ids.download() == wsi &&
                                      std::memcmp(gsp.data(), wsp.data(), wsp.size() * sizeof(float)) == 0);
                }
            }
        }
        for (float tt : {0.0f, 0.7f}) {
            auto reset_p = [&](DeviceArray<DeviceParams>& dst) {
                dst.zero(ctx.stream.get());
                spec::dflash2::kernels::set_params(
                    dst.get(), anchor, nullptr, 0, slots + 1, 0, 0.0f, ctx.stream.get(), 0, 1.0f,
                    42ULL, spec::TreeCut{.max_width = 4, .temperature = tt, .depth_decay = 0.95f},
                    hint);
            };
            auto launch_t = [&](const weights::Dense& p, const weights::Dense& s, DeviceArray<DeviceParams>& dst) {
                spec::dflash2::kernels::selector_tree(cand_dev.get(), unary_dev.get(), bf16_c(h_dev), p, s,
                                                dst.get(), slots, top_k, rank, 30.0f, ctx.stream.get());
            };
            reset_p(ref_p);
            launch_t(fc.pv, fc.sv, ref_p);
            ctx.sync();
            const DeviceParams wp = ref_p.download()[0];
            auto launch_ut = [&] { launch_t(p_uva, s_uva, uva_p); };
            cuda::Graph g;
            g.capture(ctx.stream.get(), launch_ut);
            g.instantiate(ctx.stream.get());
            for (int mode = 0; mode < 3; ++mode) {
                reset_p(uva_p);
                if (mode == 0) launch_ut(); else g.launch(ctx.stream.get());
                ctx.sync();
                const DeviceParams gp = uva_p.download()[0];
                SEPPIA_TEST_CHECK(std::memcmp(&gp.tree_spec, &wp.tree_spec, sizeof(seppia::kernels::TreeSpec)) == 0);
            }
        }
    }
}

void test_dflash2_host_codebooks_load_and_fallback(GpuContext& ctx) {
    test::ScopedEnv clear_pin_env("SEPPIA_HOST_PIN_LIMIT_MB", nullptr);
    constexpr int k_h = 256, k_i = 256, k_nh = 2, k_nkvh = 2, k_hd = 128, k_v = 4096, k_r = 256;
    constexpr int k_taps = 2, k_grp = 16, k_cproj = 2 * k_taps * (k_h / k_grp);

    test::TempDir tmp("dflash2_host_cb");
    test::write_text_file(
        tmp.child("config.json"),
        R"({"architectures":["DFlash2DraftModel"],"hidden_size":256,"intermediate_size":256,)"
        R"("num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":128,)"
        R"("vocab_size":4096,"sliding_window":64,"use_sliding_window":true,"is_causal":true,)"
        R"("rms_norm_eps":1e-6,"rope_theta":10000.0,"dflash_config":{"block_size":8,)"
        R"("target_layer_ids":[0],"mask_token_id":4095,"conv_kernel_size":2,"conv_group_size":16,)"
        R"("selector_rank":256,"selector_top_k":16,"output_multiplier":1.0}})");

    Rng rng(707);
    std::deque<std::vector<uint16_t>> bf16_bufs;
    std::deque<std::vector<float>> f32_bufs;
    std::vector<weights::safetensors::WriteTensor> tensors;
    struct TSpec { const char* name; std::vector<int64_t> shape; double scale; double off; bool f32; };
    for (const TSpec& ts : {
             TSpec{"fc.weight", {k_h, k_h}, 0.1, 0.0, false},
             {"hidden_norm.weight", {k_h}, 0.05, 1.0, false},
             {"norm.weight", {k_h}, 0.05, 1.0, false},
             {"candidate_selector.hidden_projection.weight", {k_r, k_h}, 0.1, 0.0, false},
             {"candidate_selector.predecessor_codebook", {k_v, k_r}, 0.2, 0.0, false},
             {"candidate_selector.successor_codebook", {k_v, k_r}, 0.2, 0.0, true},
             {"layers.0.input_layernorm.weight", {k_h}, 0.05, 1.0, false},
             {"layers.0.post_attention_layernorm.weight", {k_h}, 0.05, 1.0, false},
             {"layers.0.self_attn.q_norm.weight", {k_hd}, 0.05, 1.0, false},
             {"layers.0.self_attn.k_norm.weight", {k_hd}, 0.05, 1.0, false},
             {"layers.0.self_attn.q_proj.weight", {k_nh * k_hd, k_h}, 0.1, 0.0, false},
             {"layers.0.self_attn.k_proj.weight", {k_nkvh * k_hd, k_h}, 0.1, 0.0, false},
             {"layers.0.self_attn.v_proj.weight", {k_nkvh * k_hd, k_h}, 0.1, 0.0, false},
             {"layers.0.self_attn.o_proj.weight", {k_h, k_nh * k_hd}, 0.1, 0.0, false},
             {"layers.0.mlp.gate_proj.weight", {k_i, k_h}, 0.1, 0.0, false},
             {"layers.0.mlp.up_proj.weight", {k_i, k_h}, 0.1, 0.0, false},
             {"layers.0.mlp.down_proj.weight", {k_h, k_i}, 0.1, 0.0, false},
             {"layers.0.attention_conv.base_kernel", {2, k_taps, k_h}, 0.1, 0.0, false},
             {"layers.0.attention_conv.kernel_projection.weight", {k_cproj, k_h}, 0.1, 0.0, false},
             {"layers.0.mlp_conv.base_kernel", {2, k_taps, k_h}, 0.1, 0.0, false},
             {"layers.0.mlp_conv.kernel_projection.weight", {k_cproj, k_h}, 0.1, 0.0, false},
         }) {
        std::size_t n = 1;
        for (int64_t d : ts.shape) n *= static_cast<std::size_t>(d);
        if (ts.f32) {
            const auto& v = f32_bufs.emplace_back(randn(rng, n, ts.scale));
            tensors.push_back({ts.name, weights::Storage::f32, ts.shape, std::as_bytes(std::span<const float>(v))});
        } else {
            const auto& v = bf16_bufs.emplace_back(to_bf16(randn(rng, n, ts.scale, ts.off)));
            tensors.push_back({ts.name, weights::Storage::bf16, ts.shape, std::as_bytes(std::span<const uint16_t>(v))});
        }
    }
    weights::safetensors::write_file(tmp.child("model.safetensors"), tensors);

    DeviceArray<uint16_t> emb_d(to_bf16(randn(rng, k_v * k_h, 0.2))),
        unemb_d(to_bf16(randn(rng, k_v * k_h, 0.2))), taps_d(to_bf16(randn(rng, 4 * k_h, 0.2)));
    spec::SharedWeights shared{};
    shared.embed = {emb_d.get(), nullptr, nullptr, nullptr, k_v, k_h, 0, weights::QuantFormat::bf16};
    shared.unembed = {unemb_d.get(), nullptr, nullptr, nullptr, k_v, k_h, 0, weights::QuantFormat::bf16};
    shared.valid_vocab_size = k_v;

    const std::array<int32_t, 4> prompt_toks = {12, 34, 56, 78};
    struct ProposeOut { std::vector<int32_t> toks; int32_t cnt = 0; seppia::kernels::TreeSpec tree{}; };
    auto run_propose = [&](DFlash2& df, bool tree_mode) {
        const std::array<int, 1> slots{1};
        df.warm_slots(slots, 8, ctx.stream.get());
        SEPPIA_TEST_EQ(df.length(), 0);
        df.reset(ctx.stream.get());
        df.note_prompt(prompt_toks, taps_d.get(), 0, ctx.stream.get());
        spec::DraftArgs dargs{};
        dargs.seed = 42ULL;
        dargs.tree_cut = spec::TreeCut{
            .target_nodes = tree_mode ? 8 : 0,
            .alt_nodes = tree_mode ? 5 : 0,
            .max_width = 4,
            .temperature = 0.0f,
            .depth_decay = 0.95f,
        };
        const spec::Proposal p =
            df.propose(99, static_cast<int>(prompt_toks.size()), dargs, ctx.stream.get());
        ctx.sync();
        ProposeOut out{};
        out.toks.resize(static_cast<std::size_t>(p.max_tokens));
        CUDA_CHECK(cudaMemcpy(out.toks.data(), p.tokens_dev, out.toks.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&out.cnt, p.count_dev, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (tree_mode) {
            SEPPIA_TEST_CHECK(p.tree_spec_dev != nullptr);
            CUDA_CHECK(cudaMemcpy(&out.tree, p.tree_spec_dev, sizeof(out.tree), cudaMemcpyDeviceToHost));
        }
        return out;
    };

    std::size_t vram_i8_heap = 0;
    ProposeOut vram_i8_out{};
    for (weights::QuantFormat fmt : {weights::QuantFormat::bf16, weights::QuantFormat::int8, weights::QuantFormat::int4}) {
        spec::Settings vs{};
        vs.weights_path = tmp.path(); vs.weight_format = fmt; vs.host_codebooks = false;
        spec::Settings hs = vs; hs.host_codebooks = true;
        perf::state().reset();
        DFlash2 vdf(vs, ctx.facts, true, tmp.path(), shared, 64, ctx.stream.get());
        SEPPIA_TEST_EQ(test::perf_note_count("dflash2_codebook_vram"), std::size_t{0});
        DFlash2 hdf(hs, ctx.facts, true, tmp.path(), shared, 64, ctx.stream.get());
        SEPPIA_TEST_EQ(test::perf_note_count("dflash2_codebook_vram"), std::size_t{0});
        SEPPIA_TEST_CHECK(!vdf.codebooks_on_host() && hdf.codebooks_on_host() && hdf.codebook_bytes() > 0);
        SEPPIA_TEST_EQ(hdf.codebook_bytes(), vdf.codebook_bytes());
        SEPPIA_TEST_EQ(vdf.heap_bytes() - hdf.heap_bytes(), hdf.codebook_bytes());
        SEPPIA_TEST_EQ(hdf.caps().fingerprint_hash, vdf.caps().fingerprint_hash);
        for (bool tree : {false, true}) {
            const auto v = run_propose(vdf, tree), h = run_propose(hdf, tree);
            SEPPIA_TEST_CHECK(h.cnt == v.cnt && h.toks == v.toks);
            if (tree) SEPPIA_TEST_CHECK(std::memcmp(&h.tree, &v.tree, sizeof(h.tree)) == 0);
            if (fmt == weights::QuantFormat::int8 && !tree) { vram_i8_heap = vdf.heap_bytes(); vram_i8_out = v; }
        }
    }
    {
        perf::state().reset();
        test::ScopedEnv pin_env("SEPPIA_HOST_PIN_LIMIT_MB", "1");
        spec::Settings s{}; s.weights_path = tmp.path(); s.weight_format = weights::QuantFormat::int8; s.host_codebooks = true;
        DFlash2 df(s, ctx.facts, true, tmp.path(), shared, 64, ctx.stream.get());
        SEPPIA_TEST_CHECK(!df.codebooks_on_host() && df.heap_bytes() == vram_i8_heap &&
                          test::perf_note_count("dflash2_codebook_vram") == 1);
        const auto fb = run_propose(df, false);
        SEPPIA_TEST_CHECK(fb.cnt == vram_i8_out.cnt && fb.toks == vram_i8_out.toks);
    }
    {
        perf::state().reset();
        spec::Settings s{}; s.weights_path = tmp.path(); s.weight_format = weights::QuantFormat::int8;
        DFlash2 adf(s, ctx.facts, true, tmp.path(), shared, 64, ctx.stream.get());
        SEPPIA_TEST_CHECK(!adf.codebooks_on_host() && adf.heap_bytes() == vram_i8_heap &&
                          test::perf_note_count("dflash2_host_codebooks") == 0);
        std::size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        s.vram_reserve_bytes = free_b;
        DFlash2 tdf(s, ctx.facts, true, tmp.path(), shared, 64, ctx.stream.get());
        SEPPIA_TEST_CHECK(tdf.codebooks_on_host() && test::perf_note_count("dflash2_host_codebooks") == 1);
        const auto to = run_propose(tdf, false);
        SEPPIA_TEST_CHECK(to.cnt == vram_i8_out.cnt && to.toks == vram_i8_out.toks);
    }
    {
        spec::Settings hs{}; hs.weights_path = tmp.path(); hs.weight_format = weights::QuantFormat::bf16; hs.host_codebooks = false;
        DFlash2 df_commit(hs, ctx.facts, true, tmp.path(), shared, 256, ctx.stream.get());
        df_commit.reset(ctx.stream.get());
        std::vector<int32_t> rp;
        for (int i = 0; i < 40; ++i) rp.push_back(100 + i);
        for (int i = 0; i < 12; ++i) rp.push_back(100 + i);
        DeviceArray<uint16_t> rep_taps(to_bf16(randn(rng, rp.size() * k_h, 0.2)));
        df_commit.note_prompt(rp, rep_taps.get(), 0, ctx.stream.get());
        spec::DraftArgs commit_args{};
        commit_args.commit_only = true;
        const spec::Proposal pc =
            df_commit.propose(112, static_cast<int>(rp.size()), commit_args, ctx.stream.get());
        SEPPIA_TEST_EQ(pc.host_count, 0);

        const std::array<int32_t, 2> non_match = {3001, 3002};
        spec::DraftArgs tree_args{};
        tree_args.seed = 8ULL;
        tree_args.tree_cut = spec::TreeCut{
            .target_nodes = 8,
            .alt_nodes = 5,
            .max_width = 4,
            .temperature = 1.25f,
            .depth_decay = 0.95f,
        };
        const spec::Proposal pt = df_commit.advance(non_match, nullptr, rep_taps.get(),
                                                    static_cast<int>(rp.size()) + 1, tree_args,
                                                    ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_CHECK(pt.tree_spec_dev != nullptr);
        seppia::kernels::TreeSpec ts{};
        CUDA_CHECK(cudaMemcpy(&ts, pt.tree_spec_dev, sizeof(ts), cudaMemcpyDeviceToHost));
        SEPPIA_TEST_EQ(ts.tokens[0], non_match.back());
    }
}

void test_int4_quant_and_gemv(GpuContext& ctx) {
    Rng rng(501);
    struct Shape { int m, rows, cols; bool add; const char* label; };
    for (const Shape& sh : {
             Shape{8, 2048, 2048, false, "dflash2_int4_2048x2048_m8"},
             {8, 2048, 2048, true, "dflash2_int4_2048x2048_m8_add"},
             {7, 512, 2048, false, "dflash2_int4_512x2048_m7_sk8"},
             {8, 2304, 6912, false, "dflash2_int4_2304x6912_m8"},
             {1, 2048, 10240, false, "dflash2_int4_2048x10240_m1"},
             {3, 256, 2304, true, "dflash2_int4_256x2304_m3_sk8_add"},
         }) {
        const auto x_f = randn_bf16(rng, sh.m * sh.cols, 0.3), w_f = randn_bf16(rng, sh.rows * sh.cols, 0.25),
                   init_f = randn_bf16(rng, sh.m * sh.rows, 0.5);
        DeviceArray<uint16_t> x_d(to_bf16(x_f)), w_d(to_bf16(w_f)), w_dq_d(sh.rows * sh.cols),
            out128_d(to_bf16(init_f)), out32_d(to_bf16(init_f));
        DeviceArray<uint32_t> q128_d(sh.rows * (sh.cols / 8)), q32_d(sh.rows * (sh.cols / 8));
        DeviceArray<uint16_t> s128_d(sh.rows * (sh.cols / 128)), s32_d(sh.rows * (sh.cols / 32));

        spec::dflash2::kernels::quantize_int4_g128(bf16_c(w_d), sh.rows, sh.cols, q128_d.get(), s128_d.get(), ctx.stream.get());
        const weights::Dense w128{q128_d.get(), s128_d.get(), nullptr, nullptr, sh.rows, sh.cols, 128, weights::QuantFormat::int4};
        seppia::kernels::dense::dequant_rows(w128, w_dq_d.get(), ctx.stream.get());
        spec::dflash2::kernels::int4_gemv_bf16(bf16_c(x_d), sh.m, w128, bf16_m(out128_d), sh.add,
                                         ctx.facts, ctx.paths, ctx.stream.get());

        spec::dflash2::kernels::quantize_int4_g32(bf16_c(w_d), sh.rows, sh.cols, q32_d.get(), s32_d.get(), ctx.stream.get());
        const weights::Dense w32{q32_d.get(), s32_d.get(), nullptr, nullptr, sh.rows, sh.cols, 32, weights::QuantFormat::int4};
        spec::dflash2::kernels::int4_gemv_bf16(bf16_c(x_d), sh.m, w32, bf16_m(out32_d), sh.add,
                                         ctx.facts, ctx.paths, ctx.stream.get());
        ctx.sync();

        const auto q128_h = q128_d.download(), q32_h = q32_d.download();
        const auto s128_h = s128_d.download(), s32_h = s32_d.download();
        std::vector<double> w128_ex(sh.rows * sh.cols), w32_ex(sh.rows * sh.cols);
        for (int r = 0; r < sh.rows; ++r) {
            for (int c = 0; c < sh.cols; ++c) {
                const uint32_t qw128 = q128_h[static_cast<std::size_t>(r) * (sh.cols / 8) + (c >> 3)];
                w128_ex[static_cast<std::size_t>(r) * sh.cols + c] =
                    static_cast<double>(static_cast<int>((qw128 >> (4 * (c & 7))) & 0xFu) - 8) *
                    seppia::kernels::quant_f16_to_f32(s128_h[static_cast<std::size_t>(r) * (sh.cols / 128) + (c >> 7)]);

                const int sg = c >> 7, rem = c & 127, s = rem >> 5, t = (rem & 31) >> 3, nib = rem & 7;
                const uint32_t qw32 = q32_h[static_cast<std::size_t>(r) * (sh.cols / 8) +
                                            static_cast<std::size_t>(sg) * 16u + static_cast<std::size_t>(t) * 4u + s];
                w32_ex[static_cast<std::size_t>(r) * sh.cols + c] =
                    static_cast<double>(static_cast<int>((qw32 >> (4 * nib)) & 0xFu) - 8) *
                    seppia::kernels::quant_f16_to_f32(s32_h[static_cast<std::size_t>(r) * (sh.cols / 32) + (c >> 5)]);
            }
        }
        SEPPIA_TEST_CHECK((OracleCheck{"dflash2_int4_dequant_layout", 1e-2, 1e-2, 1.0})(bf16_download(w_dq_d), w128_ex));
        OracleCheck chk{sh.label, 1.5e-2, 1.5e-2, 1.0};
        SEPPIA_TEST_CHECK(chk(bf16_download(out128_d), ref_gemv(x_f, w128_ex, sh.m, sh.rows, sh.cols, &init_f, sh.add)));
        SEPPIA_TEST_CHECK(chk(bf16_download(out32_d), ref_gemv(x_f, w32_ex, sh.m, sh.rows, sh.cols, &init_f, sh.add)));
    }
}

void test_q6k_lm_head_topk(GpuContext& ctx) {
    Rng rng(601);
    struct Case { int m, rows, valid, cols, top_k; float mult, cap; };
    for (const Case& tc : {Case{7, 4096, 4096, 2048, 16, 1.0f, 0.0f},
                           {1, 1024, 997, 2048, 16, 0.5f, 30.0f},
                           {4, 2051, 2051, 2048, 16, 1.0f, 30.0f}}) {
        const int nchunks = tc.cols / 256;
        std::vector<uint8_t> raw(static_cast<std::size_t>(tc.rows) * nchunks * sizeof(seppia::kernels::BlockQ6_K));
        for (int r = 0; r < tc.rows; ++r) {
            uint8_t* rp = raw.data() + static_cast<std::size_t>(r) * nchunks * sizeof(seppia::kernels::BlockQ6_K);
            for (int b = 0; b < nchunks; ++b) {
                seppia::kernels::BlockQ6_K blk{};
                blk.d = f32_to_f16(static_cast<float>(0.002 * rng.uniform(0.5, 1.5)));
                for (uint8_t& v : blk.ql) v = static_cast<uint8_t>(rng.next() & 0xFFu);
                for (uint8_t& v : blk.qh) v = static_cast<uint8_t>(rng.next() & 0xFFu);
                for (int8_t& s : blk.scales) s = static_cast<int8_t>(static_cast<int>(rng.next() % 127) - 63);
                std::memcpy(rp + static_cast<std::size_t>(b) * sizeof(blk), &blk, sizeof(blk));
            }
        }
        DeviceArray<uint8_t> w_dev(raw);
        DeviceArray<uint16_t> x_dev(to_bf16(randn_bf16(rng, tc.m * tc.cols, 0.5)));
        const weights::Dense w_q6k{w_dev.get(), nullptr, nullptr, nullptr, tc.rows, tc.cols, 0, weights::QuantFormat::q6_k};
        const int n_blocks = q6k_topk_blocks(tc.valid), n_q8 = tc.cols / 32;
        DeviceArray<int32_t> q8_qs(tc.m * n_q8 * 8), st_ids(tc.m * n_blocks * tc.top_k), got_ids(tc.m * tc.top_k),
            r_si(tc.m * k_topk_chunks * tc.top_k), r_ids(tc.m * tc.top_k);
        DeviceArray<float> q8_d(tc.m * n_q8), st_vals(tc.m * n_blocks * tc.top_k), got_vals(tc.m * tc.top_k),
            logits(tc.m * tc.rows), r_sv(tc.m * k_topk_chunks * tc.top_k), r_vals(tc.m * tc.top_k);

        spec::dflash2::kernels::q6k_lm_head_topk(bf16_c(x_dev), tc.m, tc.cols, w_q6k, tc.valid, tc.top_k, q8_qs.get(),
                                           q8_d.get(), st_vals.get(), st_ids.get(), ctx.stream.get());
        spec::dflash2::kernels::topk_merge(st_vals.get(), st_ids.get(), tc.m, n_blocks, tc.top_k, tc.mult, tc.cap,
                                     got_ids.get(), got_vals.get(), ctx.stream.get());
        TestQ8Workspace q8_ws(ctx.stream.get());
        seppia::kernels::dense::gemv(x_dev.get(), tc.m, tc.cols, w_q6k, logits.get(), ctx.facts,
                                     ctx.paths, ctx.stream.get(), q8_ws.view());
        spec::dflash2::kernels::topk_candidates(logits.get(), tc.m, tc.valid, tc.rows, tc.top_k, tc.mult, tc.cap,
                                          r_sv.get(), r_si.get(), r_ids.get(), r_vals.get(), ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_CHECK(got_ids.download() == r_ids.download());
        const auto gv = got_vals.download(), rv = r_vals.download();
        for (std::size_t i = 0; i < gv.size(); ++i) SEPPIA_TEST_NEAR(gv[i], rv[i], 1e-4);

        const int map_len = (tc.valid > 256) ? (tc.valid - 123) : tc.valid;
        std::vector<int32_t> h_rmap(map_len);
        for (int i = 0; i < map_len; ++i) h_rmap[i] = (i < map_len - 32) ? i : (tc.rows - 1 - (i - (map_len - 32)));
        DeviceArray<int32_t> rmap_dev(h_rmap);
        weights::Dense w_mapped = w_q6k;
        w_mapped.row_map = rmap_dev.get();
        const int mb = q6k_topk_blocks(map_len);
        DeviceArray<float> msv(tc.m * mb * tc.top_k), mgv(tc.m * tc.top_k);
        DeviceArray<int32_t> msi(tc.m * mb * tc.top_k), mgi(tc.m * tc.top_k);
        spec::dflash2::kernels::q6k_lm_head_topk(bf16_c(x_dev), tc.m, tc.cols, w_mapped, map_len, tc.top_k, q8_qs.get(),
                                           q8_d.get(), msv.get(), msi.get(), ctx.stream.get());
        spec::dflash2::kernels::topk_merge(msv.get(), msi.get(), tc.m, mb, tc.top_k, tc.mult, tc.cap,
                                     mgi.get(), mgv.get(), ctx.stream.get(), w_mapped.row_map);
        ctx.sync();
        const auto all_logits = logits.download(), mg_vals = mgv.download();
        const auto mg_ids = mgi.download();
        for (int r = 0; r < tc.m; ++r) {
            std::vector<std::pair<float, int32_t>> cand;
            cand.reserve(map_len);
            const float* rp = all_logits.data() + static_cast<std::size_t>(r) * tc.rows;
            for (int i = 0; i < map_len; ++i) cand.emplace_back(rp[h_rmap[i]], h_rmap[i]);
            std::partial_sort(cand.begin(), cand.begin() + tc.top_k, cand.end(), [](const auto& a, const auto& b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            for (int k = 0; k < tc.top_k; ++k) {
                const std::size_t idx = static_cast<std::size_t>(r) * tc.top_k + k;
                float ev = cand[k].first * tc.mult;
                if (tc.cap > 0.0f) ev = tc.cap * std::tanh(ev / tc.cap);
                SEPPIA_TEST_EQ(mg_ids[idx], cand[k].second);
                SEPPIA_TEST_NEAR(mg_vals[idx], ev, 1e-4);
            }
        }
    }
}

void test_fused_norm_rope_and_conv(GpuContext& ctx) {
    Rng rng(701);
    for (int hd : {128, 64}) {
        const int tokens = 8, qh = 16, kvh = 4, qd = qh * hd, kvd = kvh * hd, ring = 2048;
        const float eps = 1e-6f, theta = 10000000.0f;
        const int64_t prefix = 2045;
        const auto qkv_u16 = to_bf16(randn_bf16(rng, tokens * (qd + 2 * kvd), 0.5));
        DeviceArray<uint16_t> qkv_d(qkv_u16), qw_d(to_bf16(randn_bf16(rng, hd, 0.5))),
            kw_d(to_bf16(randn_bf16(rng, hd, 0.5)));
        DeviceArray<int64_t> pos_d(std::vector<int64_t>{prefix});
        DeviceArray<uint16_t> q_f(tokens * qd), k_f(tokens * kvd), v_f(tokens * kvd),
            q_r(tokens * qd), k_r(tokens * kvd), v_r(tokens * kvd);
        spec::dflash2::kernels::fused_qkv_norm_rope(bf16_c(qkv_d), bf16_c(qw_d), bf16_c(kw_d), bf16_m(q_f),
                                              bf16_m(k_f), bf16_m(v_f), tokens, qh, kvh, hd, eps, theta,
                                              pos_d.get(), 0, ctx.stream.get());
        {
            std::vector<uint16_t> qh_v(tokens * qd), kh_v(tokens * kvd), vh_v(tokens * kvd);
            const int stride = qd + 2 * kvd;
            for (int t = 0; t < tokens; ++t) {
                std::memcpy(qh_v.data() + t * qd, qkv_u16.data() + t * stride, qd * 2);
                std::memcpy(kh_v.data() + t * kvd, qkv_u16.data() + t * stride + qd, kvd * 2);
                std::memcpy(vh_v.data() + t * kvd, qkv_u16.data() + t * stride + qd + kvd, kvd * 2);
            }
            q_r.upload(qh_v); k_r.upload(kh_v); v_r.upload(vh_v);
        }
        seppia::kernels::norm::rms_norm(bf16_c(q_r), bf16_c(qw_d), tokens * qh, hd, eps, bf16_m(q_r), ctx.stream.get());
        seppia::kernels::norm::rms_norm(bf16_c(k_r), bf16_c(kw_d), tokens * kvh, hd, eps, bf16_m(k_r), ctx.stream.get());
        seppia::kernels::rope::Args ra{};
        ra.q = bf16_m(q_r); ra.k = bf16_m(k_r); ra.tokens = tokens; ra.q_heads = qh; ra.kv_heads = kvh;
        ra.positions = pos_d.get(); ra.pos_stride = 0; ra.params.head_dim = hd; ra.params.theta = theta;
        seppia::kernels::rope::apply_neox(ra, ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_CHECK((OracleCheck{"dflash2_fused_qkv_q", 1e-2, 1e-2, 1.0})(bf16_download(q_f), to_f64(bf16_download(q_r))));
        SEPPIA_TEST_CHECK((OracleCheck{"dflash2_fused_qkv_k", 1e-2, 1e-2, 1.0})(bf16_download(k_f), to_f64(bf16_download(k_r))));
        SEPPIA_TEST_CHECK(v_f.download() == v_r.download());

        const auto kv_u16 = to_bf16(randn_bf16(rng, tokens * 2 * kvd, 0.5));
        DeviceArray<uint16_t> kv_d(kv_u16), kr_f(ring * kvd), vr_f(ring * kvd), kr_r(ring * kvd), vr_r(ring * kvd),
            k_tmp(tokens * kvd), v_tmp(tokens * kvd);
        kr_f.zero(ctx.stream.get()); vr_f.zero(ctx.stream.get());
        spec::dflash2::kernels::fused_kv_norm_rope_store(bf16_c(kv_d), bf16_c(kw_d), bf16_m(kr_f), bf16_m(vr_f),
                                                   tokens, kvh, hd, eps, theta, pos_d.get(), 0, ring, ctx.stream.get());
        {
            std::vector<uint16_t> kh_v(tokens * kvd), vh_v(tokens * kvd);
            for (int t = 0; t < tokens; ++t) {
                std::memcpy(kh_v.data() + t * kvd, kv_u16.data() + t * 2 * kvd, kvd * 2);
                std::memcpy(vh_v.data() + t * kvd, kv_u16.data() + t * 2 * kvd + kvd, kvd * 2);
            }
            k_tmp.upload(kh_v); v_tmp.upload(vh_v);
        }
        seppia::kernels::norm::rms_norm(bf16_c(k_tmp), bf16_c(kw_d), tokens * kvh, hd, eps, bf16_m(k_tmp), ctx.stream.get());
        seppia::kernels::rope::Args kra{};
        kra.q = bf16_m(k_tmp); kra.tokens = tokens; kra.q_heads = kvh; kra.pos_offset = prefix;
        kra.params.head_dim = hd; kra.params.theta = theta;
        seppia::kernels::rope::apply_neox(kra, ctx.stream.get());
        ctx.sync();
        {
            const auto kh_v = k_tmp.download(), vh_v = v_tmp.download();
            std::vector<uint16_t> kr_h(ring * kvd, 0), vr_h(ring * kvd, 0);
            for (int t = 0; t < tokens; ++t) {
                const int slot = static_cast<int>((prefix + t) % ring);
                std::memcpy(kr_h.data() + slot * kvd, kh_v.data() + t * kvd, kvd * 2);
                std::memcpy(vr_h.data() + slot * kvd, vh_v.data() + t * kvd, kvd * 2);
            }
            kr_r.upload(kr_h); vr_r.upload(vr_h);
        }
        SEPPIA_TEST_CHECK((OracleCheck{"dflash2_fused_kv_ring_k", 1e-2, 1e-2, 1.0})(bf16_download(kr_f), to_f64(bf16_download(kr_r))));
        SEPPIA_TEST_CHECK(vr_f.download() == vr_r.download());
    }

    const int tokens = 8, hidden = 2304, taps = 2, group = 16, ng = hidden / group, dstride = 2 * taps * ng;
    const auto res_u16 = to_bf16(randn_bf16(rng, tokens * hidden, 0.5));
    DeviceArray<uint16_t> x_d(to_bf16(randn_bf16(rng, tokens * hidden, 0.5))),
        d_d(to_bf16(randn_bf16(rng, tokens * dstride, 0.25))),
        b_d(to_bf16(randn_bf16(rng, taps * hidden, 0.5))), nw_d(to_bf16(randn_bf16(rng, hidden, 0.5))),
        res_f(res_u16), h_f(tokens * hidden), res_r(res_u16), h_r(tokens * hidden);
    spec::dflash2::kernels::grouped_conv_add_norm(bf16_c(x_d), bf16_c(d_d), bf16_c(b_d), bf16_c(nw_d),
                                            bf16_m(res_f), bf16_m(h_f), tokens, hidden, tokens, taps, group,
                                            dstride, taps * ng, 1e-6f, ctx.stream.get());
    spec::dflash2::kernels::grouped_conv(bf16_c(x_d), bf16_c(d_d), bf16_c(b_d), bf16_m(res_r), tokens, hidden,
                                   tokens, taps, group, dstride, taps * ng, true, ctx.stream.get());
    seppia::kernels::norm::rms_norm(bf16_c(res_r), bf16_c(nw_d), tokens, hidden, 1e-6f, bf16_m(h_r), ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_CHECK(res_f.download() == res_r.download());
    SEPPIA_TEST_CHECK((OracleCheck{"dflash2_grouped_conv_add_norm", 5e-3, 5e-3, 1.0})(
        bf16_download(h_f), to_f64(bf16_download(h_r))));

    const int w_tokens = 16, w_hidden = 6656, w_taps = 2, w_group = 16;
    const int w_ng = w_hidden / w_group, w_dstride = 2 * w_taps * w_ng;
    const auto w_res_u16 = to_bf16(randn_bf16(rng, w_tokens * w_hidden, 0.5));
    DeviceArray<uint16_t> wx_d(to_bf16(randn_bf16(rng, w_tokens * w_hidden, 0.5))),
        wd_d(to_bf16(randn_bf16(rng, w_tokens * w_dstride, 0.25))),
        wb_d(to_bf16(randn_bf16(rng, w_taps * w_hidden, 0.5))),
        wnw_d(to_bf16(randn_bf16(rng, w_hidden, 0.5))), wres_f(w_res_u16),
        wh_f(w_tokens * w_hidden), wres_r(w_res_u16), wh_r(w_tokens * w_hidden);
    spec::dflash2::kernels::grouped_conv_add_norm(bf16_c(wx_d), bf16_c(wd_d), bf16_c(wb_d), bf16_c(wnw_d),
                                            bf16_m(wres_f), bf16_m(wh_f), w_tokens, w_hidden,
                                            w_tokens, w_taps, w_group, w_dstride, w_taps * w_ng,
                                            1e-6f, ctx.stream.get());
    spec::dflash2::kernels::grouped_conv(bf16_c(wx_d), bf16_c(wd_d), bf16_c(wb_d), bf16_m(wres_r),
                                   w_tokens, w_hidden, w_tokens, w_taps, w_group, w_dstride,
                                   w_taps * w_ng, true, ctx.stream.get());
    seppia::kernels::norm::rms_norm(bf16_c(wres_r), bf16_c(wnw_d), w_tokens, w_hidden, 1e-6f,
                                    bf16_m(wh_r), ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_CHECK(wres_f.download() == wres_r.download());
    SEPPIA_TEST_CHECK((OracleCheck{"dflash2_grouped_conv_add_norm_6656", 5e-3, 5e-3, 1.0})(
        bf16_download(wh_f), to_f64(bf16_download(wh_r))));
}

void test_q4_lm_head_topk_batched(GpuContext& ctx) {
    Rng rng(733);
    const int rows = 2048;
    const int cols = 2048;
    const int prefix_vocab = 1536;
    const int total_vocab = 1800;
    const int top_k = 16;
    const int nchunks = cols / 256;
    std::vector<uint8_t> raw(static_cast<std::size_t>(rows) * nchunks * sizeof(seppia::kernels::BlockQ6_K));
    for (int r = 0; r < rows; ++r) {
        uint8_t* rp = raw.data() + static_cast<std::size_t>(r) * nchunks * sizeof(seppia::kernels::BlockQ6_K);
        for (int b = 0; b < nchunks; ++b) {
            seppia::kernels::BlockQ6_K blk{};
            blk.d = f32_to_f16(static_cast<float>(0.002 * rng.uniform(0.5, 1.5)));
            for (uint8_t& v : blk.ql) v = static_cast<uint8_t>(rng.next() & 0xFFu);
            for (uint8_t& v : blk.qh) v = static_cast<uint8_t>(rng.next() & 0xFFu);
            for (int8_t& s : blk.scales) s = static_cast<int8_t>(static_cast<int>(rng.next() % 127) - 63);
            std::memcpy(rp + static_cast<std::size_t>(b) * sizeof(blk), &blk, sizeof(blk));
        }
    }
    DeviceArray<uint8_t> w_dev(raw);
    const weights::Dense w_q6k{w_dev.get(), nullptr, nullptr, nullptr, rows, cols, 0, weights::QuantFormat::q6_k};
    cuda::DeviceBuffer q4_buf(q4_lm_head_bytes(prefix_vocab, cols));
    spec::dflash2::kernels::repack_to_q4_tiles(w_q6k, prefix_vocab, q4_buf.data(), ctx.stream.get());
    spec::dflash2::kernels::prewarm_topk_attributes();

    const int q4_blocks = q4_topk_blocks(prefix_vocab);
    const int hot_blocks = q4_hot_tail_blocks(total_vocab - prefix_vocab);
    const int total_chunks = q4_blocks + hot_blocks;
    const int n_q8 = cols / 32;

    for (int m : {7, 14, 28, 32}) {
        const auto x_f = randn_bf16(rng, m * cols, 0.4);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        DeviceArray<int32_t> q8_qs(m * n_q8 * 8), st_ids(m * total_chunks * top_k), got_ids(m * top_k);
        DeviceArray<float> q8_d(m * n_q8), st_vals(m * total_chunks * top_k), got_vals(m * top_k);

        spec::dflash2::kernels::q4_lm_head_topk(bf16_c(x_dev), m, cols, q4_buf.data(), prefix_vocab, w_q6k,
                                          total_vocab, top_k, q8_qs.get(), q8_d.get(), st_vals.get(),
                                          st_ids.get(), ctx.facts, ctx.paths, ctx.stream.get());
        spec::dflash2::kernels::topk_merge(st_vals.get(), st_ids.get(), m, total_chunks, top_k, 1.0f, 0.0f,
                                     got_ids.get(), got_vals.get(), ctx.stream.get());

        std::vector<int32_t> ref_ids(static_cast<std::size_t>(m * top_k));
        std::vector<float> ref_vals(static_cast<std::size_t>(m * top_k));
        for (int off = 0; off < m; off += 4) {
            const int chunk = std::min(4, m - off);
            const int eff = chunk < 2 ? 2 : chunk;
            DeviceArray<int32_t> c_qs(eff * n_q8 * 8), c_si(eff * total_chunks * top_k), c_gi(eff * top_k);
            DeviceArray<float> c_qd(eff * n_q8), c_sv(eff * total_chunks * top_k), c_gv(eff * top_k);
            const int start_row = (chunk < 2) ? (m - 2) : off;
            spec::dflash2::kernels::q4_lm_head_topk(
                bf16_c(x_dev) + static_cast<std::size_t>(start_row) * cols, eff, cols, q4_buf.data(),
                prefix_vocab, w_q6k, total_vocab, top_k, c_qs.get(), c_qd.get(), c_sv.get(),
                c_si.get(), ctx.facts, ctx.paths, ctx.stream.get());
            spec::dflash2::kernels::topk_merge(c_sv.get(), c_si.get(), eff, total_chunks, top_k, 1.0f, 0.0f,
                                         c_gi.get(), c_gv.get(), ctx.stream.get());
            ctx.sync();
            const auto ci = c_gi.download();
            const auto cv = c_gv.download();
            for (int r = 0; r < chunk; ++r) {
                const int src_r = (chunk < 2) ? (eff - chunk + r) : r;
                std::copy_n(ci.data() + static_cast<std::size_t>(src_r * top_k), top_k,
                            ref_ids.data() + static_cast<std::size_t>((off + r) * top_k));
                std::copy_n(cv.data() + static_cast<std::size_t>(src_r * top_k), top_k,
                            ref_vals.data() + static_cast<std::size_t>((off + r) * top_k));
            }
        }
        ctx.sync();
        SEPPIA_TEST_CHECK(got_ids.download() == ref_ids);
        const auto gv = got_vals.download();
        for (std::size_t i = 0; i < gv.size(); ++i) SEPPIA_TEST_NEAR(gv[i], ref_vals[i], 1e-4);
    }
}

void test_int4_gemv_swiglu(GpuContext& ctx) {
    Rng rng(751);
    struct Shape {
        int m, inter, cols;
        const char* label;
    };
    for (const Shape& sh : {
             Shape{1, 128, 1024, "dflash2_int4_swiglu_128x1024_m1_sk8"},
             {7, 256, 2048, "dflash2_int4_swiglu_256x2048_m7_sk8"},
             {1, 2576, 2304, "dflash2_int4_swiglu_2576x2304_m1_sk4"},
             {14, 128, 2048, "dflash2_int4_swiglu_128x2048_m14_mb2"},
             {28, 128, 2304, "dflash2_int4_swiglu_128x2304_m28_mb4"},
         }) {
        const int rows = 2 * sh.inter;
        const auto x_f = randn_bf16(rng, sh.m * sh.cols, 0.25);
        const auto w_f = randn_bf16(rng, rows * sh.cols, 0.2);
        DeviceArray<uint16_t> x_d(to_bf16(x_f)), w_d(to_bf16(w_f));
        DeviceArray<uint32_t> q128_d(rows * (sh.cols / 8)), q32_d(rows * (sh.cols / 8));
        DeviceArray<uint16_t> s128_d(rows * (sh.cols / 128)), s32_d(rows * (sh.cols / 32));
        DeviceArray<uint16_t> fused128_d(sh.m * sh.inter), fused32_d(sh.m * sh.inter);
        DeviceArray<uint16_t> unfused_fc1_d(sh.m * rows), unfused128_d(sh.m * sh.inter),
            unfused32_d(sh.m * sh.inter);

        spec::dflash2::kernels::quantize_int4_g128(bf16_c(w_d), rows, sh.cols, q128_d.get(),
                                             s128_d.get(), ctx.stream.get());
        const weights::Dense w128{q128_d.get(), s128_d.get(), nullptr, nullptr, rows, sh.cols, 128,
                                  weights::QuantFormat::int4};
        SEPPIA_TEST_CHECK(spec::dflash2::kernels::supports_int4_gemv_swiglu(w128, sh.m));
        spec::dflash2::kernels::int4_gemv_swiglu_bf16(bf16_c(x_d), sh.m, w128, bf16_m(fused128_d),
                                                ctx.facts, ctx.paths, ctx.stream.get());
        spec::dflash2::kernels::int4_gemv_bf16(bf16_c(x_d), sh.m, w128, bf16_m(unfused_fc1_d), false,
                                         ctx.facts, ctx.paths, ctx.stream.get());
        seppia::kernels::norm::swiglu(bf16_c(unfused_fc1_d), bf16_m(unfused128_d), sh.m, sh.inter,
                                      ctx.stream.get());

        spec::dflash2::kernels::quantize_int4_g32(bf16_c(w_d), rows, sh.cols, q32_d.get(), s32_d.get(),
                                            ctx.stream.get());
        const weights::Dense w32{q32_d.get(), s32_d.get(), nullptr, nullptr, rows, sh.cols, 32,
                                 weights::QuantFormat::int4};
        SEPPIA_TEST_CHECK(spec::dflash2::kernels::supports_int4_gemv_swiglu(w32, sh.m));
        spec::dflash2::kernels::int4_gemv_swiglu_bf16(bf16_c(x_d), sh.m, w32, bf16_m(fused32_d),
                                                ctx.facts, ctx.paths, ctx.stream.get());
        spec::dflash2::kernels::int4_gemv_bf16(bf16_c(x_d), sh.m, w32, bf16_m(unfused_fc1_d), false,
                                         ctx.facts, ctx.paths, ctx.stream.get());
        seppia::kernels::norm::swiglu(bf16_c(unfused_fc1_d), bf16_m(unfused32_d), sh.m, sh.inter,
                                      ctx.stream.get());
        ctx.sync();

        OracleCheck chk{sh.label, 2e-2, 2e-2, 1.0};
        SEPPIA_TEST_CHECK(chk(bf16_download(fused128_d), to_f64(bf16_download(unfused128_d))));
        SEPPIA_TEST_CHECK(chk(bf16_download(fused32_d), to_f64(bf16_download(unfused32_d))));
    }
}

void test_universal_q4_lm_head_topk(GpuContext& ctx) {
    Rng rng(781);
    spec::dflash2::kernels::prewarm_topk_attributes();

    auto verify_head = [&](const weights::Dense& w_base, int cols, int prefix_vocab,
                           int total_vocab, int top_k, const std::vector<int>& ms,
                           const std::vector<int32_t>& h_rmap, const std::vector<float>& x_base) {
        SEPPIA_TEST_CHECK(spec::dflash2::kernels::supports_compact_q4_head(w_base));
        cuda::DeviceBuffer q4_buf(q4_lm_head_bytes(prefix_vocab, cols));
        spec::dflash2::kernels::repack_to_q4_tiles(w_base, prefix_vocab, q4_buf.data(), ctx.stream.get());

        DeviceArray<int32_t> rmap_dev(h_rmap);
        weights::Dense hot_w = w_base;
        hot_w.row_map = rmap_dev.get();
        const int q4_blocks = q4_topk_blocks(prefix_vocab);
        const int hot_blocks = q4_hot_tail_blocks(total_vocab - prefix_vocab);
        const int total_chunks = q4_blocks + hot_blocks;
        const int n_q8 = cols / 32;

        const int max_m = *std::max_element(ms.begin(), ms.end());
        DeviceArray<uint16_t> x_all_dev(to_bf16(x_base));
        DeviceArray<float> ref_logits_dev(static_cast<std::size_t>(max_m) * w_base.rows);
        TestQ8Workspace q8_ws(ctx.stream.get());
        for (int off = 0; off < max_m; off += 8) {
            const int chunk = std::min(8, max_m - off);
            seppia::kernels::dense::gemv(x_all_dev.get() + static_cast<std::size_t>(off) * cols,
                                         chunk, cols, w_base,
                                         ref_logits_dev.get() +
                                             static_cast<std::size_t>(off) * w_base.rows,
                                         ctx.facts, ctx.paths, ctx.stream.get(), q8_ws.view());
        }
        ctx.sync();
        const auto ref_logits = ref_logits_dev.download();

        std::vector<int32_t> single_ids;
        std::vector<float> single_vals;
        for (int m : ms) {
            SEPPIA_TEST_CHECK(spec::dflash2::kernels::supports_q4_lm_head_topk(hot_w, m, top_k));
            DeviceArray<int32_t> q8_qs(m * n_q8 * 8), st_ids(m * total_chunks * top_k),
                got_ids(m * top_k);
            DeviceArray<float> q8_d(m * n_q8), st_vals(m * total_chunks * top_k),
                got_vals(m * top_k);
            spec::dflash2::kernels::q4_lm_head_topk(bf16_c(x_all_dev), m, cols, q4_buf.data(),
                                              prefix_vocab, hot_w, total_vocab, top_k, q8_qs.get(),
                                              q8_d.get(), st_vals.get(), st_ids.get(), ctx.facts,
                                              ctx.paths, ctx.stream.get());
            spec::dflash2::kernels::topk_merge(st_vals.get(), st_ids.get(), m, total_chunks, top_k, 1.0f,
                                         0.0f, got_ids.get(), got_vals.get(), ctx.stream.get(),
                                         hot_w.row_map);
            ctx.sync();
            const auto gi = got_ids.download();
            const auto gv = got_vals.download();

            for (int r = 0; r < m; ++r) {
                std::vector<std::pair<float, int32_t>> cand;
                cand.reserve(static_cast<std::size_t>(total_vocab));
                const float* rp = ref_logits.data() + static_cast<std::size_t>(r) * w_base.rows;
                for (int i = 0; i < total_vocab; ++i) cand.emplace_back(rp[h_rmap[i]], h_rmap[i]);
                std::partial_sort(cand.begin(), cand.begin() + top_k, cand.end(),
                                  [](const auto& a, const auto& b) {
                                      return a.first != b.first ? a.first > b.first
                                                                : a.second < b.second;
                                  });
                const int32_t ref_top0 = cand[0].second;
                const int32_t got_top0 = gi[static_cast<std::size_t>(r) * top_k];
                SEPPIA_TEST_EQ(got_top0, ref_top0);
                if (ref_top0 >= prefix_vocab) {
                    const float diff =
                        std::fabs(gv[static_cast<std::size_t>(r) * top_k] - cand[0].first);
                    SEPPIA_TEST_CHECK(diff <= std::max(0.05f, 0.01f * std::fabs(cand[0].first)));
                } else {
                    const float diff =
                        std::fabs(gv[static_cast<std::size_t>(r) * top_k] - cand[0].first);
                    SEPPIA_TEST_CHECK(diff <= std::max(0.5f, 0.15f * std::fabs(cand[0].first)));
                }
            }
            if (m == 1) {
                single_ids = gi;
                single_vals = gv;
            } else if (!single_ids.empty()) {
                for (int k = 0; k < top_k; ++k) {
                    SEPPIA_TEST_EQ(gi[k], single_ids[k]);
                    SEPPIA_TEST_NEAR(gv[k], single_vals[k], 1e-3);
                }
            }
        }
    };

    for (int cols : {2304, 3072}) {
        const int rows = 512;
        const int prefix_vocab = 256;
        const int total_vocab = 320;
        const int max_m = 14;
        auto w_f = randn_bf16(rng, rows * cols, 0.15);
        auto x_f = randn_bf16(rng, max_m * cols, 0.25);

        std::vector<int32_t> h_rmap(static_cast<std::size_t>(total_vocab));
        for (int i = 0; i < prefix_vocab; ++i) h_rmap[i] = i;
        for (int i = prefix_vocab; i < total_vocab; ++i) {
            h_rmap[i] = rows - 1 - (i - prefix_vocab);
        }
        for (int r = 0; r < max_m; ++r) {
            const int target_row = (r % 2 == 0) ? (17 + r * 11) : h_rmap[prefix_vocab + r * 3];
            for (int c = 0; c < cols; ++c) {
                w_f[static_cast<std::size_t>(target_row) * cols + c] =
                    x_f[static_cast<std::size_t>(r) * cols + c] * 0.6f;
            }
        }
        DeviceArray<uint16_t> w_bf16_d(to_bf16(w_f));
        const weights::Dense w_bf16{w_bf16_d.get(), nullptr, nullptr, nullptr, rows, cols, 0,
                                    weights::QuantFormat::bf16};
        verify_head(w_bf16, cols, prefix_vocab, total_vocab, 16,
                    cols == 2304 ? std::vector<int>{1, 7, 14} : std::vector<int>{1, 7}, h_rmap,
                    x_f);
        if (cols == 2304) {
            verify_head(w_bf16, cols, prefix_vocab, 300, 3, {1, 7},
                        std::vector<int32_t>(h_rmap.begin(), h_rmap.begin() + 300), x_f);

            DeviceArray<uint8_t> w_i8_d(static_cast<std::size_t>(rows) * cols);
            DeviceArray<float> s_i8_d(rows);
            seppia::kernels::dense::quantize_int8_rows(w_bf16_d.get(), rows, cols, w_i8_d.get(),
                                                       s_i8_d.get(), ctx.stream.get());
            ctx.sync();
            const weights::Dense w_i8{w_i8_d.get(), s_i8_d.get(), nullptr, nullptr, rows, cols, 0,
                                      weights::QuantFormat::int8};
            verify_head(w_i8, cols, prefix_vocab, total_vocab, 16, {1, 7}, h_rmap, x_f);

            DeviceArray<uint8_t> w_fp8_d(static_cast<std::size_t>(rows) * cols);
            DeviceArray<float> s_fp8_d(rows);
            seppia::kernels::dense::quantize_fp8_rows(w_bf16_d.get(), rows, cols, w_fp8_d.get(),
                                                      s_fp8_d.get(), ctx.stream.get());
            ctx.sync();
            const weights::Dense w_fp8{w_fp8_d.get(), s_fp8_d.get(), nullptr, nullptr, rows, cols,
                                       0, weights::QuantFormat::fp8};
            verify_head(w_fp8, cols, prefix_vocab, total_vocab, 16, {7}, h_rmap, x_f);

            const std::size_t q8_bytes =
                static_cast<std::size_t>(rows) * (cols / 32) * sizeof(seppia::kernels::BlockQ8_0);
            DeviceArray<uint8_t> w_q8_d(q8_bytes);
            seppia::kernels::dense::pack_bf16_to_q8_0(w_bf16_d.get(), rows, cols, w_q8_d.get(),
                                                      ctx.stream.get());
            ctx.sync();
            const weights::Dense w_q8{w_q8_d.get(), nullptr, nullptr, nullptr, rows, cols, 0,
                                      weights::QuantFormat::q8_0};
            verify_head(w_q8, cols, prefix_vocab, total_vocab, 16, {7}, h_rmap, x_f);

            const std::size_t s8_bytes =
                seppia::kernels::dense::s8tc_matrix_bytes(weights::QuantFormat::q8_0, rows, cols);
            DeviceArray<uint8_t> w_q8_s8_d(s8_bytes);
            seppia::kernels::dense::repack_to_s8tc(w_q8_d.get(), weights::QuantFormat::q8_0, rows,
                                                   cols, w_q8_s8_d.get(), ctx.stream.get());
            ctx.sync();
            weights::Dense w_q8_s8{w_q8_s8_d.get(), nullptr, nullptr, nullptr, rows, cols, 0,
                                   weights::QuantFormat::q8_0};
            w_q8_s8.layout = weights::DenseLayout::s8tc_16x32;
            verify_head(w_q8_s8, cols, prefix_vocab, total_vocab, 16, {1, 7, 14}, h_rmap, x_f);

            const int nchunks = cols / 256;
            std::vector<uint8_t> raw_q6(static_cast<std::size_t>(rows) * nchunks *
                                        sizeof(seppia::kernels::BlockQ6_K));
            for (int r = 0; r < rows; ++r) {
                uint8_t* rp = raw_q6.data() + static_cast<std::size_t>(r) * nchunks *
                                                  sizeof(seppia::kernels::BlockQ6_K);
                for (int b = 0; b < nchunks; ++b) {
                    seppia::kernels::BlockQ6_K blk{};
                    blk.d = f32_to_f16(static_cast<float>(0.002 * rng.uniform(0.5, 1.5)));
                    for (uint8_t& v : blk.ql) v = static_cast<uint8_t>(rng.next() & 0xFFu);
                    for (uint8_t& v : blk.qh) v = static_cast<uint8_t>(rng.next() & 0xFFu);
                    for (int8_t& s : blk.scales) {
                        s = static_cast<int8_t>(static_cast<int>(rng.next() % 127) - 63);
                    }
                    std::memcpy(rp + static_cast<std::size_t>(b) * sizeof(blk), &blk, sizeof(blk));
                }
            }
            DeviceArray<uint8_t> w_q6_d(raw_q6);
            const weights::Dense w_q6{w_q6_d.get(), nullptr, nullptr, nullptr, rows, cols, 0,
                                      weights::QuantFormat::q6_k};
            const std::size_t q6_s8_bytes =
                seppia::kernels::dense::s8tc_matrix_bytes(weights::QuantFormat::q6_k, rows, cols);
            DeviceArray<uint8_t> w_q6_s8_d(q6_s8_bytes);
            seppia::kernels::dense::repack_to_s8tc(w_q6_d.get(), weights::QuantFormat::q6_k, rows,
                                                   cols, w_q6_s8_d.get(), ctx.stream.get());
            ctx.sync();
            weights::Dense w_q6_s8{w_q6_s8_d.get(), nullptr, nullptr, nullptr, rows, cols, 0,
                                   weights::QuantFormat::q6_k};
            w_q6_s8.layout = weights::DenseLayout::s8tc_16x32;
            DeviceArray<uint16_t> x_q6_d(to_bf16(x_f));
            const std::vector<int32_t> q6_map(h_rmap.begin(), h_rmap.begin() + 300);
            for (const weights::Dense& wq : {w_q6, w_q6_s8}) {
                cuda::DeviceBuffer qb(q4_lm_head_bytes(prefix_vocab, cols));
                spec::dflash2::kernels::repack_to_q4_tiles(wq, prefix_vocab, qb.data(), ctx.stream.get());
                DeviceArray<int32_t> rm(q6_map);
                weights::Dense hw = wq;
                hw.row_map = rm.get();
                const int qb_n = q4_topk_blocks(prefix_vocab);
                const int hb_n = q4_hot_tail_blocks(300 - prefix_vocab);
                const int tc_n = qb_n + hb_n;
                DeviceArray<int32_t> q8_qs(7 * (cols / 32) * 8), si(7 * tc_n * 16), gi(7 * 16);
                DeviceArray<float> q8_d(7 * (cols / 32)), sv(7 * tc_n * 16), gv(7 * 16);
                spec::dflash2::kernels::q4_lm_head_topk(bf16_c(x_q6_d), 7, cols, qb.data(),
                                                  prefix_vocab, hw, 300, 16, q8_qs.get(),
                                                  q8_d.get(), sv.get(), si.get(), ctx.facts,
                                                  ctx.paths, ctx.stream.get());
                spec::dflash2::kernels::topk_merge(sv.get(), si.get(), 7, tc_n, 16, 1.0f, 0.0f, gi.get(),
                                             gv.get(), ctx.stream.get(), hw.row_map);
                ctx.sync();
                const auto ids = gi.download();
                for (int32_t id : ids) SEPPIA_TEST_CHECK(id >= 0 && id < rows);
            }
        }
    }
}

void test_compact_q4_vram_reserve_and_tiers(GpuContext& ctx) {
    constexpr int k_h = 512, k_i = 512, k_nh = 8, k_nkvh = 2, k_hd = 64, k_v = 106496, k_rank = 128;
    constexpr int k_taps = 2, k_cgrp = 16, k_cproj = 2 * k_taps * (k_h / k_cgrp);
    test::TempDir tmp("dflash2_compact_q4_vram");
    test::write_text_file(tmp.child("config.json"), R"({
      "architectures":["DFlash2DraftModel"],"hidden_size":512,"intermediate_size":512,
      "num_hidden_layers":1,"num_attention_heads":8,"num_key_value_heads":2,"head_dim":64,
      "vocab_size":106496,"rms_norm_eps":1e-6,"rope_theta":10000.0,"sliding_window":64,
      "use_sliding_window":true,"is_causal":true,
      "dflash_config":{"block_size":8,"target_layer_ids":[0],"mask_token_id":106488,
        "conv_kernel_size":2,"conv_group_size":16,"selector_rank":128,"selector_top_k":16}
    })");

    Rng rng(809);
    std::deque<std::vector<uint16_t>> bf16_bufs;
    std::deque<std::vector<float>> f32_bufs;
    std::vector<weights::safetensors::WriteTensor> tensors;
    struct TSpec {
        const char* name;
        std::vector<int64_t> shape;
        double scale, off;
        bool f32;
    };
    for (const TSpec& ts : {
             TSpec{"fc.weight", {k_h, k_h}, 0.1, 0.0, false},
             {"hidden_norm.weight", {k_h}, 0.05, 1.0, false},
             {"norm.weight", {k_h}, 0.05, 1.0, false},
             {"candidate_selector.hidden_projection.weight", {k_rank, k_h}, 0.1, 0.0, false},
             {"candidate_selector.predecessor_codebook", {k_v, k_rank}, 0.1, 0.0, false},
             {"candidate_selector.successor_codebook", {k_v, k_rank}, 0.1, 0.0, false},
             {"layers.0.input_layernorm.weight", {k_h}, 0.05, 1.0, false},
             {"layers.0.post_attention_layernorm.weight", {k_h}, 0.05, 1.0, false},
             {"layers.0.self_attn.q_norm.weight", {k_hd}, 0.05, 1.0, false},
             {"layers.0.self_attn.k_norm.weight", {k_hd}, 0.05, 1.0, false},
             {"layers.0.self_attn.q_proj.weight", {k_nh * k_hd, k_h}, 0.1, 0.0, false},
             {"layers.0.self_attn.k_proj.weight", {k_nkvh * k_hd, k_h}, 0.1, 0.0, false},
             {"layers.0.self_attn.v_proj.weight", {k_nkvh * k_hd, k_h}, 0.1, 0.0, false},
             {"layers.0.self_attn.o_proj.weight", {k_h, k_nh * k_hd}, 0.1, 0.0, false},
             {"layers.0.mlp.gate_proj.weight", {k_i, k_h}, 0.1, 0.0, false},
             {"layers.0.mlp.up_proj.weight", {k_i, k_h}, 0.1, 0.0, false},
             {"layers.0.mlp.down_proj.weight", {k_h, k_i}, 0.1, 0.0, false},
             {"layers.0.attention_conv.base_kernel", {2, k_taps, k_h}, 0.1, 0.0, false},
             {"layers.0.attention_conv.kernel_projection.weight", {k_cproj, k_h}, 0.1, 0.0, false},
             {"layers.0.mlp_conv.base_kernel", {2, k_taps, k_h}, 0.1, 0.0, false},
             {"layers.0.mlp_conv.kernel_projection.weight", {k_cproj, k_h}, 0.1, 0.0, false},
         }) {
        std::size_t n = 1;
        for (int64_t d : ts.shape) n *= static_cast<std::size_t>(d);
        if (ts.f32) {
            const auto& v = f32_bufs.emplace_back(randn(rng, n, ts.scale));
            tensors.push_back(
                {ts.name, weights::Storage::f32, ts.shape, std::as_bytes(std::span<const float>(v))});
        } else {
            const auto& v = bf16_bufs.emplace_back(to_bf16(randn(rng, n, ts.scale, ts.off)));
            tensors.push_back({ts.name, weights::Storage::bf16, ts.shape,
                               std::as_bytes(std::span<const uint16_t>(v))});
        }
    }
    weights::safetensors::write_file(tmp.child("model.safetensors"), tensors);

    DeviceArray<uint16_t> emb_d(to_bf16(randn(rng, static_cast<std::size_t>(k_v) * k_h, 0.15)));
    DeviceArray<uint16_t> unemb_d(to_bf16(randn(rng, static_cast<std::size_t>(k_v) * k_h, 0.15)));
    DeviceArray<uint16_t> taps_d(to_bf16(randn(rng, 4 * k_h, 0.2)));
    spec::SharedWeights shared{};
    shared.embed = {emb_d.get(), nullptr, nullptr, nullptr, k_v, k_h, 0, weights::QuantFormat::bf16};
    shared.unembed = {unemb_d.get(), nullptr, nullptr, nullptr, k_v, k_h, 0,
                      weights::QuantFormat::bf16};
    shared.valid_vocab_size = k_v;
    const std::array<int32_t, 4> prompt_toks = {10, 20, 30, 40};

    perf::state().reset();
    spec::Settings ok_s{};
    ok_s.weights_path = tmp.path();
    ok_s.weight_format = weights::QuantFormat::bf16;
    ok_s.host_codebooks = false;
    DFlash2 ok_df(ok_s, ctx.facts, true, tmp.path(), shared, 64, ctx.stream.get());
    SEPPIA_TEST_EQ(ok_df.num_shortlist_tiers(), 2);
    SEPPIA_TEST_EQ(ok_df.compact_q4_vocab(), k_shortlist_tier0 - k_shortlist_hot_slots);
    SEPPIA_TEST_EQ(test::perf_note_count("dflash2_compact_q4_skipped_vram"), std::size_t{0});
    const std::array<int, 2> buckets{1, 2};
    ok_df.init_slots(2, ctx.stream.get());
    SEPPIA_TEST_THROWS(ok_df.warm_slots(buckets, 8, ctx.stream.get(), std::size_t{1} << 60),
                       mem::Exhausted);
    ok_df.warm_slots(buckets, 8, ctx.stream.get());
    SEPPIA_TEST_EQ(ok_df.length(), 0);
    SEPPIA_TEST_THROWS(ok_df.warm_slots(buckets, 8, ctx.stream.get(), std::size_t{1} << 60),
                       mem::Exhausted);
    ok_df.reset(ctx.stream.get());
    ok_df.note_prompt(prompt_toks, taps_d.get(), 0, ctx.stream.get());
    const spec::Proposal p_ok =
        ok_df.propose(55, 4, spec::DraftArgs{.seed = 1ULL}, ctx.stream.get());
    ctx.sync();
    std::vector<int32_t> ok_toks(static_cast<std::size_t>(p_ok.max_tokens));
    CUDA_CHECK(cudaMemcpy(ok_toks.data(), p_ok.tokens_dev, ok_toks.size() * sizeof(int32_t),
                          cudaMemcpyDeviceToHost));
    for (int32_t t : ok_toks) SEPPIA_TEST_CHECK(t >= 0 && t < k_v);

    perf::state().reset();
    std::size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    spec::Settings tight_s = ok_s;
    tight_s.vram_reserve_bytes = free_b;
    DFlash2 tight_df(tight_s, ctx.facts, true, tmp.path(), shared, 64, ctx.stream.get());
    SEPPIA_TEST_EQ(tight_df.num_shortlist_tiers(), 2);
    SEPPIA_TEST_EQ(tight_df.compact_q4_vocab(), 0);
    SEPPIA_TEST_EQ(test::perf_note_count("dflash2_compact_q4_skipped_vram"), std::size_t{1});
    tight_df.warm_slots(std::span(buckets).first(1), 8, ctx.stream.get());
    tight_df.reset(ctx.stream.get());
    tight_df.note_prompt(prompt_toks, taps_d.get(), 0, ctx.stream.get());
    const spec::Proposal p_tight =
        tight_df.propose(55, 4, spec::DraftArgs{.seed = 1ULL}, ctx.stream.get());
    ctx.sync();
    std::vector<int32_t> tight_toks(static_cast<std::size_t>(p_tight.max_tokens));
    CUDA_CHECK(cudaMemcpy(tight_toks.data(), p_tight.tokens_dev, tight_toks.size() * sizeof(int32_t),
                          cudaMemcpyDeviceToHost));
    for (int32_t t : tight_toks) SEPPIA_TEST_CHECK(t >= 0 && t < k_v);
}

void test_boot_graph_warm_budget_and_clean_state(GpuContext& ctx) {
    DeviceArray<int32_t> state_buf(std::vector<int32_t>{12345});
    DeviceArray<int32_t> src_buf(std::vector<int32_t>{99999});
    cuda::Graph graph;

    auto mutate_state = [&]() {
        CUDA_CHECK(cudaMemcpyAsync(state_buf.get(), src_buf.get(), sizeof(int32_t),
                                   cudaMemcpyDeviceToDevice, ctx.stream.get()));
    };
    graph.capture(ctx.stream.get(), mutate_state);
    ctx.sync();
    SEPPIA_TEST_CHECK(!graph.has_replayed());
    SEPPIA_TEST_EQ(state_buf.download()[0], 12345);

    graph.instantiate(ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_CHECK(graph.is_ready() && !graph.has_replayed());
    SEPPIA_TEST_EQ(state_buf.download()[0], 12345);

    graph.launch(ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_CHECK(graph.has_replayed());
    SEPPIA_TEST_EQ(state_buf.download()[0], 99999);
}

void test_selector_tree_meta_evict_and_rope_offset(GpuContext& ctx) {
    Rng rng(907);
    constexpr int k_slots = 7;
    constexpr int k_top_k = 16;
    constexpr int k_rank = 64;
    constexpr int k_vocab = 256;
    constexpr int32_t k_anchor = 13;

    std::vector<int32_t> cand_ids(k_slots * k_top_k);
    std::vector<float> unary_sharp(k_slots * k_top_k, 0.0f);
    std::vector<float> unary_flat(k_slots * k_top_k, 0.0f);
    for (int s = 0; s < k_slots; ++s) {
        for (int c = 0; c < k_top_k; ++c) {
            cand_ids[static_cast<std::size_t>(s * k_top_k + c)] = (s * 19 + c * 7 + 5) % k_vocab;
        }
        unary_sharp[static_cast<std::size_t>(s * k_top_k)] = 10.0f;
        unary_flat[static_cast<std::size_t>(s * k_top_k)] = 0.8f;
    }

    DeviceArray<int32_t> cand_dev(cand_ids);
    DeviceArray<float> sharp_dev(unary_sharp), flat_dev(unary_flat);
    DeviceArray<uint16_t> h_dev(std::vector<uint16_t>(k_slots * k_rank, 0u));
    DeviceArray<uint16_t> pred_dev(std::vector<uint16_t>(k_vocab * k_rank, 0u));
    DeviceArray<uint16_t> succ_dev(std::vector<uint16_t>(k_vocab * k_rank, 0u));
    const weights::Dense pred_w{pred_dev.get(), nullptr, nullptr, nullptr,
                                k_vocab, k_rank, 0, weights::QuantFormat::bf16};
    const weights::Dense succ_w{succ_dev.get(), nullptr, nullptr, nullptr,
                                k_vocab, k_rank, 0, weights::QuantFormat::bf16};

    DeviceArray<DeviceParams> p_dev(1);
    auto run_tree = [&](const DeviceArray<float>& u_dev) {
        spec::dflash2::kernels::set_params(
            p_dev.get(), k_anchor, nullptr, 0, 8, 32, 0.0f, ctx.stream.get(), 0, 1.0f, 42ULL,
            spec::TreeCut{.target_nodes = 8,
                          .alt_nodes = 5,
                          .max_width = 4,
                          .temperature = 1.25f,
                          .depth_decay = 0.95f});
        spec::dflash2::kernels::selector_tree(cand_dev.get(), u_dev.get(), bf16_c(h_dev), pred_w, succ_w,
                                        p_dev.get(), k_slots, k_top_k, k_rank, 0.0f,
                                        ctx.stream.get());
        ctx.sync();
        return p_dev.download()[0];
    };

    const DeviceParams sharp_out = run_tree(sharp_dev);
    SEPPIA_TEST_EQ(sharp_out.tree_spec.num_nodes, 8);
    SEPPIA_TEST_EQ(sharp_out.tree_spec_evict.num_nodes, 5);
    SEPPIA_TEST_EQ(sharp_out.tree_spec_evict.tokens[0], k_anchor);
    SEPPIA_TEST_EQ(sharp_out.tree_spec_evict.parent[0], -1);
    SEPPIA_TEST_EQ(sharp_out.tree_stats.actual_nodes, 8);
    SEPPIA_TEST_CHECK(spec::tree_exp_tokens(sharp_out.tree_stats, 5) >= 4.5f);
    SEPPIA_TEST_CHECK(spec::tree_exp_tokens(sharp_out.tree_stats, 8) >
                      spec::tree_exp_tokens(sharp_out.tree_stats, 5) + 2.0f);
    SEPPIA_TEST_CHECK(spec::tree_deep_prob(sharp_out.tree_stats) > 0.85f);
    SEPPIA_TEST_EQ(sharp_out.tree_stats.spine_len, 8);
    SEPPIA_TEST_EQ(sharp_out.tree_stats.spine_tokens[0], k_anchor);
    for (int s = 0; s < k_slots; ++s) {
        SEPPIA_TEST_EQ(sharp_out.tree_stats.spine_tokens[static_cast<std::size_t>(s + 1)],
                       cand_ids[static_cast<std::size_t>(s * k_top_k)]);
    }

    const DeviceParams flat_out = run_tree(flat_dev);
    SEPPIA_TEST_EQ(flat_out.tree_spec.num_nodes, 8);
    SEPPIA_TEST_EQ(flat_out.tree_spec_evict.num_nodes, 5);
    SEPPIA_TEST_EQ(flat_out.tree_stats.actual_nodes, 8);
    SEPPIA_TEST_CHECK(spec::tree_exp_tokens(flat_out.tree_stats, 5) <=
                      spec::tree_exp_tokens(flat_out.tree_stats, 8) + 1e-5f);
    SEPPIA_TEST_CHECK(spec::tree_deep_prob(flat_out.tree_stats) < 0.05f);

    constexpr int k_blk = 8;
    constexpr int k_hq = 4;
    constexpr int k_hkv = 2;
    constexpr int k_hd = 64;
    constexpr int k_qkv_dim = (k_hq + 2 * k_hkv) * k_hd;
    const auto qkv_h = randn_bf16(rng, k_blk * k_qkv_dim, 0.5);
    const auto nw_h = randn_bf16(rng, k_hd, 0.3);
    DeviceArray<uint16_t> qkv_d(to_bf16(qkv_h));
    DeviceArray<uint16_t> nw_d(to_bf16(nw_h));
    DeviceArray<uint16_t> q_ref(k_blk * k_hq * k_hd), k_ref(k_blk * k_hkv * k_hd),
        v_ref(k_blk * k_hkv * k_hd);
    DeviceArray<uint16_t> q_off(k_blk * k_hq * k_hd), k_off(k_blk * k_hkv * k_hd),
        v_off(k_blk * k_hkv * k_hd);
    DeviceArray<int64_t> pos_direct(std::vector<int64_t>{39});
    DeviceArray<int64_t> pos_base(std::vector<int64_t>{32});
    DeviceArray<int64_t> rope_off(std::vector<int64_t>{7});

    spec::dflash2::kernels::fused_qkv_norm_rope(bf16_c(qkv_d), bf16_c(nw_d), bf16_c(nw_d), bf16_m(q_ref),
                                          bf16_m(k_ref), bf16_m(v_ref), k_blk, k_hq, k_hkv, k_hd,
                                          1e-6f, 1000000.0f, pos_direct.get(), 0, ctx.stream.get());
    spec::dflash2::kernels::fused_qkv_norm_rope(bf16_c(qkv_d), bf16_c(nw_d), bf16_c(nw_d), bf16_m(q_off),
                                          bf16_m(k_off), bf16_m(v_off), k_blk, k_hq, k_hkv, k_hd,
                                          1e-6f, 1000000.0f, pos_base.get(), 0, ctx.stream.get(), 1,
                                          rope_off.get());
    ctx.sync();
    SEPPIA_TEST_CHECK(q_ref.download() == q_off.download());
    SEPPIA_TEST_CHECK(k_ref.download() == k_off.download());
    SEPPIA_TEST_CHECK(v_ref.download() == v_off.download());
}

void test_adversarial_sentinel_guards(const GpuContext& ctx) {
    using namespace seppia::spec::dflash2;
    constexpr int k_vocab = 64;
    constexpr int k_rank = 64;
    constexpr int k_top_k = 8;
    constexpr int k_slots = 7;
    constexpr int32_t k_mask = 5;

    const float qnan = std::numeric_limits<float>::quiet_NaN();
    DeviceArray<float> nan_logits(std::vector<float>(static_cast<std::size_t>(2 * k_vocab), qnan));
    DeviceArray<float> stage_vals(static_cast<std::size_t>(2 * 64 * k_top_k));
    DeviceArray<int32_t> stage_ids(static_cast<std::size_t>(2 * 64 * k_top_k));
    DeviceArray<int32_t> out_ids(static_cast<std::size_t>(2 * k_top_k));
    DeviceArray<float> out_vals(static_cast<std::size_t>(2 * k_top_k));
    spec::dflash2::kernels::topk_candidates(nan_logits.get(), 2, k_vocab, k_vocab, k_top_k, 1.0f, 0.0f,
                                      stage_vals.get(), stage_ids.get(), out_ids.get(),
                                      out_vals.get(), ctx.stream.get());
    ctx.sync();
    for (int32_t id : out_ids.download()) {
        SEPPIA_TEST_CHECK(id >= 0 && id < k_vocab);
    }

    DeviceArray<DeviceParams> p_dev(1);
    DeviceArray<int32_t> bad_neg(std::vector<int32_t>{-1});
    DeviceArray<int32_t> bad_oob(std::vector<int32_t>{k_vocab + 7});
    spec::dflash2::kernels::set_params(
        p_dev.get(), -1, bad_neg.get(), k_mask, 8, 16, 0.0f, ctx.stream.get(), 0, 1.0f, 0ULL,
        spec::TreeCut{.max_width = 4, .temperature = 0.0f, .depth_decay = 0.95f}, {}, 0, k_vocab);
    ctx.sync();
    SEPPIA_TEST_EQ(p_dev.download()[0].block_ids[0], k_mask);

    spec::dflash2::kernels::set_advance_params(
        p_dev.get(), 0, bad_oob.get(), k_mask, 8, 0, 16, 0.0f, ctx.stream.get(), 0, 1.0f, 0ULL,
        spec::TreeCut{.max_width = 4, .temperature = 0.0f, .depth_decay = 0.95f}, {}, 0, k_vocab);
    ctx.sync();
    SEPPIA_TEST_EQ(p_dev.download()[0].block_ids[0], k_mask);

    Rng rng(0xD41A5421ULL);
    const std::size_t cb_elems = static_cast<std::size_t>(k_vocab) * k_rank;
    const std::vector<float> cb_f = randn(rng, cb_elems, 0.1);
    const std::vector<uint16_t> cb_bf16 = to_bf16(cb_f);
    DeviceArray<uint16_t> pred_bf(cb_bf16);
    DeviceArray<uint16_t> succ_bf(cb_bf16);
    DeviceArray<uint8_t> pred_i8(cb_elems);
    DeviceArray<float> pred_i8_sc(static_cast<std::size_t>(k_vocab));
    DeviceArray<uint8_t> succ_i8(cb_elems);
    DeviceArray<float> succ_i8_sc(static_cast<std::size_t>(k_vocab));
    seppia::kernels::dense::quantize_int8_rows(pred_bf.get(), k_vocab, k_rank, pred_i8.get(),
                                               pred_i8_sc.get(), ctx.stream.get());
    seppia::kernels::dense::quantize_int8_rows(succ_bf.get(), k_vocab, k_rank, succ_i8.get(),
                                               succ_i8_sc.get(), ctx.stream.get());

    std::vector<int32_t> bad_cands(static_cast<std::size_t>(k_slots * k_top_k), 0x7FFFFFFF);
    for (int s = 0; s < k_slots; ++s) {
        bad_cands[static_cast<std::size_t>(s * k_top_k + 0)] = -1;
        bad_cands[static_cast<std::size_t>(s * k_top_k + 1)] = 0x7FFFFFFF;
        bad_cands[static_cast<std::size_t>(s * k_top_k + 2)] = k_vocab + 1000;
        bad_cands[static_cast<std::size_t>(s * k_top_k + 3)] = 3;
    }
    DeviceArray<int32_t> cand_dev(bad_cands);
    DeviceArray<float> u_dev(std::vector<float>(static_cast<std::size_t>(k_slots * k_top_k), 0.5f));
    DeviceArray<uint16_t> h_dev(
        to_bf16(randn(rng, static_cast<std::size_t>(k_slots) * k_rank, 0.2)));
    DeviceArray<int32_t> draft_toks(k_slots);
    DeviceArray<int32_t> draft_cnt(1);
    DeviceArray<float> draft_conf(k_slots);

    std::vector<BatchDeviceParams> bp_h(1);
    bp_h[0].in.anchor_tokens[0] = -1;
    bp_h[0].in.temperatures[0] = 0.0f;
    DeviceArray<BatchDeviceParams> bp_dev(bp_h);

    for (bool use_i8 : {false, true}) {
        weights::Dense pred_w{};
        pred_w.rows = k_vocab;
        pred_w.cols = k_rank;
        pred_w.format = use_i8 ? weights::QuantFormat::int8 : weights::QuantFormat::bf16;
        pred_w.data = use_i8 ? static_cast<const void*>(pred_i8.get())
                             : static_cast<const void*>(pred_bf.get());
        pred_w.scales = use_i8 ? static_cast<const void*>(pred_i8_sc.get()) : nullptr;

        weights::Dense succ_w = pred_w;
        succ_w.data = use_i8 ? static_cast<const void*>(succ_i8.get())
                             : static_cast<const void*>(succ_bf.get());
        succ_w.scales = use_i8 ? static_cast<const void*>(succ_i8_sc.get()) : nullptr;

        spec::dflash2::kernels::selector_walk(cand_dev.get(), u_dev.get(), bf16_c(h_dev), pred_w, succ_w,
                                        bad_neg.get(), -1, nullptr, 0.0f, k_slots, k_top_k, k_rank,
                                        0.0f, draft_toks.get(), draft_cnt.get(), draft_conf.get(),
                                        0.0f, ctx.stream.get());
        spec::dflash2::kernels::selector_tree(cand_dev.get(), u_dev.get(), bf16_c(h_dev), pred_w, succ_w,
                                        p_dev.get(), k_slots, k_top_k, k_rank, 0.0f,
                                        ctx.stream.get());
        spec::dflash2::kernels::selector_walk(cand_dev.get(), u_dev.get(), bf16_c(h_dev), pred_w, succ_w,
                                        bp_dev.get(), 1, k_slots, k_top_k, k_rank, 0.0f,
                                        ctx.stream.get());
        spec::dflash2::kernels::selector_tree_slots(cand_dev.get(), u_dev.get(), bf16_c(h_dev), pred_w,
                                              succ_w, bp_dev.get(), 1, k_slots, k_top_k, k_rank,
                                              0.0f, ctx.stream.get());
        ctx.sync();
    }
    std::printf("PASS dflash2 adversarial -1/0x7FFFFFFF sentinel guards\n");
}

void verify_tree_spec_invariants(const seppia::kernels::TreeSpec& ts, int expected_nodes,
                                 int32_t anchor) {
    SEPPIA_TEST_EQ(ts.num_nodes, expected_nodes);
    SEPPIA_TEST_CHECK(ts.num_nodes >= 1 && ts.num_nodes <= seppia::kernels::k_max_tree_nodes);
    SEPPIA_TEST_EQ(ts.tokens[0], anchor);
    SEPPIA_TEST_EQ(ts.parent[0], int8_t{-1});
    SEPPIA_TEST_EQ(ts.depth[0], int8_t{0});
    SEPPIA_TEST_EQ(ts.attn_mask[0], uint64_t{1ULL});

    std::array<uint64_t, seppia::kernels::k_max_tree_nodes> expected_child_mask{};
    int max_dep = 0;
    for (int i = 1; i < ts.num_nodes; ++i) {
        const int par = static_cast<int>(ts.parent[i]);
        SEPPIA_TEST_CHECK(par >= 0 && par < i);
        SEPPIA_TEST_EQ(static_cast<int>(ts.depth[i]), static_cast<int>(ts.depth[par]) + 1);
        if (static_cast<int>(ts.depth[i]) > max_dep) max_dep = static_cast<int>(ts.depth[i]);
        SEPPIA_TEST_EQ(ts.attn_mask[i], ts.attn_mask[par] | (uint64_t{1} << i));
        expected_child_mask[static_cast<std::size_t>(par)] |= (uint64_t{1} << i);
        for (int j = 1; j < i; ++j) {
            if (ts.parent[j] == ts.parent[i]) {
                SEPPIA_TEST_CHECK(ts.tokens[j] != ts.tokens[i]);
            }
        }
    }
    SEPPIA_TEST_EQ(ts.max_depth, max_dep);
    for (int i = 0; i < ts.num_nodes; ++i) {
        SEPPIA_TEST_EQ(ts.child_mask[i], expected_child_mask[static_cast<std::size_t>(i)]);
    }
}

void test_selector_tree_suffix_hint_graft(GpuContext& ctx) {
    constexpr int k_slots = 7;
    constexpr int k_top_k = 16;
    constexpr int k_rank = 64;
    constexpr int k_vocab = 256;
    constexpr int32_t k_anchor = 13;

    std::vector<int32_t> cand_ids(k_slots * k_top_k);
    std::vector<float> unary(k_slots * k_top_k, 0.0f);
    for (int s = 0; s < k_slots; ++s) {
        for (int c = 0; c < k_top_k; ++c) {
            cand_ids[static_cast<std::size_t>(s * k_top_k + c)] = 20 + s * k_top_k + c;
        }
        unary[static_cast<std::size_t>(s * k_top_k + 0)] = 2.5f;
        unary[static_cast<std::size_t>(s * k_top_k + 1)] = 1.6f;
        unary[static_cast<std::size_t>(s * k_top_k + 2)] = 1.0f;
    }

    DeviceArray<int32_t> cand_dev(cand_ids);
    DeviceArray<float> u_dev(unary);
    DeviceArray<uint16_t> h_dev(std::vector<uint16_t>(k_slots * k_rank, 0u));
    DeviceArray<uint16_t> pred_dev(std::vector<uint16_t>(k_vocab * k_rank, 0u));
    DeviceArray<uint16_t> succ_dev(std::vector<uint16_t>(k_vocab * k_rank, 0u));
    const weights::Dense pred_w{pred_dev.get(), nullptr, nullptr, nullptr,
                                k_vocab, k_rank, 0, weights::QuantFormat::bf16};
    const weights::Dense succ_w{succ_dev.get(), nullptr, nullptr, nullptr,
                                k_vocab, k_rank, 0, weights::QuantFormat::bf16};

    DeviceArray<DeviceParams> p_dev(1);
    auto run_with_hint = [&](const SuffixHint& hint) {
        spec::dflash2::kernels::set_params(
            p_dev.get(), k_anchor, nullptr, 0, 8, 4096, 0.0f, ctx.stream.get(), 0, 1.0f, 7ULL,
            spec::TreeCut{.target_nodes = 8,
                          .alt_nodes = 5,
                          .max_width = 4,
                          .temperature = 1.25f,
                          .depth_decay = 0.95f},
            hint, 0, k_vocab);
        spec::dflash2::kernels::selector_tree(cand_dev.get(), u_dev.get(), bf16_c(h_dev), pred_w, succ_w,
                                        p_dev.get(), k_slots, k_top_k, k_rank, 0.0f,
                                        ctx.stream.get());
        ctx.sync();
        return p_dev.download()[0];
    };

    const std::array<int32_t, k_slots> oov_suf{220, 221, 222, 223, 224, 225, 226};

    {
        SuffixHint weak{};
        weak.match_len = 5;
        weak.count = k_slots;
        for (int i = 0; i < k_slots; ++i) weak.tokens[i] = oov_suf[static_cast<std::size_t>(i)];
        const DeviceParams out = run_with_hint(weak);
        verify_tree_spec_invariants(out.tree_spec, 8, k_anchor);
        verify_tree_spec_invariants(out.tree_spec_evict, 5, k_anchor);
        for (int i = 1; i < out.tree_spec.num_nodes; ++i) {
            SEPPIA_TEST_CHECK(out.tree_spec.tokens[i] != oov_suf[0]);
        }
    }

    for (const int ml : {6, 8, 11}) {
        SuffixHint hint{};
        hint.match_len = ml;
        hint.count = k_slots;
        for (int i = 0; i < k_slots; ++i) hint.tokens[i] = oov_suf[static_cast<std::size_t>(i)];
        const DeviceParams out = run_with_hint(hint);
        verify_tree_spec_invariants(out.tree_spec, 8, k_anchor);
        verify_tree_spec_invariants(out.tree_spec_evict, 5, k_anchor);

        int cur = 0;
        int matched_depth = 0;
        for (int d = 0; d < k_slots; ++d) {
            int next_node = -1;
            for (int i = 1; i < out.tree_spec.num_nodes; ++i) {
                if (static_cast<int>(out.tree_spec.parent[i]) == cur &&
                    out.tree_spec.tokens[i] == oov_suf[static_cast<std::size_t>(d)]) {
                    next_node = i;
                    break;
                }
            }
            if (next_node < 0) break;
            cur = next_node;
            ++matched_depth;
        }
        SEPPIA_TEST_CHECK(matched_depth >= 2);
        bool has_dflash_child = false;
        for (int i = 1; i < out.tree_spec.num_nodes; ++i) {
            if (out.tree_spec.parent[i] == 0 && out.tree_spec.tokens[i] == cand_ids[0]) {
                has_dflash_child = true;
            }
        }
        SEPPIA_TEST_CHECK(has_dflash_child);
    }

    {
        SuffixHint in_topk{};
        in_topk.match_len = 8;
        in_topk.count = 4;
        for (int i = 0; i < 4; ++i) {
            in_topk.tokens[i] = cand_ids[static_cast<std::size_t>(i * k_top_k + 2)];
        }
        const DeviceParams out = run_with_hint(in_topk);
        verify_tree_spec_invariants(out.tree_spec, 8, k_anchor);
        verify_tree_spec_invariants(out.tree_spec_evict, 5, k_anchor);
        bool found_boosted = false;
        for (int i = 1; i < out.tree_spec.num_nodes; ++i) {
            if (out.tree_spec.parent[i] == 0 && out.tree_spec.tokens[i] == in_topk.tokens[0]) {
                found_boosted = true;
            }
        }
        SEPPIA_TEST_CHECK(found_boosted);
    }
}

void test_nope_and_mixed_rings(GpuContext& ctx) {
    Rng rng(9101);
    constexpr int k_blk = 4;
    constexpr int k_qh = 4;
    constexpr int k_kvh = 2;
    constexpr int k_hd = 128;
    constexpr int k_qd = k_qh * k_hd;
    constexpr int k_kvd = k_kvh * k_hd;
    constexpr int k_qkv_stride = k_qd + 2 * k_kvd;
    constexpr float k_eps = 1e-5f;
    constexpr float k_theta = 1000000.0f;
    constexpr int64_t k_pos = 137;

    const auto qkv_f = randn_bf16(rng, k_blk * k_qkv_stride, 0.5);
    const auto qnw_f = randn_bf16(rng, k_hd, 1.0);
    const auto knw_f = randn_bf16(rng, k_hd, 1.0);
    DeviceArray<uint16_t> qkv_d(to_bf16(qkv_f)), qnw_d(to_bf16(qnw_f)), knw_d(to_bf16(knw_f));
    DeviceArray<uint16_t> q_nope_d(k_blk * k_qd), k_nope_d(k_blk * k_kvd), v_nope_d(k_blk * k_kvd);
    DeviceArray<uint16_t> q_rope_d(k_blk * k_qd), k_rope_d(k_blk * k_kvd), v_rope_d(k_blk * k_kvd);

    spec::dflash2::kernels::fused_qkv_norm_rope(bf16_c(qkv_d), bf16_c(qnw_d), bf16_c(knw_d),
                                          bf16_m(q_nope_d), bf16_m(k_nope_d), bf16_m(v_nope_d),
                                          k_blk, k_qh, k_kvh, k_hd, k_eps, k_theta, nullptr, k_pos,
                                          ctx.stream.get(), 1, nullptr, false);
    spec::dflash2::kernels::fused_qkv_norm_rope(bf16_c(qkv_d), bf16_c(qnw_d), bf16_c(knw_d),
                                          bf16_m(q_rope_d), bf16_m(k_rope_d), bf16_m(v_rope_d),
                                          k_blk, k_qh, k_kvh, k_hd, k_eps, k_theta, nullptr, k_pos,
                                          ctx.stream.get(), 1, nullptr, true);
    ctx.sync();

    const auto q_nope_h = bf16_download(q_nope_d);
    const auto k_nope_h = bf16_download(k_nope_d);
    const auto q_rope_h = bf16_download(q_rope_d);
    double max_rope_diff = 0.0;
    for (std::size_t i = 0; i < q_nope_h.size(); ++i) {
        max_rope_diff = std::max(max_rope_diff, std::fabs(static_cast<double>(q_nope_h[i]) -
                                                          static_cast<double>(q_rope_h[i])));
    }
    SEPPIA_TEST_CHECK(max_rope_diff > 0.1);

    std::vector<double> q_ref(static_cast<std::size_t>(k_blk) * k_qd, 0.0);
    std::vector<double> k_ref(static_cast<std::size_t>(k_blk) * k_kvd, 0.0);
    for (int t = 0; t < k_blk; ++t) {
        for (int h = 0; h < k_qh; ++h) {
            double ss = 0.0;
            for (int d = 0; d < k_hd; ++d) {
                const double x = qkv_f[static_cast<std::size_t>(t) * k_qkv_stride + h * k_hd + d];
                ss += x * x;
            }
            const double inv = 1.0 / std::sqrt(ss / k_hd + k_eps);
            for (int d = 0; d < k_hd; ++d) {
                const double x = qkv_f[static_cast<std::size_t>(t) * k_qkv_stride + h * k_hd + d];
                q_ref[static_cast<std::size_t>(t) * k_qd + h * k_hd + d] =
                    x * inv * static_cast<double>(qnw_f[static_cast<std::size_t>(d)]);
            }
        }
        for (int h = 0; h < k_kvh; ++h) {
            double ss = 0.0;
            for (int d = 0; d < k_hd; ++d) {
                const double x =
                    qkv_f[static_cast<std::size_t>(t) * k_qkv_stride + k_qd + h * k_hd + d];
                ss += x * x;
            }
            const double inv = 1.0 / std::sqrt(ss / k_hd + k_eps);
            for (int d = 0; d < k_hd; ++d) {
                const double x =
                    qkv_f[static_cast<std::size_t>(t) * k_qkv_stride + k_qd + h * k_hd + d];
                k_ref[static_cast<std::size_t>(t) * k_kvd + h * k_hd + d] =
                    x * inv * static_cast<double>(knw_f[static_cast<std::size_t>(d)]);
            }
        }
    }
    SEPPIA_TEST_CHECK((OracleCheck{"dflash2_qkv_nope_q", 1e-2, 1e-2, 1.0})(q_nope_h, q_ref));
    SEPPIA_TEST_CHECK((OracleCheck{"dflash2_qkv_nope_k", 1e-2, 1e-2, 1.0})(k_nope_h, k_ref));

    std::vector<float> kv_f(static_cast<std::size_t>(k_blk) * 2 * k_kvd);
    for (int t = 0; t < k_blk; ++t) {
        std::copy_n(qkv_f.begin() + static_cast<std::ptrdiff_t>(t * k_qkv_stride + k_qd),
                    2 * k_kvd, kv_f.begin() + static_cast<std::ptrdiff_t>(t * 2 * k_kvd));
    }
    DeviceArray<uint16_t> kv_d(to_bf16(kv_f));
    constexpr int k_ring_slots = 64;
    DeviceArray<uint16_t> kr_d(k_ring_slots * k_kvd), vr_d(k_ring_slots * k_kvd);
    spec::dflash2::kernels::fused_kv_norm_rope_store(bf16_c(kv_d), bf16_c(knw_d), bf16_m(kr_d),
                                               bf16_m(vr_d), k_blk, k_kvh, k_hd, k_eps, k_theta,
                                               nullptr, k_pos, k_ring_slots, ctx.stream.get(),
                                               false);
    ctx.sync();
    const auto kr_h = bf16_download(kr_d);
    for (int t = 0; t < k_blk; ++t) {
        const int slot = static_cast<int>((k_pos + t) % k_ring_slots);
        std::vector<float> got(kr_h.begin() + static_cast<std::ptrdiff_t>(slot * k_kvd),
                               kr_h.begin() + static_cast<std::ptrdiff_t>((slot + 1) * k_kvd));
        std::vector<double> want(k_ref.begin() + static_cast<std::ptrdiff_t>(t * k_kvd),
                                 k_ref.begin() + static_cast<std::ptrdiff_t>((t + 1) * k_kvd));
        SEPPIA_TEST_CHECK((OracleCheck{"dflash2_kv_store_nope", 1e-2, 1e-2, 1.0})(got, want));
    }

    constexpr int64_t k_prefix = 5000;
    constexpr int k_swa_ring = 4096;
    constexpr int k_full_ring = 8192;
    const int bs = 4, qh = 4, kvh = 2, hd = 128, qd = qh * hd, kvd = kvh * hd;
    std::vector<float> q_one(static_cast<std::size_t>(bs) * qd, 0.0f);
    std::vector<float> kb_zero(static_cast<std::size_t>(bs) * kvd, 0.0f);
    std::vector<float> vb_zero(static_cast<std::size_t>(bs) * kvd, 0.0f);
    for (int i = 0; i < bs * qd; ++i) q_one[static_cast<std::size_t>(i)] = 1.0f;

    std::vector<float> kr_full(static_cast<std::size_t>(k_full_ring) * kvd, 0.0f);
    std::vector<float> vr_full(static_cast<std::size_t>(k_full_ring) * kvd, 0.0f);
    for (int d = 0; d < kvd; ++d) {
        kr_full[static_cast<std::size_t>(100) * kvd + d] = 4.0f;
        vr_full[static_cast<std::size_t>(100) * kvd + d] = 7.0f;
    }
    std::vector<float> kr_swa(static_cast<std::size_t>(k_swa_ring) * kvd, 0.0f);
    std::vector<float> vr_swa(static_cast<std::size_t>(k_swa_ring) * kvd, 0.0f);
    for (int d = 0; d < kvd; ++d) {
        kr_swa[static_cast<std::size_t>(100) * kvd + d] = 4.0f;
        vr_swa[static_cast<std::size_t>(100) * kvd + d] = 7.0f;
    }
    DeviceArray<uint16_t> q_d(to_bf16(q_one)), kb_d(to_bf16(kb_zero)), vb_d(to_bf16(vb_zero));
    DeviceArray<uint16_t> krf_d(to_bf16(kr_full)), vrf_d(to_bf16(vr_full));
    DeviceArray<uint16_t> krs_d(to_bf16(kr_swa)), vrs_d(to_bf16(vr_swa));
    DeviceArray<uint16_t> out_full_d(bs * qd), out_swa_d(bs * qd);
    const std::size_t ws_b = spec::dflash2::kernels::block_attention_scratch_bytes(bs, qh, kvh, hd);
    DeviceArray<float> ws_d(std::max<std::size_t>(ws_b / sizeof(float), 1u));

    spec::dflash2::kernels::block_attention(bf16_c(q_d), bf16_c(kb_d), bf16_c(vb_d), bf16_c(krf_d),
                                      bf16_c(vrf_d), bf16_m(out_full_d), bs, qh, kvh, hd, nullptr,
                                      k_prefix, k_full_ring, 0, false, ctx.stream.get(), ws_d.get(),
                                      ws_b);
    spec::dflash2::kernels::block_attention(bf16_c(q_d), bf16_c(kb_d), bf16_c(vb_d), bf16_c(krf_d),
                                      bf16_c(vrf_d), bf16_m(out_swa_d), bs, qh, kvh, hd, nullptr,
                                      k_prefix, k_full_ring, k_swa_ring, false, ctx.stream.get(),
                                      ws_d.get(), ws_b);
    ctx.sync();
    const auto out_full_h = bf16_download(out_full_d);
    const auto out_swa_h = bf16_download(out_swa_d);
    SEPPIA_TEST_CHECK(out_full_h[0] > 6.5f);
    SEPPIA_TEST_CHECK(out_swa_h[0] < 0.05f);
    (void)krs_d;
    (void)vrs_d;
}

void test_grouped_conv_k4_3072(GpuContext& ctx) {
    Rng rng(9102);
    const int tokens = 16, hidden = 3072, block_size = 16, taps = 4, group_size = 16;
    const int ng = hidden / group_size, delta_stride = 2 * taps * ng;

    const auto x_f = randn_bf16(rng, tokens * hidden, 0.35);
    const auto d_f = randn_bf16(rng, tokens * delta_stride, 0.2);
    const auto b_f = randn_bf16(rng, 2 * taps * hidden, 0.35);
    const auto res_f = randn_bf16(rng, tokens * hidden, 0.35);
    const auto nw_f = randn_bf16(rng, hidden, 1.0);
    constexpr float k_eps = 1e-5f;

    DeviceArray<uint16_t> x_d(to_bf16(x_f)), d_d(to_bf16(d_f)), b_d(to_bf16(b_f));
    DeviceArray<uint16_t> nw_d(to_bf16(nw_f)), res_d(to_bf16(res_f));
    DeviceArray<uint16_t> out_d(tokens * hidden), h_out_d(tokens * hidden);

    spec::dflash2::kernels::grouped_conv(bf16_c(x_d), bf16_c(d_d), bf16_c(b_d), bf16_m(out_d), tokens,
                                   hidden, block_size, taps, group_size, delta_stride, 0, false,
                                   ctx.stream.get());
    spec::dflash2::kernels::grouped_conv_add_norm(
        bf16_c(x_d), bf16_c(d_d), bf16_c(b_d) + static_cast<std::size_t>(taps) * hidden,
        bf16_c(nw_d), bf16_m(res_d), bf16_m(h_out_d), tokens, hidden, block_size, taps, group_size,
        delta_stride, taps * ng, k_eps, ctx.stream.get());
    ctx.sync();

    const auto ref0 = grouped_conv_ref(
        to_f64(x_f), to_f64(d_f),
        to_f64(std::vector<float>(b_f.begin(), b_f.begin() + taps * hidden)), tokens, hidden,
        block_size, taps, group_size, delta_stride, 0);
    SEPPIA_TEST_CHECK(
        (OracleCheck{"dflash2_grouped_conv_k4_3072", 1.5e-2, 1.5e-2, 1.0})(bf16_download(out_d),
                                                                           ref0));

    auto ref1 = grouped_conv_ref(
        to_f64(x_f), to_f64(d_f),
        to_f64(std::vector<float>(b_f.begin() + taps * hidden, b_f.end())), tokens, hidden,
        block_size, taps, group_size, delta_stride, taps * ng);
    std::vector<double> h_ref(static_cast<std::size_t>(tokens) * hidden, 0.0);
    for (int t = 0; t < tokens; ++t) {
        double ss = 0.0;
        for (int c = 0; c < hidden; ++c) {
            const std::size_t idx = static_cast<std::size_t>(t) * hidden + c;
            ref1[idx] += static_cast<double>(res_f[idx]);
            ss += ref1[idx] * ref1[idx];
        }
        const double inv = 1.0 / std::sqrt(ss / hidden + k_eps);
        for (int c = 0; c < hidden; ++c) {
            const std::size_t idx = static_cast<std::size_t>(t) * hidden + c;
            h_ref[idx] = ref1[idx] * inv * static_cast<double>(nw_f[static_cast<std::size_t>(c)]);
        }
    }
    SEPPIA_TEST_CHECK((OracleCheck{"dflash2_grouped_conv_add_norm_k4_3072", 2e-2, 2e-2, 1.0})(
        bf16_download(h_out_d), h_ref));
}

void test_gemv_topk_3072_and_q4_top32(GpuContext& ctx) {
    Rng rng(9103);
    constexpr int k_cols = 3072;
    constexpr int k_vocab = 2048;
    constexpr int k_m = 8;
    constexpr int k_top_k = 32;

    const auto x_f = randn_bf16(rng, k_m * k_cols, 0.25);
    const auto w_f = randn_bf16(rng, k_vocab * k_cols, 0.25);
    DeviceArray<uint16_t> x_d(to_bf16(x_f)), w_bf16_d(to_bf16(w_f));
    const auto ref_logits = ref_gemv(x_f, to_f64(w_f), k_m, k_vocab, k_cols);

    const gpu::Paths paths{};
    const int n_blocks = seppia::kernels::dense::gemv_topk_blocks(k_vocab);
    DeviceArray<float> stage_vals_d(static_cast<std::size_t>(k_m) * n_blocks * k_top_k);
    DeviceArray<int32_t> stage_ids_d(static_cast<std::size_t>(k_m) * n_blocks * k_top_k);
    DeviceArray<int32_t> out_ids_d(k_m * k_top_k);
    DeviceArray<float> out_vals_d(k_m * k_top_k);

    for (weights::QuantFormat fmt :
         {weights::QuantFormat::bf16, weights::QuantFormat::int8, weights::QuantFormat::fp8}) {
        if (fmt == weights::QuantFormat::fp8 && !ctx.facts.has_fp8) continue;
        DeviceArray<uint8_t> q_d(static_cast<std::size_t>(k_vocab) * k_cols);
        DeviceArray<float> s_d(k_vocab);
        weights::Dense w_desc{};
        w_desc.rows = k_vocab;
        w_desc.cols = k_cols;
        w_desc.format = fmt;
        if (fmt == weights::QuantFormat::bf16) {
            w_desc.data = w_bf16_d.get();
        } else if (fmt == weights::QuantFormat::int8) {
            seppia::kernels::dense::quantize_int8_rows(w_bf16_d.get(), k_vocab, k_cols, q_d.get(),
                                                       s_d.get(), ctx.stream.get());
            w_desc.data = q_d.get();
            w_desc.scales = s_d.get();
        } else {
            seppia::kernels::dense::quantize_fp8_rows(w_bf16_d.get(), k_vocab, k_cols, q_d.get(),
                                                      s_d.get(), ctx.stream.get());
            w_desc.data = q_d.get();
            w_desc.scales = s_d.get();
        }
        std::vector<double> fmt_ref_logits = ref_logits;
        if (fmt != weights::QuantFormat::bf16) {
            DeviceArray<uint16_t> w_deq(static_cast<std::size_t>(k_vocab) * k_cols);
            seppia::kernels::dense::dequant_rows(w_desc, w_deq.get(), ctx.stream.get());
            ctx.sync();
            fmt_ref_logits = ref_gemv(x_f, to_f64(bf16_download(w_deq)), k_m, k_vocab, k_cols);
        }
        seppia::kernels::dense::gemv_topk(bf16_c(x_d), k_m, k_cols, w_desc, k_vocab, k_top_k,
                                          stage_vals_d.get(), stage_ids_d.get(), ctx.facts, paths,
                                          ctx.stream.get());
        spec::dflash2::kernels::topk_merge(stage_vals_d.get(), stage_ids_d.get(), k_m, n_blocks, k_top_k,
                                     1.0f, 0.0f, out_ids_d.get(), out_vals_d.get(),
                                     ctx.stream.get(), nullptr);
        ctx.sync();
        const auto got_ids = out_ids_d.download();
        const auto got_vals = out_vals_d.download();
        for (int mi = 0; mi < k_m; ++mi) {
            std::vector<int> order(k_vocab);
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + k_top_k, order.end(),
                              [&](int a, int b) {
                                  const double va =
                                      fmt_ref_logits[static_cast<std::size_t>(mi) * k_vocab + a];
                                  const double vb =
                                      fmt_ref_logits[static_cast<std::size_t>(mi) * k_vocab + b];
                                  return va != vb ? va > vb : a < b;
                              });
            SEPPIA_TEST_EQ(got_ids[static_cast<std::size_t>(mi) * k_top_k], order[0]);
            for (int k = 1; k < k_top_k; ++k) {
                SEPPIA_TEST_CHECK(got_vals[static_cast<std::size_t>(mi) * k_top_k + k - 1] >=
                                  got_vals[static_cast<std::size_t>(mi) * k_top_k + k] - 1e-5f);
            }
        }
    }

    for (int hot_count : {32, 600}) {
        const int prefix_vocab = k_vocab - hot_count;
        const std::size_t q4_bytes = spec::dflash2::q4_lm_head_bytes(prefix_vocab, k_cols);
        DeviceArray<uint8_t> q4_tiles_d(q4_bytes);
        weights::Dense hot_w{w_bf16_d.get(), nullptr, nullptr, nullptr, k_vocab, k_cols, 0,
                             weights::QuantFormat::bf16};
        spec::dflash2::kernels::repack_to_q4_tiles(hot_w, prefix_vocab, q4_tiles_d.get(),
                                             ctx.stream.get());
        const int n_q4_blocks = spec::dflash2::q4_topk_blocks(prefix_vocab);
        const int n_hot_blocks = spec::dflash2::q4_hot_tail_blocks(hot_count);
        const int total_chunks = n_q4_blocks + n_hot_blocks;
        DeviceArray<int32_t> q8_qs_d(static_cast<std::size_t>(k_m) * (k_cols >> 5) * 8u);
        DeviceArray<float> q8_d_d(static_cast<std::size_t>(k_m) * (k_cols >> 5));
        DeviceArray<float> sv_d(static_cast<std::size_t>(k_m) * total_chunks * k_top_k);
        DeviceArray<int32_t> si_d(static_cast<std::size_t>(k_m) * total_chunks * k_top_k);

        spec::dflash2::kernels::q4_lm_head_topk(bf16_c(x_d), k_m, k_cols, q4_tiles_d.get(), prefix_vocab,
                                          hot_w, k_vocab, k_top_k, q8_qs_d.get(), q8_d_d.get(),
                                          sv_d.get(), si_d.get(), ctx.facts, ctx.paths,
                                          ctx.stream.get());
        spec::dflash2::kernels::topk_merge(sv_d.get(), si_d.get(), k_m, total_chunks, k_top_k, 1.0f, 0.0f,
                                     out_ids_d.get(), out_vals_d.get(), ctx.stream.get(), nullptr);
        ctx.sync();
        const auto got_ids = out_ids_d.download();
        const auto got_vals = out_vals_d.download();
        for (int mi = 0; mi < k_m; ++mi) {
            std::vector<int> order(k_vocab);
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + 5, order.end(), [&](int a, int b) {
                return ref_logits[static_cast<std::size_t>(mi) * k_vocab + a] >
                       ref_logits[static_cast<std::size_t>(mi) * k_vocab + b];
            });
            bool top1_in_top3 = false;
            for (int k = 0; k < 3; ++k) {
                if (got_ids[static_cast<std::size_t>(mi) * k_top_k + k] == order[0]) {
                    top1_in_top3 = true;
                }
            }
            SEPPIA_TEST_CHECK(top1_in_top3);
            for (int k = 0; k < k_top_k; ++k) {
                const int32_t id = got_ids[static_cast<std::size_t>(mi) * k_top_k + k];
                SEPPIA_TEST_CHECK(id >= 0 && id < k_vocab);
                SEPPIA_TEST_CHECK(std::isfinite(got_vals[static_cast<std::size_t>(mi) * k_top_k + k]));
                if (k > 0) {
                    SEPPIA_TEST_CHECK(got_vals[static_cast<std::size_t>(mi) * k_top_k + k - 1] >=
                                      got_vals[static_cast<std::size_t>(mi) * k_top_k + k] - 1e-5f);
                }
            }
        }
    }
}

void test_selector_tree_top32_and_slots(GpuContext& ctx) {
    Rng rng(1337);
    constexpr int k_nodes = 8;
    constexpr int k_slots = k_nodes - 1;
    const int block_slots = 15;
    const int top_k = 32;
    const int rank = 256;
    const int vocab = 512;
    const int32_t anchor = 17;

    std::vector<int32_t> cand_ids(static_cast<std::size_t>(block_slots) * top_k);
    std::vector<float> unary_f(static_cast<std::size_t>(block_slots) * top_k, -4.0f);
    for (int s = 0; s < block_slots; ++s) {
        for (int c = 0; c < top_k; ++c) {
            cand_ids[static_cast<std::size_t>(s) * top_k + c] = (s * 41 + c * 13 + 7) % vocab;
            unary_f[static_cast<std::size_t>(s) * top_k + c] =
                static_cast<float>(rng.normal() * 0.6);
        }
        unary_f[static_cast<std::size_t>(s) * top_k + 25] = 4.2f;
        unary_f[static_cast<std::size_t>(s) * top_k + 29] = 3.8f;
        unary_f[static_cast<std::size_t>(s) * top_k + 31] = 3.5f;
    }

    const auto h_f = randn_bf16(rng, block_slots * rank, 0.15);
    const auto pred_f = randn_bf16(rng, vocab * rank, 0.15);
    const auto succ_f = randn_bf16(rng, vocab * rank, 0.15);
    DeviceArray<int32_t> cand_dev(cand_ids);
    DeviceArray<float> unary_dev(unary_f);
    DeviceArray<uint16_t> h_dev(to_bf16(h_f));
    DeviceArray<uint16_t> pred_dev(to_bf16(pred_f));
    DeviceArray<uint16_t> succ_dev(to_bf16(succ_f));
    const weights::Dense pred_w{pred_dev.get(), nullptr, nullptr, nullptr, vocab, rank, 0,
                                weights::QuantFormat::bf16};
    const weights::Dense succ_w{succ_dev.get(), nullptr, nullptr, nullptr, vocab, rank, 0,
                                weights::QuantFormat::bf16};

    const float tree_temp = 1.25f;
    const float depth_decay = 0.95f;
    const int max_width = 4;
    DeviceArray<DeviceParams> p_dev(1);
    spec::dflash2::kernels::set_params(
        p_dev.get(), anchor, nullptr, 0, 16, 0, 0.0f, ctx.stream.get(), 0, 1.0f, 0ULL,
        spec::TreeCut{.target_nodes = k_nodes,
                      .alt_nodes = 0,
                      .max_width = max_width,
                      .temperature = tree_temp,
                      .depth_decay = depth_decay});
    spec::dflash2::kernels::selector_tree(cand_dev.get(), unary_dev.get(), bf16_c(h_dev), pred_w, succ_w,
                                    p_dev.get(), block_slots, top_k, rank, 0.0f, ctx.stream.get());
    ctx.sync();

    const DeviceParams got = p_dev.download()[0];
    SEPPIA_TEST_EQ(got.tree_spec.num_nodes, k_nodes);
    SEPPIA_TEST_EQ(got.tree_spec.tokens[0], anchor);
    SEPPIA_TEST_EQ(got.draft_count, k_slots);

    const auto hd = to_f64(h_f), pd = to_f64(pred_f), sd = to_f64(succ_f);
    std::array<int32_t, k_nodes> raw_tok{};
    std::array<int, k_nodes> raw_par{}, raw_dep{}, raw_nch{};
    std::array<double, k_nodes> raw_prob{};
    std::array<std::array<double, 32>, k_nodes> cand_prob{};
    std::array<std::array<uint8_t, 32>, k_nodes> cand_used{};
    for (auto& row : cand_used) row.fill(1);
    raw_tok[0] = anchor;
    raw_par[0] = -1;
    raw_dep[0] = 0;
    raw_nch[0] = 0;
    raw_prob[0] = 1.0;
    int expand_u = 0;
    bool picked_high_idx = false;
    for (int step = 0; step < k_slots; ++step) {
        if (expand_u >= 0) {
            const int s = raw_dep[expand_u];
            const int32_t ptok = raw_tok[expand_u];
            std::array<double, 32> sc{};
            double mx = -1e30;
            for (int c = 0; c < top_k; ++c) {
                const int32_t ctok = cand_ids[static_cast<std::size_t>(s) * top_k + c];
                double dot = 0.0;
                for (int r = 0; r < rank; ++r) {
                    dot += hd[static_cast<std::size_t>(s) * rank + r] *
                           pd[static_cast<std::size_t>(ptok) * rank + r] *
                           sd[static_cast<std::size_t>(ctok) * rank + r];
                }
                sc[c] = unary_f[static_cast<std::size_t>(s) * top_k + c] + dot;
                mx = std::max(mx, sc[c]);
            }
            double sum_e = 0.0;
            std::array<double, 32> ev{};
            for (int c = 0; c < top_k; ++c) {
                ev[c] = std::exp((sc[c] - mx) / tree_temp);
                sum_e += ev[c];
            }
            for (int c = 0; c < top_k; ++c) {
                cand_prob[expand_u][c] = ev[c] * ((raw_prob[expand_u] * depth_decay) / sum_e);
                cand_used[expand_u][c] = 0;
            }
        }
        double best_p = -1.0;
        int best_u = 0, best_c = 0;
        for (int u = 0; u <= step; ++u) {
            if (raw_dep[u] >= k_slots || raw_nch[u] >= max_width) continue;
            for (int c = 0; c < top_k; ++c) {
                if (cand_used[u][c] == 0 && cand_prob[u][c] > best_p) {
                    best_p = cand_prob[u][c];
                    best_u = u;
                    best_c = c;
                }
            }
        }
        if (best_c >= 16) picked_high_idx = true;
        const int v = step + 1;
        const int s_par = raw_dep[best_u];
        cand_used[best_u][best_c] = 1;
        raw_nch[best_u]++;
        raw_tok[v] = cand_ids[static_cast<std::size_t>(s_par) * top_k + best_c];
        raw_par[v] = best_u;
        raw_dep[v] = s_par + 1;
        raw_nch[v] = 0;
        raw_prob[v] = best_p;
        expand_u = (raw_dep[v] < k_slots && step < k_slots - 1) ? v : -1;
    }
    SEPPIA_TEST_CHECK(picked_high_idx);
    std::vector<int32_t> got_toks(got.tree_spec.tokens, got.tree_spec.tokens + k_nodes);
    std::vector<int32_t> ref_toks(raw_tok.begin(), raw_tok.end());
    std::sort(got_toks.begin(), got_toks.end());
    std::sort(ref_toks.begin(), ref_toks.end());
    SEPPIA_TEST_CHECK(got_toks == ref_toks);

    const int num_slots = 2;
    const int b_rows = num_slots * k_slots;
    std::vector<int32_t> bcand(static_cast<std::size_t>(b_rows) * top_k);
    std::vector<float> bunary(static_cast<std::size_t>(b_rows) * top_k);
    for (int bi = 0; bi < num_slots; ++bi) {
        for (int s = 0; s < k_slots; ++s) {
            const std::size_t dst = static_cast<std::size_t>(bi * k_slots + s) * top_k;
            const std::size_t src = static_cast<std::size_t>(s) * top_k;
            std::copy_n(cand_ids.begin() + src, top_k, bcand.begin() + dst);
            std::copy_n(unary_f.begin() + src, top_k, bunary.begin() + dst);
        }
    }
    std::vector<float> bh_f(static_cast<std::size_t>(b_rows) * rank);
    for (int bi = 0; bi < num_slots; ++bi) {
        std::copy_n(h_f.begin(), static_cast<std::size_t>(k_slots) * rank,
                    bh_f.begin() + static_cast<std::size_t>(bi * k_slots) * rank);
    }
    DeviceArray<int32_t> bcand_dev(bcand);
    DeviceArray<float> bunary_dev(bunary);
    DeviceArray<uint16_t> bh_dev(to_bf16(bh_f));
    std::vector<BatchDeviceParams> bp_h(1);
    bp_h[0].in.num_slots = num_slots;
    bp_h[0].in.block_size = k_nodes;
    bp_h[0].in.tree_target_nodes = k_nodes;
    bp_h[0].in.anchor_tokens[0] = anchor;
    bp_h[0].in.anchor_tokens[1] = anchor;
    bp_h[0].in.temperatures[0] = 0.0f;
    bp_h[0].in.temperatures[1] = 0.0f;
    DeviceArray<BatchDeviceParams> bp_dev(bp_h);
    spec::dflash2::kernels::selector_tree_slots(bcand_dev.get(), bunary_dev.get(), bf16_c(bh_dev), pred_w,
                                          succ_w, bp_dev.get(), num_slots, k_slots, top_k, rank,
                                          0.0f, ctx.stream.get());
    ctx.sync();
    const auto bgot_v = bp_dev.download();
    const BatchDeviceParams& bgot = bgot_v[0];
    for (int bi = 0; bi < num_slots; ++bi) {
        SEPPIA_TEST_EQ(bgot.out.draft_counts[bi], k_slots);
        SEPPIA_TEST_EQ(bgot.out.slot_trees[bi].num_nodes, k_nodes);
        for (int n = 0; n < k_nodes; ++n) {
            SEPPIA_TEST_EQ(bgot.out.slot_trees[bi].tokens[n], got.tree_spec.tokens[n]);
            SEPPIA_TEST_EQ(bgot.out.slot_trees[bi].parent[n], got.tree_spec.parent[n]);
        }
    }
}

void test_slot_tau_slope_and_f64_residual(GpuContext& ctx) {
    const int slots = 7;
    const int top_k = 8;
    const int rank = 128;
    const int vocab = 64;
    std::vector<int32_t> cand_ids(slots * top_k);
    std::vector<float> unary(slots * top_k, 0.0f);
    for (int s = 0; s < slots; ++s) {
        for (int c = 0; c < top_k; ++c) {
            cand_ids[s * top_k + c] = c + 1;
            unary[s * top_k + c] = (c == 0) ? 2.0f : (c == 1 ? 1.0f : -10.0f);
        }
    }
    DeviceArray<int32_t> cand_dev(cand_ids), out_toks(slots), out_cnt(1),
        sp_ids(slots * k_max_top_k), topk_dev(std::vector<int32_t>{top_k});
    DeviceArray<float> unary_dev(unary), out_conf(slots), sp_probs(slots * k_max_top_k),
        temp_dev(std::vector<float>{1.0f}), topp_dev(std::vector<float>{1.0f});
    DeviceArray<uint64_t> seed_dev(std::vector<uint64_t>{42ULL});
    DeviceArray<uint16_t> zero_h(std::vector<uint16_t>(slots * rank, 0u));
    DeviceArray<uint16_t> zero_cb(std::vector<uint16_t>(vocab * rank, 0u));
    const weights::Dense z_w{zero_cb.get(), nullptr, nullptr, nullptr, vocab, rank, 0,
                             weights::QuantFormat::bf16};

    spec::dflash2::kernels::selector_walk(cand_dev.get(), unary_dev.get(), bf16_c(zero_h), z_w, z_w,
                                    nullptr, 1, temp_dev.get(), 0.0f, slots, top_k, rank, 0.0f,
                                    out_toks.get(), out_cnt.get(), out_conf.get(), 0.0f,
                                    ctx.stream.get(), topk_dev.get(), topp_dev.get(),
                                    seed_dev.get(), sp_ids.get(), sp_probs.get());
    ctx.sync();
    const auto sp = sp_probs.download();
    const float p0_first = sp[0];
    const float p0_last = sp[6 * k_max_top_k];
    const double exp_first = 1.0 / (1.0 + std::exp(-1.0 / k_draft_temp_scale));
    const double exp_last =
        1.0 / (1.0 + std::exp(-1.0 / (k_draft_temp_scale + 6.0 * k_slot_tau_slope)));
    SEPPIA_TEST_NEAR(p0_first, exp_first, 1e-4);
    SEPPIA_TEST_NEAR(p0_last, exp_last, 1e-4);
    SEPPIA_TEST_CHECK(p0_first > p0_last + 0.01f);

    const int k = 4;
    const std::vector<int32_t> tids = {10, 11, 12, 13, 10, 11, 12, 13};
    const std::vector<float> tvals = {0.0f, 0.0f, -5.0f, -20.0f, 0.0f, 0.0f, -5.0f, -20.0f};
    const double e0 = 1.0, e1 = 1.0, e2 = std::exp(-5.0), e3 = std::exp(-20.0);
    const double z = e0 + e1 + e2 + e3;
    const float p0 = static_cast<float>(e0 / z);
    const float p2 = static_cast<float>(e2 / z);
    const std::vector<int32_t> drafts = {11};
    const std::vector<int32_t> sids = {10, 11, 12, 13};
    const std::vector<float> sprobs = {p0 - 2.0e-6f, 1.0f, p2, 0.0f};
    DeviceArray<int32_t> d_tids(tids), d_drafts(drafts), d_sids(sids);
    DeviceArray<float> d_tvals(tvals), d_sprobs(sprobs);
    DeviceArray<seppia::kernels::head::Acceptance> d_acc(1);
    spec::Proposal prop{};
    prop.tokens_dev = d_drafts.get();
    prop.max_tokens = 1;
    prop.host_count = 1;
    prop.sparse_ids_dev = d_sids.get();
    prop.sparse_probs_dev = d_sprobs.get();
    prop.sparse_stride_elems = k;
    prop.sparse_k_elems = k;
    seppia::kernels::head::SamplingParams sparams{};
    sparams.temperature = 1.0f;
    sparams.top_k = k;
    sparams.top_p = 1.0f;
    seppia::kernels::head::SamplerRng srng{777ULL, 0ULL};
    int rejected_count = 0;
    int hit_tok10 = 0;
    for (int trial = 0; trial < 128; ++trial) {
        seppia::kernels::head::verify_accept_topk(d_tids.get(), d_tvals.get(), 2, k, prop, sparams,
                                                  srng, d_acc.get(), ctx.stream.get());
        ctx.sync();
        const auto res = d_acc.download()[0];
        if (res.accepted == 0) {
            ++rejected_count;
            if (res.next == 10) ++hit_tok10;
        }
    }
    SEPPIA_TEST_CHECK(rejected_count >= 30);
    SEPPIA_TEST_EQ(hit_tok10, rejected_count);
}

void test_l2_hints_gating_and_large_ring_offsets(GpuContext& ctx) {
    Rng rng(9474);
    gpu::Facts facts_off = ctx.facts;
    facts_off.has_l2_evict_first = false;
    gpu::Paths paths_off = ctx.paths;
    paths_off.l2_evict_first = false;
    gpu::Paths paths_on = ctx.paths;
    paths_on.l2_evict_first = true;

    {
        constexpr int k_m = 7;
        constexpr int k_rows = 512;
        constexpr int k_cols = 1024;
        const auto x_f = randn_bf16(rng, k_m * k_cols, 0.3);
        const auto w_f = randn_bf16(rng, k_rows * k_cols, 0.25);
        DeviceArray<uint16_t> x_d(to_bf16(x_f)), w_d(to_bf16(w_f));
        DeviceArray<uint32_t> q128_d(k_rows * (k_cols / 8)), q32_d(k_rows * (k_cols / 8));
        DeviceArray<uint16_t> s128_d(k_rows * (k_cols / 128)), s32_d(k_rows * (k_cols / 32));
        spec::dflash2::kernels::quantize_int4_g128(bf16_c(w_d), k_rows, k_cols, q128_d.get(),
                                             s128_d.get(), ctx.stream.get());
        spec::dflash2::kernels::quantize_int4_g32(bf16_c(w_d), k_rows, k_cols, q32_d.get(), s32_d.get(),
                                            ctx.stream.get());
        const weights::Dense w128{q128_d.get(), s128_d.get(), nullptr, nullptr, k_rows, k_cols, 128,
                                  weights::QuantFormat::int4};
        const weights::Dense w32{q32_d.get(), s32_d.get(), nullptr, nullptr, k_rows, k_cols, 32,
                                 weights::QuantFormat::int4};

        DeviceArray<uint16_t> out_off(k_m * k_rows), out_on(k_m * k_rows), out_mis(k_m * k_rows);
        DeviceArray<uint16_t> sw_off(k_m * (k_rows / 2)), sw_on(k_m * (k_rows / 2)),
            sw_mis(k_m * (k_rows / 2));

        for (const weights::Dense& w : {w128, w32}) {
            spec::dflash2::kernels::int4_gemv_bf16(bf16_c(x_d), k_m, w, bf16_m(out_off), false,
                                             facts_off, paths_off, ctx.stream.get());
            spec::dflash2::kernels::int4_gemv_bf16(bf16_c(x_d), k_m, w, bf16_m(out_on), false, ctx.facts,
                                             paths_on, ctx.stream.get());
            spec::dflash2::kernels::int4_gemv_bf16(bf16_c(x_d), k_m, w, bf16_m(out_mis), false,
                                             facts_off, paths_on, ctx.stream.get());
            spec::dflash2::kernels::int4_gemv_swiglu_bf16(bf16_c(x_d), k_m, w, bf16_m(sw_off), facts_off,
                                                    paths_off, ctx.stream.get());
            spec::dflash2::kernels::int4_gemv_swiglu_bf16(bf16_c(x_d), k_m, w, bf16_m(sw_on), ctx.facts,
                                                    paths_on, ctx.stream.get());
            spec::dflash2::kernels::int4_gemv_swiglu_bf16(bf16_c(x_d), k_m, w, bf16_m(sw_mis), facts_off,
                                                    paths_on, ctx.stream.get());
            ctx.sync();
            SEPPIA_TEST_CHECK(out_off.download() == out_on.download());
            SEPPIA_TEST_CHECK(out_off.download() == out_mis.download());
            SEPPIA_TEST_CHECK(sw_off.download() == sw_on.download());
            SEPPIA_TEST_CHECK(sw_off.download() == sw_mis.download());
        }
    }

    {
        constexpr int k_m = 7;
        constexpr int k_vocab = 2048;
        constexpr int k_prefix = 1536;
        constexpr int k_cols = 1024;
        constexpr int k_top_k = 16;
        const auto x_f = randn_bf16(rng, k_m * k_cols, 0.3);
        const auto w_f = randn_bf16(rng, k_vocab * k_cols, 0.25);
        DeviceArray<uint16_t> x_d(to_bf16(x_f)), w_d(to_bf16(w_f));
        const weights::Dense hot_w{w_d.get(), nullptr, nullptr, nullptr, k_vocab, k_cols, 0,
                                   weights::QuantFormat::bf16};
        cuda::DeviceBuffer q4_buf(q4_lm_head_bytes(k_prefix, k_cols));
        spec::dflash2::kernels::repack_to_q4_tiles(hot_w, k_prefix, q4_buf.data(), ctx.stream.get());
        spec::dflash2::kernels::prewarm_topk_attributes();

        const int total_chunks = q4_topk_blocks(k_prefix) + q4_hot_tail_blocks(k_vocab - k_prefix);
        const int n_q8 = k_cols >> 5;
        DeviceArray<int32_t> q8_qs(k_m * n_q8 * 8), si_off(k_m * total_chunks * k_top_k),
            si_on(k_m * total_chunks * k_top_k), si_mis(k_m * total_chunks * k_top_k),
            ids_off(k_m * k_top_k), ids_on(k_m * k_top_k), ids_mis(k_m * k_top_k);
        DeviceArray<float> q8_d(k_m * n_q8), sv_off(k_m * total_chunks * k_top_k),
            sv_on(k_m * total_chunks * k_top_k), sv_mis(k_m * total_chunks * k_top_k),
            vals_off(k_m * k_top_k), vals_on(k_m * k_top_k), vals_mis(k_m * k_top_k);

        spec::dflash2::kernels::q4_lm_head_topk(bf16_c(x_d), k_m, k_cols, q4_buf.data(), k_prefix, hot_w,
                                          k_vocab, k_top_k, q8_qs.get(), q8_d.get(), sv_off.get(),
                                          si_off.get(), facts_off, paths_off, ctx.stream.get());
        spec::dflash2::kernels::topk_merge(sv_off.get(), si_off.get(), k_m, total_chunks, k_top_k, 1.0f,
                                     0.0f, ids_off.get(), vals_off.get(), ctx.stream.get());

        spec::dflash2::kernels::q4_lm_head_topk(bf16_c(x_d), k_m, k_cols, q4_buf.data(), k_prefix, hot_w,
                                          k_vocab, k_top_k, q8_qs.get(), q8_d.get(), sv_on.get(),
                                          si_on.get(), ctx.facts, paths_on, ctx.stream.get());
        spec::dflash2::kernels::topk_merge(sv_on.get(), si_on.get(), k_m, total_chunks, k_top_k, 1.0f,
                                     0.0f, ids_on.get(), vals_on.get(), ctx.stream.get());

        spec::dflash2::kernels::q4_lm_head_topk(bf16_c(x_d), k_m, k_cols, q4_buf.data(), k_prefix, hot_w,
                                          k_vocab, k_top_k, q8_qs.get(), q8_d.get(), sv_mis.get(),
                                          si_mis.get(), facts_off, paths_on, ctx.stream.get());
        spec::dflash2::kernels::topk_merge(sv_mis.get(), si_mis.get(), k_m, total_chunks, k_top_k, 1.0f,
                                     0.0f, ids_mis.get(), vals_mis.get(), ctx.stream.get());
        ctx.sync();

        SEPPIA_TEST_CHECK(ids_off.download() == ids_on.download());
        SEPPIA_TEST_CHECK(ids_off.download() == ids_mis.download());
        SEPPIA_TEST_CHECK(vals_off.download() == vals_on.download());
        SEPPIA_TEST_CHECK(vals_off.download() == vals_mis.download());
    }

    {
        Config large_cfg{};
        large_cfg.num_layers = 8;
        large_cfg.num_kv_heads = 8;
        large_cfg.head_dim = 128;
        large_cfg.block_size = 8;
        large_cfg.use_sliding_window = false;
        const std::size_t expected_16gib =
            static_cast<std::size_t>(524288) * 1024u * sizeof(uint16_t) * 2u * 8u;
        SEPPIA_TEST_EQ(large_cfg.total_kv_ring_bytes(524288, 0), expected_16gib);
        SEPPIA_TEST_CHECK(expected_16gib > (std::size_t{4} << 30));

        constexpr int k_ring = 524288;
        constexpr int k_bs = 8;
        constexpr int k_qh = 4;
        constexpr int k_kvh = 1;
        constexpr int k_hd = 128;
        constexpr int k_kvd = k_kvh * k_hd;
        constexpr int k_qd = k_qh * k_hd;
        constexpr int k_win = 16;
        constexpr int64_t k_start_pos = 524280;
        constexpr int k_store_tokens = 16;

        DeviceArray<uint16_t> kr_d(static_cast<std::size_t>(k_ring) * k_kvd);
        DeviceArray<uint16_t> vr_d(static_cast<std::size_t>(k_ring) * k_kvd);
        kr_d.zero(ctx.stream.get());
        vr_d.zero(ctx.stream.get());

        const auto kv_f = randn_bf16(rng, k_store_tokens * 2 * k_kvd, 0.35);
        const std::vector<float> knorm_f(k_hd, 1.0f);
        DeviceArray<uint16_t> kv_d(to_bf16(kv_f)), knorm_d(to_bf16(knorm_f));
        spec::dflash2::kernels::fused_kv_norm_rope_store(
            bf16_c(kv_d), bf16_c(knorm_d), bf16_m(kr_d), bf16_m(vr_d), k_store_tokens, k_kvh, k_hd,
            1e-6f, 10000.0f, nullptr, k_start_pos, k_ring, ctx.stream.get(), false);

        const auto q_f = randn_bf16(rng, k_bs * k_qd, 0.35);
        const auto kb_f = randn_bf16(rng, k_bs * k_kvd, 0.35);
        const auto vb_f = randn_bf16(rng, k_bs * k_kvd, 0.35);
        DeviceArray<uint16_t> q_d(to_bf16(q_f)), kb_d(to_bf16(kb_f)), vb_d(to_bf16(vb_f)),
            out_d(k_bs * k_qd), out_sp_d(k_bs * k_qd);
        const int64_t prefix = k_start_pos + k_store_tokens;
        DeviceArray<int64_t> pos_d(std::vector<int64_t>{prefix});
        const std::size_t ws_b =
            spec::dflash2::kernels::block_attention_scratch_bytes(k_bs, k_qh, k_kvh, k_hd);
        DeviceArray<float> ws_d(ws_b / sizeof(float));

        spec::dflash2::kernels::block_attention(bf16_c(q_d), bf16_c(kb_d), bf16_c(vb_d), bf16_c(kr_d),
                                          bf16_c(vr_d), bf16_m(out_d), k_bs, k_qh, k_kvh, k_hd,
                                          pos_d.get(), 0, k_ring, k_win, true, ctx.stream.get());
        spec::dflash2::kernels::block_attention(bf16_c(q_d), bf16_c(kb_d), bf16_c(vb_d), bf16_c(kr_d),
                                          bf16_c(vr_d), bf16_m(out_sp_d), k_bs, k_qh, k_kvh, k_hd,
                                          pos_d.get(), 0, k_ring, k_win, true, ctx.stream.get(),
                                          ws_d.get(), ws_b);
        ctx.sync();

        const auto out_h = bf16_download(out_d);
        const auto out_sp_h = bf16_download(out_sp_d);
        std::vector<uint16_t> k_hi(8 * k_kvd), k_lo(8 * k_kvd), v_hi(8 * k_kvd), v_lo(8 * k_kvd);
        const std::size_t hi_off = static_cast<std::size_t>(k_start_pos) * k_kvd;
        CUDA_CHECK(cudaMemcpy(k_hi.data(), kr_d.get() + hi_off, k_hi.size() * sizeof(uint16_t),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(k_lo.data(), kr_d.get(), k_lo.size() * sizeof(uint16_t),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(v_hi.data(), vr_d.get() + hi_off, v_hi.size() * sizeof(uint16_t),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(v_lo.data(), vr_d.get(), v_lo.size() * sizeof(uint16_t),
                              cudaMemcpyDeviceToHost));
        std::vector<double> kr_ref(static_cast<std::size_t>(k_store_tokens) * k_kvd);
        std::vector<double> vr_ref(static_cast<std::size_t>(k_store_tokens) * k_kvd);
        for (int t = 0; t < k_store_tokens; ++t) {
            const uint16_t* k_src = (t < 8) ? (k_hi.data() + t * k_kvd)
                                            : (k_lo.data() + (t - 8) * k_kvd);
            const uint16_t* v_src = (t < 8) ? (v_hi.data() + t * k_kvd)
                                            : (v_lo.data() + (t - 8) * k_kvd);
            for (int d = 0; d < k_kvd; ++d) {
                const double kv_exp =
                    static_cast<double>(kv_f[static_cast<std::size_t>(t) * 2 * k_kvd + k_kvd + d]);
                const double v_got = static_cast<double>(bf16_to_f32(v_src[d]));
                SEPPIA_TEST_NEAR(v_got, kv_exp, 1e-3);
                kr_ref[static_cast<std::size_t>(t) * k_kvd + d] =
                    static_cast<double>(bf16_to_f32(k_src[d]));
                vr_ref[static_cast<std::size_t>(t) * k_kvd + d] = v_got;
            }
        }
        const auto attn_ref = block_attention_ref(to_f64(q_f), to_f64(kb_f), to_f64(vb_f), kr_ref,
                                                  vr_ref, k_bs, k_qh, k_kvh, k_hd, k_store_tokens,
                                                  k_store_tokens, k_win, true);
        OracleCheck chk{"dflash2_512k_ring_wrap_oracle", 1.5e-2, 1e-2, 1.0};
        SEPPIA_TEST_CHECK(chk(out_h, attn_ref) && chk(out_sp_h, attn_ref));
    }
}

void test_selector_tree_flexible_64_and_guards(GpuContext& ctx) {
    Rng rng(202607);
    constexpr int k_pred_slots = 15;
    constexpr int k_top_k = 16;
    constexpr int k_rank = 64;
    constexpr int k_vocab = 256;
    constexpr int32_t k_anchor = 17;

    std::vector<int32_t> cand_ids(k_pred_slots * k_top_k);
    std::vector<float> unary_branch(k_pred_slots * k_top_k);
    std::vector<float> unary_sharp(k_pred_slots * k_top_k, 0.0f);
    for (int s = 0; s < k_pred_slots; ++s) {
        for (int c = 0; c < k_top_k; ++c) {
            cand_ids[static_cast<std::size_t>(s * k_top_k + c)] = (s * 17 + c * 11 + 3) % k_vocab;
            unary_branch[static_cast<std::size_t>(s * k_top_k + c)] =
                3.2f - 0.35f * static_cast<float>(c) + 0.05f * static_cast<float>((s + c) % 3);
        }
        unary_sharp[static_cast<std::size_t>(s * k_top_k)] = 9.0f;
    }
    const auto h_f = randn_bf16(rng, k_pred_slots * k_rank, 0.25);
    const auto pred_f = randn_bf16(rng, k_vocab * k_rank, 0.2);
    const auto succ_f = randn_bf16(rng, k_vocab * k_rank, 0.2);

    DeviceArray<int32_t> cand_dev(cand_ids);
    DeviceArray<float> u_branch_dev(unary_branch), u_sharp_dev(unary_sharp);
    DeviceArray<uint16_t> h_dev(to_bf16(h_f));
    DeviceArray<uint16_t> pred_dev(to_bf16(pred_f));
    DeviceArray<uint16_t> succ_dev(to_bf16(succ_f));
    const weights::Dense pred_w{pred_dev.get(), nullptr, nullptr, nullptr,
                                k_vocab, k_rank, 0, weights::QuantFormat::bf16};
    const weights::Dense succ_w{succ_dev.get(), nullptr, nullptr, nullptr,
                                k_vocab, k_rank, 0, weights::QuantFormat::bf16};
    DeviceArray<DeviceParams> p_dev(1);

    for (int target_nodes : {4, 8, 16, 24, 32, 48, 64}) {
        const int evict_nodes = (target_nodes >= 8) ? std::max(4, target_nodes / 2) : 0;
        const int max_tier = (target_nodes <= 16) ? 16 : 64;
        spec::dflash2::kernels::set_params(
            p_dev.get(), k_anchor, nullptr, 0, 16, 64, 0.0f, ctx.stream.get(), 0, 1.0f, 11ULL,
            spec::TreeCut{.target_nodes = target_nodes,
                          .alt_nodes = evict_nodes,
                          .max_width = 4,
                          .temperature = 1.35f,
                          .depth_decay = 0.95f});
        spec::dflash2::kernels::selector_tree(cand_dev.get(), u_branch_dev.get(), bf16_c(h_dev), pred_w,
                                        succ_w, p_dev.get(), k_pred_slots, k_top_k, k_rank, 0.0f,
                                        ctx.stream.get(), max_tier);
        ctx.sync();
        const DeviceParams out = p_dev.download()[0];
        SEPPIA_TEST_EQ(out.tree_spec.num_nodes, target_nodes);
        SEPPIA_TEST_EQ(out.tree_exhausted, 0);
        SEPPIA_TEST_EQ(out.draft_count, target_nodes - 1);
        const int max_stack = static_cast<int>(std::bit_width(static_cast<unsigned>(target_nodes))) - 1;
        SEPPIA_TEST_CHECK(seppia::kernels::gdn::validate_tree_spec(
            out.tree_spec, target_nodes, max_stack));
        if (evict_nodes >= 4) {
            SEPPIA_TEST_EQ(out.tree_spec_evict.num_nodes, evict_nodes);
            const int evict_stack =
                static_cast<int>(std::bit_width(static_cast<unsigned>(evict_nodes))) - 1;
            SEPPIA_TEST_CHECK(seppia::kernels::gdn::validate_tree_spec(
                out.tree_spec_evict, evict_nodes, evict_stack));
        }
        SEPPIA_TEST_EQ(static_cast<int>(out.tree_stats.actual_nodes), target_nodes);
        float prev_exp = 0.0f;
        for (int k : {4, 8, 16, 32, 64}) {
            if (k > target_nodes) break;
            const float exp_k = spec::tree_exp_tokens(out.tree_stats, k);
            SEPPIA_TEST_CHECK(exp_k + 1e-5f >= prev_exp);
            prev_exp = exp_k;
        }
    }

    {
        spec::dflash2::kernels::set_params(
            p_dev.get(), k_anchor, nullptr, 0, 16, 64, 0.0f, ctx.stream.get(), 0, 1.0f, 11ULL,
            spec::TreeCut{.target_nodes = 16,
                          .alt_nodes = 8,
                          .max_width = 4,
                          .temperature = 1.25f,
                          .depth_decay = 0.95f});
        spec::dflash2::kernels::selector_tree(cand_dev.get(), u_sharp_dev.get(), bf16_c(h_dev), pred_w,
                                        succ_w, p_dev.get(), k_pred_slots, k_top_k, k_rank, 0.0f,
                                        ctx.stream.get(), 16);
        ctx.sync();
        const DeviceParams out = p_dev.download()[0];
        SEPPIA_TEST_EQ(out.tree_spec.num_nodes, 16);
        SEPPIA_TEST_CHECK(out.tree_stats.spine_len >= 12);
        SEPPIA_TEST_EQ(static_cast<int>(out.tree_stats.actual_nodes), 16);
    }

    {
        spec::dflash2::kernels::set_params(
            p_dev.get(), k_anchor, nullptr, 0, 16, 64, 0.0f, ctx.stream.get(), 0, 1.0f, 11ULL,
            spec::TreeCut{.target_nodes = 32,
                          .alt_nodes = 8,
                          .max_width = 4,
                          .temperature = 0.0f,
                          .depth_decay = 0.95f});
        spec::dflash2::kernels::selector_tree(cand_dev.get(), u_branch_dev.get(), bf16_c(h_dev), pred_w,
                                        succ_w, p_dev.get(), k_pred_slots, k_top_k, k_rank, 0.0f,
                                        ctx.stream.get(), 64);
        ctx.sync();
        const DeviceParams out = p_dev.download()[0];
        SEPPIA_TEST_EQ(out.tree_spec.num_nodes, k_pred_slots + 1);
        SEPPIA_TEST_EQ(out.tree_exhausted, 1);
        SEPPIA_TEST_CHECK(seppia::kernels::gdn::validate_tree_spec(out.tree_spec, 16, 0));
    }

    {
        spec::dflash2::kernels::set_params(
            p_dev.get(), k_anchor, nullptr, 0, 4, 64, 0.0f, ctx.stream.get(), 0, 1.0f, 11ULL,
            spec::TreeCut{.target_nodes = 32,
                          .alt_nodes = 20,
                          .max_width = 2,
                          .temperature = 1.5f,
                          .depth_decay = 0.95f});
        spec::dflash2::kernels::selector_tree(cand_dev.get(), u_branch_dev.get(), bf16_c(h_dev), pred_w,
                                        succ_w, p_dev.get(), 3, k_top_k, k_rank, 0.0f,
                                        ctx.stream.get(), 64);
        ctx.sync();
        const DeviceParams out = p_dev.download()[0];
        SEPPIA_TEST_EQ(out.tree_spec.num_nodes, 15);
        SEPPIA_TEST_EQ(out.tree_spec_evict.num_nodes, 15);
        SEPPIA_TEST_EQ(out.tree_exhausted, 1);
        SEPPIA_TEST_CHECK(seppia::kernels::gdn::validate_tree_spec(out.tree_spec, 15, 3));
    }

    struct BatchCase {
        int slots;
        int target_nodes;
    };
    for (const BatchCase bc : {BatchCase{2, 64}, BatchCase{4, 32}, BatchCase{8, 16},
                               BatchCase{16, 8}}) {
        const int max_tier = (bc.target_nodes <= 16) ? 16 : 64;
        spec::dflash2::kernels::set_params(
            p_dev.get(), k_anchor, nullptr, 0, 16, 64, 0.0f, ctx.stream.get(), 0, 1.0f, 0ULL,
            spec::TreeCut{.target_nodes = bc.target_nodes,
                          .alt_nodes = 0,
                          .max_width = 4,
                          .temperature = 1.25f,
                          .depth_decay = 0.95f});
        spec::dflash2::kernels::selector_tree(cand_dev.get(), u_branch_dev.get(), bf16_c(h_dev), pred_w,
                                        succ_w, p_dev.get(), k_pred_slots, k_top_k, k_rank, 0.0f,
                                        ctx.stream.get(), max_tier);
        ctx.sync();
        const DeviceParams solo_ref = p_dev.download()[0];

        std::vector<int32_t> bcand(static_cast<std::size_t>(bc.slots * k_pred_slots * k_top_k));
        std::vector<float> bunary(static_cast<std::size_t>(bc.slots * k_pred_slots * k_top_k));
        std::vector<float> bh(static_cast<std::size_t>(bc.slots * k_pred_slots * k_rank));
        for (int bi = 0; bi < bc.slots; ++bi) {
            std::copy(cand_ids.begin(), cand_ids.end(),
                      bcand.begin() + static_cast<std::size_t>(bi * k_pred_slots * k_top_k));
            std::copy(unary_branch.begin(), unary_branch.end(),
                      bunary.begin() + static_cast<std::size_t>(bi * k_pred_slots * k_top_k));
            std::copy(h_f.begin(), h_f.end(),
                      bh.begin() + static_cast<std::size_t>(bi * k_pred_slots * k_rank));
        }
        DeviceArray<int32_t> bcand_dev(bcand);
        DeviceArray<float> bunary_dev(bunary);
        DeviceArray<uint16_t> bh_dev(to_bf16(bh));
        std::vector<BatchDeviceParams> bp_h(1);
        bp_h[0].in.num_slots = bc.slots;
        bp_h[0].in.block_size = 16;
        bp_h[0].in.tree_target_nodes = bc.target_nodes;
        for (int bi = 0; bi < bc.slots; ++bi) {
            bp_h[0].in.anchor_tokens[bi] = k_anchor;
            bp_h[0].in.temperatures[bi] = 0.0f;
        }
        DeviceArray<BatchDeviceParams> bp_dev(bp_h);
        spec::dflash2::kernels::selector_tree_slots(bcand_dev.get(), bunary_dev.get(), bf16_c(bh_dev),
                                              pred_w, succ_w, bp_dev.get(), bc.slots, k_pred_slots,
                                              k_top_k, k_rank, 0.0f, ctx.stream.get(), max_tier);
        ctx.sync();
        const auto bp_out = bp_dev.download();
        for (int bi = 0; bi < bc.slots; ++bi) {
            SEPPIA_TEST_EQ(bp_out[0].out.draft_counts[bi], bc.target_nodes - 1);
            SEPPIA_TEST_EQ(std::memcmp(&bp_out[0].out.slot_trees[bi], &solo_ref.tree_spec,
                                       sizeof(seppia::kernels::TreeSpec)),
                           0);
        }
    }

    {
        cuda::Graph g_tier0;
        cuda::Graph g_tier1;
        g_tier0.capture(ctx.stream.get(), [&]() {
            spec::dflash2::kernels::selector_tree(cand_dev.get(), u_branch_dev.get(), bf16_c(h_dev),
                                            pred_w, succ_w, p_dev.get(), k_pred_slots, k_top_k,
                                            k_rank, 0.0f, ctx.stream.get(), 16);
        });
        g_tier0.instantiate(ctx.stream.get());
        g_tier1.capture(ctx.stream.get(), [&]() {
            spec::dflash2::kernels::selector_tree(cand_dev.get(), u_branch_dev.get(), bf16_c(h_dev),
                                            pred_w, succ_w, p_dev.get(), k_pred_slots, k_top_k,
                                            k_rank, 0.0f, ctx.stream.get(), 64);
        });
        g_tier1.instantiate(ctx.stream.get());

        for (int n : {8, 16, 32, 64, 8}) {
            const int ev = std::max(4, n / 2);
            const int max_tier = (n <= 16) ? 16 : 64;
            spec::dflash2::kernels::set_params(
                p_dev.get(), k_anchor, nullptr, 0, 16, 64, 0.0f, ctx.stream.get(), 0, 1.0f, 11ULL,
                spec::TreeCut{.target_nodes = n,
                              .alt_nodes = ev,
                              .max_width = 4,
                              .temperature = 1.35f,
                              .depth_decay = 0.95f});
            spec::dflash2::kernels::selector_tree(cand_dev.get(), u_branch_dev.get(), bf16_c(h_dev),
                                            pred_w, succ_w, p_dev.get(), k_pred_slots, k_top_k,
                                            k_rank, 0.0f, ctx.stream.get(), max_tier);
            ctx.sync();
            const DeviceParams eager_out = p_dev.download()[0];

            spec::dflash2::kernels::set_params(
                p_dev.get(), k_anchor, nullptr, 0, 16, 64, 0.0f, ctx.stream.get(), 0, 1.0f, 11ULL,
                spec::TreeCut{.target_nodes = n,
                              .alt_nodes = ev,
                              .max_width = 4,
                              .temperature = 1.35f,
                              .depth_decay = 0.95f});
            if (n <= 16) g_tier0.launch(ctx.stream.get());
            else g_tier1.launch(ctx.stream.get());
            ctx.sync();
            const DeviceParams graph_out = p_dev.download()[0];

            SEPPIA_TEST_EQ(std::memcmp(&graph_out.tree_spec, &eager_out.tree_spec,
                                       sizeof(seppia::kernels::TreeSpec)),
                           0);
            SEPPIA_TEST_EQ(std::memcmp(&graph_out.tree_spec_evict, &eager_out.tree_spec_evict,
                                       sizeof(seppia::kernels::TreeSpec)),
                           0);
            SEPPIA_TEST_EQ(std::memcmp(&graph_out.tree_stats, &eager_out.tree_stats,
                                       sizeof(spec::TreeNodeStats)),
                           0);
        }
    }
}

void test_dflash2_clear_caches_and_recapture(GpuContext& ctx) {
    constexpr int k_h = 256, k_i = 256, k_nh = 2, k_nkvh = 2, k_hd = 128, k_v = 4096, k_r = 256;
    constexpr int k_taps = 2, k_grp = 16, k_cproj = 2 * k_taps * (k_h / k_grp);

    test::TempDir tmp("dflash2_clear_caches");
    test::write_text_file(
        tmp.child("config.json"),
        R"({"architectures":["DFlash2DraftModel"],"hidden_size":256,"intermediate_size":256,)"
        R"("num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":128,)"
        R"("vocab_size":4096,"sliding_window":64,"use_sliding_window":true,"is_causal":true,)"
        R"("rms_norm_eps":1e-6,"rope_theta":10000.0,"dflash_config":{"block_size":8,)"
        R"("target_layer_ids":[0],"mask_token_id":4095,"conv_kernel_size":2,"conv_group_size":16,)"
        R"("selector_rank":256,"selector_top_k":16,"output_multiplier":1.0}})");

    Rng rng(913);
    std::deque<std::vector<uint16_t>> bf16_bufs;
    std::vector<weights::safetensors::WriteTensor> tensors;
    struct TSpec {
        const char* name;
        std::vector<int64_t> shape;
        double scale;
        double off;
    };
    for (const TSpec& ts : {
             TSpec{"fc.weight", {k_h, k_h}, 0.1, 0.0},
             {"hidden_norm.weight", {k_h}, 0.05, 1.0},
             {"norm.weight", {k_h}, 0.05, 1.0},
             {"candidate_selector.hidden_projection.weight", {k_r, k_h}, 0.1, 0.0},
             {"candidate_selector.predecessor_codebook", {k_v, k_r}, 0.2, 0.0},
             {"candidate_selector.successor_codebook", {k_v, k_r}, 0.2, 0.0},
             {"layers.0.input_layernorm.weight", {k_h}, 0.05, 1.0},
             {"layers.0.post_attention_layernorm.weight", {k_h}, 0.05, 1.0},
             {"layers.0.self_attn.q_norm.weight", {k_hd}, 0.05, 1.0},
             {"layers.0.self_attn.k_norm.weight", {k_hd}, 0.05, 1.0},
             {"layers.0.self_attn.q_proj.weight", {k_nh * k_hd, k_h}, 0.1, 0.0},
             {"layers.0.self_attn.k_proj.weight", {k_nkvh * k_hd, k_h}, 0.1, 0.0},
             {"layers.0.self_attn.v_proj.weight", {k_nkvh * k_hd, k_h}, 0.1, 0.0},
             {"layers.0.self_attn.o_proj.weight", {k_h, k_nh * k_hd}, 0.1, 0.0},
             {"layers.0.mlp.gate_proj.weight", {k_i, k_h}, 0.1, 0.0},
             {"layers.0.mlp.up_proj.weight", {k_i, k_h}, 0.1, 0.0},
             {"layers.0.mlp.down_proj.weight", {k_h, k_i}, 0.1, 0.0},
             {"layers.0.attention_conv.base_kernel", {2, k_taps, k_h}, 0.1, 0.0},
             {"layers.0.attention_conv.kernel_projection.weight", {k_cproj, k_h}, 0.1, 0.0},
             {"layers.0.mlp_conv.base_kernel", {2, k_taps, k_h}, 0.1, 0.0},
             {"layers.0.mlp_conv.kernel_projection.weight", {k_cproj, k_h}, 0.1, 0.0},
         }) {
        std::size_t n = 1;
        for (int64_t d : ts.shape) n *= static_cast<std::size_t>(d);
        const auto& v = bf16_bufs.emplace_back(to_bf16(randn(rng, n, ts.scale, ts.off)));
        tensors.push_back({ts.name, weights::Storage::bf16, ts.shape,
                           std::as_bytes(std::span<const uint16_t>(v))});
    }
    weights::safetensors::write_file(tmp.child("model.safetensors"), tensors);

    DeviceArray<uint16_t> emb_d(to_bf16(randn(rng, k_v * k_h, 0.2)));
    DeviceArray<uint16_t> unemb_d(to_bf16(randn(rng, k_v * k_h, 0.2)));
    DeviceArray<uint16_t> taps_d(to_bf16(randn(rng, 4 * k_h, 0.2)));
    DeviceArray<uint16_t> adv_taps_d(to_bf16(randn(rng, 2 * k_h, 0.2)));
    spec::SharedWeights shared{};
    shared.embed = {emb_d.get(), nullptr, nullptr, nullptr, k_v, k_h, 0, weights::QuantFormat::bf16};
    shared.unembed = {unemb_d.get(), nullptr, nullptr, nullptr, k_v, k_h, 0,
                      weights::QuantFormat::bf16};
    shared.valid_vocab_size = k_v;

    const std::array<int32_t, 4> prompt_toks = {11, 22, 33, 44};
    const std::array<int32_t, 2> verified_toks = {55, 66};
    struct RoundOut {
        std::vector<int32_t> propose_toks;
        int32_t propose_cnt = 0;
        std::vector<int32_t> advance_toks;
        int32_t advance_cnt = 0;
        seppia::kernels::TreeSpec tree{};
    };
    auto run_solo_round = [&](spec::Drafter& df, bool tree_mode) {
        df.reset(ctx.stream.get());
        df.note_prompt(prompt_toks, taps_d.get(), 0, ctx.stream.get());
        spec::DraftArgs dargs{};
        dargs.seed = 19ULL;
        dargs.tree_cut = spec::TreeCut{
            .target_nodes = tree_mode ? 8 : 0,
            .alt_nodes = tree_mode ? 5 : 0,
            .max_width = 4,
            .temperature = 0.0f,
            .depth_decay = 0.95f,
        };
        const spec::Proposal p =
            df.propose(77, static_cast<int>(prompt_toks.size()), dargs, ctx.stream.get());
        ctx.sync();
        RoundOut out{};
        CUDA_CHECK(cudaMemcpy(&out.propose_cnt, p.count_dev, sizeof(int32_t),
                              cudaMemcpyDeviceToHost));
        SEPPIA_TEST_CHECK(out.propose_cnt >= 0 && out.propose_cnt <= p.max_tokens);
        out.propose_toks.resize(static_cast<std::size_t>(out.propose_cnt));
        if (!out.propose_toks.empty()) {
            CUDA_CHECK(cudaMemcpy(out.propose_toks.data(), p.tokens_dev,
                                  out.propose_toks.size() * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost));
        }
        if (tree_mode) {
            SEPPIA_TEST_CHECK(p.tree_spec_dev != nullptr);
            CUDA_CHECK(cudaMemcpy(&out.tree, p.tree_spec_dev, sizeof(out.tree),
                                  cudaMemcpyDeviceToHost));
        }
        dargs.seed = 23ULL;
        const spec::Proposal adv = df.advance(verified_toks, nullptr, adv_taps_d.get(),
                                              static_cast<int>(prompt_toks.size()) + 1, dargs,
                                              ctx.stream.get());
        ctx.sync();
        CUDA_CHECK(cudaMemcpy(&out.advance_cnt, adv.count_dev, sizeof(int32_t),
                              cudaMemcpyDeviceToHost));
        SEPPIA_TEST_CHECK(out.advance_cnt >= 0 && out.advance_cnt <= adv.max_tokens);
        out.advance_toks.resize(static_cast<std::size_t>(out.advance_cnt));
        if (!out.advance_toks.empty()) {
            CUDA_CHECK(cudaMemcpy(out.advance_toks.data(), adv.tokens_dev,
                                  out.advance_toks.size() * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost));
        }
        return out;
    };

    auto run_batch_round = [&](DFlash2& df) {
        const int max_t = df.caps().max_tokens;
        df.reset_slot(0, ctx.stream.get());
        df.reset_slot(1, ctx.stream.get());
        df.observe_slot(0, 0, prompt_toks, taps_d.get(), ctx.stream.get());
        df.observe_slot(1, 0, prompt_toks, taps_d.get(), ctx.stream.get());
        const std::array<spec::ProposeSlot, 2> reqs = {
            spec::ProposeSlot{.slot_id = 0,
                               .anchor_token_id = 77,
                               .token_pos = 4,
                               .max_draft_tokens = max_t,
                               .temperature = 0.0f,
                               .rng_seed = 101ULL},
            spec::ProposeSlot{.slot_id = 1,
                               .anchor_token_id = 88,
                               .token_pos = 4,
                               .max_draft_tokens = max_t,
                               .temperature = 0.0f,
                               .rng_seed = 202ULL},
        };
        const auto handle = df.propose_slots_begin(reqs, 8, ctx.stream.get());
        std::vector<int32_t> out_toks(static_cast<std::size_t>(2 * max_t), -1);
        std::vector<float> out_confs(static_cast<std::size_t>(2 * max_t), 0.0f);
        std::vector<int32_t> out_cnts(2, -1);
        df.propose_slots_end(handle, out_toks, out_confs, out_cnts, max_t, ctx.stream.get());
        return std::pair{out_toks, out_cnts};
    };

    spec::Settings settings{};
    settings.weights_path = tmp.path();
    settings.weight_format = weights::QuantFormat::bf16;
    settings.host_codebooks = false;

    DFlash2 df(settings, ctx.facts, true, tmp.path(), shared, 64, ctx.stream.get());
    df.init_slots(2, ctx.stream.get());
    const std::array<int, 2> buckets{1, 2};
    df.warm_slots(buckets, 8, ctx.stream.get());

    const RoundOut base_lin = run_solo_round(df, false);
    const RoundOut base_tree = run_solo_round(df, true);
    const auto base_batch = run_batch_round(df);

    df.clear_caches();
    df.clear_caches();

    const uint64_t live_before_recap =
        perf::state().live_graph_instantiations.load(std::memory_order_relaxed);
    const RoundOut after_lin = run_solo_round(df, false);
    const uint64_t live_after_recap =
        perf::state().live_graph_instantiations.load(std::memory_order_relaxed);
    SEPPIA_TEST_CHECK(live_after_recap > live_before_recap);
    const RoundOut replay_lin = run_solo_round(df, false);
    const uint64_t live_after_replay =
        perf::state().live_graph_instantiations.load(std::memory_order_relaxed);
    SEPPIA_TEST_EQ(live_after_replay, live_after_recap);
    SEPPIA_TEST_EQ(replay_lin.propose_cnt, base_lin.propose_cnt);
    SEPPIA_TEST_CHECK(replay_lin.propose_toks == base_lin.propose_toks);
    const RoundOut after_tree = run_solo_round(df, true);
    const auto after_batch = run_batch_round(df);

    SEPPIA_TEST_EQ(after_lin.propose_cnt, base_lin.propose_cnt);
    SEPPIA_TEST_CHECK(after_lin.propose_toks == base_lin.propose_toks);
    SEPPIA_TEST_EQ(after_lin.advance_cnt, base_lin.advance_cnt);
    SEPPIA_TEST_CHECK(after_lin.advance_toks == base_lin.advance_toks);
    SEPPIA_TEST_EQ(after_tree.propose_cnt, base_tree.propose_cnt);
    SEPPIA_TEST_CHECK(after_tree.propose_toks == base_tree.propose_toks);
    SEPPIA_TEST_EQ(std::memcmp(&after_tree.tree, &base_tree.tree, sizeof(base_tree.tree)), 0);
    SEPPIA_TEST_CHECK(after_batch.first == base_batch.first);
    SEPPIA_TEST_CHECK(after_batch.second == base_batch.second);

    df.clear_caches();
    df.warm_slots(buckets, 8, ctx.stream.get());
    const uint64_t live_before_rewarm =
        perf::state().live_graph_instantiations.load(std::memory_order_relaxed);
    const RoundOut rewarmed_lin = run_solo_round(df, false);
    const uint64_t live_after_rewarm =
        perf::state().live_graph_instantiations.load(std::memory_order_relaxed);
    SEPPIA_TEST_EQ(live_after_rewarm - live_before_rewarm, uint64_t{0});
    SEPPIA_TEST_EQ(rewarmed_lin.propose_cnt, base_lin.propose_cnt);
    SEPPIA_TEST_CHECK(rewarmed_lin.propose_toks == base_lin.propose_toks);
}

void write_mini_dflash2_checkpoint(const test::TempDir& tmp, int num_layers, Rng& rng) {
    constexpr int k_h = 256, k_i = 256, k_nh = 4, k_nkvh = 2, k_hd = 64, k_v = 512, k_r = 64;
    constexpr int k_taps = 2, k_cgrp = 16, k_cproj = 2 * k_taps * (k_h / k_cgrp);
    test::write_text_file(
        tmp.child("config.json"),
        "{\"architectures\":[\"DFlash2DraftModel\"],\"hidden_size\":256,\"intermediate_size\":256,"
        "\"num_hidden_layers\":" +
            std::to_string(num_layers) +
            ",\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":64,"
            "\"vocab_size\":512,\"rms_norm_eps\":1e-6,\"rope_theta\":10000.0,"
            "\"sliding_window\":64,\"use_sliding_window\":true,\"is_causal\":true,"
            "\"dflash_config\":{\"block_size\":8,\"target_layer_ids\":[0],\"mask_token_id\":500,"
            "\"conv_kernel_size\":2,\"conv_group_size\":16,\"selector_rank\":64,"
            "\"selector_top_k\":8}}");

    std::deque<std::vector<uint16_t>> bf16_bufs;
    std::vector<weights::safetensors::WriteTensor> tensors;
    auto push = [&](const std::string& name, std::initializer_list<int64_t> shape, double scale,
                    double off) {
        std::size_t n = 1;
        for (int64_t d : shape) n *= static_cast<std::size_t>(d);
        const auto& v = bf16_bufs.emplace_back(to_bf16(randn(rng, n, scale, off)));
        tensors.push_back({name, weights::Storage::bf16, std::vector<int64_t>(shape),
                           std::as_bytes(std::span<const uint16_t>(v))});
    };
    push("fc.weight", {k_h, k_h}, 0.1, 0.0);
    push("hidden_norm.weight", {k_h}, 0.05, 1.0);
    push("norm.weight", {k_h}, 0.05, 1.0);
    push("candidate_selector.hidden_projection.weight", {k_r, k_h}, 0.1, 0.0);
    push("candidate_selector.predecessor_codebook", {k_v, k_r}, 0.2, 0.0);
    push("candidate_selector.successor_codebook", {k_v, k_r}, 0.2, 0.0);
    for (int l = 0; l < num_layers; ++l) {
        const std::string pfx = "layers." + std::to_string(l) + ".";
        push(pfx + "input_layernorm.weight", {k_h}, 0.05, 1.0);
        push(pfx + "post_attention_layernorm.weight", {k_h}, 0.05, 1.0);
        push(pfx + "self_attn.q_norm.weight", {k_hd}, 0.05, 1.0);
        push(pfx + "self_attn.k_norm.weight", {k_hd}, 0.05, 1.0);
        push(pfx + "self_attn.q_proj.weight", {k_nh * k_hd, k_h}, 0.1, 0.0);
        push(pfx + "self_attn.k_proj.weight", {k_nkvh * k_hd, k_h}, 0.1, 0.0);
        push(pfx + "self_attn.v_proj.weight", {k_nkvh * k_hd, k_h}, 0.1, 0.0);
        push(pfx + "self_attn.o_proj.weight", {k_h, k_nh * k_hd}, 0.1, 0.0);
        push(pfx + "mlp.gate_proj.weight", {k_i, k_h}, 0.1, 0.0);
        push(pfx + "mlp.up_proj.weight", {k_i, k_h}, 0.1, 0.0);
        push(pfx + "mlp.down_proj.weight", {k_h, k_i}, 0.1, 0.0);
        push(pfx + "attention_conv.base_kernel", {2, k_taps, k_h}, 0.1, 0.0);
        push(pfx + "attention_conv.kernel_projection.weight", {k_cproj, k_h}, 0.1, 0.0);
        push(pfx + "mlp_conv.base_kernel", {2, k_taps, k_h}, 0.1, 0.0);
        push(pfx + "mlp_conv.kernel_projection.weight", {k_cproj, k_h}, 0.1, 0.0);
    }
    weights::safetensors::write_file(tmp.child("model.safetensors"), tensors);
}

void test_dflash2_owned_q8_workspace_fallback(GpuContext& ctx) {
    constexpr int k_h = 256, k_v = 512;
    test::TempDir tmp("dflash2_owned_q8_ws");
    Rng rng(941);
    write_mini_dflash2_checkpoint(tmp, 2, rng);

    DeviceArray<uint16_t> emb_d(to_bf16(randn(rng, k_v * k_h, 0.2)));
    DeviceArray<uint16_t> unemb_d(to_bf16(randn(rng, k_v * k_h, 0.2)));
    DeviceArray<uint16_t> taps_d(to_bf16(randn(rng, 4 * k_h, 0.2)));
    DeviceArray<uint16_t> adv_taps_d(to_bf16(randn(rng, 2 * k_h, 0.2)));
    spec::SharedWeights shared{};
    shared.embed = {emb_d.get(), nullptr, nullptr, nullptr, k_v, k_h, 0, weights::QuantFormat::bf16};
    shared.unembed = {unemb_d.get(), nullptr, nullptr, nullptr, k_v, k_h, 0,
                      weights::QuantFormat::bf16};
    shared.valid_vocab_size = k_v;
    shared.q8_workspace_dev = nullptr;
    shared.q8_workspace_bytes = 0;

    const std::array<int32_t, 4> prompt_toks = {11, 22, 33, 44};
    const std::array<int32_t, 2> verified_toks = {55, 66};
    for (weights::QuantFormat fmt : {weights::QuantFormat::int8, weights::QuantFormat::int4}) {
        spec::Settings settings{};
        settings.weights_path = tmp.path();
        settings.weight_format = fmt;
        settings.host_codebooks = false;

        DFlash2 df(settings, ctx.facts, true, tmp.path(), shared, 64, ctx.stream.get());
        const int max_t = df.caps().max_tokens;
        df.reset(ctx.stream.get());
        df.note_prompt(prompt_toks, taps_d.get(), 0, ctx.stream.get());
        const spec::Proposal p = df.propose(77, static_cast<int>(prompt_toks.size()),
                                            spec::DraftArgs{.seed = 19ULL}, ctx.stream.get());
        ctx.sync();
        int32_t draft_count = -1;
        CUDA_CHECK(cudaMemcpy(&draft_count, p.count_dev, sizeof(draft_count),
                              cudaMemcpyDeviceToHost));
        SEPPIA_TEST_CHECK(draft_count >= 0 && draft_count <= p.max_tokens);

        const spec::Proposal adv = df.advance(verified_toks, nullptr, adv_taps_d.get(),
                                              static_cast<int>(prompt_toks.size()) + 1,
                                              spec::DraftArgs{.seed = 23ULL}, ctx.stream.get());
        ctx.sync();
        CUDA_CHECK(cudaMemcpy(&draft_count, adv.count_dev, sizeof(draft_count),
                              cudaMemcpyDeviceToHost));
        SEPPIA_TEST_CHECK(draft_count >= 0 && draft_count <= adv.max_tokens);

        df.init_slots(2, ctx.stream.get());
        df.observe_slot(0, 0, prompt_toks, taps_d.get(), ctx.stream.get());
        df.observe_slot(1, 0, prompt_toks, taps_d.get(), ctx.stream.get());
        const std::array<spec::ProposeSlot, 2> reqs = {
            spec::ProposeSlot{.slot_id = 0,
                               .anchor_token_id = 77,
                               .token_pos = 4,
                               .max_draft_tokens = max_t,
                               .temperature = 0.0f,
                               .rng_seed = 101ULL},
            spec::ProposeSlot{.slot_id = 1,
                               .anchor_token_id = 88,
                               .token_pos = 4,
                               .max_draft_tokens = max_t,
                               .temperature = 0.0f,
                               .rng_seed = 202ULL},
        };
        const auto handle = df.propose_slots_begin(reqs, 8, ctx.stream.get());
        std::vector<int32_t> out_toks(static_cast<std::size_t>(2 * max_t), -1);
        std::vector<float> out_confs(static_cast<std::size_t>(2 * max_t), 0.0f);
        std::vector<int32_t> out_counts(2, -1);
        df.propose_slots_end(handle, out_toks, out_confs, out_counts, max_t, ctx.stream.get());
        SEPPIA_TEST_CHECK(out_counts[0] >= 0 && out_counts[0] <= max_t);
        SEPPIA_TEST_CHECK(out_counts[1] >= 0 && out_counts[1] <= max_t);
    }
}

void test_dflash2_batched_commit_zero_pageable_h2d(GpuContext& ctx) {
    constexpr int k_h = 256, k_v = 512;
    test::TempDir tmp("dflash2_zero_pageable_h2d");
    Rng rng(1063);
    write_mini_dflash2_checkpoint(tmp, 3, rng);

    const std::vector<uint16_t> emb_host = to_bf16(randn(rng, k_v * k_h, 0.2));
    DeviceArray<uint16_t> emb_d(emb_host);
    DeviceArray<uint16_t> unemb_d(to_bf16(randn(rng, k_v * k_h, 0.2)));
    DeviceArray<uint16_t> taps_d(to_bf16(randn(rng, 8 * k_h, 0.2)));
    spec::SharedWeights shared{};
    shared.embed = {emb_d.get(), nullptr, nullptr, nullptr, k_v, k_h, 0, weights::QuantFormat::bf16};
    shared.unembed = {unemb_d.get(), nullptr, nullptr, nullptr, k_v, k_h, 0,
                      weights::QuantFormat::bf16};
    shared.valid_vocab_size = k_v;

    spec::Settings settings{};
    settings.weights_path = tmp.path();
    settings.weight_format = weights::QuantFormat::bf16;
    settings.host_codebooks = false;

    const std::array<int32_t, 4> prompt_toks = {11, 22, 33, 44};
    const std::array<int32_t, 6> batch_toks = {12, 23, 34, 45, 56, 67};
    const std::array<int16_t, 3> non_contig_rows = {0, 2, 5};

    for (bool use_graphs : {false, true}) {
        DFlash2 df(settings, ctx.facts, use_graphs, tmp.path(), shared, 64, ctx.stream.get());
        perf::RequestScope perf_scope;

        if (df.caps().supports_bg_ctx_proj(6)) {
            df.emit_graph_context_proj(taps_d.get(), 6, ctx.stream.get());
            df.note_context_preprojected(taps_d.get(), 6, non_contig_rows);
            df.commit_taps_only(taps_d.get(), 3, 0, ctx.stream.get());
        }

        df.init_slots(4, ctx.stream.get());
        for (int s = 0; s < 4; ++s) {
            df.reset_slot(s, ctx.stream.get());
            df.observe_slot(s, 0, prompt_toks, taps_d.get(), ctx.stream.get());
        }

        const std::array<spec::ObserveSlot, 2> obs = {
            spec::ObserveSlot{.slot_id = 1,
                               .start_pos = 4,
                               .offset_rows = 0,
                               .accepted_tokens = 2},
            spec::ObserveSlot{.slot_id = 2,
                               .start_pos = 4,
                               .offset_rows = 3,
                               .accepted_tokens = 2},
        };
        if (df.caps().supports_bg_ctx_proj(6)) {
            df.emit_graph_context_proj(taps_d.get(), 6, ctx.stream.get());
            df.note_context_preprojected(taps_d.get(), 6);
            df.observe_slots(obs, batch_toks, taps_d.get(), k_h, ctx.stream.get());
        }
        df.observe_slots(obs, batch_toks, taps_d.get(), k_h, ctx.stream.get());
        ctx.sync();

        for (int i = 0; i < perf_scope.note_count; ++i) {
            SEPPIA_TEST_CHECK(perf_scope.notes[static_cast<std::size_t>(i)].tag != "pageable_h2d");
        }
    }

    spec::SharedWeights host_embed_shared = shared;
    host_embed_shared.embed.data = emb_host.data();
    host_embed_shared.embed_on_host = true;
    DFlash2 host_emb_df(settings, ctx.facts, false, tmp.path(), host_embed_shared, 64,
                        ctx.stream.get());
    const int host_max_t = host_emb_df.caps().max_tokens;
    host_emb_df.note_prompt(prompt_toks, taps_d.get(), 0, ctx.stream.get());
    const std::array<spec::ProposeSlot, 1> lazy_req = {
        spec::ProposeSlot{.slot_id = 0,
                           .anchor_token_id = 77,
                           .token_pos = 4,
                           .max_draft_tokens = host_max_t,
                           .temperature = 0.0f,
                           .rng_seed = 303ULL},
    };
    const auto lazy_handle = host_emb_df.propose_slots_begin(lazy_req, 8, ctx.stream.get());
    std::vector<int32_t> lazy_toks(static_cast<std::size_t>(host_max_t), -1);
    std::vector<float> lazy_confs(static_cast<std::size_t>(host_max_t), 0.0f);
    std::vector<int32_t> lazy_counts(1, -1);
    host_emb_df.propose_slots_end(lazy_handle, lazy_toks, lazy_confs, lazy_counts, host_max_t,
                                  ctx.stream.get());
    SEPPIA_TEST_CHECK(lazy_counts[0] >= 0 && lazy_counts[0] <= host_max_t);
}

void test_selector_walk_device_tree_cut_and_min_cum_prob(GpuContext& ctx) {
    Rng rng(202691);
    constexpr int k_slots = 7;
    constexpr int k_top_k = 16;
    constexpr int k_rank = 64;
    constexpr int k_vocab = 256;
    constexpr int32_t k_anchor = 13;

    std::vector<int32_t> cand_ids(k_slots * k_top_k);
    std::vector<float> unary_f(k_slots * k_top_k, 0.0f);
    for (int s = 0; s < k_slots; ++s) {
        for (int c = 0; c < k_top_k; ++c) {
            cand_ids[static_cast<std::size_t>(s * k_top_k + c)] = (s * 11 + c * 7 + 1) % k_vocab;
            unary_f[static_cast<std::size_t>(s * k_top_k + c)] =
                (c == 0) ? (4.0f - 0.8f * static_cast<float>(s)) : 0.0f;
        }
    }
    const std::vector<float> zeros_h(k_slots * k_rank, 0.0f);
    const std::vector<float> zeros_cb(k_vocab * k_rank, 0.0f);
    DeviceArray<int32_t> cand_dev(cand_ids), out_toks(k_slots), out_cnt(1);
    DeviceArray<float> unary_dev(unary_f), out_conf(k_slots);
    DeviceArray<uint16_t> h_dev(to_bf16(zeros_h)), pred_dev(to_bf16(zeros_cb)),
        succ_dev(to_bf16(zeros_cb));
    const weights::Dense pred_w{pred_dev.get(), nullptr, nullptr, nullptr,
                                k_vocab, k_rank, 0, weights::QuantFormat::bf16};
    const weights::Dense succ_w{succ_dev.get(), nullptr, nullptr, nullptr,
                                k_vocab, k_rank, 0, weights::QuantFormat::bf16};

    std::array<double, k_slots> slot_p{};
    for (int s = 0; s < k_slots; ++s) {
        const double l0 = 4.0 - 0.8 * static_cast<double>(s);
        const double mx = std::max(l0, 0.0);
        const double z = std::exp(l0 - mx) + static_cast<double>(k_top_k - 1) * std::exp(0.0 - mx);
        slot_p[static_cast<std::size_t>(s)] = std::exp(l0 - mx) / z;
    }

    auto run_cut = [&](const spec::TreeCut& cut) -> int32_t {
        DeviceArray<spec::TreeCut> cut_dev(std::vector<spec::TreeCut>{cut});
        spec::dflash2::kernels::selector_walk(
            cand_dev.get(), unary_dev.get(), bf16_c(h_dev), pred_w, succ_w, nullptr, k_anchor,
            nullptr, 0.0f, k_slots, k_top_k, k_rank, 0.0f, out_toks.get(), out_cnt.get(),
            out_conf.get(), 0.0f, ctx.stream.get(), nullptr, nullptr, nullptr, nullptr, nullptr,
            0.0f, 0.0f, cut_dev.get());
        ctx.sync();
        return out_cnt.download()[0];
    };

    const float p0 = static_cast<float>(slot_p[0]);
    const float p01 = static_cast<float>(slot_p[0] * slot_p[1]);
    const float thresh = 0.5f * (p0 + p01);
    const int32_t cnt_bellman_min = run_cut(spec::TreeCut{
        .walk_min_cum_prob = thresh,
        .walk_step_cost = 0.01f,
        .walk_c0 = 0.99f,
    });
    SEPPIA_TEST_EQ(cnt_bellman_min, 1);

    const int32_t cnt_min_only = run_cut(spec::TreeCut{.walk_min_cum_prob = thresh});
    SEPPIA_TEST_EQ(cnt_min_only, 1);

    const int32_t cnt_above_1 = run_cut(spec::TreeCut{.walk_min_cum_prob = 1.0f});
    SEPPIA_TEST_EQ(cnt_above_1, 0);

    const int32_t cnt_zero = run_cut(spec::TreeCut{.walk_min_cum_prob = 0.0f});
    SEPPIA_TEST_EQ(cnt_zero, k_slots);

    std::vector<float> nan_unary = unary_f;
    nan_unary[0] = std::numeric_limits<float>::quiet_NaN();
    unary_dev.upload(nan_unary);
    const int32_t cnt_nan = run_cut(spec::TreeCut{
        .walk_min_cum_prob = 0.05f,
        .walk_step_cost = 0.05f,
        .walk_c0 = 0.90f,
    });
    SEPPIA_TEST_EQ(cnt_nan, 0);
    (void)rng;
}

void test_selector_tree_min_node_prob_and_64_node_edges(GpuContext& ctx) {
    Rng rng(202692);
    constexpr int k_pred_slots = 15;
    constexpr int k_top_k = 16;
    constexpr int k_rank = 128;
    constexpr int k_vocab = 256;
    constexpr int32_t k_anchor = 9;

    std::vector<int32_t> cand_ids(k_pred_slots * k_top_k);
    std::vector<float> unary_branch(k_pred_slots * k_top_k);
    std::vector<float> unary_flat(k_pred_slots * k_top_k, 0.0f);
    for (int s = 0; s < k_pred_slots; ++s) {
        for (int c = 0; c < k_top_k; ++c) {
            cand_ids[static_cast<std::size_t>(s * k_top_k + c)] = (s * 13 + c * 5 + 7) % k_vocab;
            unary_branch[static_cast<std::size_t>(s * k_top_k + c)] =
                3.0f - 0.30f * static_cast<float>(c);
        }
    }
    const auto h_f = randn_bf16(rng, k_pred_slots * k_rank, 0.2);
    const auto pred_f = randn_bf16(rng, k_vocab * k_rank, 0.15);
    const auto succ_f = randn_bf16(rng, k_vocab * k_rank, 0.15);
    DeviceArray<int32_t> cand_dev(cand_ids);
    DeviceArray<float> u_branch_dev(unary_branch), u_flat_dev(unary_flat);
    DeviceArray<uint16_t> h_dev(to_bf16(h_f)), pred_bf(to_bf16(pred_f)), succ_bf(to_bf16(succ_f));
    DeviceArray<uint8_t> pred_i8(k_vocab * k_rank), succ_i8(k_vocab * k_rank);
    DeviceArray<float> pred_s8(k_vocab), succ_s8(k_vocab);
    seppia::kernels::dense::quantize_int8_rows(pred_bf.get(), k_vocab, k_rank, pred_i8.get(),
                                               pred_s8.get(), ctx.stream.get());
    seppia::kernels::dense::quantize_int8_rows(succ_bf.get(), k_vocab, k_rank, succ_i8.get(),
                                               succ_s8.get(), ctx.stream.get());
    DeviceArray<uint32_t> pred_q4(k_vocab * (k_rank / 8)), succ_q4(k_vocab * (k_rank / 8));
    DeviceArray<uint16_t> pred_s4(k_vocab * (k_rank / 128)), succ_s4(k_vocab * (k_rank / 128));
    spec::dflash2::kernels::quantize_int4_g128(bf16_c(pred_bf), k_vocab, k_rank, pred_q4.get(),
                                               pred_s4.get(), ctx.stream.get());
    spec::dflash2::kernels::quantize_int4_g128(bf16_c(succ_bf), k_vocab, k_rank, succ_q4.get(),
                                               succ_s4.get(), ctx.stream.get());

    const std::array<std::pair<weights::Dense, weights::Dense>, 3> cb_pairs{{
        {weights::Dense{pred_bf.get(), nullptr, nullptr, nullptr, k_vocab, k_rank, 0,
                        weights::QuantFormat::bf16},
         weights::Dense{succ_bf.get(), nullptr, nullptr, nullptr, k_vocab, k_rank, 0,
                        weights::QuantFormat::bf16}},
        {weights::Dense{pred_i8.get(), pred_s8.get(), nullptr, nullptr, k_vocab, k_rank, 0,
                        weights::QuantFormat::int8},
         weights::Dense{succ_i8.get(), succ_s8.get(), nullptr, nullptr, k_vocab, k_rank, 0,
                        weights::QuantFormat::int8}},
        {weights::Dense{pred_q4.get(), pred_s4.get(), nullptr, nullptr, k_vocab, k_rank, 128,
                        weights::QuantFormat::int4},
         weights::Dense{succ_q4.get(), succ_s4.get(), nullptr, nullptr, k_vocab, k_rank, 128,
                        weights::QuantFormat::int4}},
    }};

    DeviceArray<DeviceParams> p_dev(1);
    for (const auto& [pw, sw] : cb_pairs) {
        spec::dflash2::kernels::set_params(
            p_dev.get(), k_anchor, nullptr, 0, 16, 64, 0.0f, ctx.stream.get(), 0, 1.0f, 7ULL,
            spec::TreeCut{.target_nodes = 64,
                          .alt_nodes = 16,
                          .max_width = 4,
                          .temperature = 1.35f,
                          .depth_decay = 0.95f});
        spec::dflash2::kernels::selector_tree(cand_dev.get(), u_branch_dev.get(), bf16_c(h_dev), pw,
                                              sw, p_dev.get(), k_pred_slots, k_top_k, k_rank, 0.0f,
                                              ctx.stream.get(), 64);
        ctx.sync();
        const DeviceParams out64 = p_dev.download()[0];
        SEPPIA_TEST_EQ(out64.tree_spec.num_nodes, 64);
        SEPPIA_TEST_CHECK((out64.tree_spec.attn_mask[31] & (uint64_t{1} << 31)) != 0ULL);
        SEPPIA_TEST_CHECK((out64.tree_spec.attn_mask[32] & (uint64_t{1} << 32)) != 0ULL);
        SEPPIA_TEST_CHECK((out64.tree_spec.attn_mask[63] & (uint64_t{1} << 63)) != 0ULL);
        SEPPIA_TEST_CHECK(seppia::kernels::gdn::validate_tree_spec(out64.tree_spec, 64, 5));
    }

    spec::dflash2::kernels::set_params(
        p_dev.get(), k_anchor, nullptr, 0, 16, 64, 0.0f, ctx.stream.get(), 0, 1.0f, 7ULL,
        spec::TreeCut{.target_nodes = 64,
                      .alt_nodes = 0,
                      .max_width = 4,
                      .temperature = 1.5f,
                      .depth_decay = 0.95f,
                      .min_node_prob = 0.15f});
    spec::dflash2::kernels::selector_tree(cand_dev.get(), u_flat_dev.get(), bf16_c(h_dev),
                                          cb_pairs[0].first, cb_pairs[0].second, p_dev.get(),
                                          k_pred_slots, k_top_k, k_rank, 0.0f, ctx.stream.get(),
                                          64);
    ctx.sync();
    const DeviceParams pruned = p_dev.download()[0];
    SEPPIA_TEST_CHECK(pruned.tree_spec.num_nodes < 64);

    for (int edge_n : {0, 1, 2, 3, 65}) {
        spec::dflash2::kernels::set_params(
            p_dev.get(), k_anchor, nullptr, 0, 16, 64, 0.0f, ctx.stream.get(), 0, 1.0f, 7ULL,
            spec::TreeCut{.target_nodes = edge_n,
                          .max_width = 4,
                          .temperature = 1.25f,
                          .depth_decay = 0.95f});
        spec::dflash2::kernels::selector_tree(cand_dev.get(), u_branch_dev.get(), bf16_c(h_dev),
                                              cb_pairs[0].first, cb_pairs[0].second, p_dev.get(),
                                              k_pred_slots, k_top_k, k_rank, 0.0f, ctx.stream.get(),
                                              64);
        ctx.sync();
        const DeviceParams out_e = p_dev.download()[0];
        SEPPIA_TEST_CHECK(out_e.tree_spec.num_nodes >= 1 &&
                          out_e.tree_spec.num_nodes <= spec::k_max_tree_nodes);
    }

    spec::dflash2::kernels::set_params(
        p_dev.get(), k_anchor, nullptr, 0, 16, 64, 0.0f, ctx.stream.get(), 0, 1.0f, 7ULL,
        spec::TreeCut{.target_nodes = 16,
                      .max_width = 4,
                      .temperature = std::numeric_limits<float>::quiet_NaN(),
                      .depth_decay = std::numeric_limits<float>::quiet_NaN(),
                      .min_node_prob = std::numeric_limits<float>::quiet_NaN()});
    spec::dflash2::kernels::selector_tree(cand_dev.get(), u_branch_dev.get(), bf16_c(h_dev),
                                          cb_pairs[0].first, cb_pairs[0].second, p_dev.get(),
                                          k_pred_slots, k_top_k, k_rank, 0.0f, ctx.stream.get(),
                                          16);
    ctx.sync();
    const DeviceParams out_nan = p_dev.download()[0];
    SEPPIA_TEST_CHECK(out_nan.tree_spec.num_nodes >= 1 &&
                      out_nan.tree_spec.num_nodes <= spec::k_max_tree_nodes);
}

void test_dflash2_placement_layout_and_pin_fallback(GpuContext& ctx) {
    Config cfg{};
    cfg.hidden_size = 512;
    cfg.num_layers = 4;
    cfg.num_attention_heads = 8;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 64;
    cfg.intermediate_size = 1024;
    cfg.vocab_size = 4096;
    cfg.block_size = 8;
    cfg.sliding_window = 256;
    cfg.target_layer_ids = {0, 1};
    cfg.layer_is_sliding = {1, 0, 1, 0};

    const RuntimeFootprint fp_bf16 = estimate_dflash2_runtime_footprint(
        cfg, weights::QuantFormat::bf16, ShortlistMode::compact_q4, 0, cfg.vocab_size, 4096, 4096);
    const RuntimeFootprint fp_int4 = estimate_dflash2_runtime_footprint(
        cfg, weights::QuantFormat::int4, ShortlistMode::compact_q4, 0, cfg.vocab_size, 4096, 4096);
    SEPPIA_TEST_CHECK(fp_bf16.bytes > 0 && fp_int4.bytes > 0);
    SEPPIA_TEST_CHECK(fp_int4.bytes <= fp_bf16.bytes);

    spec::Placement p{};
    p.format = weights::QuantFormat::int8;
    p.full_ring_cap = 4096;
    p.neural_slot_bytes = cfg.total_kv_ring_bytes(4096, 4096);
    p.device_bytes = std::max(fp_bf16.bytes, p.neural_slot_bytes * 2u);
    p.load_peak_bytes = p.device_bytes;
    const spec::Placement resized = resize_placement(cfg, p, 8192);
    SEPPIA_TEST_CHECK(resized.device_bytes > 0);
    SEPPIA_TEST_CHECK(default_full_ring_cap(std::size_t{256} << 20, 8192, 65536) >=
                      k_min_full_ring_tokens);
    (void)ctx;
}

void test_dflash2_bind_choice_embed_on_host_gpu(GpuContext& ctx) {
    constexpr int k_h = 256, k_v = 512, k_ctx = 64;
    test::TempDir tmp("dflash2_bind_choice_embed_host");
    Rng rng(1201);
    write_mini_dflash2_checkpoint(tmp, 2, rng);

    const std::vector<uint16_t> emb_host = to_bf16(randn(rng, k_v * k_h, 0.2));
    DeviceArray<uint16_t> emb_d(emb_host);
    DeviceArray<uint16_t> unemb_d(to_bf16(randn(rng, k_v * k_h, 0.2)));

    spec::SharedWeights gpu_shared{};
    gpu_shared.embed = {emb_d.get(), nullptr, nullptr, nullptr, k_v, k_h, 0,
                        weights::QuantFormat::bf16};
    gpu_shared.unembed = {unemb_d.get(), nullptr, nullptr, nullptr, k_v, k_h, 0,
                          weights::QuantFormat::bf16};
    gpu_shared.valid_vocab_size = k_v;
    gpu_shared.embed_on_host = false;

    spec::SharedWeights host_shared = gpu_shared;
    host_shared.embed.data = emb_host.data();
    host_shared.embed_on_host = true;

    auto measure_for = [&](bool embed_host) {
        PlacementInput in{};
        in.drafter_path = tmp.path();
        in.facts = ctx.facts;
        in.unembed = gpu_shared.unembed;
        in.format = weights::QuantFormat::bf16;
        in.target_vocab = k_v;
        in.max_ctx_tokens = k_ctx;
        in.full_ring_cap = k_min_full_ring_tokens;
        in.embed_on_host = embed_host;
        in.host_codebooks = false;
        const auto choices = measure_placements(in);
        SEPPIA_TEST_CHECK(!choices.empty());
        SEPPIA_TEST_EQ(choices.front().embed_on_host, embed_host);
        return choices.front();
    };

    const spec::Placement p_gpu = measure_for(false);
    const spec::Placement p_host = measure_for(true);
    SEPPIA_TEST_CHECK(p_host.device_bytes > p_gpu.device_bytes);
    SEPPIA_TEST_CHECK(p_host.pinned_host_bytes > p_gpu.pinned_host_bytes);

    auto make_settings = [&](const spec::Placement& pl) {
        spec::Settings settings{};
        settings.weights_path = tmp.path();
        settings.weight_format = weights::QuantFormat::bf16;
        settings.host_codebooks = pl.host_codebooks;
        settings.placement = pl;
        return settings;
    };

    auto assert_no_stage_note = [](const perf::RequestScope& scope, std::size_t eng_before) {
        SEPPIA_TEST_EQ(perf::state().engine_note_count("dflash2_embed_stage"), eng_before);
        for (int i = 0; i < scope.note_count; ++i) {
            SEPPIA_TEST_CHECK(scope.notes[static_cast<std::size_t>(i)].tag !=
                              "dflash2_embed_stage");
        }
    };

    for (const auto& [shared_ptr, grant, label] : {
             std::tuple{&gpu_shared, p_gpu, "dflash2_exact_gpu_gpu"},
             std::tuple{&host_shared, p_host, "dflash2_exact_host_host"},
             std::tuple{&gpu_shared, p_host, "dflash2_uva_subset_gpu_host"},
         }) {
        test::VramScope vram;
        const std::size_t eng_before = perf::state().engine_note_count("dflash2_embed_stage");
        perf::RequestScope perf_scope;
        {
            DFlash2 df(make_settings(grant), ctx.facts, false, tmp.path(), *shared_ptr, k_ctx,
                       ctx.stream.get());
            ctx.sync();
        }
        assert_no_stage_note(perf_scope, eng_before);
        vram.check_clean(label);
    }

    {
        test::VramScope vram;
        SEPPIA_TEST_THROWS(
            DFlash2(make_settings(p_gpu), ctx.facts, false, tmp.path(), host_shared, k_ctx,
                    ctx.stream.get()),
            std::runtime_error);
        vram.check_clean("dflash2_host_runtime_tight_gpu_grant_reject");
    }

    {
        spec::Placement bad_source = p_gpu;
        bad_source.source_id ^= 1ULL;
        spec::Placement shrunk_dev = p_gpu;
        shrunk_dev.device_bytes -= 4096;
        spec::Placement bad_cb = p_host;
        bad_cb.host_codebooks = !p_host.host_codebooks;

        for (const spec::Placement& tampered : {bad_source, shrunk_dev, bad_cb}) {
            test::VramScope vram;
            SEPPIA_TEST_THROWS(
                DFlash2(make_settings(tampered), ctx.facts, false, tmp.path(), gpu_shared, k_ctx,
                        ctx.stream.get()),
                std::runtime_error);
            vram.check_clean("dflash2_tampered_grant_reject");
        }
    }
}

void test_dflash2_retain_slot_prefix_wraparound_and_preproj(GpuContext& ctx) {
    constexpr int k_h = 256;
    constexpr int k_v = 512;
    constexpr int k_ctx = 16;
    test::TempDir tmp("dflash2_retain_prefix_wrap");
    Rng rng(1337);
    write_mini_dflash2_checkpoint(tmp, 2, rng);

    const std::vector<uint16_t> emb_host = to_bf16(randn(rng, k_v * k_h, 0.2));
    DeviceArray<uint16_t> emb_d(emb_host);
    DeviceArray<uint16_t> unemb_d(to_bf16(randn(rng, k_v * k_h, 0.2)));
    spec::SharedWeights shared{};
    shared.embed = {emb_d.get(), nullptr, nullptr, nullptr, k_v, k_h, 0,
                    weights::QuantFormat::bf16};
    shared.unembed = {unemb_d.get(), nullptr, nullptr, nullptr, k_v, k_h, 0,
                      weights::QuantFormat::bf16};
    shared.valid_vocab_size = k_v;

    spec::Settings settings{};
    settings.weights_path = tmp.path();
    settings.weight_format = weights::QuantFormat::bf16;

    DFlash2 df(settings, ctx.facts, false, tmp.path(), shared, k_ctx, ctx.stream.get());
    df.init_slots(2, ctx.stream.get());

    const int tap_elems = df.config().num_taps() * k_h;
    DeviceArray<uint16_t> taps_d(to_bf16(randn(rng, 64 * tap_elems, 0.3)));
    std::vector<int32_t> toks12(12);
    for (int i = 0; i < 12; ++i) toks12[static_cast<std::size_t>(i)] = 10 + i;
    std::vector<int32_t> toks64(64);
    for (int i = 0; i < 64; ++i) toks64[static_cast<std::size_t>(i)] = 20 + i;

    df.observe_slot(0, 0, toks12, taps_d.get(), ctx.stream.get());
    df.observe_slot(1, 0, toks12, taps_d.get(), ctx.stream.get());
    SEPPIA_TEST_EQ(df.slot_length(0), 12);
    SEPPIA_TEST_EQ(df.slot_length(1), 12);

    df.note_context_preprojected(taps_d.get(), 4);
    df.retain_slot_prefix(0, 6, ctx.stream.get());
    SEPPIA_TEST_EQ(df.slot_length(0), 6);
    SEPPIA_TEST_EQ(df.length(), 6);

    df.note_context_preprojected(taps_d.get(), 4);
    df.retain_slot_prefix(1, 6, ctx.stream.get());
    SEPPIA_TEST_EQ(df.slot_length(1), 6);

    df.observe_slot(0, 6, toks64, taps_d.get(), ctx.stream.get());
    df.observe_slot(1, 6, toks64, taps_d.get(), ctx.stream.get());
    SEPPIA_TEST_EQ(df.slot_length(0), 70);
    SEPPIA_TEST_EQ(df.slot_length(1), 70);

    df.note_context_preprojected(taps_d.get(), 4);
    df.retain_slot_prefix(0, 6, ctx.stream.get());
    SEPPIA_TEST_EQ(df.slot_length(0), 0);
    SEPPIA_TEST_EQ(df.length(), 0);

    df.note_context_preprojected(taps_d.get(), 4);
    df.retain_slot_prefix(1, 6, ctx.stream.get());
    SEPPIA_TEST_EQ(df.slot_length(1), 0);

    df.observe_slot(1, 0, toks12, taps_d.get(), ctx.stream.get());
    SEPPIA_TEST_EQ(df.slot_length(1), 12);
    df.retain_slot_prefix(1, 0, ctx.stream.get());
    SEPPIA_TEST_EQ(df.slot_length(1), 0);
    ctx.sync();
}

void test_dflash2_bg_ctx_proj_int8_bf16_fail_closed_and_kv_parity(GpuContext& ctx) {
    constexpr int k_h = 256, k_v = 512, k_ctx = 64, k_rows = 4;
    test::TempDir tmp("dflash2_bg_ctx_proj_fail_closed");
    Rng rng(1409);
    write_mini_dflash2_checkpoint(tmp, 2, rng);

    DeviceArray<uint16_t> emb_d(to_bf16(randn(rng, k_v * k_h, 0.2)));
    DeviceArray<uint16_t> unemb_d(to_bf16(randn(rng, k_v * k_h, 0.2)));
    spec::SharedWeights shared{};
    shared.embed = {emb_d.get(), nullptr, nullptr, nullptr, k_v, k_h, 0,
                    weights::QuantFormat::bf16};
    shared.unembed = {unemb_d.get(), nullptr, nullptr, nullptr, k_v, k_h, 0,
                      weights::QuantFormat::bf16};
    shared.valid_vocab_size = k_v;

    for (weights::QuantFormat fmt : {weights::QuantFormat::int8, weights::QuantFormat::bf16}) {
        gpu::Facts facts = ctx.facts;
        if (fmt == weights::QuantFormat::int8) facts.has_fp8 = false;

        spec::Settings settings{};
        settings.weights_path = tmp.path();
        settings.weight_format = fmt;
        settings.weight_format_explicit = true;

        DFlash2 df_graph(settings, facts, false, tmp.path(), shared, k_ctx, ctx.stream.get());
        DFlash2 df_eager(settings, facts, false, tmp.path(), shared, k_ctx, ctx.stream.get());
        SEPPIA_TEST_EQ(df_graph.caps().bg_ctx_proj_max_rows, 0);
        SEPPIA_TEST_CHECK(!df_graph.supports_bg_context_proj(1));
        SEPPIA_TEST_CHECK(!df_graph.supports_bg_context_proj(k_rows));

        const int tap_elems = df_graph.config().num_taps() * k_h;
        DeviceArray<uint16_t> taps_d(to_bf16(randn(rng, k_rows * tap_elems, 0.35)));
        DeviceArray<int64_t> start_pos_d(std::vector<int64_t>{0});

        SEPPIA_TEST_THROWS(
            df_graph.emit_graph_context_proj(taps_d.get(), k_rows, ctx.stream.get()),
            std::runtime_error);

        spec::GraphStepIo bad_io{};
        bad_io.taps_bf16_dev = taps_d.get();
        bad_io.commit_start_pos_dev = start_pos_d.get();
        bad_io.max_rows = k_rows;
        bad_io.active_slots = 1;
        bad_io.use_preprojected_ctx = true;
        bad_io.skip_draft = true;
        SEPPIA_TEST_THROWS(df_graph.emit_graph_draft_step(bad_io, ctx.stream.get()),
                           std::runtime_error);

        spec::GraphStepIo good_io = bad_io;
        good_io.use_preprojected_ctx = false;
        SEPPIA_TEST_CHECK(df_graph.emit_graph_draft_step(good_io, ctx.stream.get()));

        const std::array<int32_t, k_rows> toks{10, 11, 12, 13};
        df_eager.note_prompt(toks, taps_d.get(), 0, ctx.stream.get());
        df_graph.save_checkpoint(ctx.stream.get());
        df_eager.save_checkpoint(ctx.stream.get());
        ctx.sync();

        const auto graph_spans = df_graph.checkpoint_spans();
        const auto eager_spans = df_eager.checkpoint_spans();
        SEPPIA_TEST_CHECK(!graph_spans.read.empty() && !eager_spans.read.empty());
        const std::size_t nbytes = graph_spans.read[0].row_bytes * graph_spans.read[0].rows;
        SEPPIA_TEST_EQ(nbytes, eager_spans.read[0].row_bytes * eager_spans.read[0].rows);
        std::vector<uint16_t> h_graph(nbytes / sizeof(uint16_t));
        std::vector<uint16_t> h_eager(nbytes / sizeof(uint16_t));
        CUDA_CHECK(cudaMemcpy(h_graph.data(), graph_spans.read[0].ptr, nbytes,
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_eager.data(), eager_spans.read[0].ptr, nbytes,
                              cudaMemcpyDeviceToHost));
        int nonzero = 0;
        for (std::size_t i = 0; i < h_graph.size(); ++i) {
            if (h_graph[i] != 0) ++nonzero;
            SEPPIA_TEST_EQ(h_graph[i], h_eager[i]);
        }
        SEPPIA_TEST_CHECK(nonzero > 0);
    }
}

void test_c2_dice_tree_and_graph_rng(const GpuContext& ctx) {
    const bool fast = (std::getenv("SEPPIA_UNDER_SANITIZER") != nullptr) ||
                      (std::getenv("SEPPIA_SANITIZER_FAST") != nullptr);
    constexpr int k_pred_slots = 4;
    constexpr int k_top_k = 16;
    constexpr int k_rank = 32;
    constexpr int k_vocab = 64;
    constexpr int k_target_nodes = 8;

    std::vector<uint16_t> zero_cb(static_cast<std::size_t>(k_vocab) * k_rank, 0);
    DeviceArray<uint16_t> d_pred_cb(zero_cb), d_succ_cb(zero_cb);
    DeviceArray<uint16_t> d_h_sel(std::vector<uint16_t>(
        static_cast<std::size_t>(2 * k_pred_slots) * k_rank, 0));
    weights::Dense cb{};
    cb.data = d_pred_cb.get();
    cb.rows = k_vocab;
    cb.cols = k_rank;
    cb.format = weights::QuantFormat::bf16;
    weights::Dense scb = cb;
    scb.data = d_succ_cb.get();

    const std::array<float, k_top_k> row_logits = {
        2.15f, 2.10f, 2.02f, 1.94f, 1.40f, 1.10f, 0.80f, 0.50f,
        0.20f, 0.00f, -0.50f, -1.0f, -2.0f, -3.0f, -4.0f, -5.0f};
    std::vector<int32_t> h_cand_ids(static_cast<std::size_t>(k_pred_slots) * k_top_k);
    std::vector<float> h_unary(static_cast<std::size_t>(k_pred_slots) * k_top_k);
    for (int s = 0; s < k_pred_slots; ++s) {
        for (int c = 0; c < k_top_k; ++c) {
            h_cand_ids[static_cast<std::size_t>(s) * k_top_k + c] = 10 + c;
            h_unary[static_cast<std::size_t>(s) * k_top_k + c] = row_logits[static_cast<std::size_t>(c)];
        }
    }
    DeviceArray<int32_t> d_cand_ids(h_cand_ids);
    DeviceArray<float> d_unary(h_unary);
    DeviceArray<DeviceParams> d_params(DeviceArray<DeviceParams>::zeroed(1));

    spec::TreeCut cut{};
    cut.target_nodes = k_target_nodes;
    cut.max_width = 2;
    cut.temperature = 1.25f;
    cut.depth_decay = 0.95f;

    seppia::kernels::TreeSpec greedy_ref{};
    const std::array<std::pair<uint64_t, uint64_t>, 4> greedy_rngs = {
        {{0ULL, 0ULL}, {1ULL, 0ULL}, {42ULL, 17ULL}, {0xDEADBEEFULL, 999ULL}}};
    for (std::size_t i = 0; i < greedy_rngs.size(); ++i) {
        spec::dflash2::kernels::set_params(d_params.get(), 1, nullptr, 0, 8, 0, 0.0f, ctx.stream.get(),
                                     k_top_k, 1.0f, greedy_rngs[i].first, cut, {}, 0, k_vocab,
                                     greedy_rngs[i].second);
        spec::dflash2::kernels::selector_tree(d_cand_ids.get(), d_unary.get(), bf16_c(d_h_sel), cb, scb,
                                        d_params.get(), k_pred_slots, k_top_k, k_rank, 0.0f,
                                        ctx.stream.get(), 16);
        ctx.sync();
        const DeviceParams hp = d_params.download()[0];
        if (i == 0) {
            greedy_ref = hp.tree_spec;
            SEPPIA_TEST_EQ(greedy_ref.num_nodes, k_target_nodes);
        } else {
            SEPPIA_TEST_EQ(std::memcmp(&hp.tree_spec, &greedy_ref, sizeof(greedy_ref)), 0);
        }
    }

    spec::dflash2::kernels::set_params(d_params.get(), 1, nullptr, 0, 8, 0, 0.6f, ctx.stream.get(),
                                 k_top_k, 1.0f, 0ULL, cut, {}, 0, k_vocab, 0ULL);
    spec::dflash2::kernels::selector_tree(d_cand_ids.get(), d_unary.get(), bf16_c(d_h_sel), cb, scb,
                                    d_params.get(), k_pred_slots, k_top_k, k_rank, 0.0f,
                                    ctx.stream.get(), 16);
    ctx.sync();
    const seppia::kernels::TreeSpec seed0_c0 = d_params.download()[0].tree_spec;
    bool seed0_varied = false;
    for (uint64_t c = 1; c <= 16; ++c) {
        spec::dflash2::kernels::set_params(d_params.get(), 1, nullptr, 0, 8, 0, 0.6f, ctx.stream.get(),
                                     k_top_k, 1.0f, 0ULL, cut, {}, 0, k_vocab, c * 7ULL);
        spec::dflash2::kernels::selector_tree(d_cand_ids.get(), d_unary.get(), bf16_c(d_h_sel), cb, scb,
                                        d_params.get(), k_pred_slots, k_top_k, k_rank, 0.0f,
                                        ctx.stream.get(), 16);
        ctx.sync();
        const seppia::kernels::TreeSpec cur = d_params.download()[0].tree_spec;
        if (std::memcmp(&cur.tokens[1], &seed0_c0.tokens[1],
                        static_cast<std::size_t>(k_target_nodes - 1) * sizeof(int32_t)) != 0) {
            seed0_varied = true;
            break;
        }
    }
    SEPPIA_TEST_CHECK(seed0_varied);

    std::vector<int32_t> tgt_ids(static_cast<std::size_t>(k_target_nodes) * k_top_k);
    std::vector<float> tgt_vals(static_cast<std::size_t>(k_target_nodes) * k_top_k);
    for (int n = 0; n < k_target_nodes; ++n) {
        for (int c = 0; c < k_top_k; ++c) {
            tgt_ids[static_cast<std::size_t>(n) * k_top_k + c] = 10 + c;
            tgt_vals[static_cast<std::size_t>(n) * k_top_k + c] =
                row_logits[static_cast<std::size_t>(c)];
        }
    }
    DeviceArray<int32_t> d_tgt_ids(tgt_ids),
        d_emit_dice(DeviceArray<int32_t>::zeroed(k_target_nodes)),
        d_emit_ctrl(DeviceArray<int32_t>::zeroed(k_target_nodes));
    DeviceArray<float> d_tgt_vals(tgt_vals);
    DeviceArray<seppia::kernels::head::Acceptance>
        d_acc_dice(DeviceArray<seppia::kernels::head::Acceptance>::zeroed(1)),
        d_acc_ctrl(DeviceArray<seppia::kernels::head::Acceptance>::zeroed(1));
    DeviceArray<seppia::kernels::TreeCommit>
        d_com_dice(DeviceArray<seppia::kernels::TreeCommit>::zeroed(1)),
        d_com_ctrl(DeviceArray<seppia::kernels::TreeCommit>::zeroed(1));
    DeviceArray<DeviceParams> d_params_ctrl(DeviceArray<DeviceParams>::zeroed(1));

    const seppia::kernels::head::SamplingParams sp{0.6f, k_top_k, 1.0f, 0.0f, 0.0f};
    const int trials = fast ? 32 : 512;
    long sum_acc_dice = 0;
    long sum_acc_ctrl = 0;
    for (int t = 0; t < trials; ++t) {
        const uint64_t seed = (t < trials / 2) ? 0ULL : 12345ULL;
        const uint64_t ctr = static_cast<uint64_t>(t) * 16ULL;
        spec::dflash2::kernels::set_params(d_params.get(), 1, nullptr, 0, 8, 0, 0.6f, ctx.stream.get(),
                                     k_top_k, 1.0f, seed, cut, {}, 0, k_vocab, ctr);
        spec::dflash2::kernels::selector_tree(d_cand_ids.get(), d_unary.get(), bf16_c(d_h_sel), cb, scb,
                                        d_params.get(), k_pred_slots, k_top_k, k_rank, 0.0f,
                                        ctx.stream.get(), 16);
        seppia::kernels::head::verify_accept_tree_topk(
            d_tgt_ids.get(), d_tgt_vals.get(), k_top_k, &d_params.get()->tree_spec, sp, seed, ctr,
            d_acc_dice.get(), d_com_dice.get(), d_emit_dice.get(), ctx.stream.get());

        spec::dflash2::kernels::set_params(d_params_ctrl.get(), 1, nullptr, 0, 8, 0, 0.6f,
                                     ctx.stream.get(), k_top_k, 1.0f, seed ^ 0x9E3779B97F4A7C15ULL,
                                     cut, {}, 0, k_vocab, ctr + 999999ULL);
        spec::dflash2::kernels::selector_tree(d_cand_ids.get(), d_unary.get(), bf16_c(d_h_sel), cb, scb,
                                        d_params_ctrl.get(), k_pred_slots, k_top_k, k_rank, 0.0f,
                                        ctx.stream.get(), 16);
        seppia::kernels::head::verify_accept_tree_topk(
            d_tgt_ids.get(), d_tgt_vals.get(), k_top_k, &d_params_ctrl.get()->tree_spec, sp, seed,
            ctr, d_acc_ctrl.get(), d_com_ctrl.get(), d_emit_ctrl.get(), ctx.stream.get());
        ctx.sync();

        const auto ad = d_acc_dice.download()[0];
        const auto ac = d_acc_ctrl.download()[0];
        const auto ed = d_emit_dice.download();
        const auto ec = d_emit_ctrl.download();
        SEPPIA_TEST_EQ(ed[0], ec[0]);
        sum_acc_dice += ad.accepted;
        sum_acc_ctrl += ac.accepted;
    }
    const double mean_dice = static_cast<double>(sum_acc_dice) / static_cast<double>(trials);
    const double mean_ctrl = static_cast<double>(sum_acc_ctrl) / static_cast<double>(trials);
    std::printf("PASS c2_dice_solo_gain (N=%d): mean_acc dice=%.3f ctrl=%.3f\n", trials, mean_dice,
                mean_ctrl);
    if (!fast) SEPPIA_TEST_CHECK(mean_dice > mean_ctrl + 0.15);

    {
        constexpr int k_slots = 2;
        std::vector<int32_t> b_cand(static_cast<std::size_t>(k_slots * k_pred_slots) * k_top_k);
        std::vector<float> b_unary(static_cast<std::size_t>(k_slots * k_pred_slots) * k_top_k);
        for (int b = 0; b < k_slots; ++b) {
            std::copy(h_cand_ids.begin(), h_cand_ids.end(),
                      b_cand.begin() + static_cast<std::ptrdiff_t>(b * k_pred_slots * k_top_k));
            std::copy(h_unary.begin(), h_unary.end(),
                      b_unary.begin() + static_cast<std::ptrdiff_t>(b * k_pred_slots * k_top_k));
        }
        DeviceArray<int32_t> d_bcand(b_cand);
        DeviceArray<float> d_bunary(b_unary);
        DeviceArray<BatchDeviceParams> d_bp(DeviceArray<BatchDeviceParams>::zeroed(1));

        std::vector<BatchDeviceParams> hp_vec(1);
        BatchDeviceParams& hp = hp_vec[0];
        hp.in.num_slots = k_slots;
        hp.in.block_size = 5;
        hp.in.tree_target_nodes = k_target_nodes;
        hp.in.anchor_tokens[0] = 1;
        hp.in.anchor_tokens[1] = 1;
        hp.in.temperatures[0] = 0.0f;
        hp.in.temperatures[1] = 0.0f;
        hp.in.rng_seeds[0] = 0ULL;
        hp.in.rng_seeds[1] = 0xCAFEBABEULL;
        hp.in.rng_counters[0] = 0ULL;
        hp.in.rng_counters[1] = 77ULL;
        d_bp.upload(hp_vec);
        spec::dflash2::kernels::selector_tree_slots(d_bcand.get(), d_bunary.get(), bf16_c(d_h_sel),
                                                    cb, scb, d_bp.get(), k_slots, k_pred_slots,
                                                    k_top_k, k_rank, 0.0f, ctx.stream.get(), 16);
        ctx.sync();
        const auto gout_vec = d_bp.download();
        SEPPIA_TEST_EQ(
            std::memcmp(&gout_vec[0].out.slot_trees[0], &gout_vec[0].out.slot_trees[1],
                        sizeof(seppia::kernels::TreeSpec)),
            0);

        hp.in.temperatures[0] = 0.6f;
        hp.in.temperatures[1] = 0.6f;
        hp.in.rng_seeds[0] = 0ULL;
        hp.in.rng_counters[0] = 5ULL;
        hp.in.rng_seeds[1] = 0x9E3779B97F4A7C15ULL;
        hp.in.rng_counters[1] = 55555ULL;
        d_bp.upload(hp_vec);
        spec::dflash2::kernels::selector_tree_slots(d_bcand.get(), d_bunary.get(), bf16_c(d_h_sel), cb,
                                              scb, d_bp.get(), k_slots, k_pred_slots, k_top_k,
                                              k_rank, 0.0f, ctx.stream.get(), 16);
        seppia::kernels::head::verify_accept_tree_topk(
            d_tgt_ids.get(), d_tgt_vals.get(), k_top_k, &d_bp.get()->out.slot_trees[0], sp, 0ULL,
            5ULL, d_acc_dice.get(), d_com_dice.get(), d_emit_dice.get(), ctx.stream.get());
        seppia::kernels::head::verify_accept_tree_topk(
            d_tgt_ids.get(), d_tgt_vals.get(), k_top_k, &d_bp.get()->out.slot_trees[1], sp, 0ULL,
            5ULL, d_acc_ctrl.get(), d_com_ctrl.get(), d_emit_ctrl.get(), ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_EQ(d_emit_dice.download()[0], d_emit_ctrl.download()[0]);
    }

    {
        DeviceArray<uint64_t> d_seed(1), d_ctr(1);
        DeviceArray<int32_t> d_acc(1);
        cuda::Graph g;
        g.capture(ctx.stream.get(), [&] {
            spec::dflash2::kernels::update_graph_step_rng(d_params.get(), d_seed.get(), d_ctr.get(),
                                                    d_acc.get(), ctx.stream.get());
        });
        g.instantiate(ctx.stream.get());

        uint64_t cur_ctr = 10ULL;
        const std::array<int32_t, 4> acc_seq = {0, 2, 1, 3};
        for (int r = 0; r < 4; ++r) {
            const uint64_t seed = (r % 2 == 0) ? 0ULL : 42ULL;
            d_seed.upload(std::vector<uint64_t>{seed});
            d_ctr.upload(std::vector<uint64_t>{cur_ctr});
            d_acc.upload(std::vector<int32_t>{acc_seq[static_cast<std::size_t>(r)]});
            g.launch(ctx.stream.get());
            ctx.sync();
            const DeviceParams hp = d_params.download()[0];
            const uint64_t expected_next =
                cur_ctr + static_cast<uint64_t>(acc_seq[static_cast<std::size_t>(r)] + 1);
            SEPPIA_TEST_EQ(hp.seed, seed);
            SEPPIA_TEST_EQ(hp.rng_counter, expected_next);
            cur_ctr = expected_next;
        }
    }
}

}  // namespace

int main() {
    if (!require_gpu()) return seppia::test::k_skip_code;
    GpuContext ctx;
    return seppia::test::run("dflash2_kernels", [&] {
        test_grouped_conv(ctx);
        test_block_attention(ctx);
        test_topk_candidates(ctx);
        test_gemv_topk(ctx);
        test_gemv_dflash2_shapes(ctx);
        test_selector_walk(ctx);
        test_selector_walk_device_tree_cut_and_min_cum_prob(ctx);
        test_selector_uva_codebooks(ctx);
        test_dflash2_host_codebooks_load_and_fallback(ctx);
        test_int4_quant_and_gemv(ctx);
        test_q6k_lm_head_topk(ctx);
        test_q4_lm_head_topk_batched(ctx);
        test_int4_gemv_swiglu(ctx);
        test_universal_q4_lm_head_topk(ctx);
        test_compact_q4_vram_reserve_and_tiers(ctx);
        test_boot_graph_warm_budget_and_clean_state(ctx);
        test_selector_tree_meta_evict_and_rope_offset(ctx);
        test_selector_tree_suffix_hint_graft(ctx);
        test_fused_norm_rope_and_conv(ctx);
        test_adversarial_sentinel_guards(ctx);
        test_nope_and_mixed_rings(ctx);
        test_grouped_conv_k4_3072(ctx);
        test_gemv_topk_3072_and_q4_top32(ctx);
        test_selector_tree_top32_and_slots(ctx);
        test_slot_tau_slope_and_f64_residual(ctx);
        test_l2_hints_gating_and_large_ring_offsets(ctx);
        test_selector_tree_flexible_64_and_guards(ctx);
        test_selector_tree_min_node_prob_and_64_node_edges(ctx);
        test_dflash2_placement_layout_and_pin_fallback(ctx);
        test_dflash2_clear_caches_and_recapture(ctx);
        test_dflash2_owned_q8_workspace_fallback(ctx);
        test_dflash2_batched_commit_zero_pageable_h2d(ctx);
        test_dflash2_bind_choice_embed_on_host_gpu(ctx);
        test_dflash2_retain_slot_prefix_wraparound_and_preproj(ctx);
        test_dflash2_bg_ctx_proj_int8_bf16_fail_closed_and_kv_parity(ctx);
        test_c2_dice_tree_and_graph_rng(ctx);
    });
}
