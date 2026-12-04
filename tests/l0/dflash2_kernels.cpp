#include "kernels/dense/dense.h"
#include "l0_common.h"
#include "models/common/dflash2.h"
#include "dflash2_oracle.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::dflash2;
using namespace seppia::test::l0;

std::vector<double> to_f64(const std::vector<float>& v) {
    std::vector<double> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = static_cast<double>(v[i]);
    return out;
}

void test_grouped_conv(GpuContext& ctx) {
    Rng rng(101);
    const int tokens = 8;
    const int hidden = 2304;
    const int block_size = 8;
    const int taps = 2;
    const int group_size = 16;
    const int num_groups = hidden / group_size;
    const int delta_stride = 2 * taps * num_groups;

    const auto x_f = randn_bf16(rng, tokens * hidden, 0.5);
    const auto d_f = randn_bf16(rng, tokens * delta_stride, 0.25);
    const auto b_f = randn_bf16(rng, 2 * taps * hidden, 0.5);
    const auto res_f = randn_bf16(rng, tokens * hidden, 0.5);

    DeviceArray<uint16_t> x_dev(to_bf16(x_f));
    DeviceArray<uint16_t> d_dev(to_bf16(d_f));
    DeviceArray<uint16_t> b_dev(to_bf16(b_f));
    DeviceArray<uint16_t> out_dev(tokens * hidden);

    dflash2::kernels::grouped_conv(reinterpret_cast<const __nv_bfloat16*>(x_dev.get()),
                          reinterpret_cast<const __nv_bfloat16*>(d_dev.get()),
                          reinterpret_cast<const __nv_bfloat16*>(b_dev.get()),
                          reinterpret_cast<__nv_bfloat16*>(out_dev.get()), tokens, hidden,
                          block_size, taps, group_size, delta_stride, 0, false, ctx.stream.get());
    ctx.sync();

    const auto x_d = to_f64(x_f);
    const auto d_d = to_f64(d_f);
    const auto b0_d = to_f64(std::vector<float>(b_f.begin(), b_f.begin() + taps * hidden));
    const auto ref0 = grouped_conv_ref(x_d, d_d, b0_d, tokens, hidden, block_size, taps, group_size,
                                       delta_stride, 0);
    OracleCheck chk0{"dflash2_grouped_conv_side0", 1e-2, 1e-2, 1.0};
    SEPPIA_TEST_CHECK(chk0(bf16_download(out_dev), ref0));

    DeviceArray<uint16_t> res_dev(to_bf16(res_f));
    dflash2::kernels::grouped_conv(reinterpret_cast<const __nv_bfloat16*>(x_dev.get()),
                          reinterpret_cast<const __nv_bfloat16*>(d_dev.get()),
                          reinterpret_cast<const __nv_bfloat16*>(b_dev.get()) +
                              static_cast<std::size_t>(taps) * hidden,
                          reinterpret_cast<__nv_bfloat16*>(res_dev.get()), tokens, hidden,
                          block_size, taps, group_size, delta_stride, taps * num_groups, true,
                          ctx.stream.get());
    ctx.sync();

    const auto b1_d = to_f64(std::vector<float>(b_f.begin() + taps * hidden, b_f.end()));
    auto ref1 = grouped_conv_ref(x_d, d_d, b1_d, tokens, hidden, block_size, taps, group_size,
                                 delta_stride, taps * num_groups);
    for (std::size_t i = 0; i < ref1.size(); ++i) {
        ref1[i] = static_cast<double>(res_f[i]) + ref1[i];
    }
    OracleCheck chk1{"dflash2_grouped_conv_side1_add", 1.5e-2, 1.5e-2, 1.0};
    SEPPIA_TEST_CHECK(chk1(bf16_download(res_dev), ref1));
}

void run_block_attn_case(GpuContext& ctx, int head_dim, int64_t prefix_len, int ring_slots,
                         int sliding_window, bool is_causal, uint64_t seed, const char* label) {
    Rng rng(seed);
    const int block_size = 8;
    const int q_heads = 32;
    const int kv_heads = 8;
    const int q_dim = q_heads * head_dim;
    const int kv_dim = kv_heads * head_dim;

    const auto q_f = randn_bf16(rng, block_size * q_dim, 0.35);
    const auto kb_f = randn_bf16(rng, block_size * kv_dim, 0.35);
    const auto vb_f = randn_bf16(rng, block_size * kv_dim, 0.35);
    const auto kr_f = randn_bf16(rng, ring_slots * kv_dim, 0.35);
    const auto vr_f = randn_bf16(rng, ring_slots * kv_dim, 0.35);

    DeviceArray<uint16_t> q_dev(to_bf16(q_f));
    DeviceArray<uint16_t> kb_dev(to_bf16(kb_f));
    DeviceArray<uint16_t> vb_dev(to_bf16(vb_f));
    DeviceArray<uint16_t> kr_dev(to_bf16(kr_f));
    DeviceArray<uint16_t> vr_dev(to_bf16(vr_f));
    DeviceArray<uint16_t> out_dev(block_size * q_dim);
    DeviceArray<int64_t> pos_dev(std::vector<int64_t>{prefix_len});

    dflash2::kernels::block_attention(
        reinterpret_cast<const __nv_bfloat16*>(q_dev.get()),
        reinterpret_cast<const __nv_bfloat16*>(kb_dev.get()),
        reinterpret_cast<const __nv_bfloat16*>(vb_dev.get()),
        reinterpret_cast<const __nv_bfloat16*>(kr_dev.get()),
        reinterpret_cast<const __nv_bfloat16*>(vr_dev.get()),
        reinterpret_cast<__nv_bfloat16*>(out_dev.get()), block_size, q_heads, kv_heads, head_dim,
        pos_dev.get(), 0, ring_slots, sliding_window, is_causal, ctx.stream.get());
    ctx.sync();

    const auto ref =
        block_attention_ref(to_f64(q_f), to_f64(kb_f), to_f64(vb_f), to_f64(kr_f), to_f64(vr_f),
                            block_size, q_heads, kv_heads, head_dim, prefix_len, ring_slots,
                            sliding_window, is_causal);
    OracleCheck chk{label, 1.5e-2, 1e-2, 1.0};
    SEPPIA_TEST_CHECK(chk(bf16_download(out_dev), ref));
}

void test_block_attention(GpuContext& ctx) {
    run_block_attn_case(ctx, 128, 0, 256, 256, false, 201, "dflash2_attn_d128_empty");
    run_block_attn_case(ctx, 128, 73, 256, 256, false, 202, "dflash2_attn_d128_mid");
    run_block_attn_case(ctx, 128, 619, 256, 256, false, 203, "dflash2_attn_d128_wrap");
    run_block_attn_case(ctx, 64, 150, 128, 128, false, 204, "dflash2_attn_d64_wrap");
    run_block_attn_case(ctx, 128, 0, 256, 256, true, 205, "dflash2_attn_d128_causal_empty");
    run_block_attn_case(ctx, 128, 619, 256, 256, true, 206, "dflash2_attn_d128_causal_wrap");
}

void test_topk_candidates(GpuContext& ctx) {
    Rng rng(301);
    const int rows = 7;
    const int valid_vocab = 200058;
    const int row_stride = 200064;
    const int top_k = 16;

    std::vector<float> logits(static_cast<std::size_t>(rows) * row_stride, 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < valid_vocab; ++c) {
            logits[static_cast<std::size_t>(r) * row_stride + c] =
                static_cast<float>(rng.normal() * 4.0);
        }
        logits[static_cast<std::size_t>(r) * row_stride + 100] = 25.0f;
        logits[static_cast<std::size_t>(r) * row_stride + 50000] = 25.0f;
        for (int c = valid_vocab; c < row_stride; ++c) {
            logits[static_cast<std::size_t>(r) * row_stride + c] = 1e6f;
        }
    }

    DeviceArray<float> logits_dev(logits);
    DeviceArray<float> stage_vals(static_cast<std::size_t>(rows) * k_topk_chunks * top_k);
    DeviceArray<int32_t> stage_ids(static_cast<std::size_t>(rows) * k_topk_chunks * top_k);
    DeviceArray<int32_t> cand_ids(static_cast<std::size_t>(rows) * top_k);
    DeviceArray<float> unary_logits(static_cast<std::size_t>(rows) * top_k);

    dflash2::kernels::topk_candidates(logits_dev.get(), rows, valid_vocab, row_stride, top_k, 1.0f, 0.0f,
                             stage_vals.get(), stage_ids.get(), cand_ids.get(), unary_logits.get(),
                             ctx.stream.get());
    ctx.sync();

    const auto got_ids = cand_ids.download();
    const auto got_vals = unary_logits.download();

    for (int r = 0; r < rows; ++r) {
        std::vector<int32_t> order(static_cast<std::size_t>(valid_vocab));
        std::iota(order.begin(), order.end(), 0);
        const float* row_p = logits.data() + static_cast<std::size_t>(r) * row_stride;
        std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
                          [row_p](int32_t a, int32_t b) {
                              if (row_p[a] != row_p[b]) return row_p[a] > row_p[b];
                              return a < b;
                          });
        for (int k = 0; k < top_k; ++k) {
            const std::size_t idx = static_cast<std::size_t>(r) * top_k + k;
            SEPPIA_TEST_CHECK(got_ids[idx] < valid_vocab);
            SEPPIA_TEST_EQ(got_ids[idx], order[static_cast<std::size_t>(k)]);
            SEPPIA_TEST_NEAR(got_vals[idx], row_p[order[static_cast<std::size_t>(k)]], 1e-6);
        }
    }
}

void run_gemv_topk_case(GpuContext& ctx, const DeviceArray<uint16_t>& x_dev,
                        const weights::Dense& w, int m, int k, int valid_vocab, int top_k,
                        float output_multiplier, float pre_softcap) {
    const int n_blocks = seppia::kernels::dense::gemv_topk_blocks(valid_vocab);
    DeviceArray<float> fused_stage_vals(static_cast<std::size_t>(m) * n_blocks * top_k);
    DeviceArray<int32_t> fused_stage_ids(static_cast<std::size_t>(m) * n_blocks * top_k);
    DeviceArray<int32_t> fused_ids(static_cast<std::size_t>(m) * top_k);
    DeviceArray<float> fused_vals(static_cast<std::size_t>(m) * top_k);

    seppia::kernels::dense::gemv_topk(x_dev.get(), m, k, w, valid_vocab, top_k,
                                      fused_stage_vals.get(), fused_stage_ids.get(), ctx.facts,
                                      ctx.paths, ctx.stream.get());
    dflash2::kernels::topk_merge(fused_stage_vals.get(), fused_stage_ids.get(), m, n_blocks, top_k,
                                 output_multiplier, pre_softcap, fused_ids.get(), fused_vals.get(),
                                 ctx.stream.get());

    DeviceArray<float> logits_dev(static_cast<std::size_t>(m) * w.rows);
    DeviceArray<float> ref_stage_vals(static_cast<std::size_t>(m) * k_topk_chunks * top_k);
    DeviceArray<int32_t> ref_stage_ids(static_cast<std::size_t>(m) * k_topk_chunks * top_k);
    DeviceArray<int32_t> ref_ids(static_cast<std::size_t>(m) * top_k);
    DeviceArray<float> ref_vals(static_cast<std::size_t>(m) * top_k);

    seppia::kernels::dense::gemv(x_dev.get(), m, k, w, logits_dev.get(), ctx.facts, ctx.paths,
                                 ctx.stream.get());
    dflash2::kernels::topk_candidates(logits_dev.get(), m, valid_vocab, w.rows, top_k,
                                      output_multiplier, pre_softcap, ref_stage_vals.get(),
                                      ref_stage_ids.get(), ref_ids.get(), ref_vals.get(),
                                      ctx.stream.get());
    ctx.sync();

    const auto got_ids = fused_ids.download();
    const auto exp_ids = ref_ids.download();
    const auto got_vals = fused_vals.download();
    const auto exp_vals = ref_vals.download();
    for (std::size_t i = 0; i < got_ids.size(); ++i) {
        SEPPIA_TEST_CHECK(got_ids[i] >= 0 && got_ids[i] < valid_vocab);
        SEPPIA_TEST_EQ(got_ids[i], exp_ids[i]);
        SEPPIA_TEST_NEAR(got_vals[i], exp_vals[i], 1e-4);
    }
}

void test_gemv_topk(GpuContext& ctx) {
    Rng rng(351);
    const int m = 7;
    const int k = 2304;
    const int padded_vocab = 4224;
    const int valid_vocab = 4150;
    const int top_k = 16;

    const auto x_f = randn_bf16(rng, m * k, 0.3);
    auto w_f = randn_bf16(rng, padded_vocab * k, 0.25);
    for (int r = valid_vocab; r < padded_vocab; ++r) {
        for (int c = 0; c < k; ++c) {
            w_f[static_cast<std::size_t>(r) * k + c] = (r % 2 == 0) ? 8.0f : -8.0f;
        }
    }

    DeviceArray<uint16_t> x_dev(to_bf16(x_f));
    DeviceArray<uint16_t> w_bf16_dev(to_bf16(w_f));
    const weights::Dense w_bf16{w_bf16_dev.get(), nullptr, nullptr, nullptr, padded_vocab, k, 0,
                                weights::DenseFormat::bf16};

    DeviceArray<uint8_t> w_i8_q(static_cast<std::size_t>(padded_vocab) * k);
    DeviceArray<float> w_i8_s(static_cast<std::size_t>(padded_vocab));
    seppia::kernels::dense::quantize_int8_rows(w_bf16_dev.get(), padded_vocab, k, w_i8_q.get(),
                                               w_i8_s.get(), ctx.stream.get());
    const weights::Dense w_i8{w_i8_q.get(), w_i8_s.get(), nullptr, nullptr, padded_vocab, k, 0,
                              weights::DenseFormat::int8};

    DeviceArray<uint8_t> w_fp8_q(static_cast<std::size_t>(padded_vocab) * k);
    DeviceArray<float> w_fp8_s(static_cast<std::size_t>(padded_vocab));
    seppia::kernels::dense::quantize_fp8_rows(w_bf16_dev.get(), padded_vocab, k, w_fp8_q.get(),
                                              w_fp8_s.get(), ctx.stream.get());
    const weights::Dense w_fp8{w_fp8_q.get(), w_fp8_s.get(), nullptr, nullptr, padded_vocab, k, 0,
                               weights::DenseFormat::fp8};

    for (float cap : {0.0f, 30.0f}) {
        run_gemv_topk_case(ctx, x_dev, w_bf16, m, k, valid_vocab, top_k, 1.0f, cap);
        run_gemv_topk_case(ctx, x_dev, w_i8, m, k, valid_vocab, top_k, 1.0f, cap);
        run_gemv_topk_case(ctx, x_dev, w_fp8, m, k, valid_vocab, top_k, 1.0f, cap);
    }
}

void test_gemv_dflash2_shapes(GpuContext& ctx) {
    Rng rng(361);
    const int m = 8;
    const int n = 256;
    for (int k : {4096, 6912}) {
        const auto x_f = randn_bf16(rng, m * k, 0.25);
        const auto w_f = randn_bf16(rng, n * k, 0.25);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        DeviceArray<uint16_t> w_dev(to_bf16(w_f));
        DeviceArray<float> out_bf16(static_cast<std::size_t>(m) * n);
        const weights::Dense wb{w_dev.get(), nullptr, nullptr, nullptr, n, k, 0,
                                weights::DenseFormat::bf16};
        seppia::kernels::dense::gemv(x_dev.get(), m, k, wb, out_bf16.get(), ctx.facts, ctx.paths,
                                     ctx.stream.get());

        DeviceArray<uint8_t> w_i8_q(static_cast<std::size_t>(n) * k);
        DeviceArray<float> w_i8_s(static_cast<std::size_t>(n));
        DeviceArray<float> out_i8(static_cast<std::size_t>(m) * n);
        seppia::kernels::dense::quantize_int8_rows(w_dev.get(), n, k, w_i8_q.get(), w_i8_s.get(),
                                                   ctx.stream.get());
        const weights::Dense wi{w_i8_q.get(), w_i8_s.get(), nullptr, nullptr, n, k, 0,
                                weights::DenseFormat::int8};
        seppia::kernels::dense::gemv(x_dev.get(), m, k, wi, out_i8.get(), ctx.facts, ctx.paths,
                                     ctx.stream.get());
        ctx.sync();

        std::vector<double> ref(static_cast<std::size_t>(m) * n, 0.0);
        for (int r = 0; r < m; ++r) {
            for (int row = 0; row < n; ++row) {
                double acc = 0.0;
                for (int c = 0; c < k; ++c) {
                    acc += static_cast<double>(x_f[static_cast<std::size_t>(r) * k + c]) *
                           static_cast<double>(w_f[static_cast<std::size_t>(row) * k + c]);
                }
                ref[static_cast<std::size_t>(r) * n + row] = acc;
            }
        }
        DeviceArray<uint16_t> w_i8_deq(static_cast<std::size_t>(n) * k);
        seppia::kernels::dense::dequant_rows(wi, w_i8_deq.get(), ctx.stream.get());
        ctx.sync();
        const auto w_i8_h = w_i8_deq.download();
        std::vector<float> w_i8_f(w_i8_h.size());
        for (std::size_t i = 0; i < w_i8_h.size(); ++i) {
            const uint32_t bits = static_cast<uint32_t>(w_i8_h[i]) << 16;
            std::memcpy(&w_i8_f[i], &bits, sizeof(float));
        }
        std::vector<double> ref_i8(static_cast<std::size_t>(m) * n, 0.0);
        for (int r = 0; r < m; ++r) {
            for (int row = 0; row < n; ++row) {
                double acc = 0.0;
                for (int c = 0; c < k; ++c) {
                    acc += static_cast<double>(x_f[static_cast<std::size_t>(r) * k + c]) *
                           static_cast<double>(w_i8_f[static_cast<std::size_t>(row) * k + c]);
                }
                ref_i8[static_cast<std::size_t>(r) * n + row] = acc;
            }
        }
        OracleCheck chk_bf16{"dflash2_gemv_bf16", 2e-2, 2e-2, 1.0};
        SEPPIA_TEST_CHECK(chk_bf16(out_bf16.download(), ref));
        OracleCheck chk_i8{"dflash2_gemv_int8", 2e-2, 2e-2, 1.0};
        SEPPIA_TEST_CHECK(chk_i8(out_i8.download(), ref_i8));
    }
}

void test_selector_walk(GpuContext& ctx) {
    Rng rng(401);
    const int slots = 7;
    const int top_k = 16;
    const int rank = 256;
    const int vocab = 2048;
    const int32_t anchor = 42;

    std::vector<int32_t> cand_ids(static_cast<std::size_t>(slots) * top_k);
    for (int i = 0; i < slots * top_k; ++i) {
        cand_ids[static_cast<std::size_t>(i)] = static_cast<int32_t>(rng.next() % vocab);
    }
    const auto unary_f = randn(rng, slots * top_k, 3.0);
    const auto h_f = randn_bf16(rng, slots * rank, 0.3);
    const auto pred_f = randn_bf16(rng, vocab * rank, 0.3);
    const auto succ_f = randn_bf16(rng, vocab * rank, 0.3);

    DeviceArray<int32_t> cand_dev(cand_ids);
    DeviceArray<float> unary_dev(unary_f);
    DeviceArray<uint16_t> h_dev(to_bf16(h_f));
    DeviceArray<uint16_t> pred_dev(to_bf16(pred_f));
    DeviceArray<uint16_t> succ_dev(to_bf16(succ_f));
    DeviceArray<int32_t> out_toks(slots);
    DeviceArray<int32_t> out_cnt(1);

    weights::Dense pred_bf16{pred_dev.get(), nullptr, nullptr, nullptr, vocab, rank, 0,
                             weights::DenseFormat::bf16};
    weights::Dense succ_bf16{succ_dev.get(), nullptr, nullptr, nullptr, vocab, rank, 0,
                             weights::DenseFormat::bf16};

    dflash2::kernels::selector_walk(cand_dev.get(), unary_dev.get(),
                           reinterpret_cast<const __nv_bfloat16*>(h_dev.get()), pred_bf16,
                           succ_bf16, nullptr, anchor, nullptr, 0.0f, nullptr, 0, slots, top_k,
                           rank, 30.0f, out_toks.get(), out_cnt.get(), ctx.stream.get());
    ctx.sync();

    const auto ref_greedy = selector_walk_ref(cand_ids, to_f64(unary_f), to_f64(h_f),
                                              to_f64(pred_f), to_f64(succ_f), anchor, slots, top_k,
                                              rank, 30.0, 0.0, 0);
    SEPPIA_TEST_EQ(out_cnt.download()[0], slots);
    SEPPIA_TEST_CHECK(out_toks.download() == ref_greedy.tokens);

    dflash2::kernels::selector_walk(cand_dev.get(), unary_dev.get(),
                           reinterpret_cast<const __nv_bfloat16*>(h_dev.get()), pred_bf16,
                           succ_bf16, nullptr, anchor, nullptr, 0.7f, nullptr, 1337, slots, top_k,
                           rank, 30.0f, out_toks.get(), out_cnt.get(), ctx.stream.get());
    ctx.sync();
    const auto ref_samp = selector_walk_ref(cand_ids, to_f64(unary_f), to_f64(h_f), to_f64(pred_f),
                                            to_f64(succ_f), anchor, slots, top_k, rank, 30.0, 0.7,
                                            1337);
    SEPPIA_TEST_CHECK(out_toks.download() == ref_samp.tokens);

    DeviceArray<uint8_t> pred_q(static_cast<std::size_t>(vocab) * rank);
    DeviceArray<float> pred_s(static_cast<std::size_t>(vocab));
    DeviceArray<uint8_t> succ_q(static_cast<std::size_t>(vocab) * rank);
    DeviceArray<float> succ_s(static_cast<std::size_t>(vocab));
    seppia::kernels::dense::quantize_int8_rows(pred_dev.get(), vocab, rank, pred_q.get(), pred_s.get(),
                                       ctx.stream.get());
    seppia::kernels::dense::quantize_int8_rows(succ_dev.get(), vocab, rank, succ_q.get(), succ_s.get(),
                                       ctx.stream.get());
    weights::Dense pred_i8{pred_q.get(), pred_s.get(), nullptr, nullptr, vocab, rank, 0,
                           weights::DenseFormat::int8};
    weights::Dense succ_i8{succ_q.get(), succ_s.get(), nullptr, nullptr, vocab, rank, 0,
                           weights::DenseFormat::int8};
    const std::vector<float> zero_unary(static_cast<std::size_t>(slots) * top_k, 0.0f);
    DeviceArray<float> zero_unary_dev(zero_unary);
    const auto ref_sel_only = selector_walk_ref(cand_ids, to_f64(zero_unary), to_f64(h_f),
                                                to_f64(pred_f), to_f64(succ_f), anchor, slots,
                                                top_k, rank, 30.0, 0.0, 0);
    dflash2::kernels::selector_walk(cand_dev.get(), zero_unary_dev.get(),
                           reinterpret_cast<const __nv_bfloat16*>(h_dev.get()), pred_i8, succ_i8,
                           nullptr, anchor, nullptr, 0.0f, nullptr, 0, slots, top_k, rank, 30.0f,
                           out_toks.get(), out_cnt.get(), ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_CHECK(out_toks.download() == ref_sel_only.tokens);
}

}

int main() {
    if (skip_without_gpu()) return 77;
    GpuContext ctx;
    return seppia::test::run("dflash2_kernels", [&] {
        test_grouped_conv(ctx);
        test_block_attention(ctx);
        test_topk_candidates(ctx);
        test_gemv_topk(ctx);
        test_gemv_dflash2_shapes(ctx);
        test_selector_walk(ctx);
    });
}
