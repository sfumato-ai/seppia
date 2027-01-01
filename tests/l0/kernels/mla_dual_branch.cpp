#include "l0_harness.h"

#include "core/convert.h"
#include "core/os.h"
#include "cuda/graph.h"
#include "kernels/attn/mla.h"
#include "kernels/attn/sparse_indexer.h"
#include "kernels/dense/dense.h"
#include "kernels/dense/grouped_proj.h"
#include "kernels/rope/rope.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string_view>
#include <vector>

using namespace seppia;
using namespace seppia::kernels;
using namespace seppia::test::l0;

namespace {

double e4m3_to_f64(uint8_t b) {
    const int sign = (b >> 7) & 1;
    const int exp = (b >> 3) & 0xF;
    const int mant = b & 0x7;
    if (exp == 0xF && mant == 0x7) return std::numeric_limits<double>::quiet_NaN();
    double v = 0.0;
    if (exp == 0) {
        v = std::ldexp(static_cast<double>(mant) / 8.0, -6);
    } else {
        v = std::ldexp(1.0 + static_cast<double>(mant) / 8.0, exp - 7);
    }
    return sign ? -v : v;
}

double ue8m0_to_f64(uint8_t e) {
    uint32_t u = static_cast<uint32_t>(e) << 23;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return static_cast<double>(f);
}

std::vector<double> dequant_window_fp8_row(const uint8_t* row) {
    std::vector<double> out(512, 0.0);
    for (int d = 0; d < 512; ++d) {
        out[static_cast<std::size_t>(d)] = e4m3_to_f64(row[d]) * ue8m0_to_f64(row[512 + (d >> 5)]);
    }
    return out;
}

std::vector<double> dequant_compressed_fp4_row(const uint8_t* row) {
    std::vector<double> out(512, 0.0);
    for (int d = 0; d < 512; ++d) {
        const uint8_t packed = row[d >> 1];
        const uint8_t nib = (d & 1) == 0 ? (packed & 0x0Fu) : (packed >> 4);
        out[static_cast<std::size_t>(d)] =
            static_cast<double>(e2m1_nibble_to_f32(nib)) * e4m3_to_f64(row[256 + (d >> 4)]);
    }
    return out;
}

void test_pack_oracles(GpuContext& ctx) {
    Rng rng(1001ULL);
    std::vector<uint16_t> lat_bf(3u * 512u, 0u);
    std::vector<double> lat_f64(3u * 512u, 0.0);
    for (int d = 0; d < 512; ++d) {
        const float v = static_cast<float>(rng.normal() * 0.7);
        lat_bf[static_cast<std::size_t>(d)] = f32_to_bf16(v);
        lat_f64[static_cast<std::size_t>(d)] = bf16_to_f32(lat_bf[static_cast<std::size_t>(d)]);
        lat_bf[512u + d] = f32_to_bf16(0.0f);
        lat_bf[1024u + d] = f32_to_bf16(1e-7f);
    }
    DeviceArray<uint16_t> lat_dev(lat_bf);
    DeviceArray<uint8_t> win_dev(8u * attn::mla::k_window_row_fp8_bytes);
    DeviceArray<uint8_t> comp_dev(8u * attn::mla::k_compressed_row_fp4_bytes);
    win_dev.zero(ctx.stream.get());
    comp_dev.zero(ctx.stream.get());

    attn::mla::pack_window_fp8(lat_dev.get(), 3, 2, 8, win_dev.get(), ctx.stream.get());
    attn::mla::pack_compressed_fp4(lat_dev.get(), 3, 1, comp_dev.get(), nullptr, 64,
                                   ctx.stream.get());
    ctx.sync();

    const auto win_h = win_dev.download();
    const auto comp_h = comp_dev.download();
    const auto dec_win0 = dequant_window_fp8_row(win_h.data() + 2u * 528u);
    const auto dec_win1 = dequant_window_fp8_row(win_h.data() + 3u * 528u);
    const auto dec_comp0 = dequant_compressed_fp4_row(comp_h.data() + 1u * 288u);

    double err_w = 0.0;
    double err_c = 0.0;
    double dot_c = 0.0;
    double norm_c = 0.0;
    double ref_n = 0.0;
    for (int d = 0; d < 512; ++d) {
        const double ref_d = lat_f64[static_cast<std::size_t>(d)];
        const double diff = dec_win0[static_cast<std::size_t>(d)] - ref_d;
        err_w += diff * diff;
        ref_n += ref_d * ref_d;
        SEPPIA_TEST_CHECK(std::isfinite(dec_win1[static_cast<std::size_t>(d)]));
        SEPPIA_TEST_CHECK(std::abs(dec_win1[static_cast<std::size_t>(d)]) < 1e-6);
        const double comp_d = dec_comp0[static_cast<std::size_t>(d)];
        SEPPIA_TEST_CHECK(std::isfinite(comp_d));
        const double dc = comp_d - ref_d;
        err_c += dc * dc;
        dot_c += comp_d * ref_d;
        norm_c += comp_d * comp_d;
    }
    SEPPIA_TEST_CHECK(std::sqrt(err_w / std::max(ref_n, 1e-12)) < 0.08);
    const double rel_c = std::sqrt(err_c / std::max(ref_n, 1e-12));
    const double cos_c = dot_c / (std::sqrt(std::max(ref_n, 1e-12)) * std::sqrt(std::max(norm_c, 1e-12)));
    SEPPIA_TEST_CHECK(rel_c < 0.25 && cos_c > 0.96);
}

void test_interleaved_rope_and_indexer_pitfall(GpuContext& ctx) {
    Rng rng(2002ULL);
    const int heads = 4;
    const int head_dim = 512;
    const int rope_dim = 64;
    const int offset = 448;
    std::vector<uint16_t> q_bf(static_cast<std::size_t>(heads) * head_dim);
    for (auto& v : q_bf) v = f32_to_bf16(static_cast<float>(rng.normal()));

    const std::vector<int> positions = {73, 65536, 131072, 524288};
    for (int pos : positions) {
        DeviceArray<uint16_t> q_dev(q_bf);
        rope::Args args{};
        args.q = reinterpret_cast<__nv_bfloat16*>(q_dev.get());
        args.q_heads = heads;
        args.kv_heads = 0;
        args.q_row_stride = heads * head_dim;
        args.rope_offset = offset;
        args.tokens = 1;
        args.pos_offset = pos;
        args.inverse = false;
        args.params.theta = 160000.0f;
        args.params.head_dim = head_dim;
        args.params.rotary_dim = rope_dim;
        args.params.scale = 16.0f;
        args.params.yarn_attn_scale = 1.0f;
        args.params.yarn_beta_fast = 32.0f;
        args.params.yarn_beta_slow = 1.0f;
        args.params.orig_max_pos = 65536;
        rope::apply_interleaved(args, ctx.stream.get());
        ctx.sync();

        const auto rot = q_dev.download();
        for (int h = 0; h < heads; ++h) {
            for (int d = 0; d < offset; ++d) {
                SEPPIA_TEST_EQ(rot[static_cast<std::size_t>(h * head_dim + d)],
                               q_bf[static_cast<std::size_t>(h * head_dim + d)]);
            }
        }

        args.inverse = true;
        rope::apply_interleaved(args, ctx.stream.get());
        ctx.sync();
        const auto back = q_dev.download();
        double max_abs = 0.0;
        for (std::size_t i = 0; i < back.size(); ++i) {
            max_abs = std::max(
                max_abs, static_cast<double>(std::abs(bf16_to_f32(back[i]) - bf16_to_f32(q_bf[i]))));
        }
        SEPPIA_TEST_CHECK(max_abs < 0.05);
    }

    std::vector<uint16_t> unrot_k(128u);
    for (auto& v : unrot_k) v = f32_to_bf16(static_cast<float>(rng.normal()));
    DeviceArray<uint16_t> unrot_dev(unrot_k);
    DeviceArray<uint16_t> prerot_dev(unrot_k);
    rope::Args pre_args{};
    pre_args.q = reinterpret_cast<__nv_bfloat16*>(prerot_dev.get());
    pre_args.q_heads = 1;
    pre_args.q_row_stride = 128;
    pre_args.rope_offset = 64;
    pre_args.tokens = 1;
    pre_args.pos_offset = 73;
    pre_args.params.theta = 160000.0f;
    pre_args.params.head_dim = 128;
    pre_args.params.rotary_dim = 64;
    rope::apply_interleaved(pre_args, ctx.stream.get());

    DeviceArray<uint8_t> k_good(80u);
    DeviceArray<uint8_t> k_mut(80u);
    attn::mla::RopeSpec rspec{.theta = 160000.0f, .rotary_dim = 64};
    attn::sparse_indexer::PackKArgs pk{};
    pk.k_unrot_bf16 = unrot_dev.get();
    pk.count = 1;
    pk.dst_offset = 0;
    pk.compress_ratio = 2;
    pk.cache_out = k_good.get();
    pk.rope = rspec;
    attn::sparse_indexer::pack_k_mxfp4(pk, ctx.stream.get());
    pk.k_unrot_bf16 = prerot_dev.get();
    pk.cache_out = k_mut.get();
    attn::sparse_indexer::pack_k_mxfp4(pk, ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_CHECK(k_good.download() != k_mut.download());
}

void test_dual_branch_and_grouped_proj(GpuContext& ctx, bool fast) {
    Rng rng(3003ULL);
    const int q_heads = 64;
    const int head_dim = 512;
    const int pos = 73;
    const int ring_slots = 136;
    const int comp_rows = 12;

    std::vector<uint16_t> q_bf(static_cast<std::size_t>(q_heads) * head_dim);
    for (auto& v : q_bf) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.3));

    std::vector<uint16_t> win_lat(static_cast<std::size_t>(pos + 1) * head_dim);
    for (auto& v : win_lat) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.3));

    std::vector<uint16_t> comp_lat(static_cast<std::size_t>(comp_rows) * head_dim);
    for (auto& v : comp_lat) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.3));

    std::vector<float> sink(static_cast<std::size_t>(q_heads), 2.5f);
    std::vector<int32_t> sel(512u, -1);
    for (int i = 0; i < comp_rows; ++i) sel[static_cast<std::size_t>(i)] = i;

    DeviceArray<uint16_t> q_dev(q_bf);
    DeviceArray<uint16_t> win_lat_dev(win_lat);
    DeviceArray<uint16_t> comp_lat_dev(comp_lat);
    DeviceArray<uint8_t> win_fp8(static_cast<std::size_t>(ring_slots) * 528u);
    DeviceArray<uint8_t> comp_fp4(static_cast<std::size_t>(comp_rows) * 288u);
    DeviceArray<uint8_t> win_fp16(static_cast<std::size_t>(ring_slots) * 1024u);
    DeviceArray<uint8_t> comp_fp16(static_cast<std::size_t>(comp_rows) * 1024u);
    DeviceArray<float> sink_dev(sink);
    DeviceArray<int32_t> sel_dev(sel);
    DeviceArray<uint16_t> out_tc(static_cast<std::size_t>(q_heads) * head_dim);
    DeviceArray<uint16_t> out_split(static_cast<std::size_t>(q_heads) * head_dim);
    DeviceArray<uint16_t> out_no_inv(static_cast<std::size_t>(q_heads) * head_dim);
    DeviceArray<uint16_t> out_no_sink(static_cast<std::size_t>(q_heads) * head_dim);
    DeviceArray<uint16_t> out_fp16(static_cast<std::size_t>(q_heads) * head_dim);

    attn::mla::pack_window_fp8(win_lat_dev.get(), pos + 1, 0, ring_slots, win_fp8.get(),
                               ctx.stream.get());
    attn::mla::pack_compressed_fp4(comp_lat_dev.get(), comp_rows, 0, comp_fp4.get(), nullptr, 64,
                                   ctx.stream.get());
    attn::mla::pack_window_fp16(win_lat_dev.get(), pos + 1, 0, ring_slots, win_fp16.get(),
                                ctx.stream.get());
    attn::mla::pack_compressed_fp16(comp_lat_dev.get(), comp_rows, 0, comp_fp16.get(), nullptr, 64,
                                    ctx.stream.get());

    attn::mla::DualBranchArgs da{};
    da.q_bf16 = q_dev.get();
    da.window_cache = win_fp8.get();
    da.compressed_cache = comp_fp4.get();
    da.selected_indices = sel_dev.get();
    da.attn_sink = sink_dev.get();
    da.out_bf16 = out_tc.get();
    da.batch = 1;
    da.q_heads = q_heads;
    da.head_dim = head_dim;
    da.rope_dim = 64;
    da.window_size = 128;
    da.ring_slots = ring_slots;
    da.max_selected = 512;
    da.compress_ratio = 2;
    da.pos_base = pos;
    da.compress_len = comp_rows;
    da.apply_inverse_rope = true;
    da.rope = attn::mla::RopeSpec{.theta = 160000.0f, .rotary_dim = 64};
    da.kv_format = attn::mla::LatentKvFormat::fp8_fp4;
    da.precision = attn::mla::PrecisionMode::fp16_tc;

    attn::mla::dual_branch_decode(da, ctx.stream.get());

    da.out_bf16 = out_split.get();
    da.precision = attn::mla::PrecisionMode::fp16_split;
    attn::mla::dual_branch_decode(da, ctx.stream.get());

    da.out_bf16 = out_no_inv.get();
    da.precision = attn::mla::PrecisionMode::fp16_tc;
    da.apply_inverse_rope = false;
    attn::mla::dual_branch_decode(da, ctx.stream.get());

    da.out_bf16 = out_no_sink.get();
    da.apply_inverse_rope = true;
    da.attn_sink = nullptr;
    attn::mla::dual_branch_decode(da, ctx.stream.get());

    da.out_bf16 = out_fp16.get();
    da.window_cache = win_fp16.get();
    da.compressed_cache = comp_fp16.get();
    da.attn_sink = sink_dev.get();
    da.kv_format = attn::mla::LatentKvFormat::fp16;
    attn::mla::dual_branch_prefill(da, ctx.stream.get());
    ctx.sync();

    const auto h_tc = out_tc.download();
    const auto h_split = out_split.download();
    const auto h_no_inv = out_no_inv.download();
    const auto h_no_sink = out_no_sink.download();
    const auto h_fp16 = out_fp16.download();

    double diff_split = 0.0;
    double diff_inv = 0.0;
    double diff_sink = 0.0;
    double norm_tc = 0.0;
    for (std::size_t i = 0; i < h_tc.size(); ++i) {
        const double a = bf16_to_f32(h_tc[i]);
        const double b = bf16_to_f32(h_split[i]);
        const double c = bf16_to_f32(h_no_inv[i]);
        const double d = bf16_to_f32(h_no_sink[i]);
        SEPPIA_TEST_CHECK(std::isfinite(a) && std::isfinite(bf16_to_f32(h_fp16[i])));
        diff_split += (a - b) * (a - b);
        diff_inv += (a - c) * (a - c);
        diff_sink += (a - d) * (a - d);
        norm_tc += a * a;
    }
    SEPPIA_TEST_CHECK(std::sqrt(diff_split / std::max(norm_tc, 1e-12)) < 0.01);
    SEPPIA_TEST_CHECK(std::sqrt(diff_inv / std::max(norm_tc, 1e-12)) > 0.1);
    SEPPIA_TEST_CHECK(std::sqrt(diff_sink / std::max(norm_tc, 1e-12)) > 0.1);

    const std::vector<int> ms = fast ? std::vector<int>{0, 1, 3} : std::vector<int>{0, 1, 3, 17, 63, 65};
    const int groups = 4;
    const int g_in = 64;
    const int g_out = 32;
    std::vector<uint16_t> w_bf(static_cast<std::size_t>(groups) * g_out * g_in);
    for (auto& v : w_bf) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.2));
    DeviceArray<uint16_t> w_dev(w_bf);
    weights::Dense wd{};
    wd.data = w_dev.get();
    wd.rows = groups * g_out;
    wd.cols = g_in;
    wd.format = weights::QuantFormat::bf16;

    for (int m : ms) {
        std::vector<uint16_t> x_bf(static_cast<std::size_t>(std::max(1, m)) * groups * g_in);
        for (auto& v : x_bf) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.2));
        DeviceArray<uint16_t> x_dev(x_bf);
        DeviceArray<uint16_t> y_dev(static_cast<std::size_t>(std::max(1, m)) * groups * g_out);
        dense::GroupedProjArgs gp{};
        gp.x_bf16 = x_dev.get();
        gp.out_bf16 = y_dev.get();
        gp.weight = wd.data;
        gp.tokens = m;
        gp.groups = groups;
        gp.group_out = g_out;
        gp.group_in = g_in;
        gp.format = wd.format;
        dense::grouped_proj(gp, ctx.stream.get());
        ctx.sync();
        if (m == 0) continue;
        const auto y_h = y_dev.download();
        double max_abs = 0.0;
        for (int t = 0; t < m; ++t) {
            for (int g = 0; g < groups; ++g) {
                for (int r = 0; r < g_out; ++r) {
                    double ref = 0.0;
                    for (int k = 0; k < g_in; ++k) {
                        ref += static_cast<double>(bf16_to_f32(
                                   x_bf[static_cast<std::size_t>((t * groups + g) * g_in + k)])) *
                               static_cast<double>(bf16_to_f32(
                                   w_bf[static_cast<std::size_t>((g * g_out + r) * g_in + k)]));
                    }
                    const double got = bf16_to_f32(
                        y_h[static_cast<std::size_t>((t * groups + g) * g_out + r)]);
                    max_abs = std::max(max_abs, std::abs(got - ref));
                }
            }
        }
        SEPPIA_TEST_CHECK(max_abs < 0.05);
    }
}

void test_sparse_indexer_edges_and_graphs(GpuContext& ctx, bool fast) {
    Rng rng(4004ULL);
    const int heads = 32;
    const int hd = 128;
    const int topk = 512;

    std::vector<uint16_t> iq_bf(static_cast<std::size_t>(heads) * hd);
    for (auto& v : iq_bf) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.25));
    std::vector<float> iw(static_cast<std::size_t>(heads), 1.0f);
    DeviceArray<uint16_t> iq_dev(iq_bf);
    DeviceArray<float> iw_dev(iw);

    const int max_comp = fast ? 600 : 16500;
    DeviceArray<uint8_t> ik_dev(static_cast<std::size_t>(max_comp) * 80u);
    std::vector<uint16_t> k_tmp(static_cast<std::size_t>(std::min(max_comp, 1024)) * hd);
    for (auto& v : k_tmp) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.25));
    DeviceArray<uint16_t> k_tmp_dev(k_tmp);
    attn::mla::RopeSpec rspec{.theta = 160000.0f, .rotary_dim = 64};
    for (int off = 0; off < max_comp; off += 1024) {
        const int n = std::min(1024, max_comp - off);
        attn::sparse_indexer::PackKArgs pk{};
        pk.k_unrot_bf16 = k_tmp_dev.get();
        pk.count = n;
        pk.dst_offset = off;
        pk.compress_ratio = 2;
        pk.cache_out = ik_dev.get();
        pk.rope = rspec;
        attn::sparse_indexer::pack_k_mxfp4(pk, ctx.stream.get());
    }

    DeviceArray<int32_t> out_idx(static_cast<std::size_t>(topk));
    DeviceArray<float> scores_ws(static_cast<std::size_t>(max_comp));

    const std::vector<int> lens =
        fast ? std::vector<int>{0, 1, 63, 64, 65, 511, 512, 513}
             : std::vector<int>{0, 1, 63, 64, 65, 511, 512, 513, 16384, 16385};
    for (int clen : lens) {
        attn::sparse_indexer::SelectArgs sa{};
        sa.iq_bf16 = iq_dev.get();
        sa.iw_f32 = iw_dev.get();
        sa.ik_cache = ik_dev.get();
        sa.scratch_scores = scores_ws.get();
        sa.out_indices = out_idx.get();
        sa.tokens = 1;
        sa.pos_base = std::max(0, clen * 2);
        sa.compress_len = clen;
        sa.compress_ratio = 2;
        sa.top_k = topk;
        sa.scratch_stride = max_comp;
        sa.mode = (clen > 16384) ? attn::sparse_indexer::IndexMode::level2
                                 : attn::sparse_indexer::IndexMode::level1;
        attn::sparse_indexer::score_and_select(sa, ctx.stream.get());
        ctx.sync();
        const auto got = out_idx.download();
        if (clen == 0) {
            for (int32_t v : got) SEPPIA_TEST_EQ(v, -1);
        } else {
            int valid = 0;
            int32_t prev = -1;
            for (int32_t v : got) {
                if (v >= 0) {
                    SEPPIA_TEST_CHECK(v < clen);
                    SEPPIA_TEST_CHECK(v > prev);
                    prev = v;
                    ++valid;
                }
            }
            SEPPIA_TEST_EQ(valid, std::min(clen, topk));
        }
    }

    DeviceArray<int32_t> graph_out(static_cast<std::size_t>(topk));
    for (int clen : (fast ? std::vector<int>{510, 520} : std::vector<int>{510, 520, 16400})) {
        attn::sparse_indexer::SelectArgs sa{};
        sa.iq_bf16 = iq_dev.get();
        sa.iw_f32 = iw_dev.get();
        sa.ik_cache = ik_dev.get();
        sa.scratch_scores = scores_ws.get();
        sa.out_indices = out_idx.get();
        sa.tokens = 1;
        sa.pos_base = clen * 2;
        sa.compress_len = clen;
        sa.compress_ratio = 2;
        sa.top_k = topk;
        sa.scratch_stride = max_comp;
        sa.mode = (clen > 16384) ? attn::sparse_indexer::IndexMode::level2
                                 : attn::sparse_indexer::IndexMode::level1;
        attn::sparse_indexer::score_and_select(sa, ctx.stream.get());
        ctx.sync();
        const auto eager = out_idx.download();

        sa.out_indices = graph_out.get();
        cuda::Graph g;
        g.capture(ctx.stream.get(), [&]() {
            attn::sparse_indexer::score_and_select(sa, ctx.stream.get());
        });
        g.instantiate(ctx.stream.get());
        g.launch(ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_CHECK(graph_out.download() == eager);
    }

    {
        const int m_clen = 512;
        const int m_bsz = 8;
        const int m_blocks = m_clen / m_bsz;
        const int m_cand_blks = 12;
        const int m_topk = 64;
        DeviceArray<uint8_t> cand_mask(static_cast<std::size_t>(m_blocks));
        DeviceArray<int32_t> l20_idx(static_cast<std::size_t>(m_topk));
        DeviceArray<int32_t> l24_idx(static_cast<std::size_t>(m_topk));
        attn::sparse_indexer::SelectArgs s20{};
        s20.iq_bf16 = iq_dev.get();
        s20.iw_f32 = iw_dev.get();
        s20.ik_cache = ik_dev.get();
        s20.scratch_scores = scores_ws.get();
        s20.out_indices = l20_idx.get();
        s20.out_candidate_block_mask = cand_mask.get();
        s20.candidate_mask_stride = m_blocks;
        s20.candidate_block_size = m_bsz;
        s20.candidate_topk_blocks = m_cand_blks;
        s20.tokens = 1;
        s20.pos_base = m_clen * 2;
        s20.compress_len = m_clen;
        s20.compress_ratio = 2;
        s20.top_k = m_topk;
        s20.scratch_stride = max_comp;
        s20.mode = attn::sparse_indexer::IndexMode::level1;
        attn::sparse_indexer::score_and_select(s20, ctx.stream.get());

        attn::sparse_indexer::SelectArgs s24 = s20;
        s24.out_indices = l24_idx.get();
        s24.out_candidate_block_mask = nullptr;
        s24.candidate_block_mask = cand_mask.get();
        attn::sparse_indexer::score_and_select(s24, ctx.stream.get());
        ctx.sync();

        const auto h_mask = cand_mask.download();
        int ones = 0;
        for (uint8_t b : h_mask) ones += (b != 0u ? 1 : 0);
        SEPPIA_TEST_EQ(ones, m_cand_blks);
        SEPPIA_TEST_EQ(h_mask[static_cast<std::size_t>(m_blocks - 1)], static_cast<uint8_t>(1u));

        const auto h_l24 = l24_idx.download();
        int valid = 0;
        for (int32_t r : h_l24) {
            SEPPIA_TEST_CHECK(r >= 0 && r < m_clen);
            SEPPIA_TEST_EQ(h_mask[static_cast<std::size_t>(r / m_bsz)], static_cast<uint8_t>(1u));
            ++valid;
        }
        SEPPIA_TEST_EQ(valid, m_topk);
    }
}

void test_dual_branch_prefill_parity_and_scored_compress(GpuContext& ctx, bool fast) {
    Rng rng(5005ULL);
    const int head_dim = 512;

    {
        const int n_tok = 5;
        std::vector<uint16_t> kv_bf(static_cast<std::size_t>(n_tok) * head_dim);
        std::vector<uint16_t> sc_bf(static_cast<std::size_t>(n_tok) * head_dim);
        std::vector<float> norm_w(static_cast<std::size_t>(head_dim), 1.0f);
        for (std::size_t i = 0; i < kv_bf.size(); ++i) {
            kv_bf[i] = f32_to_bf16(static_cast<float>(rng.normal() * 0.5));
            sc_bf[i] = f32_to_bf16(static_cast<float>(rng.normal() * 0.7));
        }
        for (int d = 0; d < head_dim; ++d) norm_w[static_cast<std::size_t>(d)] = 0.8f + 0.001f * d;

        DeviceArray<uint16_t> kv_dev(kv_bf);
        DeviceArray<uint16_t> sc_dev(sc_bf);
        DeviceArray<float> nw_dev(norm_w);
        DeviceArray<float> st_kv(static_cast<std::size_t>(head_dim));
        DeviceArray<float> st_sc(static_cast<std::size_t>(head_dim));
        DeviceArray<int32_t> st_val(1);
        DeviceArray<float> vh_kv(static_cast<std::size_t>(n_tok) * head_dim);
        DeviceArray<float> vh_sc(static_cast<std::size_t>(n_tok) * head_dim);
        DeviceArray<uint16_t> out_bf(static_cast<std::size_t>(n_tok) * head_dim);
        DeviceArray<int32_t> out_cnt(1);
        vh_kv.zero(ctx.stream.get());
        out_bf.zero(ctx.stream.get());
        CUDA_CHECK(cudaMemsetAsync(st_val.get(), 0, sizeof(int32_t), ctx.stream.get()));

        attn::mla::CompressState cst{};
        cst.state_kv = st_kv.get();
        cst.state_score = st_sc.get();
        cst.state_valid = st_val.get();
        cst.dim = head_dim;
        cst.verify_hist_kv = vh_kv.get();
        cst.verify_hist_score = vh_sc.get();
        cst.verify_hist_cap = n_tok;

        attn::mla::compress_pool_scored(kv_dev.get(), sc_dev.get(), n_tok, 2, nw_dev.get(), 1e-6f,
                                        cst, out_bf.get(), out_cnt.get(), ctx.stream.get());
        ctx.sync();

        SEPPIA_TEST_EQ(out_cnt.download()[0], 2);
        SEPPIA_TEST_EQ(st_val.download()[0], 1);
        const auto got_out = out_bf.download();
        const auto got_vh_kv = vh_kv.download();
        for (int p = 0; p < 2; ++p) {
            std::vector<double> pooled(static_cast<std::size_t>(head_dim), 0.0);
            double sum_sq = 0.0;
            for (int d = 0; d < head_dim; ++d) {
                const double a = bf16_to_f32(kv_bf[static_cast<std::size_t>((2 * p) * head_dim + d)]);
                const double b = bf16_to_f32(kv_bf[static_cast<std::size_t>((2 * p + 1) * head_dim + d)]);
                const double sa = bf16_to_f32(sc_bf[static_cast<std::size_t>((2 * p) * head_dim + d)]);
                const double sb = bf16_to_f32(sc_bf[static_cast<std::size_t>((2 * p + 1) * head_dim + d)]);
                const double mx = std::max(sa, sb);
                const double ea = std::exp(sa - mx);
                const double eb = std::exp(sb - mx);
                const double v = (ea * a + eb * b) / (ea + eb);
                pooled[static_cast<std::size_t>(d)] = v;
                sum_sq += v * v;
            }
            const double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(head_dim) + 1e-6);
            for (int d = 0; d < head_dim; ++d) {
                const double ref = pooled[static_cast<std::size_t>(d)] * inv_rms *
                                   static_cast<double>(norm_w[static_cast<std::size_t>(d)]);
                const double got = bf16_to_f32(got_out[static_cast<std::size_t>(p * head_dim + d)]);
                SEPPIA_TEST_CHECK(std::abs(got - ref) < 0.03);
            }
        }
        for (int d = 0; d < head_dim; ++d) {
            const float ref_t2 = bf16_to_f32(kv_bf[static_cast<std::size_t>(2 * head_dim + d)]);
            SEPPIA_TEST_CHECK(std::abs(got_vh_kv[static_cast<std::size_t>(2 * head_dim + d)] - ref_t2) <
                              1e-5f);
        }
    }

    const int q_heads = 16;
    const int ring_slots = 136;
    const int comp_rows = 96;
    const int pos_base = 120;
    const std::vector<int> batches = fast ? std::vector<int>{17} : std::vector<int>{17, 32, 65};

    std::vector<uint16_t> win_lat(static_cast<std::size_t>(ring_slots) * head_dim);
    std::vector<uint16_t> comp_lat(static_cast<std::size_t>(comp_rows) * head_dim);
    std::vector<float> sink(static_cast<std::size_t>(q_heads), 0.15f);
    for (auto& v : win_lat) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.25));
    for (auto& v : comp_lat) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.25));

    DeviceArray<uint16_t> win_lat_dev(win_lat);
    DeviceArray<uint16_t> comp_lat_dev(comp_lat);
    DeviceArray<float> sink_dev(sink);
    DeviceArray<uint8_t> win_fp8(static_cast<std::size_t>(ring_slots) * 528u);
    DeviceArray<uint8_t> comp_fp4(static_cast<std::size_t>(comp_rows) * 288u);
    DeviceArray<uint8_t> win_fp16(static_cast<std::size_t>(ring_slots) * 1024u);
    DeviceArray<uint8_t> comp_fp16(static_cast<std::size_t>(comp_rows) * 1024u);
    attn::mla::pack_window_fp8(win_lat_dev.get(), ring_slots, 0, ring_slots, win_fp8.get(),
                               ctx.stream.get());
    attn::mla::pack_compressed_fp4(comp_lat_dev.get(), comp_rows, 0, comp_fp4.get(), nullptr, 64,
                                   ctx.stream.get());
    attn::mla::pack_window_fp16(win_lat_dev.get(), ring_slots, 0, ring_slots, win_fp16.get(),
                                ctx.stream.get());
    attn::mla::pack_compressed_fp16(comp_lat_dev.get(), comp_rows, 0, comp_fp16.get(), nullptr, 64,
                                    ctx.stream.get());

    for (int batch : batches) {
        std::vector<uint16_t> q_bf(static_cast<std::size_t>(batch) * q_heads * head_dim);
        for (auto& v : q_bf) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.25));
        DeviceArray<uint16_t> q_dev(q_bf);
        DeviceArray<uint16_t> out_dec(q_bf.size());
        DeviceArray<uint16_t> out_pre(q_bf.size());

        const int max_sel = 32;
        std::vector<int32_t> sel_h(static_cast<std::size_t>(batch) * max_sel, -1);
        for (int b = 0; b < batch; ++b) {
            const int vc = std::min(comp_rows, (pos_base + b + 1) / 2);
            int cur = 0;
            for (int r = (b % 3); r < vc && cur < max_sel; r += 2) {
                sel_h[static_cast<std::size_t>(b) * max_sel + cur++] = r;
            }
        }
        DeviceArray<int32_t> sel_dev(sel_h);

        for (int mode = 0; mode < 3; ++mode) {
            attn::mla::DualBranchArgs da{};
            da.q_bf16 = q_dev.get();
            da.window_cache = (mode == 2) ? win_fp16.get() : win_fp8.get();
            da.compressed_cache = (mode == 2) ? comp_fp16.get() : comp_fp4.get();
            da.selected_indices = (mode == 1) ? sel_dev.get() : nullptr;
            da.attn_sink = sink_dev.get();
            da.batch = batch;
            da.q_heads = q_heads;
            da.head_dim = head_dim;
            da.rope_dim = 64;
            da.window_size = 128;
            da.ring_slots = ring_slots;
            da.max_selected = max_sel;
            da.compress_ratio = 2;
            da.pos_base = pos_base;
            da.compress_len = comp_rows;
            da.apply_inverse_rope = true;
            da.rope = attn::mla::RopeSpec{.theta = 160000.0f, .rotary_dim = 64};
            da.kv_format = (mode == 2) ? attn::mla::LatentKvFormat::fp16
                                       : attn::mla::LatentKvFormat::fp8_fp4;
            da.precision = attn::mla::PrecisionMode::fp16_tc;

            da.out_bf16 = out_dec.get();
            attn::mla::dual_branch_decode(da, ctx.stream.get());
            da.out_bf16 = out_pre.get();
            attn::mla::dual_branch_prefill(da, ctx.stream.get());
            ctx.sync();

            const auto h_dec = out_dec.download();
            const auto h_pre = out_pre.download();
            double err2 = 0.0;
            double ref2 = 0.0;
            for (std::size_t i = 0; i < h_dec.size(); ++i) {
                const double a = bf16_to_f32(h_dec[i]);
                const double b = bf16_to_f32(h_pre[i]);
                SEPPIA_TEST_CHECK(std::isfinite(a) && std::isfinite(b));
                err2 += (a - b) * (a - b);
                ref2 += a * a;
            }
            const double rel = std::sqrt(err2 / std::max(ref2, 1e-12));
            SEPPIA_TEST_CHECK(rel < 1e-3);
        }
    }
}

void test_nonfinite_inputs_and_scales(GpuContext& ctx) {
    constexpr uint16_t k_bf16_pos_inf = 0x7F80u;
    constexpr uint16_t k_bf16_neg_inf = 0xFF80u;
    constexpr uint16_t k_bf16_qnan = 0x7FC0u;

    {
        const int rows = 4;
        std::vector<uint16_t> lat_bf(static_cast<std::size_t>(rows) * 512u, f32_to_bf16(0.5f));
        for (int d = 0; d < 32; ++d) {
            lat_bf[static_cast<std::size_t>(d)] = f32_to_bf16(1.0f);
            lat_bf[512u + d] = f32_to_bf16(-1.0f);
            lat_bf[1024u + d] = f32_to_bf16(1.0f);
            lat_bf[1536u + d] = k_bf16_qnan;
            lat_bf[1536u + 32u + d] = k_bf16_pos_inf;
            lat_bf[1536u + 64u + d] = k_bf16_neg_inf;
        }
        lat_bf[0] = k_bf16_pos_inf;
        lat_bf[512u] = k_bf16_neg_inf;
        lat_bf[1024u] = k_bf16_qnan;

        DeviceArray<uint16_t> lat_dev(lat_bf);
        DeviceArray<uint8_t> win_dev(static_cast<std::size_t>(rows) * attn::mla::k_window_row_fp8_bytes);
        attn::mla::pack_window_fp8(lat_dev.get(), rows, 0, rows, win_dev.get(), ctx.stream.get());
        ctx.sync();

        const auto win_h = win_dev.download();
        SEPPIA_TEST_EQ(static_cast<int>(win_h[512u]), 253);
        SEPPIA_TEST_EQ(static_cast<int>(win_h[528u + 512u]), 253);
        SEPPIA_TEST_EQ(static_cast<int>(win_h[3u * 528u + 512u + 1u]), 253);
        SEPPIA_TEST_EQ(static_cast<int>(win_h[3u * 528u + 512u + 2u]), 253);
        for (int r = 0; r < rows; ++r) {
            const uint8_t* row_ptr = win_h.data() + static_cast<std::size_t>(r) * 528u;
            for (int blk = 0; blk < 16; ++blk) {
                const uint8_t exp_b = row_ptr[512 + blk];
                SEPPIA_TEST_CHECK(exp_b >= 1u && exp_b <= 253u);
            }
            const auto dec = dequant_window_fp8_row(row_ptr);
            for (int d = 0; d < 512; ++d) {
                SEPPIA_TEST_CHECK(std::isfinite(dec[static_cast<std::size_t>(d)]));
            }
        }
        const auto dec_qnan_row = dequant_window_fp8_row(win_h.data() + 2u * 528u);
        SEPPIA_TEST_CHECK(dec_qnan_row[0] == 0.0);
        for (int d = 1; d < 32; ++d) {
            SEPPIA_TEST_CHECK(std::abs(dec_qnan_row[static_cast<std::size_t>(d)] - 1.0) < 0.15);
        }
    }

    {
        const int rows = 3;
        std::vector<uint16_t> k_bf(static_cast<std::size_t>(rows) * 128u, f32_to_bf16(1.0f));
        k_bf[0] = k_bf16_pos_inf;
        k_bf[128u] = k_bf16_neg_inf;
        k_bf[256u] = k_bf16_qnan;

        DeviceArray<uint16_t> k_dev(k_bf);
        DeviceArray<uint8_t> ik_dev(static_cast<std::size_t>(rows) * 80u);
        attn::sparse_indexer::PackKArgs pk{};
        pk.k_unrot_bf16 = k_dev.get();
        pk.count = rows;
        pk.dst_offset = 0;
        pk.compress_ratio = 2;
        pk.cache_out = ik_dev.get();
        pk.rope = attn::mla::RopeSpec{.theta = 160000.0f, .rotary_dim = 64};
        attn::sparse_indexer::pack_k_mxfp4(pk, ctx.stream.get());
        ctx.sync();

        const auto ik_h = ik_dev.download();
        SEPPIA_TEST_EQ(static_cast<int>(ik_h[64u]), 253);
        SEPPIA_TEST_EQ(static_cast<int>(ik_h[80u + 64u]), 253);
        SEPPIA_TEST_CHECK(ik_h[160u + 64u] >= 1u && ik_h[160u + 64u] <= 253u);
        SEPPIA_TEST_EQ(static_cast<int>(ik_h[160u] & 0x0Fu), 0);
    }

    {
        const int rows = 6;
        const int cols = 64;
        std::vector<uint16_t> w_bf(static_cast<std::size_t>(rows) * cols, f32_to_bf16(2.0f));
        for (int k = 0; k < cols; ++k) {
            w_bf[static_cast<std::size_t>(1 * cols + k)] = f32_to_bf16(-2.0f);
            w_bf[static_cast<std::size_t>(3 * cols + k)] = k_bf16_pos_inf;
            w_bf[static_cast<std::size_t>(4 * cols + k)] = k_bf16_neg_inf;
            w_bf[static_cast<std::size_t>(5 * cols + k)] = k_bf16_qnan;
        }
        w_bf[0] = k_bf16_pos_inf;
        w_bf[static_cast<std::size_t>(1 * cols)] = k_bf16_neg_inf;
        w_bf[static_cast<std::size_t>(2 * cols)] = k_bf16_qnan;

        DeviceArray<uint16_t> w_dev(w_bf);
        DeviceArray<uint8_t> fp8_dev(static_cast<std::size_t>(rows) * cols);
        DeviceArray<float> fp8_scales_dev(static_cast<std::size_t>(rows));
        DeviceArray<uint16_t> fp8_deq_dev(static_cast<std::size_t>(rows) * cols);

        dense::quantize_fp8_rows(w_dev.get(), rows, cols, fp8_dev.get(), fp8_scales_dev.get(),
                                 ctx.stream.get());
        weights::Dense wd_fp8{};
        wd_fp8.data = fp8_dev.get();
        wd_fp8.scales = fp8_scales_dev.get();
        wd_fp8.rows = rows;
        wd_fp8.cols = cols;
        wd_fp8.format = weights::QuantFormat::fp8;
        dense::dequant_rows(wd_fp8, fp8_deq_dev.get(), ctx.stream.get());
        ctx.sync();

        const auto fp8_scales = fp8_scales_dev.download();
        const auto fp8_raw = fp8_dev.download();
        const auto fp8_deq = fp8_deq_dev.download();
        for (int r = 0; r < rows; ++r) {
            SEPPIA_TEST_CHECK(std::isfinite(fp8_scales[static_cast<std::size_t>(r)]));
            SEPPIA_TEST_CHECK(fp8_scales[static_cast<std::size_t>(r)] >= 0.0f);
        }
        for (int r = 0; r < 3; ++r) {
            SEPPIA_TEST_CHECK(std::abs(fp8_scales[static_cast<std::size_t>(r)] - (2.0f / 448.0f)) <
                              1e-4f);
            SEPPIA_TEST_EQ(static_cast<int>(fp8_raw[static_cast<std::size_t>(r * cols)]), 0);
            SEPPIA_TEST_CHECK(bf16_to_f32(fp8_deq[static_cast<std::size_t>(r * cols)]) == 0.0f);
            const float expected = (r == 1) ? -2.0f : 2.0f;
            for (int k = 1; k < cols; ++k) {
                const float v = bf16_to_f32(fp8_deq[static_cast<std::size_t>(r * cols + k)]);
                SEPPIA_TEST_CHECK(std::isfinite(v));
                SEPPIA_TEST_CHECK(std::abs(v - expected) < 0.25f);
            }
        }
        for (int r = 3; r < 6; ++r) {
            SEPPIA_TEST_CHECK(fp8_scales[static_cast<std::size_t>(r)] == 0.0f);
            for (int k = 0; k < cols; ++k) {
                SEPPIA_TEST_EQ(static_cast<int>(fp8_raw[static_cast<std::size_t>(r * cols + k)]), 0);
                SEPPIA_TEST_CHECK(bf16_to_f32(fp8_deq[static_cast<std::size_t>(r * cols + k)]) ==
                                  0.0f);
            }
        }

        DeviceArray<uint32_t> i8_dev(static_cast<std::size_t>(rows) * (cols / 4));
        DeviceArray<float> i8_scales_dev(static_cast<std::size_t>(rows));
        DeviceArray<uint16_t> i8_deq_dev(static_cast<std::size_t>(rows) * cols);

        dense::quantize_int8_rows(w_dev.get(), rows, cols, i8_dev.get(), i8_scales_dev.get(),
                                  ctx.stream.get());
        weights::Dense wd_i8{};
        wd_i8.data = i8_dev.get();
        wd_i8.scales = i8_scales_dev.get();
        wd_i8.rows = rows;
        wd_i8.cols = cols;
        wd_i8.format = weights::QuantFormat::int8;
        dense::dequant_rows(wd_i8, i8_deq_dev.get(), ctx.stream.get());
        ctx.sync();

        const auto i8_scales = i8_scales_dev.download();
        const auto i8_deq = i8_deq_dev.download();
        for (int r = 0; r < rows; ++r) {
            SEPPIA_TEST_CHECK(std::isfinite(i8_scales[static_cast<std::size_t>(r)]));
            SEPPIA_TEST_CHECK(i8_scales[static_cast<std::size_t>(r)] >= 0.0f);
        }
        for (int r = 0; r < 3; ++r) {
            SEPPIA_TEST_CHECK(std::abs(i8_scales[static_cast<std::size_t>(r)] - (2.0f / 127.0f)) <
                              1e-4f);
            SEPPIA_TEST_CHECK(bf16_to_f32(i8_deq[static_cast<std::size_t>(r * cols)]) == 0.0f);
            const float expected = (r == 1) ? -2.0f : 2.0f;
            for (int k = 1; k < cols; ++k) {
                const float v = bf16_to_f32(i8_deq[static_cast<std::size_t>(r * cols + k)]);
                SEPPIA_TEST_CHECK(std::isfinite(v));
                SEPPIA_TEST_CHECK(std::abs(v - expected) < 0.1f);
            }
        }
        for (int r = 3; r < 6; ++r) {
            SEPPIA_TEST_CHECK(i8_scales[static_cast<std::size_t>(r)] == 0.0f);
            for (int k = 0; k < cols; ++k) {
                SEPPIA_TEST_CHECK(bf16_to_f32(i8_deq[static_cast<std::size_t>(r * cols + k)]) ==
                                  0.0f);
            }
        }

        const std::vector<float> bad_scales = {
            std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN(),
            1.0f,
        };
        DeviceArray<float> bad_scales_dev(bad_scales);
        std::vector<uint8_t> fp8_ones(4u * cols, 0x38u);
        DeviceArray<uint8_t> fp8_ones_dev(fp8_ones);
        DeviceArray<uint16_t> bad_out_dev(4u * cols);
        weights::Dense wd_bad_fp8{};
        wd_bad_fp8.data = fp8_ones_dev.get();
        wd_bad_fp8.scales = bad_scales_dev.get();
        wd_bad_fp8.rows = 4;
        wd_bad_fp8.cols = cols;
        wd_bad_fp8.format = weights::QuantFormat::fp8;
        dense::dequant_rows(wd_bad_fp8, bad_out_dev.get(), ctx.stream.get());
        ctx.sync();
        const auto bad_fp8_h = bad_out_dev.download();
        for (int r = 0; r < 3; ++r) {
            for (int k = 0; k < cols; ++k) {
                const float v = bf16_to_f32(bad_fp8_h[static_cast<std::size_t>(r * cols + k)]);
                SEPPIA_TEST_CHECK(std::isfinite(v) && v == 0.0f);
            }
        }
        for (int k = 0; k < cols; ++k) {
            const float v = bf16_to_f32(bad_fp8_h[static_cast<std::size_t>(3 * cols + k)]);
            SEPPIA_TEST_CHECK(std::abs(v - 1.0f) < 1e-3f);
        }

        std::vector<uint32_t> i8_ones(4u * (cols / 4), 0x01010101u);
        DeviceArray<uint32_t> i8_ones_dev(i8_ones);
        weights::Dense wd_bad_i8{};
        wd_bad_i8.data = i8_ones_dev.get();
        wd_bad_i8.scales = bad_scales_dev.get();
        wd_bad_i8.rows = 4;
        wd_bad_i8.cols = cols;
        wd_bad_i8.format = weights::QuantFormat::int8;
        dense::dequant_rows(wd_bad_i8, bad_out_dev.get(), ctx.stream.get());
        ctx.sync();
        const auto bad_i8_h = bad_out_dev.download();
        for (int r = 0; r < 3; ++r) {
            for (int k = 0; k < cols; ++k) {
                const float v = bf16_to_f32(bad_i8_h[static_cast<std::size_t>(r * cols + k)]);
                SEPPIA_TEST_CHECK(std::isfinite(v) && v == 0.0f);
            }
        }
        for (int k = 0; k < cols; ++k) {
            const float v = bf16_to_f32(bad_i8_h[static_cast<std::size_t>(3 * cols + k)]);
            SEPPIA_TEST_CHECK(std::abs(v - 1.0f) < 1e-2f);
        }
    }
}

void test_mla_wave_r6a_graph_and_splitk(GpuContext& ctx, bool fast) {
    Rng rng(7077ULL);
    const int head_dim = 512;

    {
        const int n_tok = 6;
        std::vector<uint16_t> kv_bf(static_cast<std::size_t>(n_tok) * head_dim);
        std::vector<uint16_t> sc_bf(static_cast<std::size_t>(n_tok) * head_dim);
        std::vector<float> nw(static_cast<std::size_t>(head_dim), 1.0f);
        for (std::size_t i = 0; i < kv_bf.size(); ++i) {
            kv_bf[i] = f32_to_bf16(static_cast<float>(rng.normal() * 0.5));
            sc_bf[i] = f32_to_bf16(static_cast<float>(rng.normal() * 0.5));
        }
        DeviceArray<uint16_t> kv_dev(kv_bf), sc_dev(sc_bf);
        DeviceArray<float> nw_dev(nw);
        DeviceArray<float> st_kv(head_dim), st_sc(head_dim);
        attn::mla::CompressState cst{};
        cst.state_kv = st_kv.get();
        cst.state_score = st_sc.get();
        cst.dim = head_dim;

        DeviceArray<int32_t> st_val1(1), st_val2(1), st_val3(1);
        DeviceArray<int32_t> out_cnt1(1), out_cnt2(1), out_cnt3(1);
        DeviceArray<uint16_t> out_bf1(static_cast<std::size_t>(n_tok) * head_dim);
        DeviceArray<uint16_t> out_bf2(static_cast<std::size_t>(n_tok) * head_dim);
        DeviceArray<uint16_t> out_bf3(static_cast<std::size_t>(n_tok) * head_dim);
        st_val1.zero(ctx.stream.get());
        st_val2.zero(ctx.stream.get());
        st_val3.zero(ctx.stream.get());
        out_cnt1.poison(0xFF, ctx.stream.get());
        out_cnt2.poison(0xFF, ctx.stream.get());
        out_cnt3.poison(0xFF, ctx.stream.get());
        attn::mla::CompressState cst1 = cst;
        cst1.state_valid = st_val1.get();
        attn::mla::CompressState cst2 = cst;
        cst2.state_valid = st_val2.get();
        attn::mla::CompressState cst3 = cst;
        cst3.state_valid = st_val3.get();

        cuda::Graph g_pool;
        g_pool.capture(ctx.stream.get(), [&]() {
            attn::mla::compress_pool(kv_dev.get(), n_tok, 1, nullptr, nw_dev.get(), 1e-6f, cst1,
                                     out_bf1.get(), out_cnt1.get(), ctx.stream.get());
            attn::mla::compress_pool(kv_dev.get(), n_tok, 2, nullptr, nw_dev.get(), 1e-6f, cst2,
                                     out_bf2.get(), out_cnt2.get(), ctx.stream.get());
            attn::mla::compress_pool_scored(kv_dev.get(), sc_dev.get(), n_tok, 1, nw_dev.get(),
                                            1e-6f, cst3, out_bf3.get(), out_cnt3.get(),
                                            ctx.stream.get());
        });
        g_pool.instantiate(ctx.stream.get());
        g_pool.launch(ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_EQ(out_cnt1.download()[0], n_tok);
        SEPPIA_TEST_EQ(out_cnt2.download()[0], n_tok / 2);
        SEPPIA_TEST_EQ(out_cnt3.download()[0], n_tok);
    }

    {
        const int q_heads = 16;
        const int ring_slots = 136;
        const int comp_rows = fast ? 192 : 384;
        const int pos_base = 128;
        std::vector<uint16_t> win_lat(static_cast<std::size_t>(ring_slots) * head_dim);
        std::vector<uint16_t> comp_lat(static_cast<std::size_t>(comp_rows) * head_dim);
        std::vector<float> sink(static_cast<std::size_t>(q_heads), 0.2f);
        for (auto& v : win_lat) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.25));
        for (auto& v : comp_lat) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.25));
        DeviceArray<uint16_t> win_lat_dev(win_lat), comp_lat_dev(comp_lat);
        DeviceArray<float> sink_dev(sink);
        DeviceArray<uint8_t> win_fp8(static_cast<std::size_t>(ring_slots) * 528u);
        DeviceArray<uint8_t> comp_fp4(static_cast<std::size_t>(comp_rows) * 288u);
        DeviceArray<uint8_t> win_fp16(static_cast<std::size_t>(ring_slots) * 1024u);
        DeviceArray<uint8_t> comp_fp16(static_cast<std::size_t>(comp_rows) * 1024u);
        attn::mla::pack_window_fp8(win_lat_dev.get(), ring_slots, 0, ring_slots, win_fp8.get(),
                                   ctx.stream.get());
        attn::mla::pack_compressed_fp4(comp_lat_dev.get(), comp_rows, 0, comp_fp4.get(), nullptr,
                                       64, ctx.stream.get());
        attn::mla::pack_window_fp16(win_lat_dev.get(), ring_slots, 0, ring_slots, win_fp16.get(),
                                    ctx.stream.get());
        attn::mla::pack_compressed_fp16(comp_lat_dev.get(), comp_rows, 0, comp_fp16.get(), nullptr,
                                        64, ctx.stream.get());

        for (int batch : (fast ? std::vector<int>{1, 2} : std::vector<int>{1, 2, 4})) {
            std::vector<uint16_t> q_bf(static_cast<std::size_t>(batch) * q_heads * head_dim);
            for (auto& v : q_bf) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.25));
            DeviceArray<uint16_t> q_dev(q_bf), out_ref(q_bf.size()), out_split(q_bf.size());
            const int max_sel = 128;
            std::vector<int32_t> sel_h(static_cast<std::size_t>(batch) * max_sel, -1);
            for (int b = 0; b < batch; ++b) {
                for (int i = 0; i < max_sel; ++i) {
                    sel_h[static_cast<std::size_t>(b) * max_sel + i] = i;
                }
            }
            DeviceArray<int32_t> sel_dev(sel_h);
            const std::size_t sb = attn::mla::dual_branch_decode_scratch_bytes(batch, q_heads);
            DeviceArray<uint8_t> d_sb(sb);

            for (int cfg = 0; cfg < 4; ++cfg) {
                const bool use_fp16 = (cfg & 1) != 0;
                const bool use_split_prec = (cfg & 2) != 0;
                attn::mla::DualBranchArgs da{};
                da.q_bf16 = q_dev.get();
                da.window_cache = use_fp16 ? win_fp16.get() : win_fp8.get();
                da.compressed_cache = use_fp16 ? comp_fp16.get() : comp_fp4.get();
                da.selected_indices = (cfg == 1) ? sel_dev.get() : nullptr;
                da.attn_sink = (cfg != 3) ? sink_dev.get() : nullptr;
                da.batch = batch;
                da.q_heads = q_heads;
                da.head_dim = head_dim;
                da.rope_dim = 64;
                da.window_size = 128;
                da.ring_slots = ring_slots;
                da.max_selected = max_sel;
                da.compress_ratio = 2;
                da.pos_base = pos_base;
                da.compress_len = comp_rows;
                da.apply_inverse_rope = (cfg != 2);
                da.rope = attn::mla::RopeSpec{.theta = 160000.0f, .rotary_dim = 64};
                da.kv_format = use_fp16 ? attn::mla::LatentKvFormat::fp16
                                        : attn::mla::LatentKvFormat::fp8_fp4;
                da.precision = use_split_prec ? attn::mla::PrecisionMode::fp16_split
                                              : attn::mla::PrecisionMode::fp16_tc;

                da.out_bf16 = out_ref.get();
                attn::mla::dual_branch_decode(da, ctx.stream.get());

                da.out_bf16 = out_split.get();
                da.split_scratch = d_sb.get();
                da.split_scratch_bytes = sb;
                da.sms = ctx.facts.sms;
                if (batch == 1 && cfg == 2) {
                    cuda::Graph g;
                    g.capture(ctx.stream.get(), [&]() {
                        attn::mla::dual_branch_decode(da, ctx.stream.get());
                    });
                    g.instantiate(ctx.stream.get());
                    g.launch(ctx.stream.get());
                } else {
                    attn::mla::dual_branch_decode(da, ctx.stream.get());
                }
                ctx.sync();

                const auto href = out_ref.download();
                const auto hsp = out_split.download();
                double err2 = 0.0;
                double ref2 = 0.0;
                for (std::size_t i = 0; i < href.size(); ++i) {
                    const double a = bf16_to_f32(href[i]);
                    const double b = bf16_to_f32(hsp[i]);
                    SEPPIA_TEST_CHECK(std::isfinite(a) && std::isfinite(b));
                    err2 += (a - b) * (a - b);
                    ref2 += a * a;
                }
                SEPPIA_TEST_CHECK(std::sqrt(err2 / std::max(ref2, 1e-12)) < 2e-3);
            }
        }
    }

    {
        const int heads = 32;
        const int hd = 128;
        const int topk = 64;
        const int max_comp = 1024;
        std::vector<uint16_t> iq_bf(static_cast<std::size_t>(heads) * hd);
        for (auto& v : iq_bf) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.25));
        std::vector<float> iw(static_cast<std::size_t>(heads), 1.0f);
        std::vector<uint16_t> k_bf(static_cast<std::size_t>(max_comp) * hd);
        for (auto& v : k_bf) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.25));
        DeviceArray<uint16_t> iq_dev(iq_bf), k_dev(k_bf);
        DeviceArray<float> iw_dev(iw), scores_ws(max_comp);
        DeviceArray<uint8_t> ik_dev(static_cast<std::size_t>(max_comp) * 80u);
        DeviceArray<int32_t> clen_dev(std::vector<int32_t>{0});
        DeviceArray<int32_t> pos_dev(std::vector<int32_t>{0});
        DeviceArray<int32_t> graph_out(topk), eager_out(topk);

        attn::sparse_indexer::PackKArgs pk{};
        pk.k_unrot_bf16 = k_dev.get();
        pk.count = max_comp;
        pk.dst_offset = 0;
        pk.compress_ratio = 2;
        pk.cache_out = ik_dev.get();
        pk.rope = attn::mla::RopeSpec{.theta = 160000.0f, .rotary_dim = 64};
        attn::sparse_indexer::pack_k_mxfp4(pk, ctx.stream.get());

        attn::sparse_indexer::SelectArgs sa{};
        sa.iq_bf16 = iq_dev.get();
        sa.iw_f32 = iw_dev.get();
        sa.ik_cache = ik_dev.get();
        sa.scratch_scores = scores_ws.get();
        sa.out_indices = graph_out.get();
        sa.tokens = 1;
        sa.pos_dev = pos_dev.get();
        sa.compress_len = 0;
        sa.max_compress_len = max_comp;
        sa.compress_len_dev = clen_dev.get();
        sa.compress_ratio = 2;
        sa.top_k = topk;
        sa.scratch_stride = max_comp;
        sa.mode = attn::sparse_indexer::IndexMode::level1;

        cuda::Graph g;
        g.capture(ctx.stream.get(), [&]() {
            attn::sparse_indexer::score_and_select(sa, ctx.stream.get());
        });
        g.instantiate(ctx.stream.get());

        for (int clen : {64, 512, 700, 1024}) {
            clen_dev.upload(std::vector<int32_t>{clen});
            pos_dev.upload(std::vector<int32_t>{clen * 2});
            g.launch(ctx.stream.get());

            attn::sparse_indexer::SelectArgs se = sa;
            se.pos_dev = nullptr;
            se.pos_base = clen * 2;
            se.compress_len_dev = nullptr;
            se.compress_len = clen;
            se.out_indices = eager_out.get();
            attn::sparse_indexer::score_and_select(se, ctx.stream.get());
            ctx.sync();
            SEPPIA_TEST_CHECK(graph_out.download() == eager_out.download());
        }
    }
}

void test_mla_dynamic_splits_over_16(GpuContext& ctx, bool fast) {
    VramScope vram;
    Rng rng(0x501175128ULL);
    {
        attn::mla::DualBranchArgs probe{};
        probe.batch = 8;
        probe.q_heads = 64;
        probe.head_dim = 512;
        probe.compress_ratio = 2;
        probe.pos_base = 131072 - 8;
        probe.compress_len = 131072 / 2;
        probe.compressed_cache = reinterpret_cast<const void*>(std::uintptr_t{1});
        probe.split_scratch = reinterpret_cast<void*>(std::uintptr_t{1});
        probe.split_scratch_bytes = attn::mla::dual_branch_decode_scratch_bytes(8, 64);
        probe.sms = 128;
        SEPPIA_TEST_CHECK(attn::mla::dual_branch_decode_pick_splits(probe) > 16);
    }

    {
        const int batch = fast ? 1 : 8;
        const int q_heads = fast ? 16 : 64;
        constexpr int k_head_dim = 512;
        constexpr int k_ring_slots = 136;
        constexpr int k_page_tokens = 64;
        constexpr int k_phys_pages = 16;
        constexpr int k_phys_rows = k_phys_pages * k_page_tokens;
        const int kv_len = fast ? 4096 : 131072;
        const int comp_rows = kv_len / 2;
        const int logical_pages = comp_rows / k_page_tokens;

        std::vector<int32_t> h_bt(static_cast<std::size_t>(logical_pages));
        for (int p = 0; p < logical_pages; ++p) h_bt[static_cast<std::size_t>(p)] = p % k_phys_pages;
        DeviceArray<int32_t> d_bt(h_bt);

        std::vector<uint16_t> q_bf(static_cast<std::size_t>(batch) * q_heads * k_head_dim);
        for (auto& v : q_bf) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.2));
        std::vector<uint16_t> win_bf(static_cast<std::size_t>(k_ring_slots) * k_head_dim);
        for (auto& v : win_bf) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.25));
        std::vector<uint16_t> comp_bf(static_cast<std::size_t>(k_phys_rows) * k_head_dim);
        for (auto& v : comp_bf) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.25));

        DeviceArray<uint16_t> d_q(q_bf), d_win_in(win_bf), d_comp_in(comp_bf);
        DeviceArray<uint8_t> d_win_fp8(static_cast<std::size_t>(k_ring_slots) *
                                       attn::mla::k_window_row_fp8_bytes);
        DeviceArray<uint8_t> d_comp_fp4(static_cast<std::size_t>(k_phys_rows) *
                                        attn::mla::k_compressed_row_fp4_bytes);
        attn::mla::pack_window_fp8(d_win_in.get(), k_ring_slots, 0, k_ring_slots, d_win_fp8.get(),
                                   ctx.stream.get());
        attn::mla::pack_compressed_fp4(d_comp_in.get(), k_phys_rows, 0, d_comp_fp4.get(), nullptr, 0,
                                       ctx.stream.get());

        const std::size_t sb = attn::mla::dual_branch_decode_scratch_bytes(batch, q_heads);
        DeviceArray<uint8_t> d_sb(sb);
        DeviceArray<uint16_t> out_ref(static_cast<std::size_t>(batch) * q_heads * k_head_dim);
        DeviceArray<uint16_t> out_split(out_ref.count());

        attn::mla::DualBranchArgs da{};
        da.q_bf16 = d_q.get();
        da.window_cache = d_win_fp8.get();
        da.compressed_cache = d_comp_fp4.get();
        da.block_table = d_bt.get();
        da.batch = batch;
        da.q_heads = q_heads;
        da.head_dim = k_head_dim;
        da.rope_dim = 64;
        da.window_size = 128;
        da.ring_slots = k_ring_slots;
        da.page_tokens = k_page_tokens;
        da.compress_ratio = 2;
        da.pos_base = kv_len - batch;
        da.compress_len = comp_rows;
        da.rope = attn::mla::RopeSpec{.theta = 160000.0f, .rotary_dim = 64};
        da.kv_format = attn::mla::LatentKvFormat::fp8_fp4;
        da.precision = attn::mla::PrecisionMode::fp16_tc;
        da.sms = std::max(ctx.facts.sms, 128);

        da.out_bf16 = out_ref.get();
        attn::mla::dual_branch_decode(da, ctx.stream.get());

        da.out_bf16 = out_split.get();
        da.split_scratch = d_sb.get();
        da.split_scratch_bytes = sb;
        const int picked = attn::mla::dual_branch_decode_pick_splits(da);
        SEPPIA_TEST_CHECK(picked > 16);
        attn::mla::dual_branch_decode(da, ctx.stream.get());
        ctx.sync();

        const auto href = bf16_download(out_ref);
        const auto hsp = bf16_download(out_split);
        const double rl2 = rel_l2(hsp, to_f64(href));
        std::printf("PASS mla_dynamic_splits batch=%d kv_len=%d splits=%d rel_l2=%.5f\n", batch,
                    kv_len, picked, rl2);
        SEPPIA_TEST_CHECK(rl2 < 2e-3);
    }
    vram.check_clean("mla_dynamic_splits_over_16");
}

void test_mla_batch_invariant_splits_and_bit_identity(GpuContext& ctx, bool fast) {
    VramScope vram;
    {
        for (int sms : {82, 128, 170, 188}) {
            int ref_splits = 0;
            for (int batch : {1, 2, 3, 4, 8}) {
                attn::mla::DualBranchArgs probe{};
                probe.batch = batch;
                probe.q_heads = 64;
                probe.head_dim = 512;
                probe.pos_dev = reinterpret_cast<const int32_t*>(std::uintptr_t{4});
                probe.compress_len_dev = reinterpret_cast<const int32_t*>(std::uintptr_t{4});
                probe.compressed_cache = reinterpret_cast<const void*>(std::uintptr_t{1});
                probe.split_scratch = reinterpret_cast<void*>(std::uintptr_t{1});
                probe.split_scratch_bytes = attn::mla::dual_branch_decode_scratch_bytes(batch, 64);
                probe.sms = sms;
                const int sp = attn::mla::dual_branch_decode_pick_splits(probe);
                SEPPIA_TEST_CHECK(sp > 16);
                if (ref_splits == 0) {
                    ref_splits = sp;
                } else {
                    SEPPIA_TEST_EQ(sp, ref_splits);
                }
            }
        }

        struct CaseSpec {
            int pos;
            int compress_ratio;
            int comp_rows;
        };
        const CaseSpec cases[] = {
            {97, 2, 64},
            {140, 1, 144},
        };
        const int q_heads = fast ? 16 : 64;
        constexpr int k_head_dim = 512;
        constexpr int k_window_size = 128;
        constexpr int k_ring_slots = 136;
        constexpr int k_page_tokens = 64;
        constexpr int k_slots = 4;
        constexpr int k_pages_per_slot = 4;
        const std::size_t win_slot_bytes =
            static_cast<std::size_t>(k_ring_slots) * attn::mla::k_window_row_fp8_bytes;
        const std::size_t comp_slot_bytes =
            static_cast<std::size_t>(k_pages_per_slot * k_page_tokens) *
            attn::mla::k_compressed_row_fp4_bytes;

        Rng rng(0x5A17C0DEULL);
        std::vector<uint16_t> q_batch(static_cast<std::size_t>(k_slots) * q_heads * k_head_dim);
        for (auto& v : q_batch) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.25));
        std::vector<uint16_t> win_in(static_cast<std::size_t>(k_slots * k_ring_slots) * k_head_dim);
        for (auto& v : win_in) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.25));
        std::vector<uint16_t> comp_in(
            static_cast<std::size_t>(k_slots * k_pages_per_slot * k_page_tokens) * k_head_dim);
        for (auto& v : comp_in) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.25));
        std::vector<float> sink(static_cast<std::size_t>(q_heads), 0.1f);

        DeviceArray<uint16_t> d_q(q_batch);
        DeviceArray<uint16_t> d_win_in(win_in);
        DeviceArray<uint16_t> d_comp_in(comp_in);
        DeviceArray<float> d_sink(sink);
        DeviceArray<uint8_t> d_win_fp8(static_cast<std::size_t>(k_slots) * win_slot_bytes);
        DeviceArray<uint8_t> d_comp_fp4(static_cast<std::size_t>(k_slots) * comp_slot_bytes);

        std::vector<int32_t> h_bt(static_cast<std::size_t>(k_slots * k_pages_per_slot), 0);
        for (int s = 0; s < k_slots; ++s) {
            attn::mla::pack_window_fp8(
                d_win_in.get() + static_cast<std::size_t>(s * k_ring_slots) * k_head_dim,
                k_ring_slots, 0, k_ring_slots,
                d_win_fp8.get() + static_cast<std::size_t>(s) * win_slot_bytes, ctx.stream.get());
            attn::mla::pack_compressed_fp4(
                d_comp_in.get() +
                    static_cast<std::size_t>(s * k_pages_per_slot * k_page_tokens) * k_head_dim,
                k_pages_per_slot * k_page_tokens, 0,
                d_comp_fp4.get() + static_cast<std::size_t>(s) * comp_slot_bytes, nullptr, 0,
                ctx.stream.get());
            for (int p = 0; p < k_pages_per_slot; ++p) {
                h_bt[static_cast<std::size_t>(s * k_pages_per_slot + p)] = s * k_pages_per_slot + p;
            }
        }
        DeviceArray<int32_t> d_bt(h_bt);
        const std::vector<int32_t> h_sids{0, 1, 2, 3};
        DeviceArray<int32_t> d_sids(h_sids);

        const std::size_t sb1 = attn::mla::dual_branch_decode_scratch_bytes(1, q_heads);
        const std::size_t sb4 = attn::mla::dual_branch_decode_scratch_bytes(k_slots, q_heads);
        DeviceArray<uint8_t> d_sb1(sb1);
        DeviceArray<uint8_t> d_sb4(sb4);
        DeviceArray<uint16_t> d_out1(static_cast<std::size_t>(q_heads) * k_head_dim);
        DeviceArray<uint16_t> d_out4(static_cast<std::size_t>(k_slots) * q_heads * k_head_dim);

        for (const CaseSpec& cs : cases) {
            const std::vector<int32_t> h_pos{cs.pos, cs.pos - 11, cs.pos - 5, cs.pos - 2};
            const std::vector<int32_t> h_clen{cs.comp_rows, cs.comp_rows - 4, cs.comp_rows - 2,
                                              cs.comp_rows - 1};
            DeviceArray<int32_t> d_pos(h_pos);
            DeviceArray<int32_t> d_clen(h_clen);

            attn::mla::DualBranchArgs a1{};
            a1.q_bf16 = d_q.get();
            a1.window_cache = d_win_fp8.get();
            a1.compressed_cache = d_comp_fp4.get();
            a1.block_table = d_bt.get();
            a1.attn_sink = d_sink.get();
            a1.out_bf16 = d_out1.get();
            a1.batch = 1;
            a1.q_heads = q_heads;
            a1.head_dim = k_head_dim;
            a1.rope_dim = 64;
            a1.window_size = k_window_size;
            a1.ring_slots = k_ring_slots;
            a1.page_tokens = k_page_tokens;
            a1.compress_ratio = cs.compress_ratio;
            a1.pos_base = cs.pos;
            a1.pos_dev = d_pos.get();
            a1.compress_len = cs.comp_rows;
            a1.compress_len_dev = d_clen.get();
            a1.batch_slot_ids = d_sids.get();
            a1.window_slot_stride_bytes = win_slot_bytes;
            a1.compressed_slot_stride_bytes = 0;
            a1.block_table_stride = k_pages_per_slot;
            a1.rope = attn::mla::RopeSpec{.theta = 160000.0f, .rotary_dim = 64};
            a1.kv_format = attn::mla::LatentKvFormat::fp8_fp4;
            a1.precision = attn::mla::PrecisionMode::fp16_tc;
            a1.split_scratch = d_sb1.get();
            a1.split_scratch_bytes = sb1;
            a1.sms = ctx.facts.sms;

            attn::mla::DualBranchArgs a4 = a1;
            a4.out_bf16 = d_out4.get();
            a4.batch = k_slots;
            a4.split_scratch = d_sb4.get();
            a4.split_scratch_bytes = sb4;

            const int sp1 = attn::mla::dual_branch_decode_pick_splits(a1);
            const int sp4 = attn::mla::dual_branch_decode_pick_splits(a4);
            SEPPIA_TEST_EQ(sp1, sp4);
            SEPPIA_TEST_CHECK(sp1 > 1);

            attn::mla::dual_branch_decode(a1, ctx.stream.get());
            attn::mla::dual_branch_decode(a4, ctx.stream.get());
            ctx.sync();

            const auto h1 = d_out1.download();
            const auto h4 = d_out4.download();
            SEPPIA_TEST_EQ(h1.size(), static_cast<std::size_t>(q_heads * k_head_dim));
            for (std::size_t i = 0; i < h1.size(); ++i) {
                SEPPIA_TEST_EQ(h4[i], h1[i]);
            }
            std::printf("PASS mla_batch_bit_identity pos=%d cr=%d splits=%d\n", cs.pos,
                        cs.compress_ratio, sp1);
        }
    }
    vram.check_clean("mla_batch_invariant_splits_and_bit_identity");
}

}  // namespace

int main(int argc, char** argv) {
    bool fast = seppia::env::flag("SEPPIA_SANITIZER_FAST").value_or(false);
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") fast = true;
    }
    if (!require_gpu()) return seppia::test::k_skip_code;
    GpuContext ctx;
    test_pack_oracles(ctx);
    test_interleaved_rope_and_indexer_pitfall(ctx);
    test_dual_branch_and_grouped_proj(ctx, fast);
    test_sparse_indexer_edges_and_graphs(ctx, fast);
    test_dual_branch_prefill_parity_and_scored_compress(ctx, fast);
    test_nonfinite_inputs_and_scales(ctx);
    VramScope vram;
    test_mla_dynamic_splits_over_16(ctx, fast);
    test_mla_batch_invariant_splits_and_bit_identity(ctx, fast);
    test_mla_wave_r6a_graph_and_splitk(ctx, fast);
    vram.check_clean("kernels_mla_dual_branch");
    std::printf("[PASS] kernels_mla_dual_branch\n");
    return 0;
}
