#include "l0_harness.h"

#include "core/l2_window.h"
#include "kernels/attn/attn.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/attn/mla.h"
#include "kernels/attn/sparse_indexer.h"
#include "kernels/dense/dense.h"
#include "kernels/gdn/gdn.h"
#include "kernels/moe/spill_ring.h"
#include "kernels/norm/norm.h"
#include "kernels/rope/rope.h"
#include "models/nemochonk/kernels.h"
#include "models/qwen4/kernels.h"
#include "seppia/weights.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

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

void test_rope_yarn_and_pos_stride(const GpuContext& ctx) {
    Rng rng(0xB1B20001ULL);
    constexpr int k_heads = 2;
    constexpr int k_head_dim = 128;
    constexpr int k_rot_dim = 64;
    constexpr int k_half = k_rot_dim / 2;

    std::vector<uint16_t> h_base(static_cast<std::size_t>(k_heads) * k_head_dim);
    for (uint16_t& v : h_base) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.7));

    const std::int64_t positions[] = {0, 32767, 32768, 65536, 131072, 262144, 524288, 1048576};
    const float thetas[] = {10000.0f, 1000000.0f, 10000000.0f};
    for (float theta : thetas) {
        for (std::int64_t pos : positions) {
            for (bool interleaved : {false, true}) {
                DeviceArray<uint16_t> d_q(h_base);
                rope::Args args{};
                args.q = reinterpret_cast<__nv_bfloat16*>(d_q.get());
                args.tokens = 1;
                args.q_heads = k_heads;
                args.q_row_stride = k_heads * k_head_dim;
                args.pos_offset = pos;
                args.params.theta = theta;
                args.params.head_dim = k_head_dim;
                args.params.rotary_dim = k_rot_dim;
                args.params.scale = 4.0f;
                args.params.orig_max_pos = 32768;
                args.params.yarn_beta_fast = 32.0f;
                args.params.yarn_beta_slow = 1.0f;
                args.params.yarn_attn_scale = 1.15f;
                if (interleaved) {
                    rope::apply_interleaved(args, ctx.stream.get());
                } else {
                    rope::apply_neox(args, ctx.stream.get());
                }
                ctx.sync();
                const auto fwd = d_q.download();

                constexpr double k_two_pi = 6.283185307179586476925286766559;
                const double log_theta = std::log(static_cast<double>(theta));
                auto corr_dim = [&](double n_rot) {
                    return (static_cast<double>(k_rot_dim) *
                            std::log(32768.0 / (n_rot * k_two_pi))) /
                           (2.0 * log_theta);
                };
                const double lo = std::max(0.0, std::floor(corr_dim(32.0)));
                const double hi = std::min(static_cast<double>(k_half - 1), std::ceil(corr_dim(1.0)));
                const double span = (hi > lo) ? (hi - lo) : 1e-3;
                const double inv_scale = 0.25;
                double worst = 0.0;
                for (int h = 0; h < k_heads; ++h) {
                    const std::size_t off = static_cast<std::size_t>(h) * k_head_dim;
                    for (int p = 0; p < k_half; ++p) {
                        const double base_inv = std::pow(
                            static_cast<double>(theta),
                            -static_cast<double>(2 * p) / static_cast<double>(k_rot_dim));
                        const double ramp =
                            1.0 - std::clamp((static_cast<double>(p) - lo) / span, 0.0, 1.0);
                        const double inv_freq = base_inv * (ramp * (1.0 - inv_scale) + inv_scale);
                        const double ang = static_cast<double>(pos) * inv_freq;
                        const double ce = std::cos(ang) * 1.15;
                        const double se = std::sin(ang) * 1.15;
                        const std::size_t i0 = interleaved ? (off + 2u * p) : (off + p);
                        const std::size_t i1 = interleaved ? (off + 2u * p + 1u) : (off + p + k_half);
                        const double x0 = bf16_to_f32(h_base[i0]);
                        const double x1 = bf16_to_f32(h_base[i1]);
                        const double g0 = bf16_to_f32(fwd[i0]);
                        const double g1 = bf16_to_f32(fwd[i1]);
                        SEPPIA_TEST_CHECK(std::isfinite(g0) && std::isfinite(g1));
                        worst = std::max(worst, std::fabs(g0 - (x0 * ce - x1 * se)));
                        worst = std::max(worst, std::fabs(g1 - (x0 * se + x1 * ce)));
                    }
                }
                SEPPIA_TEST_CHECK(worst < 0.02);

                args.inverse = true;
                if (interleaved) {
                    rope::apply_interleaved(args, ctx.stream.get());
                } else {
                    rope::apply_neox(args, ctx.stream.get());
                }
                ctx.sync();
                const auto back = d_q.download();
                double rt_worst = 0.0;
                for (std::size_t i = 0; i < back.size(); ++i) {
                    rt_worst = std::max(
                        rt_worst,
                        static_cast<double>(std::fabs(bf16_to_f32(back[i]) - bf16_to_f32(h_base[i]))));
                }
                SEPPIA_TEST_CHECK(rt_worst < 0.04);
            }
        }
    }

    constexpr int k_toks = 4;
    std::vector<uint16_t> h_multi(static_cast<std::size_t>(k_toks) * k_head_dim);
    for (int t = 0; t < k_toks; ++t) {
        std::copy_n(h_base.begin(), k_head_dim, h_multi.begin() + static_cast<std::size_t>(t) * k_head_dim);
    }
    const std::vector<std::int64_t> h_pos_strided = {100, 999999, 262144, 888888, 524288, 777777, 131072, 666666};
    const std::vector<std::int64_t> h_pos_dense = {100, 262144, 524288, 131072};
    DeviceArray<uint16_t> d_strided(h_multi);
    DeviceArray<uint16_t> d_dense(h_multi);
    DeviceArray<std::int64_t> d_ps(h_pos_strided);
    DeviceArray<std::int64_t> d_pd(h_pos_dense);
    rope::Args a_s{};
    a_s.q = reinterpret_cast<__nv_bfloat16*>(d_strided.get());
    a_s.tokens = k_toks;
    a_s.q_heads = 1;
    a_s.q_row_stride = k_head_dim;
    a_s.positions = d_ps.get();
    a_s.pos_stride = 2;
    a_s.params.theta = 1000000.0f;
    a_s.params.head_dim = k_head_dim;
    a_s.params.rotary_dim = k_rot_dim;
    rope::Args a_d = a_s;
    a_d.q = reinterpret_cast<__nv_bfloat16*>(d_dense.get());
    a_d.positions = d_pd.get();
    a_d.pos_stride = 1;
    rope::apply_neox(a_s, ctx.stream.get());
    rope::apply_neox(a_d, ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_CHECK(d_strided.download() == d_dense.download());

    const std::vector<std::int64_t> h_pos_step = {262144, 262146, 262148, 262150};
    DeviceArray<uint16_t> d_null_s(h_multi);
    DeviceArray<uint16_t> d_ref_s(h_multi);
    DeviceArray<std::int64_t> d_pstep(h_pos_step);
    rope::Args a_ns = a_s;
    a_ns.q = reinterpret_cast<__nv_bfloat16*>(d_null_s.get());
    a_ns.positions = nullptr;
    a_ns.pos_offset = 262144;
    a_ns.pos_stride = 2;
    rope::Args a_rs = a_s;
    a_rs.q = reinterpret_cast<__nv_bfloat16*>(d_ref_s.get());
    a_rs.positions = d_pstep.get();
    a_rs.pos_stride = 1;
    rope::apply_interleaved(a_ns, ctx.stream.get());
    rope::apply_interleaved(a_rs, ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_CHECK(d_null_s.download() == d_ref_s.download());

    DeviceArray<uint16_t> d_null_s0(h_multi);
    DeviceArray<uint16_t> d_null_s1(h_multi);
    rope::Args a_s0 = a_ns;
    a_s0.q = reinterpret_cast<__nv_bfloat16*>(d_null_s0.get());
    a_s0.pos_stride = 0;
    rope::Args a_s1 = a_ns;
    a_s1.q = reinterpret_cast<__nv_bfloat16*>(d_null_s1.get());
    a_s1.pos_stride = 1;
    rope::apply_neox(a_s0, ctx.stream.get());
    rope::apply_neox(a_s1, ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_CHECK(d_null_s0.download() == d_null_s1.download());

    constexpr int k_cr = 4;
    constexpr int k_qsa_hd = 128;
    constexpr int k_qsa_rot = 64;
    constexpr float k_qsa_theta = 10000000.0f;
    std::vector<uint16_t> k_raw_h(static_cast<std::size_t>(k_cr) * k_qsa_hd);
    for (int d = 0; d < k_qsa_hd; ++d) {
        const uint16_t val = f32_to_bf16(static_cast<float>(rng.normal() * 0.5));
        for (int t = 0; t < k_cr; ++t) {
            k_raw_h[static_cast<std::size_t>(t) * k_qsa_hd + d] = val;
        }
    }
    std::vector<float> ones_w(k_qsa_hd, 1.0f);
    DeviceArray<uint16_t> d_kraw(k_raw_h);
    DeviceArray<float> d_nw(ones_w);
    DeviceArray<float> d_tail(static_cast<std::size_t>(k_cr) * k_qsa_hd);
    DeviceArray<uint8_t> d_pool(static_cast<std::size_t>(16 / k_cr) * k_qsa_hd);
    DeviceArray<uint16_t> d_qout(k_qsa_hd);
    for (int64_t pos : {int64_t{262144}, int64_t{524288}}) {
        const int max_pages = static_cast<int>((pos / 16) + 2);
        std::vector<int32_t> bt(static_cast<std::size_t>(max_pages), 0);
        DeviceArray<int32_t> d_bt(bt);
        d_pool.zero(ctx.stream.get());
        attn::QsaIndexAppend qa{};
        qa.k_raw = d_kraw.get();
        qa.k_norm_weight = d_nw.get();
        qa.norm_eps = 1e-6f;
        qa.rotary_dim = k_qsa_rot;
        qa.rope_theta = k_qsa_theta;
        qa.head_dim = k_qsa_hd;
        qa.compress_ratio = k_cr;
        qa.tokens = k_cr;
        qa.pos0 = pos;
        qa.k_raw_tail = d_tail.get();
        qa.k_pool_fp8 = d_pool.get();
        qa.save_tail = false;
        qa.block_table = d_bt.get();
        qa.max_pages = max_pages;
        attn::qsa_index_append(qa, ctx.stream.get());

        models::qwen4::kernels_q4::qsa_idx_prep_bf16(
            reinterpret_cast<const __nv_bfloat16*>(d_kraw.get()), k_qsa_hd, d_nw.get(),
            reinterpret_cast<__nv_bfloat16*>(d_qout.get()), nullptr, 1, 1, 0, k_qsa_hd, k_qsa_rot,
            1e-6f, k_qsa_theta, pos, nullptr, true, false, ctx.stream.get());
        ctx.sync();

        const auto pool_h = d_pool.download();
        const auto q_h = d_qout.download();
        const int slot = static_cast<int>((pos / k_cr) % (16 / k_cr));
        double dot = 0.0, nq = 0.0, nk = 0.0;
        for (int d = 0; d < k_qsa_hd; ++d) {
            const double qv = bf16_to_f32(q_h[static_cast<std::size_t>(d)]);
            const double kv =
                fp8_e4m3_to_f32(pool_h[static_cast<std::size_t>(slot) * k_qsa_hd + d]);
            dot += qv * kv;
            nq += qv * qv;
            nk += kv * kv;
        }
        const double cos_sim = dot / std::sqrt(std::max(nq * nk, 1e-30));
        SEPPIA_TEST_CHECK(cos_sim > 0.99);
    }
    std::printf("PASS stress_rope_yarn_pos_stride_qsa\n");
}

void test_mla_outlier_and_inverse_yarn(const GpuContext& ctx) {
    Rng rng(0xB1B3B802ULL);
    constexpr int k_heads = 16;
    constexpr int k_dim = attn::mla::k_latent_dim;
    constexpr int k_rope_dim = 64;
    constexpr int k_ring = 16;
    constexpr int k_pos = 7;

    std::vector<uint16_t> h_q(static_cast<std::size_t>(k_heads) * k_dim);
    std::vector<uint16_t> h_lat(static_cast<std::size_t>(k_pos + 1) * k_dim);
    for (uint16_t& v : h_q) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.25));
    for (uint16_t& v : h_lat) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.25));

    auto run_mla = [&](float yarn_attn_scale) {
        DeviceArray<uint16_t> d_q(h_q);
        DeviceArray<uint16_t> d_lat(h_lat);
        rope::Args ra{};
        ra.q = reinterpret_cast<__nv_bfloat16*>(d_q.get());
        ra.k = nullptr;
        ra.tokens = 1;
        ra.q_heads = k_heads;
        ra.kv_heads = 0;
        ra.q_row_stride = k_heads * k_dim;
        ra.rope_offset = k_dim - k_rope_dim;
        ra.pos_offset = k_pos;
        ra.params.theta = 160000.0f;
        ra.params.head_dim = k_dim;
        ra.params.rotary_dim = k_rope_dim;
        ra.params.scale = 16.0f;
        ra.params.orig_max_pos = 65536;
        ra.params.yarn_attn_scale = yarn_attn_scale;
        rope::apply_interleaved(ra, ctx.stream.get());

        rope::Args ka = ra;
        ka.q = reinterpret_cast<__nv_bfloat16*>(d_lat.get());
        ka.k = nullptr;
        ka.tokens = k_pos + 1;
        ka.q_heads = 1;
        ka.q_row_stride = k_dim;
        ka.pos_offset = 0;
        rope::apply_interleaved(ka, ctx.stream.get());

        DeviceArray<uint8_t> d_win(static_cast<std::size_t>(k_ring) * attn::mla::k_latent_row_fp16_bytes);
        attn::mla::pack_window_fp16(d_lat.get(), k_pos + 1, 0, k_ring, d_win.get(), ctx.stream.get());

        DeviceArray<uint16_t> d_out(static_cast<std::size_t>(k_heads) * k_dim);
        attn::mla::DualBranchArgs da{};
        da.q_bf16 = d_q.get();
        da.window_cache = d_win.get();
        da.out_bf16 = d_out.get();
        da.batch = 1;
        da.q_heads = k_heads;
        da.head_dim = k_dim;
        da.rope_dim = k_rope_dim;
        da.window_size = 128;
        da.ring_slots = k_ring;
        da.pos_base = k_pos;
        da.apply_inverse_rope = true;
        da.kv_format = attn::mla::LatentKvFormat::fp16;
        da.precision = attn::mla::PrecisionMode::fp16_split;
        da.rope.theta = 160000.0f;
        da.rope.rotary_dim = k_rope_dim;
        da.rope.scale = 16.0f;
        da.rope.orig_max_pos = 65536;
        da.rope.yarn_attn_scale = yarn_attn_scale;
        attn::mla::dual_branch_decode(da, ctx.stream.get());
        ctx.sync();
        return d_out.download();
    };

    const auto out_1 = run_mla(1.0f);
    const auto out_scaled = run_mla(1.35f);
    double rope_norm_1 = 0.0;
    double rope_norm_s = 0.0;
    for (int h = 0; h < k_heads; ++h) {
        for (int d = k_dim - k_rope_dim; d < k_dim; ++d) {
            const double v1 = bf16_to_f32(out_1[static_cast<std::size_t>(h) * k_dim + d]);
            const double vs = bf16_to_f32(out_scaled[static_cast<std::size_t>(h) * k_dim + d]);
            rope_norm_1 += v1 * v1;
            rope_norm_s += vs * vs;
        }
    }
    const double ratio = std::sqrt(rope_norm_s / std::max(rope_norm_1, 1e-12));
    SEPPIA_TEST_CHECK(ratio > 0.7 && ratio < 1.35);

    std::vector<uint16_t> h_big(static_cast<std::size_t>(k_heads) * k_dim, f32_to_bf16(80000.0f));
    std::vector<uint16_t> h_big_lat(static_cast<std::size_t>(4) * k_dim, f32_to_bf16(80000.0f));
    DeviceArray<uint16_t> d_big_q(h_big);
    DeviceArray<uint16_t> d_big_lat(h_big_lat);
    DeviceArray<uint8_t> d_big_win(static_cast<std::size_t>(k_ring) * attn::mla::k_latent_row_fp16_bytes);
    DeviceArray<uint8_t> d_big_comp(static_cast<std::size_t>(4) * attn::mla::k_latent_row_fp16_bytes);
    attn::mla::pack_window_fp16(d_big_lat.get(), 4, 0, k_ring, d_big_win.get(), ctx.stream.get());
    attn::mla::pack_compressed_fp16(d_big_lat.get(), 4, 0, d_big_comp.get(), nullptr, 64,
                                    ctx.stream.get());

    DeviceArray<uint16_t> d_idx_k_in(std::vector<uint16_t>(128, f32_to_bf16(80000.0f)));
    DeviceArray<uint8_t> d_idx_k_out(256);
    attn::sparse_indexer::PackKArgs pk{};
    pk.k_unrot_bf16 = d_idx_k_in.get();
    pk.count = 1;
    pk.dst_offset = 0;
    pk.compress_ratio = 2;
    pk.cache_out = d_idx_k_out.get();
    pk.kv_format = attn::mla::LatentKvFormat::fp16;
    attn::sparse_indexer::pack_k_mxfp4(pk, ctx.stream.get());

    for (auto prec : {attn::mla::PrecisionMode::fp16_tc, attn::mla::PrecisionMode::fp16_split}) {
        DeviceArray<uint16_t> d_out(static_cast<std::size_t>(k_heads) * k_dim);
        attn::mla::DualBranchArgs da{};
        da.q_bf16 = d_big_q.get();
        da.window_cache = d_big_win.get();
        da.out_bf16 = d_out.get();
        da.batch = 1;
        da.q_heads = k_heads;
        da.head_dim = k_dim;
        da.rope_dim = k_rope_dim;
        da.window_size = 128;
        da.ring_slots = k_ring;
        da.pos_base = 3;
        da.apply_inverse_rope = true;
        da.kv_format = attn::mla::LatentKvFormat::fp16;
        da.precision = prec;
        attn::mla::dual_branch_decode(da, ctx.stream.get());
        ctx.sync();
        for (uint16_t b : d_out.download()) {
            SEPPIA_TEST_CHECK(std::isfinite(bf16_to_f32(b)));
        }
    }

    {
        DeviceArray<uint16_t> d_out(static_cast<std::size_t>(k_heads) * k_dim);
        attn::mla::DualBranchArgs da{};
        da.q_bf16 = d_big_q.get();
        da.out_bf16 = d_out.get();
        da.batch = 1;
        da.q_heads = k_heads;
        da.head_dim = k_dim;
        da.rope_dim = k_rope_dim;
        da.window_size = 0;
        da.ring_slots = k_ring;
        da.pos_base = 0;
        da.compress_len = 0;
        da.apply_inverse_rope = false;
        attn::mla::dual_branch_decode(da, ctx.stream.get());
        ctx.sync();
        for (uint16_t b : d_out.download()) {
            SEPPIA_TEST_CHECK(std::isfinite(bf16_to_f32(b)));
        }
    }
    std::printf("PASS stress_mla_outlier_inverse_yarn_and_empty_kv\n");
}

void test_attn_prefill_all_masked_and_outlier(const GpuContext& ctx) {
    constexpr int k_toks = 4;
    constexpr int k_kv = 4;
    constexpr int k_hq = 24;
    constexpr int k_hkv = 8;
    constexpr int k_d = 128;
    constexpr int k_proj_ld = 8664;

    DeviceArray<uint16_t> d_q(std::vector<uint16_t>(static_cast<std::size_t>(k_toks) * k_hq * k_d,
                                                    f32_to_bf16(0.5f)));
    DeviceArray<uint16_t> d_k(std::vector<uint16_t>(static_cast<std::size_t>(k_kv) * k_hkv * k_d,
                                                    f32_to_bf16(0.5f)));
    DeviceArray<uint16_t> d_v(std::vector<uint16_t>(static_cast<std::size_t>(k_kv) * k_hkv * k_d,
                                                    f32_to_bf16(80000.0f)));
    DeviceArray<uint16_t> d_rel(static_cast<std::size_t>(k_toks) * k_hq * attn::k_rel_extent);
    DeviceArray<uint16_t> d_proj(static_cast<std::size_t>(k_toks) * k_proj_ld);
    DeviceArray<uint16_t> d_out(static_cast<std::size_t>(k_toks) * k_hq * k_d);
    DeviceArray<int> d_kpos(std::vector<int>(k_kv, 100000));
    DeviceArray<int> d_bounds(4);
    attn::key_tile_bounds(d_kpos.get(), k_kv, d_bounds.get(), ctx.stream.get());

    attn::Prefill pa{};
    pa.q = d_q.get();
    pa.k = d_k.get();
    pa.v = d_v.get();
    pa.format = kv::Format::bf16;
    pa.kpos = d_kpos.get();
    pa.bounds = d_bounds.get();
    pa.kv_len = k_kv;
    pa.tokens = k_toks;
    pa.pos0 = 0;
    pa.window = 0;
    pa.rel = d_rel.get();
    pa.proj = d_proj.get();
    pa.proj_ld = k_proj_ld;
    pa.out = d_out.get();
    attn::prefill(pa, ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();
    for (uint16_t b : d_out.download()) {
        const float f = bf16_to_f32(b);
        SEPPIA_TEST_CHECK(std::isfinite(f));
        SEPPIA_TEST_EQ(f, 0.0f);
    }

    DeviceArray<int> d_kpos_valid(std::vector<int>{0, 1, 2, 3});
    attn::key_tile_bounds(d_kpos_valid.get(), k_kv, d_bounds.get(), ctx.stream.get());
    pa.kpos = d_kpos_valid.get();
    attn::prefill(pa, ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();
    for (uint16_t b : d_out.download()) {
        SEPPIA_TEST_CHECK(std::isfinite(bf16_to_f32(b)));
    }
    std::printf("PASS stress_attn_prefill_all_masked_and_outlier\n");
}

void test_gdn_decay_underflow_and_fp16_snapshot(const GpuContext& ctx) {
    gdn::Shape shape{};
    shape.k_heads = 2;
    shape.v_heads = 4;
    shape.head_dim = 128;
    shape.conv_k = 4;
    shape.rms_eps = 1e-6f;
    constexpr int k_toks = 32;

    const std::size_t q_elems = static_cast<std::size_t>(k_toks) * shape.key_dim();
    const std::size_t v_elems = static_cast<std::size_t>(k_toks) * shape.value_dim();
    const std::size_t st_elems = shape.recurrent_state_elems();

    std::vector<uint16_t> h_q(q_elems, f32_to_bf16(1.0f));
    std::vector<uint16_t> h_k(q_elems, f32_to_bf16(0.0f));
    std::vector<uint16_t> h_v(v_elems, f32_to_bf16(0.0f));
    std::vector<float> h_g(static_cast<std::size_t>(k_toks) * shape.v_heads, 0.0f);
    std::vector<float> h_beta(static_cast<std::size_t>(k_toks) * shape.v_heads, 0.0f);
    std::vector<float> h_state_tiny(st_elems, 5e-30f);

    DeviceArray<uint16_t> d_q(h_q);
    DeviceArray<uint16_t> d_k(h_k);
    DeviceArray<uint16_t> d_v(h_v);
    DeviceArray<float> d_g(h_g);
    DeviceArray<float> d_beta(h_beta);
    DeviceArray<float> d_st_in(h_state_tiny);
    DeviceArray<float> d_st_out(st_elems);
    DeviceArray<float> d_out(v_elems);

    gdn::prefill(shape, reinterpret_cast<const __nv_bfloat16*>(d_q.get()),
                 reinterpret_cast<const __nv_bfloat16*>(d_k.get()),
                 reinterpret_cast<const __nv_bfloat16*>(d_v.get()), shape.key_dim(),
                 shape.key_dim(), shape.value_dim(), d_g.get(), d_beta.get(), d_st_in.get(),
                 d_st_out.get(), d_out.get(), k_toks, ctx.stream.get(), nullptr, 0);
    ctx.sync();
    const auto out_tiny = d_out.download();
    const double expected_qs = 1.0 * 128.0 * 5e-30 / 128.0;
    int nonzero = 0;
    for (float f : out_tiny) {
        SEPPIA_TEST_CHECK(std::isfinite(f));
        if (f > expected_qs * 0.25) ++nonzero;
    }
    SEPPIA_TEST_CHECK(nonzero == static_cast<int>(v_elems));

    DeviceArray<float> d_st_big(std::vector<float>(st_elems, 75000.0f));
    DeviceArray<float> d_st_big_out(st_elems);
    DeviceArray<__half> d_snap(st_elems);
    DeviceArray<uint16_t> d_a1(std::vector<uint16_t>(shape.v_heads, f32_to_bf16(-20.0f)));
    DeviceArray<uint16_t> d_b1(std::vector<uint16_t>(shape.v_heads, f32_to_bf16(0.0f)));
    DeviceArray<float> d_alog(std::vector<float>(shape.v_heads, 0.0f));
    DeviceArray<float> d_dtbias(std::vector<float>(shape.v_heads, -20.0f));
    DeviceArray<uint16_t> d_k1(std::vector<uint16_t>(static_cast<std::size_t>(shape.key_dim()),
                                                     f32_to_bf16(1.0f)));
    DeviceArray<uint16_t> d_v1(std::vector<uint16_t>(static_cast<std::size_t>(shape.value_dim()),
                                                     f32_to_bf16(10000.0f)));
    DeviceArray<float> d_out1(shape.value_dim());
    gdn::recurrent_step_fused_snap16(
        shape, reinterpret_cast<const __nv_bfloat16*>(d_k1.get()),
        reinterpret_cast<const __nv_bfloat16*>(d_k1.get()),
        reinterpret_cast<const __nv_bfloat16*>(d_v1.get()), shape.key_dim(), shape.key_dim(),
        shape.value_dim(), reinterpret_cast<const __nv_bfloat16*>(d_a1.get()),
        reinterpret_cast<const __nv_bfloat16*>(d_b1.get()), d_alog.get(), d_dtbias.get(), false,
        d_st_big.get(), d_st_big_out.get(), d_out1.get(), 1, ctx.stream.get(), d_snap.get(), 1, 1);
    ctx.sync();
    std::vector<uint16_t> snap_bits(st_elems);
    CUDA_CHECK(cudaMemcpy(snap_bits.data(), d_snap.get(), st_elems * sizeof(uint16_t),
                          cudaMemcpyDeviceToHost));
    for (uint16_t hbits : snap_bits) {
        const float f = f16_to_f32(hbits);
        SEPPIA_TEST_CHECK(std::isfinite(f));
        SEPPIA_TEST_CHECK(std::fabs(f) <= 65504.0f);
    }
    std::printf("PASS stress_gdn_decay_underflow_and_fp16_snapshot\n");
}

void test_quant_q8_exl3_scale_and_norm_bombs(const GpuContext& ctx) {
    constexpr int k_rows = 6;
    constexpr int k_cols = 256;
    const uint16_t test_vals[k_rows] = {
        0x0000u,
        0x0001u,
        f32_to_bf16(1e-37f),
        f32_to_bf16(1e-30f),
        f32_to_bf16(10000.0f),
        0x7F80u,
    };
    std::vector<uint16_t> h_x(static_cast<std::size_t>(k_rows) * k_cols, 0u);
    for (int r = 0; r < k_rows; ++r) {
        h_x[static_cast<std::size_t>(r) * k_cols] = test_vals[r];
    }
    DeviceArray<uint16_t> d_x(h_x);
    DeviceArray<int8_t> d_i8(static_cast<std::size_t>(k_rows) * k_cols);
    DeviceArray<float> d_d(static_cast<std::size_t>(k_rows) * (k_cols / 32));
    dense::quantize_act_q8_tc(d_x.get(), k_rows, k_cols, d_i8.get(), d_d.get(), ctx.stream.get());
    ctx.sync();
    for (float d : d_d.download()) SEPPIA_TEST_CHECK(std::isfinite(d));

    DeviceArray<uint16_t> d_z(std::vector<uint16_t>(static_cast<std::size_t>(k_rows) * 128,
                                                    f32_to_bf16(1.0f)));
    DeviceArray<float> d_nw(std::vector<float>(128, 1.0f));
    DeviceArray<uint16_t> d_gout(static_cast<std::size_t>(k_rows) * 128);
    DeviceArray<int32_t> d_q8_qs(static_cast<std::size_t>(k_rows) * 32);
    DeviceArray<float> d_q8_ds(static_cast<std::size_t>(k_rows) * 8);
    gdn::rms_norm_gated_sigmoid_q8(reinterpret_cast<const __nv_bfloat16*>(d_x.get()),
                                   reinterpret_cast<const __nv_bfloat16*>(d_z.get()), d_nw.get(),
                                   k_rows, 128, 1e-6f,
                                   reinterpret_cast<__nv_bfloat16*>(d_gout.get()), d_q8_qs.get(),
                                   d_q8_ds.get(), ctx.stream.get());
    ctx.sync();
    for (float ds : d_q8_ds.download()) SEPPIA_TEST_CHECK(std::isfinite(ds));

    {
        constexpr int k_er = 128;
        constexpr int k_ec = 128;
        constexpr int k_bits = 4;
        const std::size_t words = static_cast<std::size_t>(k_ec / 16) * (k_er / 16) * (8 * k_bits);
        DeviceArray<uint32_t> d_tr(std::vector<uint32_t>(words, 0x12345678u));
        DeviceArray<uint16_t> d_suh(std::vector<uint16_t>(k_ec, f32_to_f16(1.0f)));
        DeviceArray<uint16_t> d_svh(std::vector<uint16_t>(k_er, f32_to_f16(0.25f)));
        weights::Dense w{d_tr.get(), d_suh.get(), d_svh.get(), nullptr, k_er, k_ec, 128,
                         weights::DenseFormat::exl3, static_cast<uint8_t>(k_bits),
                         static_cast<uint8_t>(weights::Exl3Codebook::mcg), 0u};
        DeviceArray<uint16_t> d_ex(std::vector<uint16_t>(k_ec, f32_to_bf16(8000.0f)));
        DeviceArray<float> d_ey(k_er);
        const std::size_t ws_bytes = dense::exl3_gemv_scratch_bytes(1, w, ctx.facts.sms);
        DeviceArray<uint8_t> d_ws(std::max<std::size_t>(ws_bytes, 256));
        dense::exl3_gemv(d_ex.get(), 1, w, d_ey.get(), nullptr, d_ws.get(), d_ws.bytes(),
                         ctx.facts.sms, ctx.stream.get());
        ctx.sync();
        for (float y : d_ey.download()) SEPPIA_TEST_CHECK(std::isfinite(y));
    }

    {
        std::vector<uint8_t> mx_codes(128, 0x7Eu);
        std::vector<uint8_t> mx_sc = {0x00u, 0x01u, 0xFEu, 0xFFu};
        DeviceArray<uint8_t> d_c(mx_codes);
        DeviceArray<uint8_t> d_s(mx_sc);
        DeviceArray<uint16_t> d_dq(128);
        weights::Dense w{};
        w.data = d_c.get();
        w.scales = d_s.get();
        w.rows = 1;
        w.cols = 128;
        w.format = weights::DenseFormat::mxfp8;
        dense::dequant_rows(w, d_dq.get(), ctx.stream.get());
        ctx.sync();
        for (uint16_t b : d_dq.download()) SEPPIA_TEST_CHECK(std::isfinite(bf16_to_f32(b)));
    }
    {
        std::vector<uint8_t> nv_codes(48, 0x77u);
        std::vector<uint8_t> nv_sc = {0x00u, 0x7Eu, 0x7Fu, 0x80u, 0xFEu, 0xFFu};
        DeviceArray<uint8_t> d_c(nv_codes);
        DeviceArray<uint8_t> d_s(nv_sc);
        DeviceArray<uint16_t> d_dq(96);
        weights::Dense w{};
        w.data = d_c.get();
        w.scales = d_s.get();
        w.rows = 1;
        w.cols = 96;
        w.global_scale = 1.0f;
        w.format = weights::DenseFormat::nvfp4;
        dense::dequant_rows(w, d_dq.get(), ctx.stream.get());
        ctx.sync();
        const auto nv_got = d_dq.download();
        for (uint16_t b : nv_got) SEPPIA_TEST_CHECK(std::isfinite(bf16_to_f32(b)));
        SEPPIA_TEST_EQ(bf16_to_f32(nv_got[32]), 0.0f);
        SEPPIA_TEST_EQ(bf16_to_f32(nv_got[80]), 0.0f);
        SEPPIA_TEST_EQ(nv_got[16], nv_got[64]);
    }
    {
        std::vector<uint8_t> q8_raw(5 * 34, 0u);
        const uint16_t ds[5] = {0x0000u, 0x0001u, 0x7BFFu, 0x7C00u, 0x7E00u};
        for (int b = 0; b < 5; ++b) {
            std::memcpy(q8_raw.data() + static_cast<std::size_t>(b) * 34u, &ds[b], 2);
            std::memset(q8_raw.data() + static_cast<std::size_t>(b) * 34u + 2u, 1, 32);
        }
        DeviceArray<uint8_t> d_q8(q8_raw);
        DeviceArray<uint16_t> d_dq(160);
        weights::Dense w{};
        w.data = d_q8.get();
        w.rows = 1;
        w.cols = 160;
        w.format = weights::DenseFormat::q8_0;
        dense::dequant_rows(w, d_dq.get(), ctx.stream.get());
        ctx.sync();
        const auto q8_got = d_dq.download();
        for (uint16_t b : q8_got) SEPPIA_TEST_CHECK(std::isfinite(bf16_to_f32(b)));
        SEPPIA_TEST_EQ(bf16_to_f32(q8_got[96]), 0.0f);
        SEPPIA_TEST_EQ(bf16_to_f32(q8_got[128]), 0.0f);
    }

    {
        std::vector<uint16_t> h_zero(k_cols, 0u);
        std::vector<uint16_t> h_huge(k_cols, 0u);
        h_huge[0] = f32_to_bf16(1e20f);
        DeviceArray<uint16_t> d_zero(h_zero);
        DeviceArray<uint16_t> d_huge(h_huge);
        DeviceArray<float> d_w1(std::vector<float>(k_cols, 1.0f));
        DeviceArray<float> d_b0(std::vector<float>(k_cols, 0.0f));
        DeviceArray<uint16_t> d_out(k_cols);

        norm::rms_norm(reinterpret_cast<const __nv_bfloat16*>(d_zero.get()), d_w1.get(), 1, k_cols,
                       0.0f, reinterpret_cast<__nv_bfloat16*>(d_out.get()), ctx.stream.get());
        ctx.sync();
        for (uint16_t b : d_out.download()) {
            SEPPIA_TEST_EQ(bf16_to_f32(b), 0.0f);
        }

        norm::rms_norm(reinterpret_cast<const __nv_bfloat16*>(d_huge.get()), d_w1.get(), 1, k_cols,
                       1e-6f, reinterpret_cast<__nv_bfloat16*>(d_out.get()), ctx.stream.get());
        ctx.sync();
        const auto huge_got = d_out.download();
        SEPPIA_TEST_NEAR(bf16_to_f32(huge_got[0]), 16.0f, 0.25f);

        norm::layer_norm(reinterpret_cast<const __nv_bfloat16*>(d_huge.get()), d_w1.get(),
                         d_b0.get(), 1, k_cols, 1e-6f,
                         reinterpret_cast<__nv_bfloat16*>(d_out.get()), ctx.stream.get());
        ctx.sync();
        for (uint16_t b : d_out.download()) SEPPIA_TEST_CHECK(std::isfinite(bf16_to_f32(b)));

        DeviceArray<uint16_t> d_f16_in(std::vector<uint16_t>(k_cols, f32_to_f16(1.0f)));
        DeviceArray<float> d_w_big(std::vector<float>(k_cols, 100000.0f));
        DeviceArray<uint16_t> d_f16_out(k_cols);
        norm::rms_norm(reinterpret_cast<const __half*>(d_f16_in.get()), d_w_big.get(), 1, k_cols,
                       1e-6f, reinterpret_cast<__half*>(d_f16_out.get()), ctx.stream.get());
        ctx.sync();
        for (uint16_t hbits : d_f16_out.download()) {
            const float f = f16_to_f32(hbits);
            SEPPIA_TEST_CHECK(std::isfinite(f));
            SEPPIA_TEST_NEAR(f, 65504.0f, 1.0f);
        }
    }
    std::printf("PASS stress_quant_q8_exl3_scale_and_norm_bombs\n");
}

void test_gdp_wy_outlier(const GpuContext& ctx) {
    namespace nc = models::nemochonk::kernels_nc;
    nc::GdpShape shape{};
    shape.heads = 4;
    shape.qk_dim = 128;
    shape.v_dim = 64;
    shape.num_updates = 3;
    constexpr int k_toks = 16;

    std::vector<uint16_t> h_qkv(static_cast<std::size_t>(k_toks) * shape.channels(),
                                f32_to_bf16(0.25f));
    h_qkv[0] = f32_to_bf16(1e20f);
    h_qkv[static_cast<std::size_t>(shape.q_dim())] = f32_to_bf16(1e20f);
    DeviceArray<uint16_t> d_qkv(h_qkv);
    DeviceArray<uint16_t> d_a(std::vector<uint16_t>(
        static_cast<std::size_t>(k_toks) * shape.heads, f32_to_bf16(-1.0f)));
    DeviceArray<uint16_t> d_b(std::vector<uint16_t>(
        static_cast<std::size_t>(k_toks) * shape.heads * shape.num_updates, f32_to_bf16(0.0f)));
    DeviceArray<float> d_neg_exp_a(std::vector<float>(shape.heads, -1.0f));
    DeviceArray<float> d_dt_bias(std::vector<float>(shape.heads, 0.0f));
    const std::size_t state_elems =
        static_cast<std::size_t>(shape.heads) * shape.qk_dim * shape.v_dim;
    DeviceArray<float> d_state(std::vector<float>(state_elems, 0.0f));
    DeviceArray<uint16_t> d_out(static_cast<std::size_t>(k_toks) * shape.out_dim());
    const std::size_t scratch_bytes = nc::gdp_prefill_wy_scratch_bytes(k_toks, shape);
    DeviceArray<uint8_t> d_scratch(std::max<std::size_t>(scratch_bytes, 256));

    nc::gdp_prefill_wy(d_qkv.get(), d_a.get(), d_b.get(), d_neg_exp_a.get(), d_dt_bias.get(),
                       d_state.get(), d_out.get(), k_toks, shape, d_scratch.get(),
                       d_scratch.bytes(), ctx.stream.get());
    ctx.sync();
    for (uint16_t b : d_out.download()) SEPPIA_TEST_CHECK(std::isfinite(bf16_to_f32(b)));
    for (float f : d_state.download()) SEPPIA_TEST_CHECK(std::isfinite(f));
    std::printf("PASS stress_gdp_wy_outlier\n");
}

void test_c4a_sync_hash_l2_and_quant_table(const GpuContext& ctx) {
    {
        constexpr int k_rows = 1;
        constexpr int k_top_k = 2;
        constexpr int k_hidden = 64;
        constexpr int k_experts = 4;
        DeviceArray<int32_t> d_slot_table(std::vector<int32_t>{-1, -1, 0, 1});
        DeviceArray<int32_t> d_ids(std::vector<int32_t>{0, 1});
        DeviceArray<int32_t> d_remapped(k_rows * k_top_k);
        DeviceArray<float> d_wts(std::vector<float>{0.5f, 0.5f});
        DeviceArray<uint16_t> d_x(std::vector<uint16_t>(k_rows * k_hidden, f32_to_bf16(0.5f)));
        DeviceArray<uint32_t> d_seq(std::vector<uint32_t>{0u});
        DeviceArray<uint32_t> d_merge_state(std::vector<uint32_t>{0u, 0u});
        DeviceArray<float> d_out(std::vector<float>(k_rows * k_hidden, 0.0f));
        DeviceArray<int32_t> d_ids_host(k_rows * k_top_k);
        DeviceArray<float> d_x_host(k_rows * k_hidden);
        DeviceArray<float> d_out_host(std::vector<float>(k_rows * k_hidden, 0.0f));
        moe::MoeBell h_bell{};
        h_bell.abort = 1u;
        DeviceArray<moe::MoeBell> d_bell(std::vector<moe::MoeBell>{h_bell});

        moe::SpillRingArgs ra{};
        ra.layer = 0;
        ra.rows = k_rows;
        ra.top_k = k_top_k;
        ra.hidden = k_hidden;
        ra.experts = k_experts;
        ra.slot_table_dev = d_slot_table.get();
        ra.ids_dev = d_ids.get();
        ra.remapped_ids_dev = d_remapped.get();
        ra.x_bf16_dev = d_x.get();
        ra.seq_dev = d_seq.get();
        ra.bell_dev = d_bell.get();
        ra.ids_host_dev = d_ids_host.get();
        ra.x_host_dev = d_x_host.get();
        moe::launch_spill_ring(ra, ctx.stream.get());

        moe::SpillMergeArgs ma{};
        ma.rows = k_rows;
        ma.top_k = k_top_k;
        ma.hidden = k_hidden;
        ma.experts = k_experts;
        ma.slot_table_dev = d_slot_table.get();
        ma.ids_dev = d_ids.get();
        ma.wts_dev = d_wts.get();
        ma.seq_dev = d_seq.get();
        ma.merge_state_dev = d_merge_state.get();
        ma.bell_dev = d_bell.get();
        ma.out_host_dev = d_out_host.get();
        ma.out_f32_dev = d_out.get();
        moe::launch_spill_merge(ma, ctx.stream.get());
        ctx.sync();
        for (float f : d_out.download()) SEPPIA_TEST_CHECK(std::isfinite(f));
    }

    {
        attn::GqaShape shape{};
        shape.q_heads = 16;
        shape.kv_heads = 2;
        shape.head_dim = 256;
        constexpr int k_toks = 4;
        constexpr int k_kv = 32;
        constexpr int k_top_blocks = 16;
        DeviceArray<uint16_t> d_q(std::vector<uint16_t>(
            static_cast<std::size_t>(k_toks) * shape.q_heads * shape.head_dim, f32_to_bf16(0.25f)));
        DeviceArray<uint16_t> d_k(std::vector<uint16_t>(
            static_cast<std::size_t>(k_kv) * shape.kv_heads * shape.head_dim, f32_to_bf16(0.25f)));
        DeviceArray<uint16_t> d_v(std::vector<uint16_t>(
            static_cast<std::size_t>(k_kv) * shape.kv_heads * shape.head_dim, f32_to_bf16(0.5f)));
        std::vector<int32_t> h_sel(static_cast<std::size_t>(k_toks) * k_top_blocks, 0);
        for (int t = 0; t < k_toks; ++t) {
            for (int b = 0; b < k_top_blocks; ++b) {
                const int idx = t * k_top_blocks + b;
                if (b == 0) h_sel[idx] = 0x0FFFFFFF;
                else if (b == 1) h_sel[idx] = -1;
                else if (b == 2) h_sel[idx] = 0x7FFFFFFF;
                else h_sel[idx] = b % 4;
            }
        }
        DeviceArray<int32_t> d_sel(h_sel);
        DeviceArray<uint16_t> d_out(static_cast<std::size_t>(k_toks) * shape.q_heads *
                                    shape.head_dim);
        const std::size_t scratch_bytes =
            attn::gqa_prefill_scratch_bytes(kv::Format::bf16, k_kv, shape);
        DeviceArray<uint8_t> d_scratch(std::max<std::size_t>(scratch_bytes, 256));

        attn::GqaPrefill gp{};
        gp.q = d_q.get();
        gp.format = kv::Format::bf16;
        gp.k_cache = d_k.get();
        gp.v_cache = d_v.get();
        gp.tokens = k_toks;
        gp.pos0 = k_kv - k_toks;
        gp.kv_len = k_kv;
        gp.selected_blocks = d_sel.get();
        gp.top_blocks = k_top_blocks;
        gp.compress_ratio = 4;
        gp.scale = 1.0f / std::sqrt(static_cast<float>(shape.head_dim));
        gp.out = d_out.get();
        gp.shape = shape;
        gp.scratch = d_scratch.get();
        gp.scratch_bytes = d_scratch.bytes();
        attn::gqa_prefill(gp, ctx.stream.get());
        ctx.sync();
        for (uint16_t b : d_out.download()) SEPPIA_TEST_CHECK(std::isfinite(bf16_to_f32(b)));
    }

    {
        int dev = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        SEPPIA_TEST_EQ(l2::Persist::refcount(dev), 0);
        DeviceArray<uint8_t> d_state(4096);
        {
            l2::Persist persist;
            l2::PersistBudget budget{};
            budget.enabled = true;
            budget.l2_bytes = ctx.facts.l2_bytes;
            budget.persisting_l2_max_bytes = ctx.facts.persisting_l2_max_bytes;
            budget.access_policy_max_window_bytes = ctx.facts.access_policy_max_window_bytes;
            persist.configure(budget, d_state.get(), d_state.bytes(), d_state.bytes(),
                              ctx.stream.get());
            if (ctx.facts.persisting_l2_max_bytes > 0) {
                SEPPIA_TEST_CHECK(persist.active());
                SEPPIA_TEST_EQ(l2::Persist::refcount(dev), 1);
                persist.set_suspended(true, ctx.stream.get());
                persist.set_suspended(false, ctx.stream.get());
            }
            persist.reset();
            SEPPIA_TEST_CHECK(!persist.active());
            SEPPIA_TEST_EQ(l2::Persist::refcount(dev), 0);
        }
        SEPPIA_TEST_EQ(l2::Persist::refcount(dev), 0);
    }

    {
        SEPPIA_TEST_CHECK(weights::dense_has_cap(weights::DenseFormat::q8_0,
                                                 weights::QuantCap::draft_q4_pack));
        SEPPIA_TEST_CHECK(weights::expert_has_cap(weights::ExpertFormat::q8_0,
                                                  weights::QuantCap::wgemm_q8));
        SEPPIA_TEST_CHECK(weights::expert_has_cap(weights::ExpertFormat::mxfp4,
                                                  weights::QuantCap::block_scaled));
        SEPPIA_TEST_CHECK(weights::expert_has_cap(weights::ExpertFormat::iq4_xs,
                                                  weights::QuantCap::moe_s8tc));
        SEPPIA_TEST_CHECK(weights::expert_has_cap(weights::ExpertFormat::iq3_s,
                                                  weights::QuantCap::iq_dp4a));
        SEPPIA_TEST_EQ(weights::expert_spec(weights::ExpertFormat::q8_0).qk, 32);
    }
    std::printf("PASS stress_c4a_sync_hash_l2_and_quant_table\n");
}

}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") break;
    }
    if (!require_gpu()) return seppia::test::k_skip_code;
    GpuContext ctx;
    auto run_all = [&] {
        test_rope_yarn_and_pos_stride(ctx);
        test_mla_outlier_and_inverse_yarn(ctx);
        test_attn_prefill_all_masked_and_outlier(ctx);
        test_gdn_decay_underflow_and_fp16_snapshot(ctx);
        test_quant_q8_exl3_scale_and_norm_bombs(ctx);
        test_gdp_wy_outlier(ctx);
        test_c4a_sync_hash_l2_and_quant_table(ctx);
    };
    run_all();
    VramScope vram;
    run_all();
    vram.check_clean("kernels_numerical_stress");
    std::printf("[PASS] kernels_numerical_stress\n");
    return 0;
}
