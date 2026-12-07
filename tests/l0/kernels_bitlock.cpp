#include "l0_common.h"

#include "kernels/attn/attn.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/moe.h"
#include "nn/moe.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>
#include "models/inkling2/arch.h"

using namespace seppia;
using namespace seppia::test::l0;
namespace attn = seppia::kernels::attn;
namespace dense = seppia::kernels::dense;
namespace moe = seppia::kernels::moe;

namespace {

constexpr int k_h = seppia::models::inkling2::k_hidden;
constexpr int k_i = seppia::models::inkling2::k_inter;
constexpr int k_topk = seppia::models::inkling2::k_top_k;
constexpr int k_e_alloc = 24;

uint64_t hash_dense(const GpuContext& ctx, int m) {
    LockGen g(0x5EED0000ULL + static_cast<uint64_t>(m));
    Fnv64 fnv;

    const int max_r = attn::k_proj_cols_full;
    const auto bf_vals = g.vec_bf16(static_cast<std::size_t>(max_r) * k_h, 0.05f);
    std::vector<uint8_t> fp8_codes = g.bytes(static_cast<std::size_t>(max_r) * k_h);
    for (uint8_t& b : fp8_codes) {
        if ((b & 0x7Fu) == 0x7Fu) b ^= 1u;
    }
    const auto scales = g.vec(max_r, 2e-4f, 4e-4f);

    DeviceArray<uint16_t> w_bf16(to_bf16(bf_vals));
    DeviceArray<uint8_t> w_fp8(fp8_codes);
    DeviceArray<float> w_sc(scales);

    const auto xin_v = g.vec_bf16(static_cast<std::size_t>(3) * m * k_h, 1.5f);
    DeviceArray<uint16_t> dxin(to_bf16(xin_v));
    for (int f8 : {0, 1}) {
        for (int shape : {0, 1, 2}) {
            const bool full = (shape == 2);
            const std::vector<int> seg = proj_segments(full, shape == 0);
            const int rows = full ? 8664 : 8600;
            DeviceArray<int> dseg(seg);
            DeviceArray<float> out(static_cast<std::size_t>(m) * rows);
            weights::Dense wd{};
            wd.data = f8 ? static_cast<const void*>(w_fp8.get()) : static_cast<const void*>(w_bf16.get());
            wd.scales = f8 ? w_sc.get() : nullptr;
            wd.rows = rows;
            wd.cols = k_h;
            wd.format = f8 ? weights::DenseFormat::fp8 : weights::DenseFormat::bf16;
            dense::proj(dxin.get(), m, wd, dseg.get(), static_cast<int>(seg.size() / 3),
                        out.get(), ctx.facts, ctx.paths, ctx.stream.get());
            ctx.sync();
            fnv.add(out.download());
        }
    }

    for (int f8 : {0, 1}) {
        weights::Dense wh{};
        wh.data = f8 ? static_cast<const void*>(w_fp8.get()) : static_cast<const void*>(w_bf16.get());
        wh.scales = f8 ? w_sc.get() : nullptr;
        wh.rows = 5003;
        wh.cols = k_h;
        wh.format = f8 ? weights::DenseFormat::fp8 : weights::DenseFormat::bf16;
        DeviceArray<float> out(static_cast<std::size_t>(m) * wh.rows);
        dense::head(dxin.get(), m, wh, out.get(), ctx.facts, ctx.paths, ctx.stream.get());
        ctx.sync();
        fnv.add(out.download());
        if (m == 1) {
            DeviceArray<float> out1(wh.rows);
            dense::head_logits(dxin.get(), wh, out1.get(), ctx.stream.get());
            ctx.sync();
            fnv.add(out1.download());
        }
    }

    const std::size_t n = static_cast<std::size_t>(m) * k_h;
    std::vector<DeviceArray<float>> blocks;
    std::vector<uint64_t> ptrs;
    for (int i = 0; i < 3; ++i) {
        blocks.emplace_back(g.vec(n, 2.0f));
        const float* p = blocks.back().get();
        uint64_t u = 0;
        std::memcpy(&u, &p, sizeof(p));
        ptrs.push_back(u);
    }
    DeviceArray<uint64_t> table(ptrs);
    DeviceArray<float> base(g.vec(n, 1.5f)), write(g.vec(n, 1.0f)), q(g.vec(4 * k_h, 0.08f)),
        nw(g.vec(4 * k_h, 0.25f, 1.0f));
    DeviceArray<float> part_a(n), part_b(n), of_a(n), of_b(4 * n);
    DeviceArray<float> part_a2(n), part_b2(n), of_a2(n), of_b2(4 * n);
    dense::Mix ma{}, mb{};
    ma.blocks = reinterpret_cast<const float* const*>(table.get());
    ma.nblocks = 2;
    ma.base = base.get();
    ma.write = write.get();
    ma.partial_out = part_a.get();
    ma.queries = q.get();
    ma.queries_count = 1;
    ma.out_f32 = of_a.get();
    ma.m = m;
    mb.blocks = reinterpret_cast<const float* const*>(table.get() + 2);
    mb.nblocks = 1;
    mb.base = blocks[1].get();
    mb.write = write.get();
    mb.partial_out = part_b.get();
    mb.queries = q.get();
    mb.queries_count = 4;
    mb.out_f32 = of_b.get();
    mb.m = m;
    dense::mix_pair(ma, mb, ctx.paths, ctx.stream.get());
    ctx.sync();
    fnv.add(part_a.download());
    fnv.add(of_a.download());
    fnv.add(of_b.download());

    ma.partial_out = part_a2.get();
    ma.out_f32 = of_a2.get();
    mb.partial_out = part_b2.get();
    mb.out_f32 = of_b2.get();
    dense::mix(mb, ctx.paths, ctx.stream.get());
    dense::mix(ma, ctx.paths, ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_CHECK(part_a.download() == part_a2.download());
    SEPPIA_TEST_CHECK(of_a.download() == of_a2.download());
    SEPPIA_TEST_CHECK(of_b.download() == of_b2.download());

    const dense::WorkspaceBytes wb = dense::workspace_bytes(ctx.facts, ctx.paths, 8);
    DeviceArray<uint8_t> dsc(wb.scratch_bytes);
    DeviceArray<uint32_t> dct(wb.counter_bytes / sizeof(uint32_t));
    DeviceArray<uint16_t> rw(to_bf16(g.vec_bf16(static_cast<std::size_t>(seppia::models::inkling2::k_experts) * k_h, 0.04f)));
    DeviceArray<float> rb(g.vec(seppia::models::inkling2::k_experts, 0.2f)), rwts(static_cast<std::size_t>(m) * k_topk);
    DeviceArray<int32_t> ridx(static_cast<std::size_t>(m) * k_topk);
    dense::Router ra{};
    ra.x_bf16 = dxin.get();
    ra.m = m;
    ra.w_bf16 = rw.get();
    ra.bias = rb.get();
    ra.idx = ridx.get();
    ra.wts = rwts.get();
    ra.workspace = {dsc.get(), dsc.bytes(), dct.get(), dct.bytes()};
    dense::router(ra, ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();
    fnv.add(ridx.download());
    fnv.add(rwts.download());

    return fnv.h;
}

uint64_t hash_moe(const GpuContext& ctx, int m) {
    LockGen g(0xBEEF0000ULL + static_cast<uint64_t>(m));
    Fnv64 fnv;

    auto make_codes = [&](std::size_t n, bool nv) {
        auto c = g.bytes(n);
        if (!nv) {
            for (uint8_t& b : c) {
                if ((b & 0x7Fu) == 0x7Fu) b ^= 1u;
            }
        }
        return c;
    };
    auto make_scales = [&](std::size_t n, bool nv) {
        auto s = g.bytes(n);
        for (uint8_t& b : s) {
            b = nv ? static_cast<uint8_t>(0x48 + (b % 0x30)) : static_cast<uint8_t>(112 + (b % 6));
        }
        return s;
    };

    for (bool nv : {true, false}) {
        const std::size_t n13 = static_cast<std::size_t>(k_e_alloc) * 2 * k_i * k_h;
        const std::size_t n2 = static_cast<std::size_t>(k_e_alloc) * k_h * k_i;
        DeviceArray<uint8_t> c13(make_codes(n13 / (nv ? 2 : 1), nv)),
            s13(make_scales(n13 / (nv ? 16 : 32), nv)),
            c2(make_codes(n2 / (nv ? 2 : 1), nv)),
            s2(make_scales(n2 / (nv ? 16 : 32), nv));
        DeviceArray<float> f13(g.vec(seppia::models::inkling2::k_experts, 1e-4f, 3e-4f)),
            f2(g.vec(seppia::models::inkling2::k_experts, 1e-4f, 3e-4f));

        std::vector<int32_t> idx;
        for (int mi = 0; mi < m; ++mi) {
            for (int k = 0; k < k_topk; ++k) idx.push_back(static_cast<int32_t>((mi * 3 + k) % k_e_alloc));
        }
        DeviceArray<int32_t> didx(idx);
        DeviceArray<uint16_t> dx(to_bf16(g.vec_bf16(static_cast<std::size_t>(m) * k_h, 1.5f))),
            dact(static_cast<std::size_t>(m) * k_topk * k_i);
        DeviceArray<float> dwts(g.vec(static_cast<std::size_t>(m) * k_topk, 0.9f, 1.1f)),
            dcw(g.vec(static_cast<std::size_t>(k_h) * 4, 0.5f)),
            dst(g.vec_bf16(static_cast<std::size_t>(3) * k_h, 0.3f)),
            dout(static_cast<std::size_t>(m) * k_h),
            dhist(static_cast<std::size_t>(m) * k_h);

        weights::Expert ex{};
        ex.w13 = c13.get();
        ex.w13_scale = s13.get();
        ex.w13_factor = nv ? f13.get() : nullptr;
        ex.w2 = c2.get();
        ex.w2_scale = s2.get();
        ex.w2_factor = nv ? f2.get() : nullptr;
        ex.w13_format = nv ? weights::ExpertFormat::nvfp4 : weights::ExpertFormat::mxfp8;
        ex.w2_format = ex.w13_format;
        ex.gate_up = weights::GateUpLayout::interleaved;

        const moe::LaunchPolicy mpol = nn::moe_policy(ctx.facts, ctx.paths);
        const moe::WorkspaceBytes wb = moe::workspace_bytes(mpol, 8, 64);
        DeviceArray<uint8_t> msc(wb.scratch_bytes);
        DeviceArray<uint32_t> mct(wb.counter_bytes / sizeof(uint32_t));
        moe::Workspace ws{msc.get(), msc.bytes(), mct.get(), mct.bytes()};

        moe::up(dx.get(), m, didx.get(), ex, dact.get(), mpol, ctx.stream.get());
        moe::down(dact.get(), m, didx.get(), dwts.get(), ex, dcw.get(), dst.get(), dout.get(),
                  dhist.get(), ws, mpol, ctx.stream.get());
        ctx.sync();
        fnv.add(dact.download());
        fnv.add(dout.download());
        fnv.add(dhist.download());
        fnv.add(dst.download());
    }
    return fnv.h;
}

uint64_t hash_attn(const GpuContext& ctx, int m) {
    LockGen g(0xCAFE0000ULL + static_cast<uint64_t>(m));
    Fnv64 fnv;

    constexpr int k_win = attn::k_window;
    constexpr int k_c = seppia::models::inkling2::k_kv_heads * seppia::models::inkling2::k_head_dim;
    const int p0 = 256;

    DeviceArray<float> dproj(g.vec_bf16(static_cast<std::size_t>(m) * attn::k_proj_cols_full, 0.5f)),
        dqs(g.vec_bf16(seppia::models::inkling2::k_q_heads * seppia::models::inkling2::k_head_dim, 0.3f, 1.0f)),
        drs(g.vec_bf16(seppia::models::inkling2::k_q_heads * attn::k_rel_dim, 0.3f, 1.0f)),
        drp(g.vec_bf16(attn::k_rel_dim * attn::k_rel_extent, 0.5f)),
        dkc(g.vec_bf16(4 * k_c, 0.3f)),
        dvc(g.vec_bf16(4 * k_c, 0.3f)),
        dck(g.vec_bf16(3 * k_c, 0.4f)),
        dcv(g.vec_bf16(3 * k_c, 0.4f));

    DeviceArray<uint16_t> dk_bf16(to_bf16(g.vec_bf16(static_cast<std::size_t>(k_win) * k_c, 0.5f))),
        dv_bf16(to_bf16(g.vec_bf16(static_cast<std::size_t>(k_win) * k_c, 0.2f)));
    std::vector<int64_t> kpos(k_win);
    for (int s = 0; s < k_win; ++s) kpos[s] = (s < p0) ? s : -1;
    DeviceArray<int64_t> dkpos(kpos), dpos(std::vector<int64_t>{p0});
    DeviceArray<uint16_t> dout(static_cast<std::size_t>(m) * seppia::models::inkling2::k_q_heads * seppia::models::inkling2::k_head_dim);

    const attn::WorkspaceBytes wb = attn::workspace_bytes(ctx.facts, ctx.paths, 8, k_win, kv::Format::bf16);
    DeviceArray<uint8_t> asc(wb.scratch_bytes);
    DeviceArray<uint32_t> act(wb.counter_bytes / sizeof(uint32_t));

    attn::Decode a{};
    a.proj = dproj.get();
    a.m = m;
    a.q_scale = dqs.get();
    a.r_scale = drs.get();
    a.rel_proj = drp.get();
    a.k_conv = dkc.get();
    a.v_conv = dvc.get();
    a.conv_k_state = dck.get();
    a.conv_v_state = dcv.get();
    a.k_cache = dk_bf16.get();
    a.v_cache = dv_bf16.get();
    a.format = kv::Format::bf16;
    a.cache_rows = k_win;
    a.kpos = dkpos.get();
    a.pos = dpos.get();
    a.window = k_win;
    a.log_scaling = false;
    a.workspace = {asc.get(), asc.bytes(), act.get(), act.bytes()};
    a.out = dout.get();

    attn::decode(a, ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();
    fnv.add(dout.download());
    fnv.add(dck.download());
    fnv.add(dcv.download());
    fnv.add(dkpos.download());
    return fnv.h;
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_bitlock", [] {
        GpuContext ctx;
        for (int m : {1, 2, 4, 8}) {
            const uint64_t d1 = hash_dense(ctx, m);
            const uint64_t d2 = hash_dense(ctx, m);
            SEPPIA_TEST_CHECK(d1 != math::k_fnv1a64_offset);
            SEPPIA_TEST_EQ(d1, d2);

            const uint64_t e1 = hash_moe(ctx, m);
            const uint64_t e2 = hash_moe(ctx, m);
            SEPPIA_TEST_CHECK(e1 != math::k_fnv1a64_offset);
            SEPPIA_TEST_EQ(e1, e2);

            const uint64_t a1 = hash_attn(ctx, m);
            const uint64_t a2 = hash_attn(ctx, m);
            SEPPIA_TEST_CHECK(a1 != math::k_fnv1a64_offset);
            SEPPIA_TEST_EQ(a1, a2);

            std::printf("bitlock M=%d: dense=0x%016llx moe=0x%016llx attn=0x%016llx\n", m,
                        static_cast<unsigned long long>(d1),
                        static_cast<unsigned long long>(e1),
                        static_cast<unsigned long long>(a1));
        }
    });
}
