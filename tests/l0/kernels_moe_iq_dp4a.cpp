#include "l0_common.h"
#include "l0_quant_helpers.h"

#include "kernels/common/s8tc_moe_layout.h"
#include "kernels/moe/cache.h"
#include "kernels/moe/moe.h"
#include "models/common/nvfp4_reorder.h"
#include "nn/moe.h"
#include "seppia/weights.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace kmoe = seppia::kernels::moe;

double sqrelu_tanh_f64(double x, double clamp) noexcept {
    const double t = clamp > 0.0 ? clamp * std::tanh(x / clamp) : x;
    const double r = t > 0.0 ? t : 0.0;
    return r * r;
}

double rel_l2_err(const std::vector<float>& got, const std::vector<double>& ref) noexcept {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

std::vector<uint8_t> make_iq_blocks(LockGen& gen, weights::ExpertFormat fmt, int rows, int cols) {
    const std::size_t blk_b = weights::expert_spec(fmt).block_bytes;
    const int nchunks = cols / 256;
    const std::size_t rb = static_cast<std::size_t>(nchunks) * blk_b;
    std::vector<uint8_t> out(static_cast<std::size_t>(rows) * rb, 0u);
    const uint16_t d_f16 = f32_to_f16(0.0625f);
    const uint16_t dmin_f16 = f32_to_f16(0.03125f);
    for (int r = 0; r < rows; ++r) {
        for (int ch = 0; ch < nchunks; ++ch) {
            uint8_t* p = out.data() + static_cast<std::size_t>(r) * rb +
                         static_cast<std::size_t>(ch) * blk_b;
            for (std::size_t i = 0; i < blk_b; ++i) {
                p[i] = static_cast<uint8_t>(gen.next() & 0xFFu);
            }
            if (fmt == weights::ExpertFormat::q2_k) {
                std::memcpy(p + 80, &d_f16, 2);
                std::memcpy(p + 82, &dmin_f16, 2);
            } else if (fmt == weights::ExpertFormat::iq1_m) {
                uint16_t s[4];
                for (int i = 0; i < 4; ++i) {
                    const uint16_t nib = static_cast<uint16_t>((d_f16 >> (4 * i)) & 0x000Fu);
                    s[i] = static_cast<uint16_t>((static_cast<uint16_t>(gen.next()) & 0x0FFFu) |
                                                 (nib << 12));
                }
                std::memcpy(p + 48, s, 8);
            } else {
                std::memcpy(p, &d_f16, 2);
            }
        }
    }
    return out;
}

std::vector<double> dequant_via_gpu_f64(const DeviceArray<uint8_t>& d_w, weights::ExpertFormat fmt,
                                        int experts, int rows, int cols, cudaStream_t stream) {
    std::vector<int32_t> eids(static_cast<std::size_t>(experts));
    for (int e = 0; e < experts; ++e) eids[static_cast<std::size_t>(e)] = e;
    DeviceArray<int32_t> d_eids(eids);
    DeviceArray<uint16_t> d_bf16(static_cast<std::size_t>(experts) * rows * cols);
    kmoe::dequant_experts(d_w.get(), nullptr, nullptr, d_eids.get(), experts, rows, cols, fmt,
                          d_bf16.get(), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto h_bf16 = d_bf16.download();
    std::vector<double> out(h_bf16.size());
    for (std::size_t i = 0; i < h_bf16.size(); ++i) out[i] = static_cast<double>(bf16_to_f32(h_bf16[i]));
    return out;
}

void test_format(const GpuContext& ctx, weights::ExpertFormat fmt, weights::GateUpLayout layout,
                 kmoe::MoeAct act, float act_clamp) {
    LockGen gen(0x1C00D4A0ULL ^ static_cast<uint64_t>(fmt) * 997ULL);
    const int hidden = 512;
    const int inter = 256;
    const int experts = 8;
    const int top_k = 4;
    const int w13_r = kernels::w13_rows(layout, inter);

    const auto h_w13 = make_iq_blocks(gen, fmt, experts * w13_r, hidden);
    const auto h_w2 = make_iq_blocks(gen, fmt, experts * hidden, inter);
    DeviceArray<uint8_t> d_w13(h_w13);
    DeviceArray<uint8_t> d_w2(h_w2);

    const auto w13_ref =
        dequant_via_gpu_f64(d_w13, fmt, experts, w13_r, hidden, ctx.stream.get());
    const auto w2_ref =
        dequant_via_gpu_f64(d_w2, fmt, experts, hidden, inter, ctx.stream.get());

    weights::Expert ex{};
    ex.w13 = d_w13.get();
    ex.w2 = d_w2.get();
    ex.w13_format = fmt;
    ex.w2_format = fmt;
    ex.gate_up = layout;

    kmoe::Shape shape{};
    shape.hidden = hidden;
    shape.inter = inter;
    shape.experts = experts;
    shape.top_k = top_k;
    shape.softcap_act = false;
    shape.act = act;
    shape.act_clamp = act_clamp;

    const kmoe::LaunchConfig pol = nn::moe_policy(ctx.facts, ctx.paths);

    for (int m : {1, 4}) {
        const int nslots = m * top_k;
        auto h_xf = gen.vec_bf16(static_cast<std::size_t>(m) * hidden, 0.7f);
        if (m == 1) {
            for (int i = 0; i < 32; ++i) h_xf[i] = 0.0f;
        }
        std::vector<uint16_t> h_xb(h_xf.size());
        for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
        std::vector<int32_t> h_idx(static_cast<std::size_t>(nslots));
        std::vector<float> h_wts(static_cast<std::size_t>(nslots), 1.0f / static_cast<float>(top_k));
        for (int p = 0; p < nslots; ++p) h_idx[static_cast<std::size_t>(p)] = (p * 3) % experts;

        DeviceArray<uint16_t> d_x(h_xb);
        DeviceArray<int32_t> d_idx(h_idx);
        DeviceArray<float> d_wts(h_wts);
        DeviceArray<float> d_out(static_cast<std::size_t>(m) * hidden);
        d_out.poison_nan(ctx.stream.get());

        nn::MoE moe_layer{};
        moe_layer.shape = shape;
        moe_layer.experts = ex;
        moe_layer.facts = &ctx.facts;
        moe_layer.paths = &ctx.paths;

        nn::Ctx meas_ctx = nn::Ctx::measure();
        moe_layer.decode(
            meas_ctx,
            nn::Tensor<const __nv_bfloat16>{reinterpret_cast<const __nv_bfloat16*>(d_x.get()), m,
                                            hidden},
            d_idx.get(), d_wts.get(), nullptr, nullptr, d_out.get(), nullptr, nullptr, {});
        DeviceArray<uint8_t> d_ws(std::max<std::size_t>(meas_ctx.peak_bytes, 256));
        d_ws.poison(0xA5, ctx.stream.get());
        nn::Ctx run_ctx = nn::Ctx::over(d_ws.get(), d_ws.bytes(), ctx.stream.get());
        moe_layer.decode(run_ctx,
                         nn::Tensor<const __nv_bfloat16>{
                             reinterpret_cast<const __nv_bfloat16*>(d_x.get()), m, hidden},
                         d_idx.get(), d_wts.get(), nullptr, nullptr, d_out.get(), nullptr, nullptr,
                         {});
        ctx.sync();
        const auto got_out = d_out.download();

        std::vector<double> ref_out(static_cast<std::size_t>(m) * hidden, 0.0);
        for (int t = 0; t < m; ++t) {
            for (int k = 0; k < top_k; ++k) {
                const int sl = t * top_k + k;
                const int e = h_idx[static_cast<std::size_t>(sl)];
                std::vector<double> act_v(inter, 0.0);
                for (int i = 0; i < inter; ++i) {
                    if (layout == weights::GateUpLayout::nongated) {
                        const std::size_t r = static_cast<std::size_t>(e) * inter + i;
                        double acc = 0.0;
                        for (int h = 0; h < hidden; ++h) {
                            acc += static_cast<double>(h_xf[static_cast<std::size_t>(t) * hidden + h]) *
                                   w13_ref[r * hidden + h];
                        }
                        act_v[i] = static_cast<double>(bf16_to_f32(
                            f32_to_bf16(static_cast<float>(sqrelu_tanh_f64(acc, act_clamp)))));
                    } else {
                        const bool sp = (layout == weights::GateUpLayout::split);
                        const std::size_t rg =
                            static_cast<std::size_t>(e) * (2 * inter) + (sp ? i : (2 * i));
                        const std::size_t ru =
                            static_cast<std::size_t>(e) * (2 * inter) + (sp ? (inter + i) : (2 * i + 1));
                        double g = 0.0, u = 0.0;
                        for (int h = 0; h < hidden; ++h) {
                            const double xv =
                                static_cast<double>(h_xf[static_cast<std::size_t>(t) * hidden + h]);
                            g += xv * w13_ref[rg * hidden + h];
                            u += xv * w13_ref[ru * hidden + h];
                        }
                        act_v[i] = static_cast<double>(
                            bf16_to_f32(f32_to_bf16(static_cast<float>(silu_f64(g) * u))));
                    }
                }
                const double wt = static_cast<double>(h_wts[static_cast<std::size_t>(sl)]);
                for (int h = 0; h < hidden; ++h) {
                    const std::size_t r = static_cast<std::size_t>(e) * hidden + h;
                    double acc = 0.0;
                    for (int i = 0; i < inter; ++i) acc += act_v[i] * w2_ref[r * inter + i];
                    ref_out[static_cast<std::size_t>(t) * hidden + h] += wt * acc;
                }
            }
        }
        SEPPIA_TEST_CHECK(rel_l2_err(got_out, ref_out) < 1.5e-2);
    }

    const int tokens = 36;
    const int nslots = tokens * top_k;
    const auto h_xf = gen.vec_bf16(static_cast<std::size_t>(tokens) * hidden, 0.5f);
    std::vector<uint16_t> h_xb(h_xf.size());
    for (std::size_t i = 0; i < h_xf.size(); ++i) h_xb[i] = f32_to_bf16(h_xf[i]);
    std::vector<int32_t> h_idx(static_cast<std::size_t>(nslots));
    for (int p = 0; p < nslots; ++p) h_idx[static_cast<std::size_t>(p)] = (p * 5) % experts;

    DeviceArray<uint16_t> d_x(h_xb);
    DeviceArray<int32_t> d_idx(h_idx);
    DeviceArray<uint8_t> d_rws(kmoe::route_scratch_bytes(tokens, shape));
    kmoe::Workspace rws{d_rws.get(), d_rws.bytes(), nullptr, 0};
    const kmoe::RouteWork rw = kmoe::bind_route_work(rws, tokens, shape);
    kmoe::route(d_idx.get(), tokens, rw, ctx.stream.get());

    DeviceArray<uint16_t> d_act(static_cast<std::size_t>(nslots) * inter);
    DeviceArray<uint16_t> d_down(static_cast<std::size_t>(nslots) * hidden);
    kmoe::wgemm_gate_up(ex, d_x.get(), tokens, rw, d_act.get(), pol, ctx.stream.get());
    kmoe::wgemm_down(ex, d_act.get(), tokens, rw, d_down.get(), pol, ctx.stream.get());
    ctx.sync();

    const auto got_down_u16 = d_down.download();
    std::vector<float> got_down(got_down_u16.size());
    for (std::size_t i = 0; i < got_down_u16.size(); ++i) got_down[i] = bf16_to_f32(got_down_u16[i]);

    std::vector<double> ref_down(static_cast<std::size_t>(nslots) * hidden, 0.0);
    for (int p = 0; p < nslots; ++p) {
        const int t = p / top_k;
        const int e = h_idx[static_cast<std::size_t>(p)];
        std::vector<double> act_v(inter, 0.0);
        for (int i = 0; i < inter; ++i) {
            if (layout == weights::GateUpLayout::nongated) {
                const std::size_t r = static_cast<std::size_t>(e) * inter + i;
                double acc = 0.0;
                for (int h = 0; h < hidden; ++h) {
                    acc += static_cast<double>(h_xf[static_cast<std::size_t>(t) * hidden + h]) *
                           w13_ref[r * hidden + h];
                }
                act_v[i] = static_cast<double>(bf16_to_f32(
                    f32_to_bf16(static_cast<float>(sqrelu_tanh_f64(acc, act_clamp)))));
            } else {
                const bool sp = (layout == weights::GateUpLayout::split);
                const std::size_t rg =
                    static_cast<std::size_t>(e) * (2 * inter) + (sp ? i : (2 * i));
                const std::size_t ru =
                    static_cast<std::size_t>(e) * (2 * inter) + (sp ? (inter + i) : (2 * i + 1));
                double g = 0.0, u = 0.0;
                for (int h = 0; h < hidden; ++h) {
                    const double xv =
                        static_cast<double>(h_xf[static_cast<std::size_t>(t) * hidden + h]);
                    g += xv * w13_ref[rg * hidden + h];
                    u += xv * w13_ref[ru * hidden + h];
                }
                act_v[i] = static_cast<double>(
                    bf16_to_f32(f32_to_bf16(static_cast<float>(silu_f64(g) * u))));
            }
        }
        for (int h = 0; h < hidden; ++h) {
            const std::size_t r = static_cast<std::size_t>(e) * hidden + h;
            double acc = 0.0;
            for (int i = 0; i < inter; ++i) acc += act_v[i] * w2_ref[r * inter + i];
            ref_down[static_cast<std::size_t>(p) * hidden + h] = acc;
        }
    }
    SEPPIA_TEST_CHECK(rel_l2_err(got_down, ref_down) < 5e-3);
}

void test_spilled_nongated_gguf_formats(const GpuContext& ctx) {
    namespace cache = seppia::kernels::moe::cache;
    constexpr int k_hidden = 512;
    constexpr int k_inter = 256;
    constexpr int k_experts = 12;
    constexpr int k_top_k = 4;
    constexpr int k_prefill_tokens = 30;
    const weights::ExpertFormat fmts[] = {
        weights::ExpertFormat::q2_k,    weights::ExpertFormat::q3_k,
        weights::ExpertFormat::q4_k,    weights::ExpertFormat::q5_k,
        weights::ExpertFormat::q6_k,    weights::ExpertFormat::q8_0,
        weights::ExpertFormat::iq1_s,   weights::ExpertFormat::iq1_m,
        weights::ExpertFormat::iq2_xxs, weights::ExpertFormat::iq2_xs,
        weights::ExpertFormat::iq2_s,   weights::ExpertFormat::iq3_xxs,
        weights::ExpertFormat::iq3_s,   weights::ExpertFormat::iq4_nl,
        weights::ExpertFormat::iq4_xs,  weights::ExpertFormat::mxfp4,
    };

    Rng rng(0x526526u);
    const auto h_xf_pre = to_bf16(randn_bf16(rng, sz(k_prefill_tokens, k_hidden), 0.5));
    const auto h_xf_dec = to_bf16(randn_bf16(rng, sz(1, k_hidden), 0.5));
    std::vector<float> h_logits_pre(sz(k_prefill_tokens, k_experts));
    for (int t = 0; t < k_prefill_tokens; ++t) {
        for (int e = 0; e < k_experts; ++e) {
            h_logits_pre[sz(t, k_experts) + e] = static_cast<float>(rng.normal());
        }
    }
    const std::vector<int32_t> h_idx_dec{1, 5, 8, 11};
    const std::vector<float> h_wts_dec(k_top_k, 1.0f / static_cast<float>(k_top_k));

    DeviceArray<uint16_t> d_x_pre(h_xf_pre);
    DeviceArray<uint16_t> d_x_dec(h_xf_dec);
    DeviceArray<float> d_logits_pre(h_logits_pre);
    DeviceArray<int32_t> d_idx_dec(h_idx_dec);
    DeviceArray<int32_t> d_slot_dec(k_top_k);
    DeviceArray<float> d_wts_dec(h_wts_dec);

    kmoe::Shape shape{};
    shape.hidden = k_hidden;
    shape.inter = k_inter;
    shape.experts = k_experts;
    shape.top_k = k_top_k;
    shape.act = kmoe::MoeAct::squared_relu_tanh;
    shape.act_clamp = 16.0f;

    for (weights::ExpertFormat fmt : fmts) {
        const auto spec = weights::expert_spec(fmt);
        const std::size_t w1_row_b = static_cast<std::size_t>(k_hidden / spec.qk) * spec.block_bytes;
        const std::size_t w2_row_b = static_cast<std::size_t>(k_inter / spec.qk) * spec.block_bytes;
        const std::size_t w1_stride = static_cast<std::size_t>(k_inter) * w1_row_b;
        const std::size_t w2_stride = static_cast<std::size_t>(k_hidden) * w2_row_b;

        std::vector<uint8_t> h_w1(static_cast<std::size_t>(k_experts) * w1_stride);
        std::vector<uint8_t> h_w2(static_cast<std::size_t>(k_experts) * w2_stride);
        const auto st = gguf_storage_of(fmt);
        for (int r = 0; r < k_experts * k_inter; ++r) {
            fill_gguf_row(rng, st, h_w1.data() + static_cast<std::size_t>(r) * w1_row_b, k_hidden,
                          0.05, GgufProfile::moe);
        }
        for (int r = 0; r < k_experts * k_hidden; ++r) {
            fill_gguf_row(rng, st, h_w2.data() + static_cast<std::size_t>(r) * w2_row_b, k_inter,
                          0.05, GgufProfile::moe);
        }

        DeviceArray<uint8_t> d_w1(h_w1);
        DeviceArray<uint8_t> d_w2(h_w2);

        weights::Expert ref_ex{};
        ref_ex.w13 = d_w1.get();
        ref_ex.w2 = d_w2.get();
        ref_ex.w13_format = fmt;
        ref_ex.w2_format = fmt;
        ref_ex.gate_up = weights::GateUpLayout::nongated;

        nn::MoE ref_moe{};
        ref_moe.shape = shape;
        ref_moe.experts = ref_ex;
        ref_moe.facts = &ctx.facts;
        ref_moe.paths = &ctx.paths;

        const auto ws_req = ref_moe.workspace_bytes(1, k_prefill_tokens);
        DeviceArray<uint8_t> d_moe_ws(std::max<std::size_t>(ws_req.scratch_bytes, 4096u));
        DeviceArray<uint32_t> d_ctr_ws(
            std::max<std::size_t>(ws_req.counter_bytes / sizeof(uint32_t), 64u));
        const kmoe::Workspace kws{d_moe_ws.get(), d_moe_ws.bytes(), d_ctr_ws.get(),
                                  d_ctr_ws.bytes()};

        const nn::Tensor<const __nv_bfloat16> x_pre_view{
            reinterpret_cast<const __nv_bfloat16*>(d_x_pre.get()), k_prefill_tokens, k_hidden};
        const nn::Tensor<const __nv_bfloat16> x_dec_view{
            reinterpret_cast<const __nv_bfloat16*>(d_x_dec.get()), 1, k_hidden};
        DeviceArray<uint16_t> d_ref_pre(sz(k_prefill_tokens, k_hidden));
        DeviceArray<float> d_ref_dec(k_hidden);
        const nn::Tensor<__nv_bfloat16> ref_pre_view{
            reinterpret_cast<__nv_bfloat16*>(d_ref_pre.get()), k_prefill_tokens, k_hidden};
        {
            nn::Ctx m_pre = nn::Ctx::measure();
            ref_moe.prefill(m_pre, x_pre_view, d_logits_pre.get(), ref_pre_view, kws, nullptr);
            nn::Ctx m_dec = nn::Ctx::measure();
            ref_moe.decode(m_dec, x_dec_view, d_idx_dec.get(), d_wts_dec.get(), nullptr, nullptr,
                           d_ref_dec.get(), nullptr, nullptr, kws);
            DeviceArray<uint8_t> ws(
                std::max<std::size_t>({m_pre.peak_bytes, m_dec.peak_bytes, 4096u}));
            nn::Ctx r_pre = nn::Ctx::over(ws.get(), ws.bytes(), ctx.stream.get());
            ref_moe.prefill(r_pre, x_pre_view, d_logits_pre.get(), ref_pre_view, kws, nullptr);
            nn::Ctx r_dec = nn::Ctx::over(ws.get(), ws.bytes(), ctx.stream.get());
            ref_moe.decode(r_dec, x_dec_view, d_idx_dec.get(), d_wts_dec.get(), nullptr, nullptr,
                           d_ref_dec.get(), nullptr, nullptr, kws);
            ctx.sync();
        }
        const auto ref_pre_u16 = d_ref_pre.download();
        std::vector<double> ref_pre_d(ref_pre_u16.size());
        double ref_pre_sq = 0.0;
        for (std::size_t i = 0; i < ref_pre_u16.size(); ++i) {
            ref_pre_d[i] = static_cast<double>(bf16_to_f32(ref_pre_u16[i]));
            ref_pre_sq += ref_pre_d[i] * ref_pre_d[i];
        }
        const auto ref_dec_f = d_ref_dec.download();
        std::vector<double> ref_dec_d(ref_dec_f.begin(), ref_dec_f.end());
        double ref_dec_sq = 0.0;
        for (double v : ref_dec_d) ref_dec_sq += v * v;
        SEPPIA_TEST_CHECK(ref_pre_sq > 0.0 && ref_dec_sq > 0.0);

        auto pin_w1 = cuda::try_pin(h_w1.size());
        auto pin_w2 = cuda::try_pin(h_w2.size());
        SEPPIA_TEST_CHECK(pin_w1.has_value() && pin_w2.has_value());
        std::memcpy(pin_w1->data(), h_w1.data(), h_w1.size());
        std::memcpy(pin_w2->data(), h_w2.data(), h_w2.size());
        const void* dev_w1 = pin_w1->device_ptr();
        const void* dev_w2 = pin_w2->device_ptr();
        SEPPIA_TEST_CHECK(dev_w1 != nullptr && dev_w2 != nullptr);

        for (auto [slots, fs] : std::array<std::pair<int, int>, 2>{{{4, 0}, {0, 4}}}) {
            const int total_slots = slots + fs;
            cuda::DeviceBuffer pool_w1(static_cast<std::size_t>(total_slots) * w1_stride);
            cuda::DeviceBuffer pool_w2(static_cast<std::size_t>(total_slots) * w2_stride);
            cuda::DeviceBuffer tmem(cache::bytes(k_experts, slots, fs));
            cache::Table tbl = cache::bind(tmem.data(), k_experts, slots, fs);
            tbl.planes[0] = cache::Plane{static_cast<const std::byte*>(dev_w1),
                                         static_cast<std::byte*>(pool_w1.data()), w1_stride};
            tbl.planes[1] = cache::Plane{static_cast<const std::byte*>(dev_w2),
                                         static_cast<std::byte*>(pool_w2.data()), w2_stride};
            tbl.plane_count = 2;
            cache::seed(tbl, ctx.stream.get());

            weights::Expert sp_ex = ref_ex;
            sp_ex.w13 = pool_w1.data();
            sp_ex.w2 = pool_w2.data();

            nn::MoE sp_moe{};
            sp_moe.shape = shape;
            sp_moe.experts = sp_ex;
            sp_moe.facts = &ctx.facts;
            sp_moe.paths = &ctx.paths;

            DeviceArray<uint16_t> d_got_pre(sz(k_prefill_tokens, k_hidden));
            DeviceArray<float> d_got_dec(k_hidden);
            d_got_dec.poison_nan(ctx.stream.get());
            const nn::Tensor<__nv_bfloat16> got_pre_view{
                reinterpret_cast<__nv_bfloat16*>(d_got_pre.get()), k_prefill_tokens, k_hidden};

            nn::Ctx m_pre = nn::Ctx::measure();
            sp_moe.prefill(m_pre, x_pre_view, d_logits_pre.get(), got_pre_view, kws, &tbl);
            nn::Ctx m_dec = nn::Ctx::measure();
            sp_moe.decode(m_dec, x_dec_view, d_slot_dec.get(), d_wts_dec.get(), nullptr, nullptr,
                          d_got_dec.get(), nullptr, nullptr, kws);
            DeviceArray<uint8_t> ws(
                std::max<std::size_t>({m_pre.peak_bytes, m_dec.peak_bytes, 4096u}));
            nn::Ctx r_pre = nn::Ctx::over(ws.get(), ws.bytes(), ctx.stream.get());
            sp_moe.prefill(r_pre, x_pre_view, d_logits_pre.get(), got_pre_view, kws, &tbl);
            cache::remap(tbl, d_idx_dec.get(), k_top_k, d_slot_dec.get(), ctx.stream.get());
            cache::fill(tbl, ctx.facts.sms, ctx.stream.get());
            nn::Ctx r_dec = nn::Ctx::over(ws.get(), ws.bytes(), ctx.stream.get());
            sp_moe.decode(r_dec, x_dec_view, d_slot_dec.get(), d_wts_dec.get(), nullptr, nullptr,
                          d_got_dec.get(), nullptr, nullptr, kws);
            ctx.sync();

            const auto got_pre_u16 = d_got_pre.download();
            std::vector<float> got_pre(got_pre_u16.size());
            for (std::size_t i = 0; i < got_pre_u16.size(); ++i) {
                got_pre[i] = bf16_to_f32(got_pre_u16[i]);
            }
            const auto got_dec = d_got_dec.download();
            SEPPIA_TEST_CHECK(std::all_of(got_pre.begin(), got_pre.end(),
                                          [](float v) { return std::isfinite(v); }));
            SEPPIA_TEST_CHECK(std::all_of(got_dec.begin(), got_dec.end(),
                                          [](float v) { return std::isfinite(v); }));
            SEPPIA_TEST_CHECK(rel_l2_err(got_pre, ref_pre_d) < 1e-4);
            SEPPIA_TEST_CHECK(rel_l2_err(got_dec, ref_dec_d) < 1e-4);
        }
    }
}

double softcap_swiglu_f64(double gate, double up) noexcept {
    const double g = static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(gate))));
    const double u = static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(up))));
    const double sig = 1.0 / (1.0 + std::exp(-g));
    return (std::tanh(g * 0.25) * 4.0) * sig * (std::tanh(u * 0.04) * 25.0);
}

void fill_nvfp4_ggml_row(Rng& rng, uint8_t* rp, int cols, bool subnormals) {
    const int nb = cols / model::k_nvfp4_ggml_block_elems;
    for (int b = 0; b < nb; ++b) {
        auto* blk = reinterpret_cast<model::BlockNvfp4Ggml*>(
            rp + static_cast<std::size_t>(b) * sizeof(model::BlockNvfp4Ggml));
        for (int sb = 0; sb < 4; ++sb) {
            blk->d[sb] = (subnormals && ((b + sb) % 5 == 0))
                             ? static_cast<uint8_t>(1 + ((b + sb) % 7))
                             : static_cast<uint8_t>(0x38u + ((b + sb) % 0x20u));
        }
        for (uint8_t& q : blk->qs) q = static_cast<uint8_t>(rng.next() & 0xFFu);
    }
}

void test_inkling2_outer_factor_experts(const GpuContext& ctx) {
    constexpr int k_hidden = 2304;
    constexpr int k_inter = 1152;
    constexpr int k_experts = 128;
    constexpr int k_active = 12;
    constexpr int k_top_k = 8;
    constexpr double k_inv_sqrt5 = 1.0 / 2.2360679774997896;

    Rng rng(0x53700001ULL);
    auto make_x = [&](int rows) {
        std::vector<uint16_t> out(static_cast<std::size_t>(rows) * k_hidden);
        for (uint16_t& v : out) v = f32_to_bf16(static_cast<float>(rng.uniform(-0.8, 0.8)));
        return out;
    };
    auto make_conv_w = [&]() {
        std::vector<float> out(static_cast<std::size_t>(4) * k_hidden);
        for (float& v : out) v = static_cast<float>(rng.uniform(-0.4, 0.4));
        return out;
    };
    auto make_conv_state = [&]() {
        std::vector<float> out(static_cast<std::size_t>(3) * k_hidden);
        for (float& v : out) v = static_cast<float>(rng.uniform(-0.5, 0.5));
        return out;
    };

    const std::vector<float> h_conv_w = make_conv_w();
    const std::vector<float> h_conv_state0 = make_conv_state();
    DeviceArray<float> d_conv_w(h_conv_w);

    kmoe::Shape shape{};
    shape.hidden = k_hidden;
    shape.inter = k_inter;
    shape.experts = k_experts;
    shape.top_k = k_top_k;
    shape.softcap_act = true;
    shape.act = kmoe::MoeAct::swiglu;

    struct CaseSpec {
        weights::Storage w13_st;
        weights::ExpertFormat w13_fmt;
        weights::Storage w2_st;
        weights::ExpertFormat w2_fmt;
        bool w13_has_factor;
        bool w2_has_factor;
        bool expect_s8tc;
        bool check_wide_prefill;
    };
    const std::vector<CaseSpec> cases = {
        {weights::Storage::iq2_xs, weights::ExpertFormat::iq2_xs, weights::Storage::nvfp4_ggml,
         weights::ExpertFormat::nvfp4, true, true, false, false},
        {weights::Storage::q3_k, weights::ExpertFormat::q3_k, weights::Storage::nvfp4_ggml,
         weights::ExpertFormat::nvfp4, true, true, true, false},
        {weights::Storage::iq2_s, weights::ExpertFormat::iq2_s, weights::Storage::q2_0,
         weights::ExpertFormat::q2_0, true, true, false, false},
        {weights::Storage::nvfp4_ggml, weights::ExpertFormat::nvfp4, weights::Storage::nvfp4_ggml,
         weights::ExpertFormat::nvfp4, true, true, false, true},
    };

    gpu::Facts sm34 = ctx.facts;
    sm34.sms = 34;

    for (const CaseSpec& cs : cases) {
        std::vector<float> h_w13_fac(k_experts, 1.0f);
        std::vector<float> h_w2_fac(k_experts, 1.0f);
        for (int e = 0; e < k_active; ++e) {
            h_w13_fac[static_cast<std::size_t>(e)] =
                cs.w13_has_factor ? (4.0e-5f + 9.0e-6f * static_cast<float>(e)) : 1.0f;
            h_w2_fac[static_cast<std::size_t>(e)] =
                cs.w2_has_factor ? (5.5e-5f + 8.5e-6f * static_cast<float>(e)) : 1.0f;
        }

        std::vector<float> w13_f32(static_cast<std::size_t>(k_active) * 2 * k_inter * k_hidden);
        std::vector<float> w2_f32(static_cast<std::size_t>(k_active) * k_hidden * k_inter);

        DeviceArray<uint8_t> d_w13;
        DeviceArray<uint8_t> d_w13_sc;
        DeviceArray<float> d_w13_fac;
        weights::Expert ex{};
        ex.w13_format = cs.w13_fmt;
        ex.w2_format = cs.w2_fmt;
        ex.gate_up = (cs.w13_st == weights::Storage::nvfp4_ggml)
                         ? weights::GateUpLayout::interleaved
                         : weights::GateUpLayout::split;

        if (cs.w13_st == weights::Storage::nvfp4_ggml) {
            const std::size_t rb =
                static_cast<std::size_t>(k_hidden / model::k_nvfp4_ggml_block_elems) *
                sizeof(model::BlockNvfp4Ggml);
            const std::size_t eb = static_cast<std::size_t>(2 * k_inter) * rb;
            std::vector<uint8_t> ggml(static_cast<std::size_t>(k_experts) * eb, 0u);
            for (int e = 0; e < k_active; ++e) {
                for (int r = 0; r < 2 * k_inter; ++r) {
                    uint8_t* rp = ggml.data() + static_cast<std::size_t>(e) * eb +
                                  static_cast<std::size_t>(r) * rb;
                    fill_nvfp4_ggml_row(rng, rp, k_hidden, (e & 1) != 0);
                    model::dequant_row_f32(
                        weights::Storage::nvfp4_ggml, rp, k_hidden,
                        w13_f32.data() +
                            (static_cast<std::size_t>(e) * 2 * k_inter + r) * k_hidden,
                        h_w13_fac[static_cast<std::size_t>(e)]);
                }
            }
            std::vector<uint8_t> codes(static_cast<std::size_t>(k_experts) * 2 * k_inter *
                                       (k_hidden / 2));
            std::vector<uint8_t> scales(static_cast<std::size_t>(k_experts) * 2 * k_inter *
                                        (k_hidden / 16));
            model::reorder_nvfp4_gate_up_experts(ggml.data(), k_experts, k_inter, k_hidden,
                                                 codes.data(), scales.data());
            d_w13 = DeviceArray<uint8_t>(codes);
            d_w13_sc = DeviceArray<uint8_t>(scales);
            d_w13_fac = DeviceArray<float>(h_w13_fac);
            ex.w13 = d_w13.get();
            ex.w13_scale = d_w13_sc.get();
            ex.w13_factor = d_w13_fac.get();
        } else {
            const std::size_t rb = *weights::storage_bytes(cs.w13_st, k_hidden, 1);
            const std::size_t eb = static_cast<std::size_t>(2 * k_inter) * rb;
            std::vector<uint8_t> raw(static_cast<std::size_t>(k_experts) * eb, 0u);
            const double amp = cs.w13_has_factor ? 1500.0 : 0.08;
            for (int e = 0; e < k_active; ++e) {
                const float fac = h_w13_fac[static_cast<std::size_t>(e)];
                for (int r = 0; r < 2 * k_inter; ++r) {
                    uint8_t* rp = raw.data() + static_cast<std::size_t>(e) * eb +
                                  static_cast<std::size_t>(r) * rb;
                    fill_gguf_row(rng, cs.w13_st, rp, k_hidden, amp, GgufProfile::moe);
                    float* dst = w13_f32.data() +
                                 (static_cast<std::size_t>(e) * 2 * k_inter + r) * k_hidden;
                    model::dequant_row_f32(cs.w13_st, rp, k_hidden, dst, 1.0f);
                    for (int c = 0; c < k_hidden; ++c) dst[c] *= fac;
                }
            }
            d_w13 = DeviceArray<uint8_t>(raw);
            ex.w13 = d_w13.get();
            if (cs.w13_has_factor) {
                d_w13_fac = DeviceArray<float>(h_w13_fac);
                ex.w13_factor = d_w13_fac.get();
            }
            const bool can_s8tc =
                kernels::supports_moe_s8tc_gate_up(ex.w13_format, ex.gate_up, k_inter, k_hidden);
            SEPPIA_TEST_EQ(can_s8tc, cs.expect_s8tc);
            if (cs.expect_s8tc) {
                kmoe::repack_s8tc_inplace(d_w13.get(), k_experts, 2 * k_inter, k_hidden,
                                          ex.w13_format, ctx.stream.get());
                ex.w13_layout = weights::ExpertLayout::s8tc_16x256;
                ctx.sync();
            }
        }

        DeviceArray<uint8_t> d_w2;
        DeviceArray<uint8_t> d_w2_sc;
        DeviceArray<float> d_w2_fac;
        if (cs.w2_st == weights::Storage::nvfp4_ggml) {
            const std::size_t rb =
                static_cast<std::size_t>(k_inter / model::k_nvfp4_ggml_block_elems) *
                sizeof(model::BlockNvfp4Ggml);
            const std::size_t eb = static_cast<std::size_t>(k_hidden) * rb;
            std::vector<uint8_t> ggml(static_cast<std::size_t>(k_experts) * eb, 0u);
            for (int e = 0; e < k_active; ++e) {
                for (int r = 0; r < k_hidden; ++r) {
                    uint8_t* rp = ggml.data() + static_cast<std::size_t>(e) * eb +
                                  static_cast<std::size_t>(r) * rb;
                    fill_nvfp4_ggml_row(rng, rp, k_inter, (e & 1) != 0);
                    model::dequant_row_f32(
                        weights::Storage::nvfp4_ggml, rp, k_inter,
                        w2_f32.data() + (static_cast<std::size_t>(e) * k_hidden + r) * k_inter,
                        h_w2_fac[static_cast<std::size_t>(e)]);
                }
            }
            std::vector<uint8_t> codes(static_cast<std::size_t>(k_experts) * k_hidden *
                                       (k_inter / 2));
            std::vector<uint8_t> scales(static_cast<std::size_t>(k_experts) * k_hidden *
                                        (k_inter / 16));
            model::reorder_nvfp4_down_experts(ggml.data(), k_experts, k_hidden, k_inter,
                                              codes.data(), scales.data());
            d_w2 = DeviceArray<uint8_t>(codes);
            d_w2_sc = DeviceArray<uint8_t>(scales);
            d_w2_fac = DeviceArray<float>(h_w2_fac);
            ex.w2 = d_w2.get();
            ex.w2_scale = d_w2_sc.get();
            ex.w2_factor = d_w2_fac.get();
        } else {
            const std::size_t rb = *weights::storage_bytes(cs.w2_st, k_inter, 1);
            const std::size_t eb = static_cast<std::size_t>(k_hidden) * rb;
            std::vector<uint8_t> raw(static_cast<std::size_t>(k_experts) * eb, 0u);
            const double amp = cs.w2_has_factor ? 1500.0 : 0.08;
            for (int e = 0; e < k_active; ++e) {
                const float fac = h_w2_fac[static_cast<std::size_t>(e)];
                for (int r = 0; r < k_hidden; ++r) {
                    uint8_t* rp = raw.data() + static_cast<std::size_t>(e) * eb +
                                  static_cast<std::size_t>(r) * rb;
                    fill_gguf_row(rng, cs.w2_st, rp, k_inter, amp, GgufProfile::moe);
                    float* dst = w2_f32.data() +
                                 (static_cast<std::size_t>(e) * k_hidden + r) * k_inter;
                    model::dequant_row_f32(cs.w2_st, rp, k_inter, dst, 1.0f);
                    for (int c = 0; c < k_inter; ++c) dst[c] *= fac;
                }
            }
            d_w2 = DeviceArray<uint8_t>(raw);
            ex.w2 = d_w2.get();
            if (cs.w2_has_factor) {
                d_w2_fac = DeviceArray<float>(h_w2_fac);
                ex.w2_factor = d_w2_fac.get();
            }
        }

        if (cs.w13_st == weights::Storage::iq2_xs || cs.w13_st == weights::Storage::q3_k) {
            std::vector<int32_t> h_eids = {0, 3, 7};
            DeviceArray<int32_t> d_eids(h_eids);
            DeviceArray<uint16_t> d_deq(static_cast<std::size_t>(h_eids.size()) * 2 * k_inter *
                                        k_hidden);
            kmoe::dequant_experts(ex.w13, ex.w13_scale, ex.w13_factor, d_eids.get(),
                                  static_cast<int>(h_eids.size()), 2 * k_inter, k_hidden,
                                  ex.w13_format, d_deq.get(), ctx.stream.get(), ex.w13_layout);
            ctx.sync();
            const auto got_u16 = d_deq.download();
            std::vector<float> got_f(got_u16.size());
            for (std::size_t i = 0; i < got_u16.size(); ++i) got_f[i] = bf16_to_f32(got_u16[i]);
            std::vector<double> ref_d(got_u16.size());
            for (std::size_t ei = 0; ei < h_eids.size(); ++ei) {
                const int e = h_eids[ei];
                const float* src =
                    w13_f32.data() + static_cast<std::size_t>(e) * 2 * k_inter * k_hidden;
                for (std::size_t j = 0; j < static_cast<std::size_t>(2 * k_inter) * k_hidden; ++j) {
                    ref_d[ei * 2 * k_inter * k_hidden + j] = static_cast<double>(src[j]);
                }
            }
            SEPPIA_TEST_CHECK(rel_l2_err(got_f, ref_d) < 1e-2);
        }

        nn::MoE moe_mod{};
        moe_mod.shape = shape;
        moe_mod.experts = ex;
        moe_mod.facts = &sm34;
        moe_mod.paths = &ctx.paths;

        const std::vector<int> dec_ms =
            (cs.w13_st == weights::Storage::iq2_xs) ? std::vector<int>{1, 4, 8}
                                                    : std::vector<int>{1, 4};
        for (int m : dec_ms) {
            const std::vector<uint16_t> h_x = make_x(m);
            std::vector<int32_t> h_idx(static_cast<std::size_t>(m) * k_top_k);
            std::vector<float> h_wts(static_cast<std::size_t>(m) * k_top_k);
            for (int r = 0; r < m; ++r) {
                for (int k = 0; k < k_top_k; ++k) {
                    h_idx[static_cast<std::size_t>(r) * k_top_k + k] = (r * 3 + k) % k_active;
                    h_wts[static_cast<std::size_t>(r) * k_top_k + k] =
                        0.4f + 0.1f * static_cast<float>((r + k) % 5);
                }
            }

            std::vector<double> ref_hist(static_cast<std::size_t>(m) * k_hidden, 0.0);
            for (int r = 0; r < m; ++r) {
                for (int k = 0; k < k_top_k; ++k) {
                    const int e = h_idx[static_cast<std::size_t>(r) * k_top_k + k];
                    const double wk = h_wts[static_cast<std::size_t>(r) * k_top_k + k];
                    std::vector<double> act(k_inter, 0.0);
                    for (int j = 0; j < k_inter; ++j) {
                        const float* wg = w13_f32.data() +
                                          (static_cast<std::size_t>(e) * 2 * k_inter + j) * k_hidden;
                        const float* wu =
                            w13_f32.data() +
                            (static_cast<std::size_t>(e) * 2 * k_inter + k_inter + j) * k_hidden;
                        double dg = 0.0;
                        double du = 0.0;
                        for (int c = 0; c < k_hidden; ++c) {
                            const double xv =
                                bf16_to_f32(h_x[static_cast<std::size_t>(r) * k_hidden + c]);
                            dg += static_cast<double>(wg[c]) * xv;
                            du += static_cast<double>(wu[c]) * xv;
                        }
                        act[static_cast<std::size_t>(j)] =
                            bf16_to_f32(f32_to_bf16(static_cast<float>(softcap_swiglu_f64(dg, du))));
                    }
                    for (int ch = 0; ch < k_hidden; ++ch) {
                        const float* wd = w2_f32.data() +
                                          (static_cast<std::size_t>(e) * k_hidden + ch) * k_inter;
                        double dd = 0.0;
                        for (int j = 0; j < k_inter; ++j) {
                            dd += static_cast<double>(wd[j]) * act[static_cast<std::size_t>(j)];
                        }
                        ref_hist[static_cast<std::size_t>(r) * k_hidden + ch] += wk * dd;
                    }
                }
            }

            std::vector<double> ref_out(static_cast<std::size_t>(m) * k_hidden, 0.0);
            for (int ch = 0; ch < k_hidden; ++ch) {
                const double cw0 = h_conv_w[4 * ch + 0];
                const double cw1 = h_conv_w[4 * ch + 1];
                const double cw2 = h_conv_w[4 * ch + 2];
                const double cw3 = h_conv_w[4 * ch + 3];
                std::vector<double> ext(static_cast<std::size_t>(m + 3));
                ext[0] = h_conv_state0[static_cast<std::size_t>(0) * k_hidden + ch];
                ext[1] = h_conv_state0[static_cast<std::size_t>(1) * k_hidden + ch];
                ext[2] = h_conv_state0[static_cast<std::size_t>(2) * k_hidden + ch];
                for (int r = 0; r < m; ++r) {
                    ext[static_cast<std::size_t>(r + 3)] =
                        ref_hist[static_cast<std::size_t>(r) * k_hidden + ch];
                }
                for (int r = 0; r < m; ++r) {
                    const double v = cw0 * ext[static_cast<std::size_t>(r)] +
                                     cw1 * ext[static_cast<std::size_t>(r + 1)] +
                                     cw2 * ext[static_cast<std::size_t>(r + 2)] +
                                     cw3 * ext[static_cast<std::size_t>(r + 3)];
                    ref_out[static_cast<std::size_t>(r) * k_hidden + ch] =
                        (v + ext[static_cast<std::size_t>(r + 3)]) * k_inv_sqrt5;
                }
            }

            DeviceArray<uint16_t> d_x(h_x);
            DeviceArray<int32_t> d_idx(h_idx);
            DeviceArray<float> d_wts(h_wts);
            DeviceArray<float> d_cs(h_conv_state0);
            DeviceArray<float> d_out(static_cast<std::size_t>(m) * k_hidden);
            DeviceArray<float> d_hist(static_cast<std::size_t>(m) * k_hidden);
            const auto moe_wb =
                kmoe::workspace_bytes(nn::moe_policy(sm34, ctx.paths), m, 0, shape);
            DeviceArray<uint32_t> d_cnt(
                std::max<std::size_t>(moe_wb.counter_bytes / sizeof(uint32_t), 64u));
            d_cnt.zero();
            kmoe::Workspace mws{};
            mws.counters = d_cnt.get();
            mws.counter_bytes = d_cnt.bytes();

            auto run_dec = [&](nn::Ctx& c) {
                moe_mod.decode(c,
                               nn::Tensor<const __nv_bfloat16>{
                                   reinterpret_cast<const __nv_bfloat16*>(d_x.get()), m, k_hidden},
                               d_idx.get(), d_wts.get(), d_conv_w.get(), d_cs.get(), d_out.get(),
                               d_hist.get(), nullptr, mws);
            };
            nn::Ctx mctx = nn::Ctx::measure();
            run_dec(mctx);
            DeviceArray<uint8_t> d_arena(std::max<std::size_t>(mctx.peak_bytes, 256u));
            nn::Ctx rctx = nn::Ctx::over(d_arena.get(), d_arena.bytes(), ctx.stream.get());
            run_dec(rctx);
            ctx.sync();

            const auto got_out = d_out.download();
            const auto got_hist = d_hist.download();
            SEPPIA_TEST_CHECK(std::all_of(got_out.begin(), got_out.end(),
                                          [](float v) { return std::isfinite(v); }));
            SEPPIA_TEST_CHECK(rel_l2_err(got_out, ref_out) < 0.05);
            SEPPIA_TEST_CHECK(rel_l2_err(got_hist, ref_hist) < 0.05);
        }

        const std::vector<int> pre_ts =
            cs.check_wide_prefill ? std::vector<int>{1, 25, 36} : std::vector<int>{1, 36};
        for (int t_len : pre_ts) {
            const std::vector<uint16_t> h_x = make_x(t_len);
            std::vector<float> h_logits(static_cast<std::size_t>(t_len) * k_experts, -10.0f);
            for (int r = 0; r < t_len; ++r) {
                for (int k = 0; k < k_top_k; ++k) {
                    const int e = (r * 3 + k) % k_active;
                    h_logits[static_cast<std::size_t>(r) * k_experts + e] =
                        2.0f - 0.1f * static_cast<float>(k);
                }
            }
            DeviceArray<uint16_t> d_x(h_x);
            DeviceArray<float> d_logits(h_logits);
            DeviceArray<uint16_t> d_out(static_cast<std::size_t>(t_len) * k_hidden);

            auto run_pre = [&](nn::Ctx& c) {
                moe_mod.prefill(c,
                                nn::Tensor<const __nv_bfloat16>{
                                    reinterpret_cast<const __nv_bfloat16*>(d_x.get()), t_len,
                                    k_hidden},
                                d_logits.get(),
                                nn::Tensor<__nv_bfloat16>{
                                    reinterpret_cast<__nv_bfloat16*>(d_out.get()), t_len,
                                    k_hidden});
            };
            nn::Ctx mctx = nn::Ctx::measure();
            run_pre(mctx);
            DeviceArray<uint8_t> d_arena(std::max<std::size_t>(mctx.peak_bytes, 256u));
            nn::Ctx rctx = nn::Ctx::over(d_arena.get(), d_arena.bytes(), ctx.stream.get());
            run_pre(rctx);
            ctx.sync();

            const auto got_u16 = d_out.download();
            std::vector<float> got_f(got_u16.size());
            for (std::size_t i = 0; i < got_u16.size(); ++i) got_f[i] = bf16_to_f32(got_u16[i]);
            SEPPIA_TEST_CHECK(std::all_of(got_f.begin(), got_f.end(),
                                          [](float v) { return std::isfinite(v); }));

            const int check_rows = std::min(t_len, 4);
            std::vector<double> ref_pre(static_cast<std::size_t>(check_rows) * k_hidden, 0.0);
            for (int r = 0; r < check_rows; ++r) {
                double wsum = 0.0;
                std::array<int, k_top_k> eids{};
                std::array<double, k_top_k> rw{};
                for (int k = 0; k < k_top_k; ++k) {
                    const int e = (r * 3 + k) % k_active;
                    eids[static_cast<std::size_t>(k)] = e;
                    const double s = 1.0 / (1.0 + std::exp(-(2.0 - 0.1 * k)));
                    rw[static_cast<std::size_t>(k)] = s;
                    wsum += s;
                }
                for (int k = 0; k < k_top_k; ++k) {
                    const int e = eids[static_cast<std::size_t>(k)];
                    const double wk = (rw[static_cast<std::size_t>(k)] / (wsum + 1e-20)) * 8.0;
                    std::vector<double> act(k_inter, 0.0);
                    for (int j = 0; j < k_inter; ++j) {
                        const float* wg = w13_f32.data() +
                                          (static_cast<std::size_t>(e) * 2 * k_inter + j) * k_hidden;
                        const float* wu =
                            w13_f32.data() +
                            (static_cast<std::size_t>(e) * 2 * k_inter + k_inter + j) * k_hidden;
                        double dg = 0.0;
                        double du = 0.0;
                        for (int c = 0; c < k_hidden; ++c) {
                            const double xv =
                                bf16_to_f32(h_x[static_cast<std::size_t>(r) * k_hidden + c]);
                            dg += static_cast<double>(wg[c]) * xv;
                            du += static_cast<double>(wu[c]) * xv;
                        }
                        act[static_cast<std::size_t>(j)] =
                            bf16_to_f32(f32_to_bf16(static_cast<float>(softcap_swiglu_f64(dg, du))));
                    }
                    for (int ch = 0; ch < k_hidden; ++ch) {
                        const float* wd = w2_f32.data() +
                                          (static_cast<std::size_t>(e) * k_hidden + ch) * k_inter;
                        double dd = 0.0;
                        for (int j = 0; j < k_inter; ++j) {
                            dd += static_cast<double>(wd[j]) * act[static_cast<std::size_t>(j)];
                        }
                        ref_pre[static_cast<std::size_t>(r) * k_hidden + ch] += wk * dd;
                    }
                }
            }
            std::vector<float> got_sub(got_f.begin(),
                                       got_f.begin() + static_cast<std::ptrdiff_t>(ref_pre.size()));
            const auto pre_pol = nn::moe_policy(sm34, ctx.paths);
            const bool uses_w4a4 =
                moe_mod.can_prefill_routed(t_len) &&
                (nn::pick_moe_prefill_gemm(ex.w13_format, ex.gate_up, true, t_len, pre_pol,
                                           shape) == nn::PrefillGemmKind::nvfp4 ||
                 nn::pick_moe_prefill_gemm(ex.w2_format, weights::GateUpLayout::interleaved, false,
                                           t_len, pre_pol, shape) == nn::PrefillGemmKind::nvfp4);
            SEPPIA_TEST_CHECK(rel_l2_err(got_sub, ref_pre) < (uses_w4a4 ? 0.22 : 0.06));
            if (uses_w4a4) {
                gpu::Paths no_w4a4_paths = ctx.paths;
                no_w4a4_paths.moe_mma = gpu::MoeMmaPath::bf16_dequant;
                nn::MoE moe_fp8 = moe_mod;
                moe_fp8.paths = &no_w4a4_paths;
                auto run_pre_fp8 = [&](nn::Ctx& c) {
                    moe_fp8.prefill(c,
                                    nn::Tensor<const __nv_bfloat16>{
                                        reinterpret_cast<const __nv_bfloat16*>(d_x.get()), t_len,
                                        k_hidden},
                                    d_logits.get(),
                                    nn::Tensor<__nv_bfloat16>{
                                        reinterpret_cast<__nv_bfloat16*>(d_out.get()), t_len,
                                        k_hidden});
                };
                nn::Ctx mf = nn::Ctx::measure();
                run_pre_fp8(mf);
                DeviceArray<uint8_t> d_af(std::max<std::size_t>(mf.peak_bytes, 256u));
                nn::Ctx rf = nn::Ctx::over(d_af.get(), d_af.bytes(), ctx.stream.get());
                run_pre_fp8(rf);
                ctx.sync();
                const auto fp8_u16 = d_out.download();
                std::vector<float> fp8_sub(ref_pre.size());
                for (std::size_t i = 0; i < fp8_sub.size(); ++i) fp8_sub[i] = bf16_to_f32(fp8_u16[i]);
                SEPPIA_TEST_CHECK(rel_l2_err(fp8_sub, ref_pre) < 0.06);
            }
        }
    }
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_moe_iq_dp4a", [] {
        GpuContext ctx;
        const weights::ExpertFormat fmts[] = {
            weights::ExpertFormat::iq1_s,  weights::ExpertFormat::iq1_m,
            weights::ExpertFormat::iq2_xxs, weights::ExpertFormat::iq2_xs,
            weights::ExpertFormat::iq2_s,  weights::ExpertFormat::iq3_xxs,
            weights::ExpertFormat::iq3_s,  weights::ExpertFormat::q2_k,
        };
        for (weights::ExpertFormat fmt : fmts) {
            test_format(ctx, fmt, weights::GateUpLayout::nongated, kmoe::MoeAct::squared_relu_tanh,
                        16.0f);
        }
        test_format(ctx, weights::ExpertFormat::iq1_s, weights::GateUpLayout::split,
                    kmoe::MoeAct::swiglu, 0.0f);
        test_format(ctx, weights::ExpertFormat::iq2_s, weights::GateUpLayout::interleaved,
                    kmoe::MoeAct::swiglu, 0.0f);
        test_spilled_nongated_gguf_formats(ctx);
        test_inkling2_outer_factor_experts(ctx);
    });
}
