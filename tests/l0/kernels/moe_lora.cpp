#include "l0_harness.h"
#include "cuda/arena.h"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/moe/moe.h"
#include "nn/ctx.h"
#include "nn/moe.h"

#include <cstring>
#include <random>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace moe = seppia::kernels::moe;

float swiglu_ref(float gate, float up, bool softcap) {
    float g = gate;
    if (softcap) g = 15.0f * std::tanh(g / 15.0f);
    const float sig = 1.0f / (1.0f + std::exp(-g));
    return (g * sig) * up;
}

void run_moe_lora_case(const GpuContext& ctx, bool broadcast, bool softcap, bool with_conv,
                       bool with_tree, int m_dec, int prefill_tokens, int kR = 32) {
    constexpr int kH = 2304;
    constexpr int kI = 1152;
    constexpr int kE = 128;
    constexpr int kK = 8;
    const moe::Shape shape{kH, kI, kE, kK, softcap};
    const cudaStream_t stream = ctx.stream.get();

    std::mt19937 rng(broadcast ? 101u : 202u);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::uniform_real_distribution<float> small(-0.08f, 0.08f);

    const std::size_t w13_code_bytes = std::size_t{kE} * (2 * kI) * (kH / 2);
    const std::size_t w13_sc_bytes = std::size_t{kE} * (2 * kI) * (kH / 16);
    const std::size_t w2_code_bytes = std::size_t{kE} * kH * (kI / 2);
    const std::size_t w2_sc_bytes = std::size_t{kE} * kH * (kI / 16);

    std::vector<uint8_t> w13_codes(w13_code_bytes, 0x22u);
    std::vector<uint8_t> w13_scales(w13_sc_bytes, 0x38u);
    std::vector<float> w13_fac(kE, 0.005f);
    std::vector<uint8_t> w2_codes(w2_code_bytes, 0x22u);
    std::vector<uint8_t> w2_scales(w2_sc_bytes, 0x38u);
    std::vector<float> w2_fac(kE, 0.005f);

    for (int e = 0; e < kE; ++e) {
        w13_fac[e] = 0.004f + 0.0001f * static_cast<float>(e % 17);
        w2_fac[e] = 0.004f + 0.0001f * static_cast<float>((e + 5) % 13);
    }

    DeviceArray<uint8_t> d_w13_c(w13_codes), d_w13_s(w13_scales);
    DeviceArray<float> d_w13_f(w13_fac);
    DeviceArray<uint8_t> d_w2_c(w2_codes), d_w2_s(w2_scales);
    DeviceArray<float> d_w2_f(w2_fac);

    weights::Expert expert{};
    expert.w13 = d_w13_c.get();
    expert.w13_scale = d_w13_s.get();
    expert.w13_factor = d_w13_f.get();
    expert.w2 = d_w2_c.get();
    expert.w2_scale = d_w2_s.get();
    expert.w2_factor = d_w2_f.get();
    expert.w13_format = weights::QuantFormat::nvfp4;
    expert.w2_format = weights::QuantFormat::nvfp4;
    expert.gate_up = weights::GateUpLayout::interleaved;

    const int ea_up = broadcast ? 1 : kE;
    const int eb_up = kE;
    const int ea_dn = kE;
    const int eb_dn = broadcast ? 1 : kE;

    auto make_bf16 = [&](std::size_t n) {
        std::vector<uint16_t> v(n);
        for (std::size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(small(rng));
        return v;
    };

    const std::vector<uint16_t> w1_a = make_bf16(std::size_t(ea_up) * kR * kH);
    const std::vector<uint16_t> w1_b = make_bf16(std::size_t(eb_up) * kI * kR);
    const std::vector<uint16_t> w3_a = make_bf16(std::size_t(ea_up) * kR * kH);
    const std::vector<uint16_t> w3_b = make_bf16(std::size_t(eb_up) * kI * kR);
    const std::vector<uint16_t> w2_a = make_bf16(std::size_t(ea_dn) * kR * kI);
    const std::vector<uint16_t> w2_b = make_bf16(std::size_t(eb_dn) * kH * kR);

    DeviceArray<uint16_t> d_w1_a(w1_a), d_w1_b(w1_b), d_w3_a(w3_a), d_w3_b(w3_b), d_w2_a(w2_a),
        d_w2_b(w2_b);

    const float sc1 = 0.75f;
    const float sc3 = 0.65f;
    const float sc2 = 0.85f;
    moe::ExpertLora lora{};
    lora.w1[0] = moe::LoraProj{d_w1_a.get(), d_w1_b.get(), ea_up, eb_up, kR, sc1};
    lora.n_w1 = 1;
    lora.w3[0] = moe::LoraProj{d_w3_a.get(), d_w3_b.get(), ea_up, eb_up, kR, sc3};
    lora.n_w3 = 1;
    lora.w2[0] = moe::LoraProj{d_w2_a.get(), d_w2_b.get(), ea_dn, eb_dn, kR, sc2};
    lora.n_w2 = 1;

    nn::MoE mod{};
    mod.experts = expert;
    mod.lora = &lora;
    mod.facts = &ctx.facts;
    mod.paths = &ctx.paths;
    mod.shape = shape;

    auto cpu_moe_tokens = [&](const std::vector<uint16_t>& x_bf16, int toks,
                              const std::vector<int32_t>& idx, const std::vector<float>& wts) {
        std::vector<float> out(std::size_t(toks) * kH, 0.0f);
        for (int t = 0; t < toks; ++t) {
            double xsum = 0.0;
            for (int c = 0; c < kH; ++c) xsum += bf16_to_f32(x_bf16[std::size_t(t) * kH + c]);
            for (int k = 0; k < kK; ++k) {
                const int e = idx[std::size_t(t) * kK + k];
                const float wt = wts[std::size_t(t) * kK + k];
                const int ea1 = ea_up == 1 ? 0 : e;
                const int eb1 = eb_up == 1 ? 0 : e;
                const int ea2 = ea_dn == 1 ? 0 : e;
                const int eb2 = eb_dn == 1 ? 0 : e;

                std::vector<double> z1(kR, 0.0), z3(kR, 0.0);
                for (int r = 0; r < kR; ++r) {
                    double s1 = 0.0, s3 = 0.0;
                    for (int c = 0; c < kH; ++c) {
                        const double xv = bf16_to_f32(x_bf16[std::size_t(t) * kH + c]);
                        s1 += bf16_to_f32(w1_a[(std::size_t(ea1) * kR + r) * kH + c]) * xv;
                        s3 += bf16_to_f32(w3_a[(std::size_t(ea1) * kR + r) * kH + c]) * xv;
                    }
                    z1[r] = s1;
                    z3[r] = s3;
                }
                const double base_gu = xsum * static_cast<double>(w13_fac[e]);
                std::vector<float> act(kI);
                double asum = 0.0;
                for (int i = 0; i < kI; ++i) {
                    double dg = 0.0, du = 0.0;
                    for (int r = 0; r < kR; ++r) {
                        dg += bf16_to_f32(w1_b[(std::size_t(eb1) * kI + i) * kR + r]) * z1[r];
                        du += bf16_to_f32(w3_b[(std::size_t(eb1) * kI + i) * kR + r]) * z3[r];
                    }
                    const float g = static_cast<float>(base_gu + dg * sc1);
                    const float u = static_cast<float>(base_gu + du * sc3);
                    act[i] = round_bf16_f32(swiglu_ref(g, u, softcap));
                    asum += act[i];
                }
                std::vector<double> z2(kR, 0.0);
                for (int r = 0; r < kR; ++r) {
                    double s2 = 0.0;
                    for (int i = 0; i < kI; ++i) {
                        s2 += bf16_to_f32(w2_a[(std::size_t(ea2) * kR + r) * kI + i]) * act[i];
                    }
                    z2[r] = s2;
                }
                const double base_dn = asum * static_cast<double>(w2_fac[e]);
                for (int h = 0; h < kH; ++h) {
                    double dd = 0.0;
                    for (int r = 0; r < kR; ++r) {
                        dd += bf16_to_f32(w2_b[(std::size_t(eb2) * kH + h) * kR + r]) * z2[r];
                    }
                    out[std::size_t(t) * kH + h] += wt * static_cast<float>(base_dn + dd * sc2);
                }
            }
        }
        return out;
    };

    {
        std::vector<uint16_t> x_h(std::size_t(m_dec) * kH);
        for (auto& v : x_h) v = f32_to_bf16(dist(rng));
        std::vector<int32_t> idx_h(std::size_t(m_dec) * kK);
        std::vector<float> wts_h(std::size_t(m_dec) * kK);
        for (int t = 0; t < m_dec; ++t) {
            for (int k = 0; k < kK; ++k) {
                idx_h[std::size_t(t) * kK + k] = (t * 13 + k * 7) % kE;
                wts_h[std::size_t(t) * kK + k] = 0.1f + 0.05f * static_cast<float>(k);
            }
        }
        std::vector<float> conv_w_h(4 * kH, 0.0f);
        std::vector<float> conv_st_h(3 * kH, 0.0f);
        std::vector<uint64_t> tree_h(m_dec, uint64_t{0});
        if (with_conv) {
            for (auto& v : conv_w_h) v = small(rng);
            for (auto& v : conv_st_h) v = small(rng);
        }
        if (with_tree) {
            for (int t = 1; t < m_dec; ++t) tree_h[t] = (uint64_t{1} << t) - uint64_t{1};
        }

        DeviceArray<uint16_t> d_x(x_h);
        DeviceArray<int32_t> d_idx(idx_h);
        DeviceArray<float> d_wts(wts_h), d_cw(conv_w_h), d_cs(conv_st_h);
        DeviceArray<uint64_t> d_tree(tree_h);
        DeviceArray<float> d_out(std::size_t(m_dec) * kH);

        const auto wb = mod.workspace_bytes(m_dec, 0);
        auto d_cnt = DeviceArray<uint32_t>::zeroed(
            std::max<std::size_t>(wb.counter_bytes, 256u) / sizeof(uint32_t));
        moe::Workspace mws{};
        mws.counters = d_cnt.get();
        mws.counter_bytes = d_cnt.bytes();

        nn::Ctx measure = nn::Ctx::measure();
        mod.decode(measure, nn::MoeDecodeArgs{
                                .x = {nullptr, m_dec, kH},
                                .conv_w = with_conv ? d_cw.get() : nullptr,
                                .conv_state = with_conv ? d_cs.get() : nullptr,
                                .tree_mask = with_tree ? d_tree.get() : nullptr,
                                .ws = mws,
                            });
        cuda::DeviceBuffer arena_buf(std::max<std::size_t>(measure.peak_bytes, 256u));
        CUDA_CHECK(cudaMemsetAsync(arena_buf.data(), 0xA5, arena_buf.bytes(), stream));
        nn::Ctx run_ctx = nn::Ctx::over(arena_buf.data(), arena_buf.bytes(), stream);
        mod.decode(run_ctx, nn::MoeDecodeArgs{
                                .x = {reinterpret_cast<const __nv_bfloat16*>(d_x.get()), m_dec, kH},
                                .idx = d_idx.get(),
                                .wts = d_wts.get(),
                                .out_f32 = d_out.get(),
                                .conv_w = with_conv ? d_cw.get() : nullptr,
                                .conv_state = with_conv ? d_cs.get() : nullptr,
                                .tree_mask = with_tree ? d_tree.get() : nullptr,
                                .ws = mws,
                            });
        ctx.sync();

        const std::vector<float> got = d_out.download();
        std::vector<float> ref = cpu_moe_tokens(x_h, m_dec, idx_h, wts_h);
        if (with_conv) {
            std::vector<float> conv_ref(std::size_t(m_dec) * kH, 0.0f);
            for (int ch = 0; ch < kH; ++ch) {
                const float w0 = conv_w_h[4 * ch + 0];
                const float w1 = conv_w_h[4 * ch + 1];
                const float w2 = conv_w_h[4 * ch + 2];
                const float w3 = conv_w_h[4 * ch + 3];
                std::vector<float> ext(3 + m_dec);
                ext[0] = conv_st_h[ch];
                ext[1] = conv_st_h[kH + ch];
                ext[2] = conv_st_h[2 * kH + ch];
                for (int mm = 0; mm < m_dec; ++mm) ext[3 + mm] = ref[std::size_t(mm) * kH + ch];
                for (int mm = 0; mm < m_dec; ++mm) {
                    const float y = (ext[mm] * w0 + ext[mm + 1] * w1 + ext[mm + 2] * w2 +
                                     ext[mm + 3] * (1.0f + w3)) /
                                    std::sqrt(5.0f);
                    conv_ref[std::size_t(mm) * kH + ch] = y;
                }
            }
            ref = std::move(conv_ref);
        }

        float max_abs = 0.0f;
        float max_ref = 0.0f;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            max_abs = std::max(max_abs, std::abs(got[i] - ref[i]));
            max_ref = std::max(max_ref, std::abs(ref[i]));
        }
        std::printf("  decode bcast=%d softcap=%d conv=%d tree=%d m=%d: max_abs=%.5f peak=%.4f\n",
                    int(broadcast), int(softcap), int(with_conv), int(with_tree), m_dec, max_abs,
                    max_ref);
        SEPPIA_TEST_CHECK(max_abs < std::max(0.05f, 0.03f * max_ref));
    }

    if (prefill_tokens > 0) {
        std::vector<uint16_t> x_h(std::size_t(prefill_tokens) * kH);
        for (auto& v : x_h) v = f32_to_bf16(dist(rng));
        std::vector<float> rlog_h(std::size_t(prefill_tokens) * kE);
        for (int t = 0; t < prefill_tokens; ++t) {
            for (int e = 0; e < kE; ++e) {
                rlog_h[std::size_t(t) * kE + e] = -5.0f;
            }
            for (int k = 0; k < kK; ++k) {
                const int e = (t * 11 + k * 5) % kE;
                rlog_h[std::size_t(t) * kE + e] = 2.0f + 0.1f * static_cast<float>(k);
            }
        }
        std::vector<float> rbias_h(kE, 0.0f);

        DeviceArray<uint16_t> d_x(x_h);
        DeviceArray<float> d_rl(rlog_h), d_rb(rbias_h);
        DeviceArray<uint16_t> d_out(std::size_t(prefill_tokens) * kH);
        DeviceArray<int32_t> d_idx_chk(std::size_t(prefill_tokens) * kK);
        DeviceArray<float> d_wts_chk(std::size_t(prefill_tokens) * kK);

        mod.router_bias = d_rb.get();
        nn::Ctx measure = nn::Ctx::measure();
        mod.prefill(measure, nn::MoePrefillArgs{
                                 .x = {nullptr, prefill_tokens, kH},
                                 .router_logits = {nullptr, prefill_tokens, kE},
                                 .out = {nullptr, prefill_tokens, kH},
                             });
        cuda::DeviceBuffer arena_buf(std::max<std::size_t>(measure.peak_bytes, 256u));
        CUDA_CHECK(cudaMemsetAsync(arena_buf.data(), 0xA5, arena_buf.bytes(), stream));
        nn::Ctx run_ctx = nn::Ctx::over(arena_buf.data(), arena_buf.bytes(), stream);
        mod.prefill(run_ctx, nn::MoePrefillArgs{
                                 .x = {reinterpret_cast<const __nv_bfloat16*>(d_x.get()),
                                       prefill_tokens, kH},
                                 .router_logits = {d_rl.get(), prefill_tokens, kE},
                                 .out = {reinterpret_cast<__nv_bfloat16*>(d_out.get()),
                                         prefill_tokens, kH},
                             });

        moe::topk(d_rl.get(), d_rb.get(), prefill_tokens, d_idx_chk.get(), d_wts_chk.get(), nullptr,
                  stream, shape, RouterScore::sigmoid);
        ctx.sync();
        const auto idx_h = d_idx_chk.download();
        const auto wts_h = d_wts_chk.download();
        const auto got_u16 = d_out.download();
        const std::vector<float> ref = cpu_moe_tokens(x_h, prefill_tokens, idx_h, wts_h);

        float max_abs = 0.0f;
        float max_ref = 0.0f;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            const float g = bf16_to_f32(got_u16[i]);
            max_abs = std::max(max_abs, std::abs(g - ref[i]));
            max_ref = std::max(max_ref, std::abs(ref[i]));
        }
        std::printf("  prefill bcast=%d softcap=%d toks=%d: max_abs=%.5f peak=%.4f\n",
                    int(broadcast), int(softcap), prefill_tokens, max_abs, max_ref);
        SEPPIA_TEST_CHECK(max_abs < std::max(0.06f, 0.04f * max_ref));
    }
}

void run_moe_lora_s8tc_case(const GpuContext& ctx, weights::QuantFormat fmt,
                            weights::GateUpLayout gate_up, bool softcap, int m_dec,
                            int prefill_tokens, int kR = 16) {
    constexpr int kH = 2048;
    constexpr int kI = 512;
    constexpr int kE = 16;
    constexpr int kK = 8;
    const moe::Shape shape{kH, kI, kE, kK, softcap};
    const cudaStream_t stream = ctx.stream.get();

    std::mt19937 rng(fmt == weights::QuantFormat::iq4_xs ? 303u : 404u);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::uniform_real_distribution<float> small(-0.06f, 0.06f);

    auto make_kquant_raw = [&](int rows, int cols) {
        const std::size_t blk_b = (fmt == weights::QuantFormat::iq4_xs)
                                      ? sizeof(kernels::BlockIQ4_XS)
                                      : sizeof(kernels::BlockQ4_K);
        const std::size_t row_b = static_cast<std::size_t>(cols / 256) * blk_b;
        std::vector<uint8_t> raw(static_cast<std::size_t>(kE) * rows * row_b);
        for (int e = 0; e < kE; ++e) {
            for (int r = 0; r < rows; ++r) {
                uint8_t* rp = raw.data() + (static_cast<std::size_t>(e) * rows + r) * row_b;
                for (int b = 0; b < cols / 256; ++b) {
                    if (fmt == weights::QuantFormat::iq4_xs) {
                        kernels::BlockIQ4_XS blk{};
                        blk.d = f32_to_f16(0.0004f);
                        blk.scales_h = static_cast<uint16_t>(rng() & 0xFFFFu);
                        for (uint8_t& sl : blk.scales_l) sl = static_cast<uint8_t>(rng() & 0xFFu);
                        for (uint8_t& q : blk.qs) q = static_cast<uint8_t>(rng() & 0xFFu);
                        std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
                    } else {
                        kernels::BlockQ4_K blk{};
                        blk.d = f32_to_f16(0.004f);
                        blk.dmin = f32_to_f16(0.002f);
                        for (uint8_t& sc : blk.scales) sc = static_cast<uint8_t>(rng() & 0xFFu);
                        for (uint8_t& q : blk.qs) q = static_cast<uint8_t>(rng() & 0xFFu);
                        std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
                    }
                }
            }
        }
        return raw;
    };

    const std::vector<uint8_t> w13_raw = make_kquant_raw(2 * kI, kH);
    const std::vector<uint8_t> w2_raw = make_kquant_raw(kH, kI);
    DeviceArray<uint8_t> d_w13_rm(w13_raw), d_w2_rm(w2_raw);
    DeviceArray<uint8_t> d_w13_s8(w13_raw), d_w2_s8(w2_raw);
    moe::repack_s8tc_inplace(d_w13_s8.get(), kE, 2 * kI, kH, fmt, stream);
    moe::repack_s8tc_inplace(d_w2_s8.get(), kE, kH, kI, fmt, stream);

    auto make_bf16 = [&](std::size_t n) {
        std::vector<uint16_t> v(n);
        for (std::size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(small(rng));
        return v;
    };
    DeviceArray<uint16_t> d_w1_a(make_bf16(std::size_t(kE) * kR * kH));
    DeviceArray<uint16_t> d_w1_b(make_bf16(std::size_t(kE) * kI * kR));
    DeviceArray<uint16_t> d_w3_a(make_bf16(std::size_t(kE) * kR * kH));
    DeviceArray<uint16_t> d_w3_b(make_bf16(std::size_t(kE) * kI * kR));
    DeviceArray<uint16_t> d_w2_a(make_bf16(std::size_t(kE) * kR * kI));
    DeviceArray<uint16_t> d_w2_b(make_bf16(std::size_t(kE) * kH * kR));

    moe::ExpertLora lora{};
    lora.w1[0] = moe::LoraProj{d_w1_a.get(), d_w1_b.get(), kE, kE, kR, 0.7f};
    lora.n_w1 = 1;
    lora.w3[0] = moe::LoraProj{d_w3_a.get(), d_w3_b.get(), kE, kE, kR, 0.6f};
    lora.n_w3 = 1;
    lora.w2[0] = moe::LoraProj{d_w2_a.get(), d_w2_b.get(), kE, kE, kR, 0.8f};
    lora.n_w2 = 1;

    auto make_mod = [&](bool s8tc) {
        weights::Expert ex{};
        ex.w13 = s8tc ? d_w13_s8.get() : d_w13_rm.get();
        ex.w2 = s8tc ? d_w2_s8.get() : d_w2_rm.get();
        ex.w13_format = fmt;
        ex.w2_format = fmt;
        ex.gate_up = gate_up;
        ex.w13_layout = s8tc ? weights::ExpertLayout::s8tc_16x256 : weights::ExpertLayout::row_major;
        ex.w2_layout = s8tc ? weights::ExpertLayout::s8tc_16x256 : weights::ExpertLayout::row_major;
        nn::MoE mod{};
        mod.experts = ex;
        mod.lora = &lora;
        mod.facts = &ctx.facts;
        mod.paths = &ctx.paths;
        mod.shape = shape;
        return mod;
    };

    const nn::MoE mod_rm = make_mod(false);
    const nn::MoE mod_s8 = make_mod(true);

    {
        std::vector<uint16_t> x_h(std::size_t(m_dec) * kH);
        for (auto& v : x_h) v = f32_to_bf16(dist(rng));
        std::vector<int32_t> idx_h(std::size_t(m_dec) * kK);
        std::vector<float> wts_h(std::size_t(m_dec) * kK);
        for (int t = 0; t < m_dec; ++t) {
            for (int k = 0; k < kK; ++k) {
                idx_h[std::size_t(t) * kK + k] = (t * 3 + k) % kE;
                wts_h[std::size_t(t) * kK + k] = 0.1f + 0.02f * static_cast<float>(k);
            }
        }
        DeviceArray<uint16_t> d_x(x_h);
        DeviceArray<int32_t> d_idx(idx_h);
        DeviceArray<float> d_wts(wts_h);

        auto run_dec = [&](const nn::MoE& mod) {
            DeviceArray<float> d_out(std::size_t(m_dec) * kH);
            const auto wb = mod.workspace_bytes(m_dec, 0);
            DeviceArray<uint32_t> d_cnt(std::max<std::size_t>(wb.counter_bytes, 256u) /
                                        sizeof(uint32_t));
            CUDA_CHECK(cudaMemsetAsync(d_cnt.get(), 0, d_cnt.bytes(), stream));
            moe::Workspace mws{};
            mws.counters = d_cnt.get();
            mws.counter_bytes = d_cnt.bytes();
            nn::Ctx measure = nn::Ctx::measure();
            mod.decode(measure, nn::MoeDecodeArgs{.x = {nullptr, m_dec, kH}, .ws = mws});
            cuda::DeviceBuffer arena_buf(std::max<std::size_t>(measure.peak_bytes, 256u));
            nn::Ctx run_ctx = nn::Ctx::over(arena_buf.data(), arena_buf.bytes(), stream);
            mod.decode(run_ctx, nn::MoeDecodeArgs{
                                    .x = {reinterpret_cast<const __nv_bfloat16*>(d_x.get()), m_dec,
                                          kH},
                                    .idx = d_idx.get(),
                                    .wts = d_wts.get(),
                                    .out_f32 = d_out.get(),
                                    .ws = mws,
                                });
            ctx.sync();
            return d_out.download();
        };

        const std::vector<float> ref = run_dec(mod_rm);
        const std::vector<float> got = run_dec(mod_s8);
        double num = 0.0, den = 0.0;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
            num += d * d;
            den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
        }
        const double rel = std::sqrt(num / std::max(den, 1e-12));
        std::printf("  s8tc lora decode %.*s %s m=%d: rel_l2=%.5f\n",
                    static_cast<int>(weights::name_of(fmt).size()), weights::name_of(fmt).data(),
                    gate_up == weights::GateUpLayout::split ? "split" : "inter", m_dec, rel);
        SEPPIA_TEST_CHECK(rel < 0.035);
    }

    if (prefill_tokens > 0) {
        std::vector<uint16_t> x_h(std::size_t(prefill_tokens) * kH);
        for (auto& v : x_h) v = f32_to_bf16(dist(rng));
        std::vector<float> rlog_h(std::size_t(prefill_tokens) * kE, -5.0f);
        for (int t = 0; t < prefill_tokens; ++t) {
            for (int k = 0; k < kK; ++k) {
                rlog_h[std::size_t(t) * kE + ((t * 5 + k) % kE)] =
                    2.0f + 0.1f * static_cast<float>(k);
            }
        }
        DeviceArray<uint16_t> d_x(x_h);
        DeviceArray<float> d_rl(rlog_h);

        auto run_pre = [&](const nn::MoE& mod) {
            DeviceArray<uint16_t> d_out(std::size_t(prefill_tokens) * kH);
            nn::Ctx measure = nn::Ctx::measure();
            mod.prefill(measure, nn::MoePrefillArgs{
                                     .x = {nullptr, prefill_tokens, kH},
                                     .router_logits = {nullptr, prefill_tokens, kE},
                                     .out = {nullptr, prefill_tokens, kH},
                                 });
            cuda::DeviceBuffer arena_buf(std::max<std::size_t>(measure.peak_bytes, 256u));
            nn::Ctx run_ctx = nn::Ctx::over(arena_buf.data(), arena_buf.bytes(), stream);
            mod.prefill(run_ctx, nn::MoePrefillArgs{
                                     .x = {reinterpret_cast<const __nv_bfloat16*>(d_x.get()),
                                           prefill_tokens, kH},
                                     .router_logits = {d_rl.get(), prefill_tokens, kE},
                                     .out = {reinterpret_cast<__nv_bfloat16*>(d_out.get()),
                                             prefill_tokens, kH},
                                 });
            ctx.sync();
            return d_out.download();
        };

        const auto ref = run_pre(mod_rm);
        const auto got = run_pre(mod_s8);
        float max_abs = 0.0f;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            max_abs = std::max(max_abs, std::abs(bf16_to_f32(got[i]) - bf16_to_f32(ref[i])));
        }
        std::printf("  s8tc lora prefill %.*s %s toks=%d: max_abs=%.5f\n",
                    static_cast<int>(weights::name_of(fmt).size()), weights::name_of(fmt).data(),
                    gate_up == weights::GateUpLayout::split ? "split" : "inter", prefill_tokens,
                    max_abs);
        SEPPIA_TEST_CHECK(max_abs <= 0.03f);
    }
}

void test_moe_lora_over_65535_pairs(const GpuContext& ctx, bool fast) {
    constexpr int kH = 64;
    constexpr int kI = 64;
    constexpr int kE = 4;
    constexpr int kK = 8;
    const int kR = fast ? 1 : 8;
    constexpr int kTokens = 8193;
    constexpr int kPairs = kTokens * kK;
    static_assert(kPairs == 65544 && kPairs > 65535);
    const moe::Shape shape{kH, kI, kE, kK, false};
    const cudaStream_t stream = ctx.stream.get();

    std::vector<uint16_t> x_h(static_cast<std::size_t>(kTokens) * kH, f32_to_bf16(0.25f));
    std::vector<uint16_t> act_h(static_cast<std::size_t>(kPairs) * kI, f32_to_bf16(0.5f));
    for (int t : {0, 8191, 8192}) {
        for (int c = 0; c < kH; ++c) {
            x_h[static_cast<std::size_t>(t) * kH + c] =
                f32_to_bf16(0.125f * static_cast<float>(1 + (t & 3)));
        }
    }
    std::vector<int32_t> idx_h(static_cast<std::size_t>(kPairs));
    std::vector<float> wts_h(static_cast<std::size_t>(kPairs), 0.125f);
    for (int t = 0; t < kTokens; ++t) {
        for (int k = 0; k < kK; ++k) {
            idx_h[static_cast<std::size_t>(t) * kK + k] = (t + k) % kE;
        }
    }

    std::vector<uint16_t> w1_a(static_cast<std::size_t>(kE) * kR * kH, f32_to_bf16(0.25f));
    std::vector<uint16_t> w1_b(static_cast<std::size_t>(kE) * kI * kR, f32_to_bf16(0.5f));
    std::vector<uint16_t> w3_a(static_cast<std::size_t>(kE) * kR * kH, f32_to_bf16(0.125f));
    std::vector<uint16_t> w3_b(static_cast<std::size_t>(kE) * kI * kR, f32_to_bf16(0.25f));
    std::vector<uint16_t> w2_a(static_cast<std::size_t>(kE) * kR * kI, f32_to_bf16(0.25f));
    std::vector<uint16_t> w2_b(static_cast<std::size_t>(kE) * kH * kR, f32_to_bf16(0.5f));
    for (int e = 0; e < kE; ++e) {
        const float ef = 0.25f * static_cast<float>(e + 1);
        for (int r = 0; r < kR; ++r) {
            for (int c = 0; c < kH; ++c) {
                w1_a[(static_cast<std::size_t>(e) * kR + r) * kH + c] = f32_to_bf16(ef);
            }
            for (int i = 0; i < kI; ++i) {
                w2_a[(static_cast<std::size_t>(e) * kR + r) * kI + i] = f32_to_bf16(ef);
            }
        }
    }

    DeviceArray<uint16_t> d_x(x_h), d_act(act_h), d_out(static_cast<std::size_t>(kTokens) * kH);
    d_out.zero(stream);
    DeviceArray<uint16_t> d_w1_a(w1_a), d_w1_b(w1_b), d_w3_a(w3_a), d_w3_b(w3_b), d_w2_a(w2_a),
        d_w2_b(w2_b);
    DeviceArray<int32_t> d_idx(idx_h), d_slot_to_pos(static_cast<std::size_t>(kPairs));
    DeviceArray<float> d_wts(wts_h);
    DeviceArray<float2> d_delta(static_cast<std::size_t>(kPairs) * kI);
    DeviceArray<float> d_z(static_cast<std::size_t>(kPairs) * kR);
    DeviceArray<float> d_zsum(static_cast<std::size_t>(kTokens) * kR);

    std::vector<int32_t> pair_token_h(static_cast<std::size_t>(kPairs));
    std::vector<int32_t> pair_dst_h(static_cast<std::size_t>(kPairs));
    for (int p = 0; p < kPairs; ++p) {
        pair_token_h[static_cast<std::size_t>(p)] = p / kK;
        pair_dst_h[static_cast<std::size_t>(p)] = p;
    }
    DeviceArray<int32_t> d_pt(pair_token_h), d_pd(pair_dst_h);
    moe::RouteWork work{};
    work.pair_token = d_pt.get();
    work.pair_dst = d_pd.get();
    work.shape = shape;

    moe::ExpertLora lora{};
    lora.w1[0] = moe::LoraProj{d_w1_a.get(), d_w1_b.get(), kE, kE, kR, 1.0f};
    lora.n_w1 = 1;
    lora.w3[0] = moe::LoraProj{d_w3_a.get(), d_w3_b.get(), kE, kE, kR, 1.0f};
    lora.n_w3 = 1;
    lora.w2[0] = moe::LoraProj{d_w2_a.get(), d_w2_b.get(), kE, kE, kR, 1.0f};
    lora.n_w2 = 1;

    moe::lora_gate_up_prefill(d_x.get(), kTokens, d_idx.get(), work, lora,
                              reinterpret_cast<Float2*>(d_delta.get()), d_z.get(), shape, stream);
    moe::lora_down_prefill(d_act.get(), kTokens, d_idx.get(), d_wts.get(), work, lora, d_out.get(),
                           d_slot_to_pos.get(), d_z.get(), d_zsum.get(), shape, stream);
    ctx.sync();

    const auto delta_h = d_delta.download();
    const auto out_h = d_out.download();
    for (int p : {0, 65535, 65536, 65543}) {
        const int t = p / kK;
        const int e = idx_h[static_cast<std::size_t>(p)];
        const float xv = bf16_to_f32(x_h[static_cast<std::size_t>(t) * kH]);
        const float ef = 0.25f * static_cast<float>(e + 1);
        const float ref_g = (xv * ef * static_cast<float>(kH)) * (0.5f * static_cast<float>(kR));
        const float ref_u = (xv * 0.125f * static_cast<float>(kH)) * (0.25f * static_cast<float>(kR));
        const float2 got = delta_h[static_cast<std::size_t>(p) * kI];
        SEPPIA_TEST_CHECK(std::abs(got.x - ref_g) < 1e-2f);
        SEPPIA_TEST_CHECK(std::abs(got.y - ref_u) < 1e-2f);
    }
    for (int t : {0, 8191, 8192}) {
        float ref_d = 0.0f;
        for (int k = 0; k < kK; ++k) {
            const int e = idx_h[static_cast<std::size_t>(t) * kK + k];
            const float ef = 0.25f * static_cast<float>(e + 1);
            ref_d += 0.125f * (0.5f * ef * static_cast<float>(kI)) * (0.5f * static_cast<float>(kR));
        }
        const float got = bf16_to_f32(out_h[static_cast<std::size_t>(t) * kH]);
        SEPPIA_TEST_CHECK(std::abs(got - ref_d) < 0.25f);
    }
    std::printf("  moe_lora_over_65535_pairs (pairs=%d): PASS\n", kPairs);
}

void test_moe_lora_inactive_slots_and_wide_m(const GpuContext& ctx) {
    constexpr int kH = 128;
    constexpr int kI = 64;
    constexpr int kE = 4;
    constexpr int kK = 2;
    constexpr int kR = 8;
    constexpr int kM = 12;

    moe::Shape shape{};
    shape.hidden = kH;
    shape.inter = kI;
    shape.experts = kE;
    shape.top_k = kK;

    std::vector<uint16_t> x_h(static_cast<std::size_t>(kM) * kH, f32_to_bf16(0.5f));
    std::vector<uint16_t> a1_h(static_cast<std::size_t>(kR) * kH, f32_to_bf16(0.25f));
    std::vector<uint16_t> a3_h(static_cast<std::size_t>(kR) * kH, f32_to_bf16(0.5f));
    std::vector<uint16_t> b1_h(static_cast<std::size_t>(kE) * kI * kR);
    std::vector<uint16_t> b3_h(static_cast<std::size_t>(kE) * kI * kR);
    for (int e = 0; e < kE; ++e) {
        const uint16_t v1 = f32_to_bf16(0.25f * static_cast<float>(e + 1));
        const uint16_t v3 = f32_to_bf16(0.125f * static_cast<float>(e + 1));
        for (int i = 0; i < kI * kR; ++i) {
            b1_h[static_cast<std::size_t>(e) * kI * kR + i] = v1;
            b3_h[static_cast<std::size_t>(e) * kI * kR + i] = v3;
        }
    }

    std::vector<int32_t> idx_h(static_cast<std::size_t>(kM) * kK, -1);
    std::vector<float> wts_h(static_cast<std::size_t>(kM) * kK, 0.0f);
    for (int m = 0; m < kM; ++m) {
        if (m % 3 == 2) continue;
        idx_h[static_cast<std::size_t>(m) * kK + 0] = m % kE;
        idx_h[static_cast<std::size_t>(m) * kK + 1] = (m + 1) % kE;
        wts_h[static_cast<std::size_t>(m) * kK + 0] = 0.6f;
        wts_h[static_cast<std::size_t>(m) * kK + 1] = 0.4f;
    }

    DeviceArray<uint16_t> d_x(x_h), d_a1(a1_h), d_a3(a3_h), d_b1(b1_h), d_b3(b3_h);
    DeviceArray<int32_t> d_idx(idx_h);
    DeviceArray<float> d_wts(wts_h);
    DeviceArray<float2> d_delta(static_cast<std::size_t>(kM) * kK * kI);
    DeviceArray<float> d_z_up(static_cast<std::size_t>(kM) * kK * kR);

    moe::ExpertLora lora{};
    lora.n_w1 = 1;
    lora.w1[0] = {d_a1.get(), d_b1.get(), 1, kE, kR, 1.0f};
    lora.n_w3 = 1;
    lora.w3[0] = {d_a3.get(), d_b3.get(), 1, kE, kR, 1.0f};
    moe::lora_gate_up_decode(d_x.get(), kM, d_idx.get(), lora,
                             reinterpret_cast<Float2*>(d_delta.get()), d_z_up.get(), shape,
                             ctx.stream.get());
    ctx.sync();

    const auto delta_h = d_delta.download();
    for (int p = 0; p < kM * kK; ++p) {
        const int e = idx_h[static_cast<std::size_t>(p)];
        const float2 d0 = delta_h[static_cast<std::size_t>(p) * kI];
        if (e < 0) {
            SEPPIA_TEST_EQ(d0.x, 0.0f);
            SEPPIA_TEST_EQ(d0.y, 0.0f);
        } else {
            const float exp1 = (0.5f * 0.25f * kH) * (0.25f * static_cast<float>(e + 1)) * kR;
            const float exp3 = (0.5f * 0.5f * kH) * (0.125f * static_cast<float>(e + 1)) * kR;
            SEPPIA_TEST_CHECK(std::abs(d0.x - exp1) < 1e-2f);
            SEPPIA_TEST_CHECK(std::abs(d0.y - exp3) < 1e-2f);
        }
    }

    std::vector<uint16_t> act_h(static_cast<std::size_t>(kM) * kK * kI, f32_to_bf16(0.5f));
    std::vector<uint16_t> a2_h(static_cast<std::size_t>(kE) * kR * kI, f32_to_bf16(0.25f));
    std::vector<uint16_t> b2_h(static_cast<std::size_t>(kH) * kR, f32_to_bf16(0.5f));
    DeviceArray<uint16_t> d_act(act_h), d_a2(a2_h), d_b2(b2_h);
    DeviceArray<float> d_out(static_cast<std::size_t>(kM) * kH);
    d_out.zero(ctx.stream.get());
    DeviceArray<float> d_z_down(static_cast<std::size_t>(kM) * kK * kR);
    DeviceArray<float> d_z_sum(static_cast<std::size_t>(kM) * kR);

    moe::ExpertLora lora_d{};
    lora_d.n_w2 = 1;
    lora_d.w2[0] = {d_a2.get(), d_b2.get(), kE, 1, kR, 1.0f};
    moe::lora_down_decode(d_act.get(), kM, d_idx.get(), d_wts.get(), lora_d, nullptr, nullptr,
                          d_out.get(), nullptr, nullptr, d_z_down.get(), d_z_sum.get(), shape,
                          ctx.stream.get());
    ctx.sync();

    const auto out_h = d_out.download();
    for (int m = 0; m < kM; ++m) {
        const float got = out_h[static_cast<std::size_t>(m) * kH];
        if (m % 3 == 2) {
            SEPPIA_TEST_EQ(got, 0.0f);
        } else {
            const float exp = (0.5f * 0.25f * kI) * (0.5f * kR);
            SEPPIA_TEST_CHECK(std::abs(got - exp) < 1e-2f);
        }
    }
    std::printf("  moe_lora_inactive_slots_and_wide_m (G19, m=%d): PASS\n", kM);
}

}  // namespace

int main(int argc, char** argv) {
    if (!require_gpu()) return seppia::test::k_skip_code;
    bool fast = seppia::env::flag("SEPPIA_SANITIZER_FAST").value_or(false);
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--fast") == 0) fast = true;
    }
    return seppia::test::run("kernels_moe_lora", [fast] {
        GpuContext ctx;
        const int r_nv = fast ? 8 : 32;
        const int r_s8 = fast ? 8 : 16;
        run_moe_lora_case(ctx, true, true, true, false, 1, fast ? 3 : 19, r_nv);
        run_moe_lora_case(ctx, true, true, true, true, fast ? 2 : 4, 0, r_nv);
        run_moe_lora_case(ctx, false, false, false, false, fast ? 2 : 4, fast ? 3 : 11, r_nv);
        run_moe_lora_s8tc_case(ctx, weights::QuantFormat::iq4_xs, weights::GateUpLayout::split,
                               false, 1, fast ? 3 : 19, r_s8);
        run_moe_lora_s8tc_case(ctx, weights::QuantFormat::q4_k, weights::GateUpLayout::interleaved,
                               true, fast ? 2 : 4, fast ? 3 : 19, r_s8);
        test_moe_lora_over_65535_pairs(ctx, fast);
        test_moe_lora_inactive_slots_and_wide_m(ctx);
    });
}
