#include "l0_common.h"
#include "core/arena.h"
#include "kernels/moe/moe.h"
#include "nn/ctx.h"
#include "nn/moe.h"

#include <random>

namespace {

using namespace seppia;
namespace moe = seppia::kernels::moe;

float swiglu_ref(float gate, float up, bool softcap) {
    float g = gate;
    if (softcap) g = 15.0f * std::tanh(g / 15.0f);
    const float sig = 1.0f / (1.0f + std::exp(-g));
    return (g * sig) * up;
}

float bf16_round(float v) { return bf16_to_f32(f32_to_bf16(v)); }

template <class T>
cuda::DeviceBuffer upload_vec(const std::vector<T>& v, cudaStream_t s) {
    cuda::DeviceBuffer buf(std::max<std::size_t>(v.size() * sizeof(T), 16u));
    if (!v.empty()) {
        CUDA_CHECK(cudaMemcpyAsync(buf.data(), v.data(), v.size() * sizeof(T),
                                   cudaMemcpyHostToDevice, s));
    }
    return buf;
}

template <class T>
std::vector<T> download_vec(const void* d_ptr, std::size_t n, cudaStream_t s) {
    std::vector<T> out(n);
    if (n > 0) {
        CUDA_CHECK(cudaMemcpyAsync(out.data(), d_ptr, n * sizeof(T), cudaMemcpyDeviceToHost, s));
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    return out;
}

void run_moe_lora_case(bool broadcast, bool softcap, bool with_conv, bool with_tree, int m_dec,
                       int prefill_tokens) {
    constexpr int kH = 2304;
    constexpr int kI = 1152;
    constexpr int kE = 128;
    constexpr int kK = 8;
    constexpr int kR = 32;
    const moe::Shape shape{kH, kI, kE, kK, softcap};

    const gpu::Facts facts = gpu::read(0);
    const gpu::Paths paths = gpu::pick(facts, gpu::Preset::auto_pick).precision.paths;
    cudaStream_t stream = nullptr;

    std::mt19937 rng(broadcast ? 101u : 202u);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::uniform_real_distribution<float> small(-0.08f, 0.08f);

    // Zero base NVFP4 weights -> isolates LoRA delta through full NVFP4 kernels & swiglu epilogue,
    // plus add non-zero diagonal/constant NVFP4 blocks on active experts so base+LoRA interact nonlinearly.
    const std::size_t w13_code_bytes = std::size_t{kE} * (2 * kI) * (kH / 2);
    const std::size_t w13_sc_bytes = std::size_t{kE} * (2 * kI) * (kH / 16);
    const std::size_t w2_code_bytes = std::size_t{kE} * kH * (kI / 2);
    const std::size_t w2_sc_bytes = std::size_t{kE} * kH * (kI / 16);

    // Use BF16 expert format in this test? No: test BOTH NVFP4 (exact Inkling2 fast path!) with
    // exact known NVFP4 constants (code=0x22 -> +1.0, scale=0x38 -> 1.0, factor=0.02)!
    std::vector<uint8_t> w13_codes(w13_code_bytes, 0x22u);
    std::vector<uint8_t> w13_scales(w13_sc_bytes, 0x38u);
    std::vector<float> w13_fac(kE, 0.005f);
    std::vector<uint8_t> w2_codes(w2_code_bytes, 0x22u);
    std::vector<uint8_t> w2_scales(w2_sc_bytes, 0x38u);
    std::vector<float> w2_fac(kE, 0.005f);

    // Vary expert factors slightly so expert routing matters
    for (int e = 0; e < kE; ++e) {
        w13_fac[e] = 0.004f + 0.0001f * static_cast<float>(e % 17);
        w2_fac[e] = 0.004f + 0.0001f * static_cast<float>((e + 5) % 13);
    }

    auto d_w13_c = upload_vec(w13_codes, stream);
    auto d_w13_s = upload_vec(w13_scales, stream);
    auto d_w13_f = upload_vec(w13_fac, stream);
    auto d_w2_c = upload_vec(w2_codes, stream);
    auto d_w2_s = upload_vec(w2_scales, stream);
    auto d_w2_f = upload_vec(w2_fac, stream);

    weights::Expert expert{};
    expert.w13 = d_w13_c.data();
    expert.w13_scale = d_w13_s.data();
    expert.w13_factor = static_cast<const float*>(d_w13_f.data());
    expert.w2 = d_w2_c.data();
    expert.w2_scale = d_w2_s.data();
    expert.w2_factor = static_cast<const float*>(d_w2_f.data());
    expert.w13_format = weights::ExpertFormat::nvfp4;
    expert.w2_format = weights::ExpertFormat::nvfp4;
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

    auto d_w1_a = upload_vec(w1_a, stream);
    auto d_w1_b = upload_vec(w1_b, stream);
    auto d_w3_a = upload_vec(w3_a, stream);
    auto d_w3_b = upload_vec(w3_b, stream);
    auto d_w2_a = upload_vec(w2_a, stream);
    auto d_w2_b = upload_vec(w2_b, stream);

    const float sc1 = 0.75f;
    const float sc3 = 0.65f;
    const float sc2 = 0.85f;
    moe::ExpertLora lora{};
    lora.w1[0] = moe::LoraProj{static_cast<const uint16_t*>(d_w1_a.data()),
                               static_cast<const uint16_t*>(d_w1_b.data()), ea_up, eb_up, kR, sc1};
    lora.n_w1 = 1;
    lora.w3[0] = moe::LoraProj{static_cast<const uint16_t*>(d_w3_a.data()),
                               static_cast<const uint16_t*>(d_w3_b.data()), ea_up, eb_up, kR, sc3};
    lora.n_w3 = 1;
    lora.w2[0] = moe::LoraProj{static_cast<const uint16_t*>(d_w2_a.data()),
                               static_cast<const uint16_t*>(d_w2_b.data()), ea_dn, eb_dn, kR, sc2};
    lora.n_w2 = 1;

    nn::MoE mod{};
    mod.experts = expert;
    mod.lora = &lora;
    mod.facts = &facts;
    mod.paths = &paths;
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
                    act[i] = bf16_round(swiglu_ref(g, u, softcap));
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

    // --- 1. Decode check ---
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
        std::vector<uint8_t> tree_h(m_dec, 0u);
        if (with_conv) {
            for (auto& v : conv_w_h) v = small(rng);
            for (auto& v : conv_st_h) v = small(rng);
        }
        if (with_tree) {
            for (int t = 1; t < m_dec; ++t) tree_h[t] = static_cast<uint8_t>((1u << t) - 1u);
        }

        auto d_x = upload_vec(x_h, stream);
        auto d_idx = upload_vec(idx_h, stream);
        auto d_wts = upload_vec(wts_h, stream);
        auto d_cw = upload_vec(conv_w_h, stream);
        auto d_cs = upload_vec(conv_st_h, stream);
        auto d_tree = upload_vec(tree_h, stream);
        cuda::DeviceBuffer d_out(std::size_t(m_dec) * kH * sizeof(float));

        const auto wb = mod.workspace_bytes(m_dec, 0);
        cuda::DeviceBuffer d_cnt(std::max<std::size_t>(wb.counter_bytes, 256u));
        CUDA_CHECK(cudaMemsetAsync(d_cnt.data(), 0, d_cnt.bytes(), stream));
        moe::Workspace mws{};
        mws.counters = static_cast<uint32_t*>(d_cnt.data());
        mws.counter_bytes = d_cnt.bytes();

        nn::Ctx measure = nn::Ctx::measure();
        mod.decode(measure, nn::Tensor<const __nv_bfloat16>{nullptr, m_dec, kH}, nullptr, nullptr,
                   with_conv ? static_cast<const float*>(d_cw.data()) : nullptr,
                   with_conv ? static_cast<float*>(d_cs.data()) : nullptr, nullptr, nullptr,
                   with_tree ? static_cast<const uint8_t*>(d_tree.data()) : nullptr, mws);
        cuda::DeviceBuffer arena_buf(std::max<std::size_t>(measure.peak_bytes, 256u));
        nn::Ctx run_ctx = nn::Ctx::over(arena_buf.data(), arena_buf.bytes(), stream);
        mod.decode(run_ctx,
                   nn::Tensor<const __nv_bfloat16>{
                       reinterpret_cast<const __nv_bfloat16*>(d_x.data()), m_dec, kH},
                   static_cast<const int32_t*>(d_idx.data()), static_cast<const float*>(d_wts.data()),
                   with_conv ? static_cast<const float*>(d_cw.data()) : nullptr,
                   with_conv ? static_cast<float*>(d_cs.data()) : nullptr,
                   static_cast<float*>(d_out.data()), nullptr,
                   with_tree ? static_cast<const uint8_t*>(d_tree.data()) : nullptr, mws);

        const std::vector<float> got =
            download_vec<float>(d_out.data(), std::size_t(m_dec) * kH, stream);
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

    // --- 2. Prefill check ---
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

        auto d_x = upload_vec(x_h, stream);
        auto d_rl = upload_vec(rlog_h, stream);
        auto d_rb = upload_vec(rbias_h, stream);
        cuda::DeviceBuffer d_out(std::size_t(prefill_tokens) * kH * sizeof(uint16_t));
        cuda::DeviceBuffer d_idx_chk(std::size_t(prefill_tokens) * kK * sizeof(int32_t));
        cuda::DeviceBuffer d_wts_chk(std::size_t(prefill_tokens) * kK * sizeof(float));

        mod.router_bias = static_cast<const float*>(d_rb.data());
        nn::Ctx measure = nn::Ctx::measure();
        mod.prefill(measure, nn::Tensor<const __nv_bfloat16>{nullptr, prefill_tokens, kH},
                    static_cast<const float*>(d_rl.data()),
                    nn::Tensor<__nv_bfloat16>{nullptr, prefill_tokens, kH});
        cuda::DeviceBuffer arena_buf(std::max<std::size_t>(measure.peak_bytes, 256u));
        nn::Ctx run_ctx = nn::Ctx::over(arena_buf.data(), arena_buf.bytes(), stream);
        mod.prefill(run_ctx,
                    nn::Tensor<const __nv_bfloat16>{
                        reinterpret_cast<const __nv_bfloat16*>(d_x.data()), prefill_tokens, kH},
                    static_cast<const float*>(d_rl.data()),
                    nn::Tensor<__nv_bfloat16>{reinterpret_cast<__nv_bfloat16*>(d_out.data()),
                                              prefill_tokens, kH});

        moe::topk(static_cast<const float*>(d_rl.data()), static_cast<const float*>(d_rb.data()),
                  prefill_tokens, static_cast<int32_t*>(d_idx_chk.data()),
                  static_cast<float*>(d_wts_chk.data()), nullptr, stream, shape, false);
        const auto idx_h =
            download_vec<int32_t>(d_idx_chk.data(), std::size_t(prefill_tokens) * kK, stream);
        const auto wts_h =
            download_vec<float>(d_wts_chk.data(), std::size_t(prefill_tokens) * kK, stream);
        const auto got_u16 =
            download_vec<uint16_t>(d_out.data(), std::size_t(prefill_tokens) * kH, stream);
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

}  // namespace

int main() {
    return seppia::test::run("kernels_moe_lora", [] {
        run_moe_lora_case(/*broadcast=*/true, /*softcap=*/true, /*with_conv=*/true,
                          /*with_tree=*/false, /*m_dec=*/1, /*prefill_tokens=*/19);
        run_moe_lora_case(/*broadcast=*/true, /*softcap=*/true, /*with_conv=*/true,
                          /*with_tree=*/true, /*m_dec=*/4, /*prefill_tokens=*/0);
        run_moe_lora_case(/*broadcast=*/false, /*softcap=*/false, /*with_conv=*/false,
                          /*with_tree=*/false, /*m_dec=*/4, /*prefill_tokens=*/11);
    });
}
