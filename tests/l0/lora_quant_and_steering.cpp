#include "core/arena.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "gguf_writer.h"
#include "kernels/dense/dense.h"
#include "l0_quant_helpers.h"
#include "lora/lora.h"
#include "models/deepseek/engram.h"
#include "nn/linear.h"
#include "seppia/edit.h"
#include "seppia/model_config.h"
#include "seppia/weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace kdense = seppia::kernels::dense;
namespace ek = seppia::models::deepseek::ek;

struct Nvfp4Base {
    int rows = 0;
    int cols = 0;
    float global_scale = 0.25f;
    std::vector<double> ref_vals;
    std::optional<DeviceArray<uint8_t>> data;
    std::optional<DeviceArray<uint8_t>> scales;

    weights::Dense desc() const noexcept {
        weights::Dense w{};
        w.data = data->get();
        w.scales = scales->get();
        w.rows = rows;
        w.cols = cols;
        w.format = weights::DenseFormat::nvfp4;
        w.global_scale = global_scale;
        return w;
    }
};

Nvfp4Base make_nvfp4_base(Rng& rng, int rows, int cols) {
    Nvfp4Base h{};
    h.rows = rows;
    h.cols = cols;
    h.ref_vals.resize(sz(rows, cols));
    const int sc_cols = cols / 16;
    std::vector<uint8_t> codes(sz(rows, cols / 2));
    std::vector<uint8_t> sc(sz(rows, sc_cols));
    for (int r = 0; r < rows; ++r) {
        for (int sb = 0; sb < sc_cols; ++sb) {
            const uint8_t sb_byte =
                f32_to_e4m3(static_cast<float>(rng.uniform(0.25, 2.0))) & 0x7Fu;
            sc[sz(r, sc_cols) + sz(sb)] = sb_byte;
            const double s = static_cast<double>(fp8_e4m3_to_f32(sb_byte)) *
                             static_cast<double>(h.global_scale) * 0.5;
            for (int j = 0; j < 8; ++j) {
                const uint8_t lo = static_cast<uint8_t>(rng.next() & 0xFu);
                const uint8_t hi = static_cast<uint8_t>(rng.next() & 0xFu);
                codes[sz(r, cols / 2) + sz(sb * 8 + j)] = static_cast<uint8_t>(lo | (hi << 4));
                h.ref_vals[sz(r, cols) + sz(sb * 16 + 2 * j + 0)] =
                    static_cast<double>(kernels::mxfp4_value(lo)) * s;
                h.ref_vals[sz(r, cols) + sz(sb * 16 + 2 * j + 1)] =
                    static_cast<double>(kernels::mxfp4_value(hi)) * s;
            }
        }
    }
    h.data.emplace(codes);
    h.scales.emplace(sc);
    return h;
}

std::vector<double> matmul_ref(const std::vector<float>& x, int m, int k,
                               const std::vector<double>& w, int n) {
    std::vector<double> out(sz(m, n), 0.0);
    for (int mi = 0; mi < m; ++mi) {
        for (int r = 0; r < n; ++r) {
            double s = 0.0;
            for (int c = 0; c < k; ++c) {
                s += static_cast<double>(x[sz(mi, k) + sz(c)]) * w[sz(r, k) + sz(c)];
            }
            out[sz(mi, n) + sz(r)] = s;
        }
    }
    return out;
}

std::vector<float> run_linear(const GpuContext& gpu, const weights::Dense& w,
                              const DeviceArray<uint16_t>& d_x, int m) {
    nn::Linear lin{};
    lin.w = w;
    lin.facts = &gpu.facts;
    lin.paths = &gpu.paths;
    lin.blas_workspace_bytes = std::size_t{4} << 20;

    DeviceArray<uint16_t> d_y(sz(m, w.rows));
    nn::Ctx mc = nn::Ctx::measure();
    lin.forward(mc, {nullptr, m, w.cols}, {nullptr, m, w.rows});
    cuda::Arena arena(std::max<std::size_t>(mc.total_bytes(), 4096u));
    nn::Ctx c = nn::Ctx::over(arena.at(0), arena.capacity_bytes(), gpu.stream.get());
    lin.forward(c, {reinterpret_cast<const __nv_bfloat16*>(d_x.get()), m, w.cols},
                {reinterpret_cast<__nv_bfloat16*>(d_y.get()), m, w.rows});
    gpu.sync();
    return bf16_download(d_y);
}

void verify_quant_lora_fold(const GpuContext& gpu, Rng& rng, const char* tag,
                            const weights::Dense& base_w, const std::vector<double>& base_ref,
                            bool repack_q8_too, void* fold_scratch, std::size_t fold_scratch_b) {
    const int rows = base_w.rows;
    const int cols = base_w.cols;
    constexpr int k_rank = 8;
    constexpr int k_m = 4;
    constexpr float k_scale = 0.85f;

    const auto x_f = randn_bf16(rng, sz(k_m, cols), 0.5);
    DeviceArray<uint16_t> d_x(to_bf16(x_f));
    const auto y_base = run_linear(gpu, base_w, d_x, k_m);
    const auto ref_base = matmul_ref(x_f, k_m, cols, base_ref, rows);
    SEPPIA_TEST_CHECK(rel_l2(y_base, ref_base) < 3.5e-2);

    double base_ss = 0.0;
    for (double v : base_ref) base_ss += v * v;
    const double base_rms = std::sqrt(base_ss / std::max<std::size_t>(base_ref.size(), 1u));
    const double ab_sd = std::sqrt(std::max(base_rms, 0.1) * 0.6 / std::sqrt(static_cast<double>(k_rank)));
    const auto a_f = randn_bf16(rng, sz(k_rank, cols), ab_sd);
    const auto b_f = randn_bf16(rng, sz(rows, k_rank), ab_sd);
    DeviceArray<uint16_t> d_a(to_bf16(a_f)), d_b(to_bf16(b_f));

    std::vector<double> folded_ref = base_ref;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            double acc = 0.0;
            for (int k = 0; k < k_rank; ++k) {
                acc += static_cast<double>(b_f[sz(r, k_rank) + sz(k)]) *
                       static_cast<double>(a_f[sz(k, cols) + sz(c)]);
            }
            folded_ref[sz(r, cols) + sz(c)] += static_cast<double>(k_scale) * acc;
        }
    }
    const auto ref_folded = matmul_ref(x_f, k_m, cols, folded_ref, rows);

    DeviceArray<uint16_t> d_bf16(sz(rows, cols));
    kdense::dequant_rows(base_w, d_bf16.get(), gpu.stream.get());
    const std::array<lora::Factors, 1> factors = {
        lora::Factors::make_lora(d_a.get(), d_b.get(), k_rank, rows, k_scale, k_scale, 1.0f),
    };
    lora::fold_bf16(d_bf16.get(), rows, cols, factors, gpu.stream.get(), fold_scratch,
                    fold_scratch_b);
    gpu.sync();

    weights::Dense w_bf16{d_bf16.get(), nullptr, nullptr, nullptr, rows, cols, 0,
                          weights::DenseFormat::bf16};
    const auto y_bf16 = run_linear(gpu, w_bf16, d_x, k_m);
    const double delta_vs_base = rel_l2(y_bf16, to_f64(y_base));
    const double err_bf16 = rel_l2(y_bf16, ref_folded);
    const double cos_bf16 = cosine(y_bf16, ref_folded);
    SEPPIA_TEST_CHECK(delta_vs_base > 0.05);
    SEPPIA_TEST_CHECK(err_bf16 < 2.5e-2 && cos_bf16 > 0.9995);

    DeviceArray<uint8_t> d_fp8(sz(rows, cols));
    DeviceArray<float> d_fp8_sc(sz(rows));
    kdense::quantize_fp8_rows(d_bf16.get(), rows, cols, d_fp8.get(), d_fp8_sc.get(),
                              gpu.stream.get());
    weights::Dense w_fp8{d_fp8.get(), d_fp8_sc.get(), nullptr, nullptr, rows, cols, 0,
                         weights::DenseFormat::fp8};
    const auto y_fp8 = run_linear(gpu, w_fp8, d_x, k_m);
    const double err_fp8 = rel_l2(y_fp8, ref_folded);
    const double cos_fp8 = cosine(y_fp8, ref_folded);
    SEPPIA_TEST_CHECK(err_fp8 < 4.5e-2 && cos_fp8 > 0.9985);

    if (repack_q8_too) {
        DeviceArray<uint8_t> d_q8_qs(sz(rows, cols));
        DeviceArray<uint16_t> d_q8_ds(sz(rows, cols / 32));
        DeviceArray<uint32_t> d_bad(1);
        CUDA_CHECK(cudaMemsetAsync(d_bad.get(), 0, sizeof(uint32_t), gpu.stream.get()));
        kdense::exl3_quant_bf16_to_split_q8_0(d_bf16.get(), rows, cols, d_q8_qs.get(),
                                              d_q8_ds.get(), d_bad.get(), gpu.stream.get());
        gpu.sync();
        SEPPIA_TEST_EQ(d_bad.download()[0], 0u);
        weights::Dense w_q8{d_q8_qs.get(), d_q8_ds.get(), nullptr, nullptr, rows, cols, 0,
                            weights::DenseFormat::q8_0};
        const auto y_q8 = run_linear(gpu, w_q8, d_x, k_m);
        SEPPIA_TEST_CHECK(rel_l2(y_q8, ref_folded) < 2.5e-2 && cosine(y_q8, ref_folded) > 0.9995);
    }

    const auto y_restored = run_linear(gpu, base_w, d_x, k_m);
    double restore_drift = 0.0;
    for (std::size_t i = 0; i < y_base.size(); ++i) {
        restore_drift = std::max(restore_drift,
                                 std::fabs(static_cast<double>(y_restored[i]) - y_base[i]));
    }
    SEPPIA_TEST_EQ(restore_drift, 0.0);

    std::printf("  lora_fold %-8s: delta=%.3f bf16_rel=%.5f fp8_rel=%.5f restore_drift=%.1f\n",
                tag, delta_vs_base, err_bf16, err_fp8, restore_drift);
}

void test_quantized_lora_folding_and_file_roundtrip(const GpuContext& gpu, Rng& rng) {
    constexpr int k_rows = 128;
    constexpr int k_cols = 256;
    DeviceArray<uint8_t> fold_scratch(std::size_t{4} << 20);

    using F = weights::DenseFormat;
    for (F fmt : {F::bf16, F::fp8, F::mxfp4, F::q4_k, F::q5_k, F::q6_k, F::iq4_xs}) {
        const DenseMat dm = make_dense(rng, k_rows, k_cols, fmt, 0.25);
        verify_quant_lora_fold(gpu, rng, std::string(weights::name_of(fmt)).c_str(), dm.desc(),
                               dm.ref_vals, fmt != F::bf16, fold_scratch.get(),
                               fold_scratch.bytes());
    }

    {
        const DenseMat q8 = make_q8_split_dense(rng, k_rows, k_cols, 0.25);
        verify_quant_lora_fold(gpu, rng, "q8_0", q8.desc(), q8.ref_vals, true, fold_scratch.get(),
                               fold_scratch.bytes());
    }

    {
        const Nvfp4Base nv = make_nvfp4_base(rng, k_rows, k_cols);
        verify_quant_lora_fold(gpu, rng, "nvfp4", nv.desc(), nv.ref_vals, true, fold_scratch.get(),
                               fold_scratch.bytes());
    }

    {
        test::TempDir tmp("seppia_lora_file");
        const auto adapter_path = tmp.path() / "adapter.safetensors";
        constexpr int k_rank = 8;
        const auto a_bits = to_bf16(randn_bf16(rng, sz(k_rank, k_cols), 0.3));
        const auto b_bits = to_bf16(randn_bf16(rng, sz(k_rows, k_rank), 0.3));
        const float alpha_val = 16.0f;
        const std::array<safetensors::WriteTensor, 3> tensors = {{
            {"model.layers.0.self_attn.q_proj.lora_A.weight", weights::Storage::bf16,
             {k_rank, k_cols}, std::as_bytes(std::span<const uint16_t>(a_bits))},
            {"model.layers.0.self_attn.q_proj.lora_B.weight", weights::Storage::bf16,
             {k_rows, k_rank}, std::as_bytes(std::span<const uint16_t>(b_bits))},
            {"model.layers.0.self_attn.q_proj.alpha", weights::Storage::f32, {},
             std::as_bytes(std::span<const float>(&alpha_val, 1))},
        }};
        safetensors::write_file(adapter_path, tensors);

        const std::array<lora::Linear, 1> linears = {{
            {"model.layers.0.self_attn.q_proj", k_rows, k_cols, k_rows, false, 0},
        }};
        const std::array<lora::File, 1> files = {{{adapter_path, 0.5f, lora::Apply::fold}}};
        const lora::Stack stack = lora::open(files, linears);
        SEPPIA_TEST_CHECK(lora::has_entries(stack, lora::Apply::fold,
                                            "model.layers.0.self_attn.q_proj"));
        const std::size_t fb =
            lora::factor_bytes(stack, lora::Apply::fold, "model.layers.0.self_attn.q_proj");
        SEPPIA_TEST_CHECK(fb > 0);
        DeviceArray<uint8_t> d_fac(fb);
        const auto factors =
            lora::read_factors(stack, lora::Apply::fold, "model.layers.0.self_attn.q_proj",
                               d_fac.get(), gpu.stream.get());
        SEPPIA_TEST_EQ(factors.size(), std::size_t{1});

        const auto w0_bits = to_bf16(randn_bf16(rng, sz(k_rows, k_cols), 0.25));
        DeviceArray<uint16_t> d_w(w0_bits);
        lora::fold_bf16(d_w.get(), k_rows, k_cols, factors, gpu.stream.get(), fold_scratch.get(),
                        fold_scratch.bytes());
        gpu.sync();

        const auto got = bf16_download(d_w);
        double max_diff = 0.0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            max_diff = std::max(
                max_diff, std::fabs(static_cast<double>(got[i]) - bf16_to_f32(w0_bits[i])));
        }
        SEPPIA_TEST_CHECK(max_diff > 0.05);
        std::printf("  lora_file safetensors roundtrip: fb=%zu max_weight_delta=%.4f\n", fb,
                    max_diff);
    }
}

void test_steering_all5_family_contracts(const GpuContext& gpu, Rng& rng) {
    test::TempDir tmp("seppia_steer_cvec");

    struct FamilyCase {
        const char* name;
        ModelConfig cfg;
        int lo_layer;
        int hi_layer;
    };
    ModelConfig nemochonk_cfg{};
    nemochonk_cfg.hidden = 4096;
    nemochonk_cfg.num_layers = 48;
    nemochonk_cfg.num_visits = 48;

    ModelConfig deepseek_cfg{};
    deepseek_cfg.hidden = 7168;
    deepseek_cfg.num_layers = 61;
    deepseek_cfg.num_visits = 61;

    const std::array<FamilyCase, 5> families = {{
        {"qwen4", ModelConfig::qwen4_35b_a3b(), 2, 5},
        {"qwen35", ModelConfig::qwen35_35b_a3b(), 2, 5},
        {"nemochonk", nemochonk_cfg, 2, 5},
        {"inkling2", ModelConfig::inkling2_mini(), 2, 5},
        {"deepseek", deepseek_cfg, 2, 5},
    }};

    for (const FamilyCase& fam : families) {
        const int hidden = fam.cfg.hidden;
        const int n_layers = fam.cfg.num_layers;
        const auto cvec_path = tmp.path() / (std::string(fam.name) + "_cvec.gguf");

        std::vector<std::vector<float>> dirs(static_cast<std::size_t>(n_layers));
        test::GgufWriter gw;
        const int n_vecs = std::min(fam.hi_layer + 2, n_layers - 1);
        gw.header(static_cast<uint64_t>(n_vecs), 1);
        gw.kv_str("general.architecture", "controlvector");
        for (int il = 1; il <= n_vecs; ++il) {
            dirs[static_cast<std::size_t>(il)] = randn(rng, sz(hidden), 0.4);
            gw.add_f32_tensor("direction." + std::to_string(il), {static_cast<uint64_t>(hidden)},
                              dirs[static_cast<std::size_t>(il)]);
        }
        gw.emit_tensors();
        gw.write_to(cvec_path);

        edit::Settings s_zero{};
        s_zero.control_vectors.push_back({cvec_path, 0.0f});
        s_zero.control_layer_start = fam.lo_layer;
        s_zero.control_layer_end = fam.hi_layer;
        const edit::Plan p_zero = edit::load(s_zero, gpu.stream.get(), fam.cfg);
        SEPPIA_TEST_CHECK(!p_zero.is_active());
        SEPPIA_TEST_EQ(p_zero.kind, edit::Kind::none);

        edit::Settings s_pos{};
        s_pos.control_vectors.push_back({cvec_path, 0.75f});
        s_pos.control_layer_start = fam.lo_layer;
        s_pos.control_layer_end = fam.hi_layer;
        const edit::Plan p_pos = edit::load(s_pos, gpu.stream.get(), fam.cfg);
        SEPPIA_TEST_CHECK(p_pos.is_active());
        SEPPIA_TEST_EQ(p_pos.kind, edit::Kind::steer);

        edit::Settings s_neg = s_pos;
        s_neg.control_vectors[0].scale = -0.75f;
        const edit::Plan p_neg = edit::load(s_neg, gpu.stream.get(), fam.cfg);
        SEPPIA_TEST_CHECK(p_neg.is_active());
        SEPPIA_TEST_CHECK(p_pos.hash != p_neg.hash);

        SEPPIA_TEST_CHECK(!p_pos.mlp_at(fam.lo_layer - 1).has_steer());
        SEPPIA_TEST_CHECK(!p_pos.mlp_at(fam.hi_layer + 1).has_steer());

        constexpr int k_tokens = 4;
        const auto h_base = randn_bf16(rng, sz(k_tokens, hidden), 0.5);
        const auto h_base_bits = to_bf16(h_base);

        for (int il = fam.lo_layer; il <= fam.hi_layer; ++il) {
            const edit::Visit vp = p_pos.mlp_at(il);
            const edit::Visit vn = p_neg.mlp_at(il);
            SEPPIA_TEST_CHECK(vp.has_steer() && vn.has_steer());
            SEPPIA_TEST_EQ(vp.steer_alpha, 1.0f);
            SEPPIA_TEST_EQ(vn.steer_alpha, 1.0f);

            DeviceArray<uint16_t> d_pos(h_base_bits), d_neg(h_base_bits), d_unloaded(h_base_bits);
            ek::add_steer_bf16(d_pos.get(), vp.steer_vec, k_tokens, hidden, gpu.stream.get());
            ek::add_steer_bf16(d_neg.get(), vn.steer_vec, k_tokens, hidden, gpu.stream.get());
            gpu.sync();

            const auto y_pos = bf16_download(d_pos);
            const auto y_neg = bf16_download(d_neg);
            const auto y_unloaded = bf16_download(d_unloaded);

            std::vector<double> ref_pos(sz(k_tokens, hidden));
            std::vector<double> ref_neg(sz(k_tokens, hidden));
            for (int t = 0; t < k_tokens; ++t) {
                for (int d = 0; d < hidden; ++d) {
                    const std::size_t idx = sz(t, hidden) + sz(d);
                    const double delta = 0.75 * static_cast<double>(dirs[static_cast<std::size_t>(il)][sz(d)]);
                    ref_pos[idx] = static_cast<double>(h_base[idx]) + delta;
                    ref_neg[idx] = static_cast<double>(h_base[idx]) - delta;
                }
            }
            const double delta_norm = rel_l2(y_pos, to_f64(h_base));
            const double err_pos = rel_l2(y_pos, ref_pos);
            const double err_neg = rel_l2(y_neg, ref_neg);
            double unload_drift = 0.0;
            for (std::size_t i = 0; i < y_unloaded.size(); ++i) {
                unload_drift = std::max(
                    unload_drift, std::fabs(static_cast<double>(y_unloaded[i]) - h_base[i]));
            }
            SEPPIA_TEST_CHECK(delta_norm > 0.25);
            SEPPIA_TEST_CHECK(err_pos < 1e-2 && err_neg < 1e-2);
            SEPPIA_TEST_EQ(unload_drift, 0.0);
        }
        std::printf("  steer_cvec %-10s hidden=%4d layers=[%d..%d]: PASS\n", fam.name, hidden,
                    fam.lo_layer, fam.hi_layer);
    }
}

void test_inkling2_mix_steer_and_ablation(const GpuContext& gpu, Rng& rng) {
    test::TempDir tmp("seppia_mix_edit");
    const ModelConfig cfg = ModelConfig::inkling2_mini();
    const int hidden = cfg.hidden;
    const int visits = cfg.effective_visits();
    constexpr int k_target_visit = 3;
    constexpr int k_m = 4;

    std::vector<float> steer_vecs(sz(visits, hidden), 0.0f);
    std::vector<float> steer_alpha(sz(visits), 0.0f);
    std::vector<float> attn_dirs(sz(visits, hidden), 1.0f);
    std::vector<float> attn_w(sz(visits), 0.0f);
    std::vector<float> mlp_dirs(sz(visits, hidden), 1.0f);
    std::vector<float> mlp_w(sz(visits), 0.0f);

    const auto sv = randn(rng, sz(hidden), 0.35);
    std::copy(sv.begin(), sv.end(),
              steer_vecs.begin() + static_cast<std::ptrdiff_t>(sz(k_target_visit, hidden)));
    steer_alpha[k_target_visit] = 0.6f;

    auto ad = randn(rng, sz(hidden), 1.0);
    double nrm2 = 0.0;
    for (float v : ad) nrm2 += static_cast<double>(v) * static_cast<double>(v);
    const double inv_nrm = 1.0 / std::sqrt(nrm2);
    for (float& v : ad) v = static_cast<float>(static_cast<double>(v) * inv_nrm);
    std::copy(ad.begin(), ad.end(),
              mlp_dirs.begin() + static_cast<std::ptrdiff_t>(sz(k_target_visit, hidden)));
    mlp_w[k_target_visit] = 1.0f;

    const auto steer_path = tmp.path() / "steer.safetensors";
    const auto abl_path = tmp.path() / "ablate.safetensors";
    const std::array<safetensors::WriteTensor, 2> st_tensors = {{
        {"mlp_vecs", weights::Storage::f32, {visits, hidden},
         std::as_bytes(std::span<const float>(steer_vecs))},
        {"mlp_alpha", weights::Storage::f32, {visits},
         std::as_bytes(std::span<const float>(steer_alpha))},
    }};
    safetensors::write_file(steer_path, st_tensors);

    const std::array<safetensors::WriteTensor, 4> ab_tensors = {{
        {"attn_dirs", weights::Storage::f32, {visits, hidden},
         std::as_bytes(std::span<const float>(attn_dirs))},
        {"attn_w", weights::Storage::f32, {visits},
         std::as_bytes(std::span<const float>(attn_w))},
        {"mlp_dirs", weights::Storage::f32, {visits, hidden},
         std::as_bytes(std::span<const float>(mlp_dirs))},
        {"mlp_w", weights::Storage::f32, {visits},
         std::as_bytes(std::span<const float>(mlp_w))},
    }};
    safetensors::write_file(abl_path, ab_tensors);

    edit::Settings set_abl{};
    set_abl.ablation_path = abl_path;
    const edit::Plan plan_abl = edit::load(set_abl, gpu.stream.get(), cfg);
    SEPPIA_TEST_EQ(plan_abl.kind, edit::Kind::ablation);

    edit::Settings set_comb{};
    set_comb.ablation_path = abl_path;
    set_comb.steer_path = steer_path;
    set_comb.steer_scale = 1.0f;
    const edit::Plan plan_comb = edit::load(set_comb, gpu.stream.get(), cfg);
    SEPPIA_TEST_EQ(plan_comb.kind, edit::Kind::combined);

    const auto h_in = randn(rng, sz(k_m, hidden), 0.8);
    const std::vector<float> zeros_in(sz(k_m, hidden), 0.0f);
    const std::vector<float> query_w(sz(hidden), 1.0f);
    const std::vector<float> norm_w(sz(hidden), 1.0f);

    DeviceArray<float> d_base(zeros_in), d_write(h_in), d_query(query_w), d_nw(norm_w);

    auto run_mix = [&](edit::Visit visit) {
        DeviceArray<float> d_partial(sz(k_m, hidden));
        DeviceArray<float> d_out_f32(sz(k_m, hidden));
        DeviceArray<uint16_t> d_out_bf16(sz(k_m, hidden));
        kdense::Mix args{};
        args.blocks = nullptr;
        args.nblocks = 0;
        args.base = d_base.get();
        args.write = d_write.get();
        args.visit = visit;
        args.partial_out = d_partial.get();
        args.queries = d_query.get();
        args.queries_count = 1;
        args.norm_w = d_nw.get();
        args.out_bf16 = d_out_bf16.get();
        args.out_f32 = d_out_f32.get();
        args.m = k_m;
        args.hidden = hidden;
        kdense::mix(args, gpu.paths, gpu.stream.get());
        gpu.sync();
        return d_partial.download();
    };

    const auto y_clean = run_mix(edit::Visit{});
    const auto y_abl = run_mix(plan_abl.mlp_at(k_target_visit));
    const auto y_comb = run_mix(plan_comb.mlp_at(k_target_visit));
    const auto y_unloaded = run_mix(edit::Visit{});

    double max_abl_dot = 0.0;
    double max_comb_err = 0.0;
    double unload_drift = 0.0;
    for (int t = 0; t < k_m; ++t) {
        double dot_clean = 0.0;
        double dot_abl = 0.0;
        for (int d = 0; d < hidden; ++d) {
            const std::size_t idx = sz(t, hidden) + sz(d);
            dot_clean += static_cast<double>(y_clean[idx]) * static_cast<double>(ad[sz(d)]);
            dot_abl += static_cast<double>(y_abl[idx]) * static_cast<double>(ad[sz(d)]);
            unload_drift = std::max(
                unload_drift, std::fabs(static_cast<double>(y_unloaded[idx]) - y_clean[idx]));
        }
        max_abl_dot = std::max(max_abl_dot, std::fabs(dot_abl));
        for (int d = 0; d < hidden; ++d) {
            const std::size_t idx = sz(t, hidden) + sz(d);
            const double expected = static_cast<double>(y_clean[idx]) -
                                    dot_clean * static_cast<double>(ad[sz(d)]) +
                                    0.6 * static_cast<double>(sv[sz(d)]);
            max_comb_err = std::max(max_comb_err, std::fabs(y_comb[idx] - expected));
        }
    }
    SEPPIA_TEST_CHECK(max_abl_dot < 1e-3);
    SEPPIA_TEST_CHECK(max_comb_err < 1e-3);
    SEPPIA_TEST_EQ(unload_drift, 0.0);
    std::printf("  mix_edit inkling2: abl_dot=%.2e comb_err=%.2e unload_drift=%.1f\n", max_abl_dot,
                max_comb_err, unload_drift);
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("lora_quant_and_steering", [] {
        GpuContext gpu;
        Rng rng(0x4C4F524153544552ULL);
        perf::state().reset();
        test_quantized_lora_folding_and_file_roundtrip(gpu, rng);
        test_steering_all5_family_contracts(gpu, rng);
        test_inkling2_mix_steer_and_ablation(gpu, rng);
        gpu.sync();

        VramScope vram;
        test_quantized_lora_folding_and_file_roundtrip(gpu, rng);
        test_steering_all5_family_contracts(gpu, rng);
        test_inkling2_mix_steer_and_ablation(gpu, rng);
        gpu.sync();
        vram.check_clean("lora_quant_and_steering");
    });
}
