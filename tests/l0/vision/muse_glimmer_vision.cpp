#include "l0_harness.h"

#include "cuda/check.h"
#include "cuda/buffer.h"
#include "cuda/stream.h"
#include "models/muse_glimmer/kernels.h"
#include "models/muse_glimmer/vision.h"
#include "seppia/gpu.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace seppia;
using namespace seppia::models::muse_glimmer;

namespace {

uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

float bf16_to_f32(uint16_t h) noexcept {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct StEntry {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<std::byte> bytes;
};

void write_safetensors(const std::filesystem::path& path, const std::vector<StEntry>& entries) {
    nlohmann::json header = nlohmann::json::object();
    std::size_t off = 0;
    for (const auto& e : entries) {
        header[e.name] = {
            {"dtype", e.dtype},
            {"shape", e.shape},
            {"data_offsets", {off, off + e.bytes.size()}},
        };
        off += e.bytes.size();
    }
    const std::string hdr_str = header.dump();
    const uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(&hdr_len), 8);
    out.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    for (const auto& e : entries) {
        out.write(reinterpret_cast<const char*>(e.bytes.data()),
                  static_cast<std::streamsize>(e.bytes.size()));
    }
}

StEntry make_bf16(const std::string& name, std::vector<int64_t> shape, float scale, uint32_t salt) {
    std::size_t n = 1;
    for (int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<std::byte> b(n * 2u);
    for (std::size_t i = 0; i < n; ++i) {
        const float v = scale * std::sin(static_cast<float>((i * 7u + salt) % 251u) * 0.19f);
        const uint16_t h = f32_to_bf16(v);
        std::memcpy(b.data() + i * 2u, &h, 2);
    }
    return {name, "BF16", std::move(shape), std::move(b)};
}

StEntry make_f32(const std::string& name, std::vector<int64_t> shape, float val) {
    std::size_t n = 1;
    for (int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<std::byte> b(n * 4u);
    for (std::size_t i = 0; i < n; ++i) {
        std::memcpy(b.data() + i * 4u, &val, 4);
    }
    return {name, "F32", std::move(shape), std::move(b)};
}

void test_pos_emb_ij_nonsquare(Stream stream) {
    constexpr int k_gh = 4;
    constexpr int k_gw = 8;
    constexpr int k_side = 32;
    constexpr int k_d = 16;

    std::vector<uint16_t> h_table(static_cast<std::size_t>(k_side * k_side * k_d));
    for (int r = 0; r < k_side; ++r) {
        for (int c = 0; c < k_side; ++c) {
            for (int d = 0; d < k_d; ++d) {
                const float val =
                    100.0f * static_cast<float>(r) + static_cast<float>(c) + 0.01f * static_cast<float>(d);
                h_table[static_cast<std::size_t>((r * k_side + c) * k_d + d)] = f32_to_bf16(val);
            }
        }
    }

    std::vector<uint16_t> h_x(static_cast<std::size_t>(k_gh * k_gw * k_d), f32_to_bf16(0.0f));
    cuda::DeviceBuffer d_table(h_table.size() * sizeof(uint16_t));
    cuda::DeviceBuffer d_x(h_x.size() * sizeof(uint16_t));
    CUDA_CHECK(cudaMemcpyAsync(d_table.data(), h_table.data(), d_table.bytes(),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x.data(), d_x.bytes(), cudaMemcpyHostToDevice, stream));

    models::muse_glimmer::kernels::vit_add_pos_emb_bilinear_bf16(d_x.data(), d_table.data(), k_gh, k_gw, k_side, k_d,
                                              stream);
    CUDA_CHECK(cudaMemcpyAsync(h_x.data(), d_x.data(), d_x.bytes(), cudaMemcpyDeviceToHost, stream));
    cuda::sync_download(stream);

    auto sample_bilinear = [&](double y_in, double x_in, int d) -> double {
        const int y0 = static_cast<int>(std::floor(y_in));
        const int x0 = static_cast<int>(std::floor(x_in));
        const double wy = y_in - static_cast<double>(y0);
        const double wx = x_in - static_cast<double>(x0);
        auto at = [&](int r, int c) -> double {
            if (r < 0 || r >= k_side || c < 0 || c >= k_side) return 0.0;
            return static_cast<double>(
                bf16_to_f32(h_table[static_cast<std::size_t>((r * k_side + c) * k_d + d)]));
        };
        const double v00 = at(y0, x0);
        const double v01 = at(y0, x0 + 1);
        const double v10 = at(y0 + 1, x0);
        const double v11 = at(y0 + 1, x0 + 1);
        return (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) + wy * ((1.0 - wx) * v10 + wx * v11);
    };

    double max_err = 0.0;
    double max_transposed_diff = 0.0;
    for (int r = 0; r < k_gh; ++r) {
        for (int c = 0; c < k_gw; ++c) {
            const double sy = (static_cast<double>(r) + 0.5) * (static_cast<double>(k_side) / k_gh) - 0.5;
            const double sx = (static_cast<double>(c) + 0.5) * (static_cast<double>(k_side) / k_gw) - 0.5;
            const double got =
                static_cast<double>(bf16_to_f32(h_x[static_cast<std::size_t>((r * k_gw + c) * k_d)]));
            const double ref_ij = sample_bilinear(sy, sx, 0);
            const double ref_ji = sample_bilinear(sx, sy, 0);
            max_err = std::max(max_err, std::abs(got - ref_ij));
            max_transposed_diff = std::max(max_transposed_diff, std::abs(got - ref_ji));
        }
    }
    SEPPIA_TEST_CHECK(max_err < 16.0);
    SEPPIA_TEST_CHECK(max_transposed_diff > 1000.0);
}

void test_attn_fp16_overflow_stress(Stream stream) {
    constexpr int k_gh = 4;
    constexpr int k_gw = 4;
    constexpr int k_n = k_gh * k_gw;
    constexpr int k_heads = 2;
    constexpr int k_hd = 96;
    constexpr int k_d = k_heads * k_hd;

    std::vector<uint16_t> h_q(static_cast<std::size_t>(k_n * k_d));
    std::vector<uint16_t> h_k(static_cast<std::size_t>(k_n * k_d));
    std::vector<uint16_t> h_v(static_cast<std::size_t>(k_n * k_d));
    for (int i = 0; i < k_n * k_d; ++i) {
        const float qv = 20.0f * std::sin(static_cast<float>(i) * 0.13f);
        const float kv = 20.0f * std::cos(static_cast<float>(i) * 0.17f);
        const float vv = 100000.0f * (0.25f + 0.75f * std::sin(static_cast<float>(i) * 0.11f));
        h_q[static_cast<std::size_t>(i)] = f32_to_bf16(qv);
        h_k[static_cast<std::size_t>(i)] = f32_to_bf16(kv);
        h_v[static_cast<std::size_t>(i)] = f32_to_bf16(vv);
    }

    cuda::DeviceBuffer d_q(h_q.size() * sizeof(uint16_t));
    cuda::DeviceBuffer d_k(h_k.size() * sizeof(uint16_t));
    cuda::DeviceBuffer d_v(h_v.size() * sizeof(uint16_t));
    cuda::DeviceBuffer d_out(h_q.size() * sizeof(uint16_t));
    CUDA_CHECK(cudaMemcpyAsync(d_q.data(), h_q.data(), d_q.bytes(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_k.data(), h_k.data(), d_k.bytes(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_v.data(), h_v.data(), d_v.bytes(), cudaMemcpyHostToDevice, stream));

    for (const int win : {0, 2}) {
        models::muse_glimmer::kernels::vit_attn_bf16_f32accum(d_q.data(), d_k.data(), d_v.data(), d_out.data(), k_gh,
                                           k_gw, k_heads, k_hd, win, stream);
        std::vector<uint16_t> h_out(static_cast<std::size_t>(k_n * k_d));
        CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_out.data(), d_out.bytes(),
                                   cudaMemcpyDeviceToHost, stream));
        cuda::sync_download(stream);

        const double scale = 1.0 / std::sqrt(static_cast<double>(k_hd));
        double max_rel = 0.0;
        for (int qr = 0; qr < k_gh; ++qr) {
            for (int qc = 0; qc < k_gw; ++qc) {
                const int qi = qr * k_gw + qc;
                const int r0 = win > 0 ? (qr / win) * win : 0;
                const int r1 = win > 0 ? std::min(k_gh, r0 + win) : k_gh;
                const int c0 = win > 0 ? (qc / win) * win : 0;
                const int c1 = win > 0 ? std::min(k_gw, c0 + win) : k_gw;
                for (int h = 0; h < k_heads; ++h) {
                    std::vector<double> scores;
                    std::vector<int> kidxs;
                    double max_s = -1e300;
                    for (int kr = r0; kr < r1; ++kr) {
                        for (int kc = c0; kc < c1; ++kc) {
                            const int ki = kr * k_gw + kc;
                            double dot = 0.0;
                            for (int dd = 0; dd < k_hd; ++dd) {
                                dot += static_cast<double>(bf16_to_f32(
                                           h_q[static_cast<std::size_t>(qi * k_d + h * k_hd + dd)])) *
                                       static_cast<double>(bf16_to_f32(
                                           h_k[static_cast<std::size_t>(ki * k_d + h * k_hd + dd)]));
                            }
                            const double s = dot * scale;
                            scores.push_back(s);
                            kidxs.push_back(ki);
                            max_s = std::max(max_s, s);
                        }
                    }
                    double sum_e = 0.0;
                    for (double& s : scores) {
                        s = std::exp(s - max_s);
                        sum_e += s;
                    }
                    for (int dd = 0; dd < k_hd; ++dd) {
                        double ref = 0.0;
                        for (std::size_t j = 0; j < scores.size(); ++j) {
                            const int ki = kidxs[j];
                            ref += (scores[j] / sum_e) *
                                   static_cast<double>(bf16_to_f32(
                                       h_v[static_cast<std::size_t>(ki * k_d + h * k_hd + dd)]));
                        }
                        const float got =
                            bf16_to_f32(h_out[static_cast<std::size_t>(qi * k_d + h * k_hd + dd)]);
                        SEPPIA_TEST_CHECK(std::isfinite(got));
                        const double denom = std::max(std::abs(ref), 1000.0);
                        max_rel = std::max(max_rel, std::abs(static_cast<double>(got) - ref) / denom);
                    }
                }
            }
        }
        SEPPIA_TEST_CHECK(max_rel < 2e-2);
    }
}

void test_pixel_shuffle_and_rope(Stream stream) {
    constexpr int k_gh = 4;
    constexpr int k_gw = 6;
    constexpr int k_heads = 2;
    constexpr int k_hd = 96;
    constexpr int k_d = k_heads * k_hd;

    std::vector<uint16_t> h_src(static_cast<std::size_t>(k_gh * k_gw * k_d));
    for (int r = 0; r < k_gh; ++r) {
        for (int c = 0; c < k_gw; ++c) {
            for (int ch = 0; ch < k_d; ++ch) {
                h_src[static_cast<std::size_t>((r * k_gw + c) * k_d + ch)] = f32_to_bf16(
                    static_cast<float>(r * 100 + c * 10) + 0.01f * static_cast<float>(ch));
            }
        }
    }
    cuda::DeviceBuffer d_src(h_src.size() * sizeof(uint16_t));
    cuda::DeviceBuffer d_dst(h_src.size() * sizeof(uint16_t));
    CUDA_CHECK(cudaMemcpyAsync(d_src.data(), h_src.data(), d_src.bytes(), cudaMemcpyHostToDevice,
                               stream));
    models::muse_glimmer::kernels::vit_pixel_shuffle_2x2_bf16(d_src.data(), d_dst.data(), k_gh, k_gw, k_d, stream);
    std::vector<uint16_t> h_dst(h_src.size());
    CUDA_CHECK(cudaMemcpyAsync(h_dst.data(), d_dst.data(), d_dst.bytes(), cudaMemcpyDeviceToHost,
                               stream));
    cuda::sync_download(stream);

    const int mh = k_gh / 2;
    const int mw = k_gw / 2;
    for (int mr = 0; mr < mh; ++mr) {
        for (int mc = 0; mc < mw; ++mc) {
            for (int ch = 0; ch < k_d; ++ch) {
                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        const std::size_t src_idx =
                            static_cast<std::size_t>(((mr * 2 + dy) * k_gw + (mc * 2 + dx)) * k_d +
                                                     ch);
                        const std::size_t dst_idx =
                            static_cast<std::size_t>((mr * mw + mc) * (4 * k_d) + ch * 4 + dy * 2 +
                                                     dx);
                        SEPPIA_TEST_CHECK(h_dst[dst_idx] == h_src[src_idx]);
                    }
                }
            }
        }
    }

    std::vector<uint16_t> h_q(static_cast<std::size_t>(k_gh * k_gw * k_d));
    std::vector<uint16_t> h_k(static_cast<std::size_t>(k_gh * k_gw * k_d));
    for (std::size_t i = 0; i < h_q.size(); ++i) {
        h_q[i] = f32_to_bf16(std::sin(static_cast<float>(i) * 0.07f));
        h_k[i] = f32_to_bf16(std::cos(static_cast<float>(i) * 0.05f));
    }
    cuda::DeviceBuffer d_q(h_q.size() * sizeof(uint16_t));
    cuda::DeviceBuffer d_k(h_k.size() * sizeof(uint16_t));
    CUDA_CHECK(cudaMemcpyAsync(d_q.data(), h_q.data(), d_q.bytes(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_k.data(), h_k.data(), d_k.bytes(), cudaMemcpyHostToDevice, stream));
    models::muse_glimmer::kernels::vit_rope_2d_axial_bf16(d_q.data(), d_k.data(), k_gh, k_gw, k_heads, k_hd, 10000.0f,
                                       false, stream);
    std::vector<uint16_t> h_q_out(h_q.size());
    std::vector<uint16_t> h_k_out(h_k.size());
    CUDA_CHECK(cudaMemcpyAsync(h_q_out.data(), d_q.data(), d_q.bytes(), cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(h_k_out.data(), d_k.data(), d_k.bytes(), cudaMemcpyDeviceToHost,
                               stream));
    cuda::sync_download(stream);

    const int half = k_hd / 2;
    const int quarter = k_hd / 4;
    double max_rope_err = 0.0;
    auto check_axial = [&](const std::vector<uint16_t>& in, const std::vector<uint16_t>& out,
                           std::size_t base, int pair, double ang_w, double ang_h) {
        const double cw = std::cos(ang_w);
        const double sw = std::sin(ang_w);
        const double ch = std::cos(ang_h);
        const double sh = std::sin(ang_h);

        const double w0 = static_cast<double>(bf16_to_f32(in[base + pair]));
        const double w1 = static_cast<double>(bf16_to_f32(in[base + half + pair]));
        const double ref_w0 = w0 * cw - w1 * sw;
        const double ref_w1 = w0 * sw + w1 * cw;
        const double got_w0 = static_cast<double>(bf16_to_f32(out[base + pair]));
        const double got_w1 = static_cast<double>(bf16_to_f32(out[base + half + pair]));
        max_rope_err = std::max(max_rope_err, std::abs(got_w0 - ref_w0));
        max_rope_err = std::max(max_rope_err, std::abs(got_w1 - ref_w1));

        const double h0 = static_cast<double>(bf16_to_f32(in[base + quarter + pair]));
        const double h1 = static_cast<double>(bf16_to_f32(in[base + half + quarter + pair]));
        const double ref_h0 = h0 * ch - h1 * sh;
        const double ref_h1 = h0 * sh + h1 * ch;
        const double got_h0 = static_cast<double>(bf16_to_f32(out[base + quarter + pair]));
        const double got_h1 = static_cast<double>(bf16_to_f32(out[base + half + quarter + pair]));
        max_rope_err = std::max(max_rope_err, std::abs(got_h0 - ref_h0));
        max_rope_err = std::max(max_rope_err, std::abs(got_h1 - ref_h1));
    };
    for (int r = 0; r < k_gh; ++r) {
        for (int c = 0; c < k_gw; ++c) {
            for (int h = 0; h < k_heads; ++h) {
                const std::size_t base = static_cast<std::size_t>((r * k_gw + c) * k_d + h * k_hd);
                for (int pair = 0; pair < quarter; ++pair) {
                    const double freq =
                        1.0 / std::pow(10000.0, static_cast<double>(2 * pair) / static_cast<double>(half));
                    const double ang_w = static_cast<double>(c + 1) * freq;
                    const double ang_h = static_cast<double>(r + 1) * freq;
                    check_axial(h_q, h_q_out, base, pair, ang_w, ang_h);
                    check_axial(h_k, h_k_out, base, pair, ang_w, ang_h);
                }
            }
        }
    }
    SEPPIA_TEST_CHECK(max_rope_err < 2e-2);
}

void test_synthetic_encoder_zero_growth(Stream stream) {
    VisionConfig vcfg{};
    vcfg.num_layers = 2;
    vcfg.hidden = 192;
    vcfg.heads = 2;
    vcfg.head_dim = 96;
    vcfg.inter_size = 256;
    vcfg.patch_size = 14;
    vcfg.merge_size = 2;
    vcfg.pos_emb_size = 32;
    vcfg.window_patches = 32;
    vcfg.max_tokens = 256;
    vcfg.adapter_dim = 128;
    constexpr int k_llm_hidden = 256;

    seppia::test::TempDir tmp("seppia_test_mg_vision_synth");
    const std::filesystem::path& tmp_dir = tmp.path();

    std::vector<StEntry> entries;
    const int d = vcfg.hidden;
    const int inter = vcfg.inter_size;
    const int patch_t2 = 2 * 3 * vcfg.patch_size * vcfg.patch_size;
    entries.push_back(
        make_bf16("model.vision_tower.patch_embedder.patch_embedding.weight", {d, patch_t2}, 0.02f, 1));
    entries.push_back(make_bf16("model.vision_tower.patch_embedder.position_embedding_table.weight",
                                {vcfg.pos_emb_size * vcfg.pos_emb_size, d}, 0.01f, 2));
    entries.push_back(make_f32("model.vision_tower.ln_pre.weight", {d}, 1.0f));
    entries.push_back(make_f32("model.vision_tower.ln_pre.bias", {d}, 0.0f));
    entries.push_back(make_f32("model.vision_tower.ln_post.weight", {d}, 1.0f));
    entries.push_back(make_f32("model.vision_tower.ln_post.bias", {d}, 0.0f));

    for (int l = 0; l < vcfg.num_layers; ++l) {
        const std::string p = "model.vision_tower.layers." + std::to_string(l) + ".";
        entries.push_back(make_f32(p + "norm1.weight", {d}, 1.0f));
        entries.push_back(make_f32(p + "norm1.bias", {d}, 0.0f));
        entries.push_back(make_f32(p + "norm2.weight", {d}, 1.0f));
        entries.push_back(make_f32(p + "norm2.bias", {d}, 0.0f));
        entries.push_back(make_bf16(p + "attn.q_proj.weight", {d, d}, 0.02f, static_cast<uint32_t>(10 + l)));
        entries.push_back(make_bf16(p + "attn.q_proj.bias", {d}, 0.001f, static_cast<uint32_t>(20 + l)));
        entries.push_back(make_bf16(p + "attn.k_proj.weight", {d, d}, 0.02f, static_cast<uint32_t>(30 + l)));
        entries.push_back(make_bf16(p + "attn.k_proj.bias", {d}, 0.001f, static_cast<uint32_t>(40 + l)));
        entries.push_back(make_bf16(p + "attn.v_proj.weight", {d, d}, 0.02f, static_cast<uint32_t>(50 + l)));
        entries.push_back(make_bf16(p + "attn.v_proj.bias", {d}, 0.001f, static_cast<uint32_t>(60 + l)));
        entries.push_back(make_bf16(p + "attn.proj.weight", {d, d}, 0.02f, static_cast<uint32_t>(70 + l)));
        entries.push_back(make_bf16(p + "attn.proj.bias", {d}, 0.001f, static_cast<uint32_t>(80 + l)));
        entries.push_back(make_bf16(p + "mlp.fc1.weight", {inter, d}, 0.02f, static_cast<uint32_t>(90 + l)));
        entries.push_back(make_bf16(p + "mlp.fc1.bias", {inter}, 0.001f, static_cast<uint32_t>(100 + l)));
        entries.push_back(make_bf16(p + "mlp.fc2.weight", {d, inter}, 0.02f, static_cast<uint32_t>(110 + l)));
        entries.push_back(make_bf16(p + "mlp.fc2.bias", {d}, 0.001f, static_cast<uint32_t>(120 + l)));
    }

    entries.push_back(make_bf16("model.vision_adapter.fc1.weight", {vcfg.adapter_dim, 4 * d}, 0.02f, 200));
    entries.push_back(make_bf16("model.vision_adapter.fc2.weight", {vcfg.adapter_dim, vcfg.adapter_dim}, 0.02f, 201));
    entries.push_back(make_bf16("model.vision_projection.weight", {k_llm_hidden, vcfg.adapter_dim}, 0.02f, 202));
    write_safetensors(tmp_dir / "model.safetensors", entries);

    const gpu::Facts facts = gpu::read(0);
    const gpu::Paths paths = mem::pick(facts, mem::Preset::auto_pick).precision.paths;
    VisionEncoder enc(tmp_dir, vcfg, k_llm_hidden, facts, paths, stream, true);

    constexpr int k_h = 84;
    constexpr int k_w = 140;
    std::vector<uint8_t> img(static_cast<std::size_t>(k_h * k_w * 3));
    for (std::size_t i = 0; i < img.size(); ++i) {
        img[i] = static_cast<uint8_t>((i * 29u + 17u) & 255u);
    }

    const vision::GridDims gd = vision_grid_spec(vcfg).dims(k_h, k_w);
    SEPPIA_TEST_CHECK(gd.rows == 3 && gd.cols == 5 && gd.tokens == 15);

    std::vector<uint16_t> res_emb(static_cast<std::size_t>(15 * k_llm_hidden));
    {
        vision::EncodedImage e1 = enc.encode(img.data(), k_h, k_w);
        SEPPIA_TEST_CHECK(e1.merged_h == 3 && e1.merged_w == 5 && e1.total_tokens == 15);
        CUDA_CHECK(cudaMemcpyAsync(res_emb.data(), e1.embeddings.data(), e1.embeddings.bytes(),
                                   cudaMemcpyDeviceToHost, stream));
        cuda::sync_download(stream);
        double l2 = 0.0;
        for (uint16_t h : res_emb) {
            const float f = bf16_to_f32(h);
            SEPPIA_TEST_CHECK(std::isfinite(f));
            l2 += static_cast<double>(f) * static_cast<double>(f);
        }
        SEPPIA_TEST_CHECK(l2 > 1.0);
    }

    {
        VisionEncoder enc_stream(tmp_dir, vcfg, k_llm_hidden, facts, paths, stream, false);
        SEPPIA_TEST_CHECK(!enc_stream.is_resident());
        for (int iter = 0; iter < 2; ++iter) {
            vision::EncodedImage es = enc_stream.encode(img.data(), k_h, k_w);
            SEPPIA_TEST_CHECK(es.merged_h == 3 && es.merged_w == 5 && es.total_tokens == 15);
            std::vector<uint16_t> got_emb(res_emb.size());
            CUDA_CHECK(cudaMemcpyAsync(got_emb.data(), es.embeddings.data(), es.embeddings.bytes(),
                                       cudaMemcpyDeviceToHost, stream));
            cuda::sync_download(stream);
            SEPPIA_TEST_CHECK(got_emb == res_emb);
        }
    }

    std::size_t cap_after_2 = 0;
    {
        vision::EncodedImage e2 = enc.encode(img.data(), k_h, k_w);
        SEPPIA_TEST_CHECK(e2.total_tokens == 15);
    }
    cap_after_2 = enc.scratch_capacity_bytes();
    SEPPIA_TEST_CHECK(cap_after_2 > 0);
    seppia::test::VramScope steady_vram;
    {
        vision::EncodedImage e3 = enc.encode(img.data(), k_h, k_w);
        SEPPIA_TEST_CHECK(e3.total_tokens == 15);
    }
    SEPPIA_TEST_CHECK(enc.scratch_capacity_bytes() == cap_after_2);
    steady_vram.check_clean("muse_glimmer_vision_steady_encode");

    enc.release_scratch();
    SEPPIA_TEST_CHECK(enc.scratch_capacity_bytes() == 0);
}

void test_attn_tc_hd96_nonsquare_and_fused_qkv(Stream stream) {
    constexpr int k_gh = 20;
    constexpr int k_gw = 24;
    constexpr int k_n = k_gh * k_gw;
    constexpr int k_heads = 2;
    constexpr int k_hd = 96;
    constexpr int k_d = k_heads * k_hd;
    constexpr int k_fused_stride = 3 * k_d;

    std::vector<uint16_t> h_qkv(static_cast<std::size_t>(k_n * k_fused_stride));
    for (int p = 0; p < k_n; ++p) {
        for (int c = 0; c < k_d; ++c) {
            const int idx = p * k_d + c;
            h_qkv[static_cast<std::size_t>(p * k_fused_stride + c)] =
                f32_to_bf16(0.6f * std::sin(static_cast<float>(idx) * 0.031f));
            h_qkv[static_cast<std::size_t>(p * k_fused_stride + k_d + c)] =
                f32_to_bf16(0.6f * std::cos(static_cast<float>(idx) * 0.027f));
            h_qkv[static_cast<std::size_t>(p * k_fused_stride + 2 * k_d + c)] =
                f32_to_bf16(0.8f * std::sin(static_cast<float>(idx) * 0.019f + 0.4f));
        }
    }

    cuda::DeviceBuffer d_qkv(h_qkv.size() * sizeof(uint16_t));
    cuda::DeviceBuffer d_out(static_cast<std::size_t>(k_n * k_d) * sizeof(uint16_t));
    CUDA_CHECK(
        cudaMemcpyAsync(d_qkv.data(), h_qkv.data(), d_qkv.bytes(), cudaMemcpyHostToDevice, stream));

    const auto* d_q = static_cast<const uint16_t*>(d_qkv.data());
    const auto* d_k = d_q + k_d;
    const auto* d_v = d_q + 2 * k_d;
    const double scale = 1.0 / std::sqrt(static_cast<double>(k_hd));

    for (const int win : {0, 16}) {
        models::muse_glimmer::kernels::vit_attn_bf16_f32accum(d_q, d_k, d_v, d_out.data(), k_gh, k_gw, k_heads, k_hd,
                                           win, stream, k_fused_stride);
        std::vector<uint16_t> h_out(static_cast<std::size_t>(k_n * k_d));
        CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_out.data(), d_out.bytes(),
                                   cudaMemcpyDeviceToHost, stream));
        cuda::sync_download(stream);

        double max_abs = 0.0;
        const int sample_rows[4] = {0, 17, 323, k_n - 1};
        for (int qi : sample_rows) {
            const int qr = qi / k_gw;
            const int qc = qi % k_gw;
            const int r0 = win > 0 ? (qr / win) * win : 0;
            const int r1 = win > 0 ? std::min(k_gh, r0 + win) : k_gh;
            const int c0 = win > 0 ? (qc / win) * win : 0;
            const int c1 = win > 0 ? std::min(k_gw, c0 + win) : k_gw;
            for (int h = 0; h < k_heads; ++h) {
                std::vector<double> scores;
                std::vector<int> kidxs;
                double max_s = -1e300;
                for (int kr = r0; kr < r1; ++kr) {
                    for (int kc = c0; kc < c1; ++kc) {
                        const int ki = kr * k_gw + kc;
                        double dot = 0.0;
                        for (int dd = 0; dd < k_hd; ++dd) {
                            const double qv = bf16_to_f32(
                                h_qkv[static_cast<std::size_t>(qi * k_fused_stride + h * k_hd + dd)]);
                            const double kv = bf16_to_f32(h_qkv[static_cast<std::size_t>(
                                ki * k_fused_stride + k_d + h * k_hd + dd)]);
                            dot += qv * kv;
                        }
                        const double s = dot * scale;
                        scores.push_back(s);
                        kidxs.push_back(ki);
                        max_s = std::max(max_s, s);
                    }
                }
                double sum_e = 0.0;
                for (double& s : scores) {
                    s = std::exp(s - max_s);
                    sum_e += s;
                }
                for (int dd = 0; dd < k_hd; ++dd) {
                    double ref = 0.0;
                    for (std::size_t j = 0; j < scores.size(); ++j) {
                        const int ki = kidxs[j];
                        ref += (scores[j] / sum_e) *
                               static_cast<double>(bf16_to_f32(h_qkv[static_cast<std::size_t>(
                                   ki * k_fused_stride + 2 * k_d + h * k_hd + dd)]));
                    }
                    const float got =
                        bf16_to_f32(h_out[static_cast<std::size_t>(qi * k_d + h * k_hd + dd)]);
                    SEPPIA_TEST_CHECK(std::isfinite(got));
                    max_abs = std::max(max_abs, std::abs(static_cast<double>(got) - ref));
                }
            }
        }
        SEPPIA_TEST_CHECK(max_abs < 1.5e-2);
    }
}

}  // namespace

int main() {
    if (!seppia::test::require_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_muse_glimmer_vision", [] {
        cuda::OwnedStream stream = cuda::OwnedStream::create(true);
        test_pos_emb_ij_nonsquare(stream.get());
        test_attn_fp16_overflow_stress(stream.get());
        test_attn_tc_hd96_nonsquare_and_fused_qkv(stream.get());
        test_pixel_shuffle_and_rope(stream.get());
        test_synthetic_encoder_zero_growth(stream.get());
    });
}
