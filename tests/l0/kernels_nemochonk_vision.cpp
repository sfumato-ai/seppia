#include "core/convert.h"
#include "core/memory.h"
#include "gguf_writer.h"
#include "l0_common.h"
#include "models/nemochonk/arch.h"
#include "models/nemochonk/kernels.h"
#include "models/nemochonk/probe.h"
#include "models/nemochonk/vision.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace nc = seppia::models::nemochonk;
namespace knc = seppia::models::nemochonk::kernels_nc;

template <class T>
cuda::DeviceBuffer upload(const std::vector<T>& v) {
    cuda::DeviceBuffer buf(v.size() * sizeof(T));
    if (!v.empty()) CUDA_CHECK(cudaMemcpy(buf.data(), v.data(), buf.bytes(), cudaMemcpyHostToDevice));
    return buf;
}

template <class T>
std::vector<T> download(const cuda::DeviceBuffer& buf, std::size_t count) {
    std::vector<T> out(count);
    if (count > 0) CUDA_CHECK(cudaMemcpy(out.data(), buf.data(), count * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
}

void test_pixtral_vision_kernels(bool fast_mode, Stream stream) {
    Rng rng(303);
    const int patch = 14;
    const int gh = 2;
    const int gw = fast_mode ? 2 : 4;
    const int h = gh * patch;
    const int w = gw * patch;
    const int hidden = 32;
    const int heads = 2;
    const int hd = hidden / heads;
    const int n_patches = gh * gw;

    std::vector<float> rgb(static_cast<std::size_t>(h) * w * 3u);
    std::vector<uint16_t> conv_w(static_cast<std::size_t>(hidden) * 3u * patch * patch);
    for (float& v : rgb) v = static_cast<float>(0.5 + 0.2 * rng.normal());
    for (uint16_t& v : conv_w) v = seppia::f32_to_bf16(static_cast<float>(0.05 * rng.normal()));

    auto d_rgb = upload(rgb);
    auto d_cw = upload(conv_w);
    cuda::DeviceBuffer d_patch(static_cast<std::size_t>(n_patches) * hidden * sizeof(uint16_t));
    knc::pixtral_patch_conv(static_cast<const float*>(d_rgb.data()), d_cw.data(), d_patch.data(), h,
                            w, patch, hidden, true, stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    const auto got_patch =
        download<uint16_t>(d_patch, static_cast<std::size_t>(n_patches) * hidden);

    for (int py = 0; py < gh; ++py) {
        for (int px = 0; px < gw; ++px) {
            const int pid = py * gw + px;
            for (int oc = 0; oc < hidden; ++oc) {
                double acc = 0.0;
                for (int c = 0; c < 3; ++c) {
                    for (int ky = 0; ky < patch; ++ky) {
                        for (int kx = 0; kx < patch; ++kx) {
                            const int iy = py * patch + ky;
                            const int ix = px * patch + kx;
                            const double raw = rgb[(static_cast<std::size_t>(iy) * w + ix) * 3u + c];
                            const double norm = (raw - nc::k_clip_mean[c]) / nc::k_clip_std[c];
                            const std::size_t widx =
                                ((static_cast<std::size_t>(oc) * 3u + c) * patch + ky) * patch + kx;
                            acc += norm * seppia::bf16_to_f32(conv_w[widx]);
                        }
                    }
                }
                SEPPIA_TEST_NEAR(seppia::bf16_to_f32(got_patch[static_cast<std::size_t>(pid) * hidden + oc]),
                                 static_cast<float>(acc), 5e-2f);
            }
        }
    }

    auto d_q = upload(got_patch);
    auto d_k = upload(got_patch);
    auto d_v = upload(got_patch);
    knc::pixtral_rope_2d_interleaved(d_q.data(), d_k.data(), gh, gw, heads, hd, 10000.0f, stream);
    cuda::DeviceBuffer d_attn(static_cast<std::size_t>(n_patches) * hidden * sizeof(uint16_t));
    knc::pixtral_vit_attn_bf16(d_q.data(), d_k.data(), d_v.data(), d_attn.data(), n_patches, heads,
                               hd, stream);

    const int mh = gh / 2;
    const int mw = gw / 2;
    cuda::DeviceBuffer d_merged(static_cast<std::size_t>(mh) * mw * 4u * hidden * sizeof(uint16_t));
    knc::pixtral_patch_merge_channel_major(d_attn.data(), d_merged.data(), gh, gw, hidden, 2,
                                           stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));

    const auto got_q = download<uint16_t>(d_q, static_cast<std::size_t>(n_patches) * hidden);
    const auto got_k = download<uint16_t>(d_k, static_cast<std::size_t>(n_patches) * hidden);
    const auto got_attn =
        download<uint16_t>(d_attn, static_cast<std::size_t>(n_patches) * hidden);
    const auto got_merged =
        download<uint16_t>(d_merged, static_cast<std::size_t>(mh) * mw * 4u * hidden);

    std::vector<double> ref_qk(static_cast<std::size_t>(n_patches) * hidden, 0.0);
    {
        const int half = hd / 2;
        const int quarter = half / 2;
        double max_rope_err = 0.0;
        for (int tok = 0; tok < n_patches; ++tok) {
            const int row = tok / gw;
            const int col = tok - row * gw;
            for (int head = 0; head < heads; ++head) {
                const std::size_t base =
                    static_cast<std::size_t>(tok) * hidden + static_cast<std::size_t>(head) * hd;
                for (int pair = 0; pair < half; ++pair) {
                    const bool is_h = pair < quarter;
                    const int freq_idx = is_h ? (2 * pair) : (2 * (pair - quarter) + 1);
                    const double freq =
                        std::pow(10000.0, -2.0 * static_cast<double>(freq_idx) / static_cast<double>(hd));
                    const double angle = static_cast<double>(is_h ? row : col) * freq;
                    const double c = std::cos(angle);
                    const double s = std::sin(angle);
                    const std::size_t off = base + static_cast<std::size_t>(2 * pair);
                    const double x0 = seppia::bf16_to_f32(got_patch[off]);
                    const double x1 = seppia::bf16_to_f32(got_patch[off + 1]);
                    const double r0 = x0 * c - x1 * s;
                    const double r1 = x0 * s + x1 * c;
                    ref_qk[off] = r0;
                    ref_qk[off + 1] = r1;
                    const double q0 = seppia::bf16_to_f32(got_q[off]);
                    const double q1 = seppia::bf16_to_f32(got_q[off + 1]);
                    const double k0 = seppia::bf16_to_f32(got_k[off]);
                    const double k1 = seppia::bf16_to_f32(got_k[off + 1]);
                    SEPPIA_TEST_CHECK(std::isfinite(q0) && std::isfinite(q1) &&
                                      std::isfinite(k0) && std::isfinite(k1));
                    max_rope_err = std::max(max_rope_err, std::abs(q0 - r0));
                    max_rope_err = std::max(max_rope_err, std::abs(q1 - r1));
                    max_rope_err = std::max(max_rope_err, std::abs(k0 - r0));
                    max_rope_err = std::max(max_rope_err, std::abs(k1 - r1));
                }
            }
        }
        SEPPIA_TEST_CHECK(max_rope_err < 2e-2);
    }

    {
        const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
        double max_attn_err = 0.0;
        for (int qi = 0; qi < n_patches; ++qi) {
            for (int head = 0; head < heads; ++head) {
                const std::size_t q_base =
                    static_cast<std::size_t>(qi) * hidden + static_cast<std::size_t>(head) * hd;
                std::vector<double> scores(static_cast<std::size_t>(n_patches), 0.0);
                double max_s = -1e300;
                for (int ki = 0; ki < n_patches; ++ki) {
                    const std::size_t k_base =
                        static_cast<std::size_t>(ki) * hidden + static_cast<std::size_t>(head) * hd;
                    double dot = 0.0;
                    for (int d = 0; d < hd; ++d) {
                        dot += ref_qk[q_base + d] * ref_qk[k_base + d];
                    }
                    scores[static_cast<std::size_t>(ki)] = dot * scale;
                    max_s = std::max(max_s, scores[static_cast<std::size_t>(ki)]);
                }
                double sum_e = 0.0;
                for (double& s : scores) {
                    s = std::exp(s - max_s);
                    sum_e += s;
                }
                for (int d = 0; d < hd; ++d) {
                    double ref = 0.0;
                    for (int ki = 0; ki < n_patches; ++ki) {
                        const std::size_t v_base = static_cast<std::size_t>(ki) * hidden +
                                                   static_cast<std::size_t>(head) * hd;
                        ref += (scores[static_cast<std::size_t>(ki)] / sum_e) *
                               static_cast<double>(seppia::bf16_to_f32(got_patch[v_base + d]));
                    }
                    const double got = seppia::bf16_to_f32(got_attn[q_base + d]);
                    SEPPIA_TEST_CHECK(std::isfinite(got));
                    max_attn_err = std::max(max_attn_err, std::abs(got - ref));
                }
            }
        }
        SEPPIA_TEST_CHECK(max_attn_err < 2e-2);
    }

    for (int my = 0; my < mh; ++my) {
        for (int mx = 0; mx < mw; ++mx) {
            const int mid = my * mw + mx;
            for (int d = 0; d < hidden; ++d) {
                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        const int src_tok = (my * 2 + dy) * gw + (mx * 2 + dx);
                        const std::size_t src_off = static_cast<std::size_t>(src_tok) * hidden + d;
                        const std::size_t dst_off =
                            static_cast<std::size_t>(mid) * 4u * hidden +
                            static_cast<std::size_t>(d) * 4u + static_cast<std::size_t>(dy * 2 + dx);
                        SEPPIA_TEST_EQ(got_merged[dst_off], got_attn[src_off]);
                    }
                }
            }
        }
    }

    const int sc_h = 2;
    const int sc_w = 3;
    const int total_img_toks = sc_h * (sc_w + 1);
    std::vector<uint16_t> patches(static_cast<std::size_t>(sc_h) * sc_w * hidden);
    std::vector<uint16_t> brk(static_cast<std::size_t>(hidden), seppia::f32_to_bf16(7.0f));
    std::vector<uint16_t> end(static_cast<std::size_t>(hidden), seppia::f32_to_bf16(9.0f));
    for (int i = 0; i < sc_h * sc_w; ++i) {
        for (int d = 0; d < hidden; ++d) {
            patches[static_cast<std::size_t>(i) * hidden + d] =
                seppia::f32_to_bf16(static_cast<float>(100 + i));
        }
    }
    auto d_patches = upload(patches);
    auto d_brk = upload(brk);
    auto d_end = upload(end);
    std::vector<uint16_t> host_hidden(static_cast<std::size_t>(total_img_toks + 2) * hidden,
                                      seppia::f32_to_bf16(-1.0f));
    auto d_hidden = upload(host_hidden);

    knc::pixtral_scatter_image_tokens(d_hidden.data(), d_patches.data(), d_brk.data(), d_end.data(),
                                      1, 0, 5, sc_h, sc_w, hidden, stream);
    knc::pixtral_scatter_image_tokens(d_hidden.data(), d_patches.data(), d_brk.data(), d_end.data(),
                                      6, 5, total_img_toks - 5, sc_h, sc_w, hidden, stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    const auto got_h =
        download<uint16_t>(d_hidden, static_cast<std::size_t>(total_img_toks + 2) * hidden);

    SEPPIA_TEST_NEAR(seppia::bf16_to_f32(got_h[0]), -1.0f, 1e-5f);
    SEPPIA_TEST_NEAR(seppia::bf16_to_f32(got_h[1 * hidden]), 100.0f, 1e-5f);
    SEPPIA_TEST_NEAR(seppia::bf16_to_f32(got_h[3 * hidden]), 102.0f, 1e-5f);
    SEPPIA_TEST_NEAR(seppia::bf16_to_f32(got_h[4 * hidden]), 7.0f, 1e-5f);
    SEPPIA_TEST_NEAR(seppia::bf16_to_f32(got_h[5 * hidden]), 103.0f, 1e-5f);
    SEPPIA_TEST_NEAR(seppia::bf16_to_f32(got_h[8 * hidden]), 9.0f, 1e-5f);
    SEPPIA_TEST_NEAR(seppia::bf16_to_f32(got_h[9 * hidden]), -1.0f, 1e-5f);
}

void test_pixtral_vision_encoder_gguf_mmproj(const gpu::Facts& facts, Stream stream) {
    test::TempDir tmp("nc_vision_gguf_l0");
    const std::filesystem::path quant_dir = tmp.child("UD-Q4_K_XL");
    std::filesystem::create_directories(quant_dir);
    const std::filesystem::path dummy_model = quant_dir / "model-00001-of-00002.gguf";
    const std::filesystem::path mmproj_path = tmp.child("mmproj-BF16.gguf");

    {
        test::GgufWriter w;
        w.header(1, 1);
        w.kv_str("general.architecture", "nemochonk");
        const std::vector<float> dummy(4, 1.0f);
        w.add_f32_tensor("output_norm.weight", {4}, dummy);
        w.emit_tensors(32);
        w.write_to(dummy_model);
    }

    nc::VisionConfig vcfg{};
    vcfg.num_layers = 1;
    vcfg.hidden = 32;
    vcfg.heads = 2;
    vcfg.head_dim = 16;
    vcfg.ffn_hidden = 64;
    vcfg.patch_size = 14;
    vcfg.spatial_merge = 2;
    vcfg.max_image_size = 112;
    const int llm_hidden = 64;
    const int patch_in = 3 * vcfg.patch_size * vcfg.patch_size;
    const int merge_in = vcfg.spatial_merge * vcfg.spatial_merge * vcfg.hidden;

    {
        test::GgufWriter w;
        w.header(15, 10);
        w.kv_str("general.architecture", "clip");
        w.kv_bool("clip.has_vision_encoder", true);
        w.kv_u32("clip.vision.block_count", static_cast<uint32_t>(vcfg.num_layers));
        w.kv_u32("clip.vision.embedding_length", static_cast<uint32_t>(vcfg.hidden));
        w.kv_u32("clip.vision.attention.head_count", static_cast<uint32_t>(vcfg.heads));
        w.kv_u32("clip.vision.feed_forward_length", static_cast<uint32_t>(vcfg.ffn_hidden));
        w.kv_u32("clip.vision.patch_size", static_cast<uint32_t>(vcfg.patch_size));
        w.kv_u32("clip.vision.spatial_merge_size", static_cast<uint32_t>(vcfg.spatial_merge));
        w.kv_u32("clip.vision.image_size", static_cast<uint32_t>(vcfg.max_image_size));
        w.kv_f32("clip.rope.freq_base", vcfg.rope_theta);

        uint64_t seed = 429;
        w.add_det_bf16_tensor("v.patch_embd.weight",
                              {static_cast<uint64_t>(patch_in), static_cast<uint64_t>(vcfg.hidden)},
                              seed, 0.15f);
        w.add_f32_tensor("v.pre_ln.weight", {static_cast<uint64_t>(vcfg.hidden)},
                         std::vector<float>(static_cast<std::size_t>(vcfg.hidden), 1.0f));
        w.add_f32_tensor("v.blk.0.ln1.weight", {static_cast<uint64_t>(vcfg.hidden)},
                         std::vector<float>(static_cast<std::size_t>(vcfg.hidden), 1.0f));
        w.add_f32_tensor("v.blk.0.ln2.weight", {static_cast<uint64_t>(vcfg.hidden)},
                         std::vector<float>(static_cast<std::size_t>(vcfg.hidden), 1.0f));
        w.add_det_bf16_tensor("v.blk.0.attn_q.weight",
                              {static_cast<uint64_t>(vcfg.hidden), static_cast<uint64_t>(vcfg.hidden)},
                              seed, 0.15f);
        w.add_det_bf16_tensor("v.blk.0.attn_k.weight",
                              {static_cast<uint64_t>(vcfg.hidden), static_cast<uint64_t>(vcfg.hidden)},
                              seed, 0.15f);
        w.add_det_bf16_tensor("v.blk.0.attn_v.weight",
                              {static_cast<uint64_t>(vcfg.hidden), static_cast<uint64_t>(vcfg.hidden)},
                              seed, 0.15f);
        w.add_det_bf16_tensor("v.blk.0.attn_out.weight",
                              {static_cast<uint64_t>(vcfg.hidden), static_cast<uint64_t>(vcfg.hidden)},
                              seed, 0.15f);
        w.add_det_bf16_tensor("v.blk.0.ffn_gate.weight",
                              {static_cast<uint64_t>(vcfg.hidden), static_cast<uint64_t>(vcfg.ffn_hidden)},
                              seed, 0.15f);
        w.add_det_bf16_tensor("v.blk.0.ffn_up.weight",
                              {static_cast<uint64_t>(vcfg.hidden), static_cast<uint64_t>(vcfg.ffn_hidden)},
                              seed, 0.15f);
        w.add_det_bf16_tensor("v.blk.0.ffn_down.weight",
                              {static_cast<uint64_t>(vcfg.ffn_hidden), static_cast<uint64_t>(vcfg.hidden)},
                              seed, 0.15f);
        w.add_f32_tensor("mm.input_norm.weight", {static_cast<uint64_t>(vcfg.hidden)},
                         std::vector<float>(static_cast<std::size_t>(vcfg.hidden), 2.0f));
        w.add_det_bf16_tensor("mm.patch_merger.weight",
                              {static_cast<uint64_t>(merge_in), static_cast<uint64_t>(vcfg.hidden)},
                              seed, 0.15f);
        w.add_det_bf16_tensor("mm.1.weight",
                              {static_cast<uint64_t>(vcfg.hidden), static_cast<uint64_t>(llm_hidden)},
                              seed, 0.25f);
        w.add_det_bf16_tensor("mm.2.weight",
                              {static_cast<uint64_t>(llm_hidden), static_cast<uint64_t>(llm_hidden)},
                              seed, 0.25f);
        w.emit_tensors(32);
        w.write_to(mmproj_path);
    }

    const auto found = nc::find_mmproj_gguf(dummy_model);
    SEPPIA_TEST_CHECK(found.has_value());
    SEPPIA_TEST_EQ(*found, mmproj_path);

    gpu::Paths paths{};
    nc::VisionEncoder enc(*found, nc::VisionConfig{}, llm_hidden, facts, paths, stream, false);
    SEPPIA_TEST_EQ(enc.config().num_layers, vcfg.num_layers);
    SEPPIA_TEST_EQ(enc.config().hidden, vcfg.hidden);

    nc::VisionEncoder enc_res(*found, nc::VisionConfig{}, llm_hidden, facts, paths, stream, true);
    SEPPIA_TEST_CHECK(enc_res.is_resident());
    const std::size_t scratch_res_112 = enc_res.measure_image(112, 112).temporary_bytes;
    const std::size_t naive_112_no_stage =
        models::vision_host::k_blas_ws_bytes + (112u * 112u * 3u * sizeof(float)) +
        (6u * 64u * static_cast<std::size_t>(vcfg.hidden) * sizeof(uint16_t)) +
        (2u * 64u * static_cast<std::size_t>(vcfg.ffn_hidden) * sizeof(uint16_t)) +
        (16u * static_cast<std::size_t>(merge_in + vcfg.hidden + llm_hidden) * sizeof(uint16_t));
    SEPPIA_TEST_CHECK(scratch_res_112 > models::vision_host::k_blas_ws_bytes);
    SEPPIA_TEST_CHECK(scratch_res_112 < naive_112_no_stage);

    {
        const std::filesystem::path bad_mmproj = tmp.child("bad_mmproj.gguf");
        test::GgufWriter bw;
        bw.header(1, 3);
        bw.kv_str("general.architecture", "clip");
        bw.kv_u32("clip.vision.block_count", 0);
        bw.kv_u32("clip.vision.embedding_length", 32);
        const std::vector<float> dummy(4, 1.0f);
        bw.add_f32_tensor("mm.1.weight", {4}, dummy);
        bw.emit_tensors(32);
        bw.write_to(bad_mmproj);
        SEPPIA_TEST_THROWS(
            (void)nc::VisionEncoder(bad_mmproj, nc::VisionConfig{}, llm_hidden, facts, paths,
                                    stream, false),
            std::invalid_argument);
    }

    std::vector<uint8_t> rgb(56u * 56u * 3u);
    for (std::size_t i = 0; i < rgb.size(); ++i) {
        rgb[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
    }
    const nc::EncodedVisionImage out = enc.encode(rgb.data(), 56, 56);
    SEPPIA_TEST_EQ(out.merged_h, 2);
    SEPPIA_TEST_EQ(out.merged_w, 2);
    SEPPIA_TEST_EQ(out.total_tokens, 6);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    const auto emb = download<uint16_t>(out.patch_embeddings, 4u * llm_hidden);
    double l2 = 0.0;
    for (uint16_t u : emb) {
        const float f = seppia::bf16_to_f32(u);
        SEPPIA_TEST_CHECK(std::isfinite(f));
        l2 += static_cast<double>(f) * static_cast<double>(f);
    }
    SEPPIA_TEST_CHECK(l2 > 1e-4);
}

void test_pixtral_vision_streaming_vs_resident_busy_stream(const gpu::Facts& facts, Stream stream,
                                                          bool fast_mode) {
    test::TempDir tmp("nc_vision_stream_race_l0");
    const std::filesystem::path mmproj_path = tmp.child("mmproj-2l-BF16.gguf");

    nc::VisionConfig vcfg{};
    vcfg.num_layers = 2;
    vcfg.hidden = 64;
    vcfg.heads = 4;
    vcfg.head_dim = 16;
    vcfg.ffn_hidden = 128;
    vcfg.patch_size = 14;
    vcfg.spatial_merge = 2;
    vcfg.max_image_size = 560;
    const int llm_hidden = 64;
    const int patch_in = 3 * vcfg.patch_size * vcfg.patch_size;
    const int merge_in = vcfg.spatial_merge * vcfg.spatial_merge * vcfg.hidden;

    {
        test::GgufWriter w;
        w.header(6 + vcfg.num_layers * 9, 10);
        w.kv_str("general.architecture", "clip");
        w.kv_bool("clip.has_vision_encoder", true);
        w.kv_u32("clip.vision.block_count", static_cast<uint32_t>(vcfg.num_layers));
        w.kv_u32("clip.vision.embedding_length", static_cast<uint32_t>(vcfg.hidden));
        w.kv_u32("clip.vision.attention.head_count", static_cast<uint32_t>(vcfg.heads));
        w.kv_u32("clip.vision.feed_forward_length", static_cast<uint32_t>(vcfg.ffn_hidden));
        w.kv_u32("clip.vision.patch_size", static_cast<uint32_t>(vcfg.patch_size));
        w.kv_u32("clip.vision.spatial_merge_size", static_cast<uint32_t>(vcfg.spatial_merge));
        w.kv_u32("clip.vision.image_size", static_cast<uint32_t>(vcfg.max_image_size));
        w.kv_f32("clip.rope.freq_base", vcfg.rope_theta);

        uint64_t seed = 51901;
        w.add_det_bf16_tensor("v.patch_embd.weight",
                              {static_cast<uint64_t>(patch_in), static_cast<uint64_t>(vcfg.hidden)},
                              seed, 0.15f);
        w.add_f32_tensor("v.pre_ln.weight", {static_cast<uint64_t>(vcfg.hidden)},
                         std::vector<float>(static_cast<std::size_t>(vcfg.hidden), 1.0f));
        for (int l = 0; l < vcfg.num_layers; ++l) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            const float ln_val = (l == 1) ? 50.0f : 1.0f;
            const float mat_scale = (l == 1) ? 4.0f : 0.12f;
            w.add_f32_tensor(p + "ln1.weight", {static_cast<uint64_t>(vcfg.hidden)},
                             std::vector<float>(static_cast<std::size_t>(vcfg.hidden), ln_val));
            w.add_f32_tensor(p + "ln2.weight", {static_cast<uint64_t>(vcfg.hidden)},
                             std::vector<float>(static_cast<std::size_t>(vcfg.hidden), ln_val));
            w.add_det_bf16_tensor(
                p + "attn_q.weight",
                {static_cast<uint64_t>(vcfg.hidden), static_cast<uint64_t>(vcfg.hidden)}, seed,
                mat_scale);
            w.add_det_bf16_tensor(
                p + "attn_k.weight",
                {static_cast<uint64_t>(vcfg.hidden), static_cast<uint64_t>(vcfg.hidden)}, seed,
                mat_scale);
            w.add_det_bf16_tensor(
                p + "attn_v.weight",
                {static_cast<uint64_t>(vcfg.hidden), static_cast<uint64_t>(vcfg.hidden)}, seed,
                mat_scale);
            w.add_det_bf16_tensor(
                p + "attn_out.weight",
                {static_cast<uint64_t>(vcfg.hidden), static_cast<uint64_t>(vcfg.hidden)}, seed,
                mat_scale);
            w.add_det_bf16_tensor(
                p + "ffn_gate.weight",
                {static_cast<uint64_t>(vcfg.hidden), static_cast<uint64_t>(vcfg.ffn_hidden)}, seed,
                mat_scale);
            w.add_det_bf16_tensor(
                p + "ffn_up.weight",
                {static_cast<uint64_t>(vcfg.hidden), static_cast<uint64_t>(vcfg.ffn_hidden)}, seed,
                mat_scale);
            w.add_det_bf16_tensor(
                p + "ffn_down.weight",
                {static_cast<uint64_t>(vcfg.ffn_hidden), static_cast<uint64_t>(vcfg.hidden)}, seed,
                mat_scale);
        }
        w.add_f32_tensor("mm.input_norm.weight", {static_cast<uint64_t>(vcfg.hidden)},
                         std::vector<float>(static_cast<std::size_t>(vcfg.hidden), 1.0f));
        w.add_det_bf16_tensor("mm.patch_merger.weight",
                              {static_cast<uint64_t>(merge_in), static_cast<uint64_t>(vcfg.hidden)},
                              seed, 0.15f);
        w.add_det_bf16_tensor("mm.1.weight",
                              {static_cast<uint64_t>(vcfg.hidden), static_cast<uint64_t>(llm_hidden)},
                              seed, 0.2f);
        w.add_det_bf16_tensor(
            "mm.2.weight",
            {static_cast<uint64_t>(llm_hidden), static_cast<uint64_t>(llm_hidden)}, seed, 0.2f);
        w.emit_tensors(32);
        w.write_to(mmproj_path);
    }

    gpu::Paths paths{};
    nc::VisionEncoder enc_res(mmproj_path, nc::VisionConfig{}, llm_hidden, facts, paths, stream,
                              true);
    nc::VisionEncoder enc_stream(mmproj_path, nc::VisionConfig{}, llm_hidden, facts, paths, stream,
                                 false);
    SEPPIA_TEST_CHECK(enc_res.is_resident());
    SEPPIA_TEST_CHECK(!enc_stream.is_resident());

    constexpr int k_img = 448;
    std::vector<uint8_t> rgb(static_cast<std::size_t>(k_img) * k_img * 3u);
    for (std::size_t i = 0; i < rgb.size(); ++i) {
        rgb[i] = static_cast<uint8_t>((i * 53u + 19u) & 0xFFu);
    }

    const nc::EncodedVisionImage ref_out = enc_res.encode(rgb.data(), k_img, k_img);
    const std::size_t elems =
        static_cast<std::size_t>(ref_out.merged_h) * ref_out.merged_w * llm_hidden;
    const auto ref_emb = download<uint16_t>(ref_out.patch_embeddings, elems);

    const int iters = fast_mode ? 1 : 4;
    for (int iter = 0; iter < iters; ++iter) {
        const nc::EncodedVisionImage got_out = enc_stream.encode(rgb.data(), k_img, k_img);
        SEPPIA_TEST_EQ(got_out.merged_h, ref_out.merged_h);
        SEPPIA_TEST_EQ(got_out.merged_w, ref_out.merged_w);
        const auto got_emb = download<uint16_t>(got_out.patch_embeddings, elems);
        float max_diff = 0.0f;
        std::size_t mismatches = 0;
        for (std::size_t i = 0; i < elems; ++i) {
            if (got_emb[i] != ref_emb[i]) {
                ++mismatches;
                max_diff = std::max(
                    max_diff, std::fabs(seppia::bf16_to_f32(got_emb[i]) - seppia::bf16_to_f32(ref_emb[i])));
            }
        }
        if (mismatches > 0) {
            std::fprintf(stderr,
                         "nemochonk streaming race iter=%d mismatches=%zu/%zu max_diff=%.6f\n",
                         iter, mismatches, elems, max_diff);
        }
        SEPPIA_TEST_EQ(mismatches, std::size_t{0});
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool fast_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--fast") == 0) fast_mode = true;
    }
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_nemochonk_vision", [&] {
        GpuContext gpu;
        test_pixtral_vision_kernels(fast_mode, gpu.stream.get());
        test_pixtral_vision_encoder_gguf_mmproj(gpu.facts, gpu.stream.get());
        test_pixtral_vision_streaming_vs_resident_busy_stream(gpu.facts, gpu.stream.get(),
                                                              fast_mode);
    });
}
