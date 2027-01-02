#include "l0_harness.h"

#include "core/convert.h"
#include "cuda/check.h"
#include "cuda/buffer.h"
#include "core/os.h"
#include "kernels/blas/blas.h"
#include "kernels/common/tree_spec.h"
#include "kernels/head/head.h"
#include "kernels/norm/norm.h"
#include "models/common/registry.h"
#include "models/muse_glimmer/arch.h"
#include "models/muse_glimmer/internal.h"
#include "models/muse_glimmer/kernels.h"
#include "models/muse_glimmer/probe.h"
#include "spec/suffix.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

using namespace seppia;
using namespace seppia::test;
namespace mg = seppia::models::muse_glimmer;

namespace {

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

float bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t pattern_val(int tok, int elem, int salt) {
    const float v = std::sin(static_cast<float>(tok * 13 + elem * 3 + salt) * 0.07f) * 2.5f;
    return f32_to_bf16(v);
}

void test_swa_ring_write_stage_and_commit() {
    cuda::OwnedStream stream = cuda::OwnedStream::create();
    constexpr int k_win = 16;
    constexpr int k_kv_heads = 2;
    constexpr int k_hd = 128;
    constexpr int k_row = k_kv_heads * k_hd;

    const std::size_t ring_bytes =
        static_cast<std::size_t>(k_win) * static_cast<std::size_t>(k_row) * sizeof(uint16_t);
    cuda::DeviceBuffer d_k_ring(ring_bytes);
    cuda::DeviceBuffer d_v_ring(ring_bytes);
    CUDA_CHECK(cudaMemsetAsync(d_k_ring.data(), 0, ring_bytes, stream.get()));
    CUDA_CHECK(cudaMemsetAsync(d_v_ring.data(), 0, ring_bytes, stream.get()));

    cuda::DeviceBuffer d_k_one(static_cast<std::size_t>(k_row) * sizeof(uint16_t));
    cuda::DeviceBuffer d_v_one(static_cast<std::size_t>(k_row) * sizeof(uint16_t));
    cuda::DeviceBuffer d_pos(2u * sizeof(int64_t));
    cuda::DeviceBuffer d_staged_pos(2u * sizeof(int64_t));

    std::vector<uint16_t> h_k(k_row);
    std::vector<uint16_t> h_v(k_row);
    for (int pos = 0; pos < 25; ++pos) {
        for (int e = 0; e < k_row; ++e) {
            h_k[static_cast<std::size_t>(e)] = pattern_val(pos, e, 1);
            h_v[static_cast<std::size_t>(e)] = pattern_val(pos, e, 2);
        }
        const int64_t p_pair[2] = {pos, pos};
        CUDA_CHECK(cudaMemcpyAsync(d_k_one.data(), h_k.data(), h_k.size() * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice, stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(d_v_one.data(), h_v.data(), h_v.size() * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice, stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(d_pos.data(), p_pair, sizeof(p_pair), cudaMemcpyHostToDevice,
                                   stream.get()));
        mg::kernels::swa_ring_write_one(d_k_one.data(), d_v_one.data(), d_k_ring.data(),
                                           d_v_ring.data(), 0,
                                           static_cast<const int64_t*>(d_pos.data()), k_win,
                                           k_kv_heads, k_hd, stream.get());
    }

    constexpr int k_m = 4;
    std::vector<uint16_t> h_k_new(static_cast<std::size_t>(k_m) * k_row);
    std::vector<uint16_t> h_v_new(static_cast<std::size_t>(k_m) * k_row);
    for (int t = 0; t < k_m; ++t) {
        for (int e = 0; e < k_row; ++e) {
            h_k_new[static_cast<std::size_t>(t * k_row + e)] = pattern_val(25 + t, e, 1);
            h_v_new[static_cast<std::size_t>(t * k_row + e)] = pattern_val(25 + t, e, 2);
        }
    }
    cuda::DeviceBuffer d_k_new(h_k_new.size() * sizeof(uint16_t));
    cuda::DeviceBuffer d_v_new(h_v_new.size() * sizeof(uint16_t));
    cuda::DeviceBuffer d_k_stage(static_cast<std::size_t>(k_win - 1 + k_m) * k_row * sizeof(uint16_t));
    cuda::DeviceBuffer d_v_stage(static_cast<std::size_t>(k_win - 1 + k_m) * k_row * sizeof(uint16_t));
    CUDA_CHECK(cudaMemcpyAsync(d_k_new.data(), h_k_new.data(), h_k_new.size() * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(d_v_new.data(), h_v_new.data(), h_v_new.size() * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, stream.get()));
    const int64_t p25[2] = {25, 25};
    CUDA_CHECK(cudaMemcpyAsync(d_pos.data(), p25, sizeof(p25), cudaMemcpyHostToDevice, stream.get()));

    mg::kernels::swa_ring_stage_tail_and_new(
        d_k_ring.data(), d_v_ring.data(), d_k_new.data(), d_v_new.data(), d_k_stage.data(),
        d_v_stage.data(), 0, static_cast<const int64_t*>(d_pos.data()),
        static_cast<int64_t*>(d_staged_pos.data()), k_m, k_win, k_kv_heads, k_hd, stream.get());

    int64_t h_staged_pos[2] = {-1, -1};
    std::vector<uint16_t> h_ks(static_cast<std::size_t>(k_win - 1 + k_m) * k_row);
    std::vector<uint16_t> h_vs(static_cast<std::size_t>(k_win - 1 + k_m) * k_row);
    CUDA_CHECK(cudaMemcpyAsync(h_staged_pos, d_staged_pos.data(), sizeof(h_staged_pos),
                               cudaMemcpyDeviceToHost, stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(h_ks.data(), d_k_stage.data(), h_ks.size() * sizeof(uint16_t),
                               cudaMemcpyDeviceToHost, stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(h_vs.data(), d_v_stage.data(), h_vs.size() * sizeof(uint16_t),
                               cudaMemcpyDeviceToHost, stream.get()));
    cuda::sync_download(stream.get());

    SEPPIA_TEST_EQ(h_staged_pos[0], int64_t{k_win - 1});
    for (int r = 0; r < k_win - 1 + k_m; ++r) {
        const int orig_pos = 25 - (k_win - 1) + r;
        for (int e = 0; e < k_row; ++e) {
            SEPPIA_TEST_EQ(h_ks[static_cast<std::size_t>(r * k_row + e)],
                           pattern_val(orig_pos, e, 1));
            SEPPIA_TEST_EQ(h_vs[static_cast<std::size_t>(r * k_row + e)],
                           pattern_val(orig_pos, e, 2));
        }
    }

    kernels::TreeCommit tc{};
    tc.count = 2;
    tc.path[0] = 0;
    tc.path[1] = 2;
    cuda::DeviceBuffer d_tc(sizeof(tc));
    CUDA_CHECK(cudaMemcpyAsync(d_tc.data(), &tc, sizeof(tc), cudaMemcpyHostToDevice, stream.get()));
    mg::kernels::swa_ring_commit_range(
        d_k_new.data(), d_v_new.data(), d_k_ring.data(), d_v_ring.data(), 25, nullptr, k_m,
        static_cast<const kernels::TreeCommit*>(d_tc.data()), k_win, k_kv_heads, k_hd,
        stream.get());

    std::vector<uint16_t> h_ring_k(static_cast<std::size_t>(k_win) * k_row);
    CUDA_CHECK(cudaMemcpyAsync(h_ring_k.data(), d_k_ring.data(), ring_bytes, cudaMemcpyDeviceToHost,
                               stream.get()));
    cuda::sync_download(stream.get());
    SEPPIA_TEST_EQ(h_ring_k[static_cast<std::size_t>((25 % k_win) * k_row)], pattern_val(25, 0, 1));
    SEPPIA_TEST_EQ(h_ring_k[static_cast<std::size_t>((26 % k_win) * k_row)], pattern_val(27, 0, 1));
    SEPPIA_TEST_EQ(h_ring_k[static_cast<std::size_t>((27 % k_win) * k_row)], pattern_val(11, 0, 1));
}

void test_post_norm_eps_mutation_proof() {
    cuda::OwnedStream stream = cuda::OwnedStream::create();
    constexpr int k_cols = 256;
    std::vector<uint16_t> h_x(k_cols);
    std::vector<float> h_w(k_cols, 1.0f);
    for (int i = 0; i < k_cols; ++i) {
        h_x[static_cast<std::size_t>(i)] = f32_to_bf16(1.0e-4f * ((i & 1) ? 1.0f : -1.0f));
    }
    cuda::DeviceBuffer d_x(h_x.size() * sizeof(uint16_t));
    cuda::DeviceBuffer d_w(h_w.size() * sizeof(float));
    cuda::DeviceBuffer d_o_e8(h_x.size() * sizeof(uint16_t));
    cuda::DeviceBuffer d_o_e5(h_x.size() * sizeof(uint16_t));
    CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x.data(), d_x.bytes(), cudaMemcpyHostToDevice,
                               stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(d_w.data(), h_w.data(), d_w.bytes(), cudaMemcpyHostToDevice,
                               stream.get()));

    kernels::norm::rms_norm(static_cast<const __nv_bfloat16*>(d_x.data()),
                            static_cast<const float*>(d_w.data()), 1, k_cols,
                            mg::k_default_post_norm_eps,
                            static_cast<__nv_bfloat16*>(d_o_e8.data()), stream.get());
    kernels::norm::rms_norm(static_cast<const __nv_bfloat16*>(d_x.data()),
                            static_cast<const float*>(d_w.data()), 1, k_cols,
                            mg::k_default_rms_norm_eps,
                            static_cast<__nv_bfloat16*>(d_o_e5.data()), stream.get());

    std::vector<uint16_t> o_e8(k_cols);
    std::vector<uint16_t> o_e5(k_cols);
    CUDA_CHECK(cudaMemcpyAsync(o_e8.data(), d_o_e8.data(), d_o_e8.bytes(), cudaMemcpyDeviceToHost,
                               stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(o_e5.data(), d_o_e5.data(), d_o_e5.bytes(), cudaMemcpyDeviceToHost,
                               stream.get()));
    cuda::sync_download(stream.get());

    const float v_e8 = std::abs(bf16_to_f32(o_e8[0]));
    const float v_e5 = std::abs(bf16_to_f32(o_e5[0]));
    SEPPIA_TEST_CHECK(v_e8 > 0.65f && v_e8 < 0.75f);
    SEPPIA_TEST_CHECK(v_e5 < 0.05f);
    SEPPIA_TEST_CHECK(v_e8 > 10.0f * v_e5);
}

void test_apply_logit_softcap_edges() {
    cuda::OwnedStream stream = cuda::OwnedStream::create();
    const std::vector<float> in{
        0.0f,
        1.0f,
        -1.0f,
        50.0f,
        -50.0f,
        1.0e6f,
        -1.0e6f,
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(),
    };
    cuda::DeviceBuffer d_logits(in.size() * sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(d_logits.data(), in.data(), d_logits.bytes(), cudaMemcpyHostToDevice,
                               stream.get()));
    kernels::head::apply_logit_softcap(static_cast<float*>(d_logits.data()), in.size(),
                                       mg::k_default_output_multiplier,
                                       mg::k_default_final_logit_softcapping, stream.get());
    std::vector<float> out(in.size(), 0.0f);
    CUDA_CHECK(cudaMemcpyAsync(out.data(), d_logits.data(), d_logits.bytes(),
                               cudaMemcpyDeviceToHost, stream.get()));
    cuda::sync_download(stream.get());

    SEPPIA_TEST_CHECK(std::abs(out[0]) < 1e-6f);
    for (std::size_t i = 1; i < 7; ++i) {
        const double ref =
            static_cast<double>(mg::k_default_final_logit_softcapping) *
            std::tanh(static_cast<double>(in[i]) *
                      static_cast<double>(mg::k_default_output_multiplier) /
                      static_cast<double>(mg::k_default_final_logit_softcapping));
        SEPPIA_TEST_CHECK(std::abs(static_cast<double>(out[i]) - ref) < 1e-4);
    }
    SEPPIA_TEST_CHECK(std::abs(out[7] - mg::k_default_final_logit_softcapping) < 1e-5f);
    SEPPIA_TEST_CHECK(std::abs(out[8] + mg::k_default_final_logit_softcapping) < 1e-5f);
    SEPPIA_TEST_CHECK(std::isnan(out[9]));
}

void test_apply_edit_bf16() {
    cuda::OwnedStream stream = cuda::OwnedStream::create();
    constexpr int k_rows = 2;
    constexpr int k_hidden = 128;
    std::vector<uint16_t> h_x(static_cast<std::size_t>(k_rows) * k_hidden);
    std::vector<float> h_steer(k_hidden);
    for (int r = 0; r < k_rows; ++r) {
        for (int c = 0; c < k_hidden; ++c) {
            h_x[static_cast<std::size_t>(r * k_hidden + c)] =
                f32_to_bf16(0.25f * static_cast<float>(r + 1) + 0.01f * static_cast<float>(c));
        }
    }
    for (int c = 0; c < k_hidden; ++c) h_steer[static_cast<std::size_t>(c)] = 0.5f;

    cuda::DeviceBuffer d_x(h_x.size() * sizeof(uint16_t));
    cuda::DeviceBuffer d_s(h_steer.size() * sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(d_x.data(), h_x.data(), d_x.bytes(), cudaMemcpyHostToDevice,
                               stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(d_s.data(), h_steer.data(), d_s.bytes(), cudaMemcpyHostToDevice,
                               stream.get()));
    weights::edit::Visit v{};
    v.steer_vec = static_cast<const float*>(d_s.data());
    v.steer_alpha = 2.0f;
    mg::kernels::apply_edit_bf16(d_x.data(), k_rows, k_hidden, v, stream.get());

    std::vector<uint16_t> out(h_x.size());
    CUDA_CHECK(cudaMemcpyAsync(out.data(), d_x.data(), d_x.bytes(), cudaMemcpyDeviceToHost,
                               stream.get()));
    cuda::sync_download(stream.get());

    for (std::size_t i = 0; i < h_x.size(); ++i) {
        const float want = bf16_to_f32(h_x[i]) + 1.0f;
        const float got = bf16_to_f32(out[i]);
        SEPPIA_TEST_CHECK(std::abs(got - want) < 0.03f);
    }
}

struct StEntry {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<std::byte> bytes;
};

void write_safetensors_raw(const std::filesystem::path& path, const std::vector<StEntry>& entries) {
    std::ostringstream hdr;
    hdr << "{";
    std::size_t off = 0;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const StEntry& e = entries[i];
        if (i > 0) hdr << ",";
        hdr << "\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
        for (std::size_t d = 0; d < e.shape.size(); ++d) {
            if (d > 0) hdr << ",";
            hdr << e.shape[d];
        }
        hdr << "],\"data_offsets\":[" << off << "," << (off + e.bytes.size()) << "]}";
        off += e.bytes.size();
    }
    hdr << "}";
    const std::string hdr_str = hdr.str();
    const uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(&hdr_len), 8);
    out.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    for (const StEntry& e : entries) {
        out.write(reinterpret_cast<const char*>(e.bytes.data()),
                  static_cast<std::streamsize>(e.bytes.size()));
    }
}

void write_muse_config(const std::filesystem::path& dir, int hidden, int layers, int q_heads,
                       int kv_heads, int head_dim, int inter, int vocab, int win) {
    std::ostringstream cfg;
    cfg << "{\n"
        << "  \"architectures\": [\"MuseGlimmerForConditionalGeneration\"],\n"
        << "  \"model_type\": \"muse_glimmer\",\n"
        << "  \"text_config\": {\n"
        << "    \"model_type\": \"muse_glimmer_text\",\n"
        << "    \"hidden_size\": " << hidden << ",\n"
        << "    \"num_hidden_layers\": " << layers << ",\n"
        << "    \"num_attention_heads\": " << q_heads << ",\n"
        << "    \"num_key_value_heads\": " << kv_heads << ",\n"
        << "    \"head_dim\": " << head_dim << ",\n"
        << "    \"intermediate_size\": " << inter << ",\n"
        << "    \"vocab_size\": " << vocab << ",\n"
        << "    \"sliding_window\": " << win << ",\n"
        << "    \"max_position_embeddings\": 512,\n"
        << "    \"rms_norm_eps\": 1e-5,\n"
        << "    \"post_norm_eps\": 1e-8,\n"
        << "    \"qk_scale_factor\": 3.87,\n"
        << "    \"output_multiplier\": 0.19611613513818404,\n"
        << "    \"final_logit_softcapping\": 20.0,\n"
        << "    \"layer_types\": [\"sliding_attention\", \"full_attention\"],\n"
        << "    \"layer_rope_theta\": [500000.0, 0.0]\n"
        << "  }\n"
        << "}\n";
    std::ofstream(dir / "config.json") << cfg.str();
}

StEntry make_f32_entry(const std::string& name, std::vector<int64_t> shape, float val) {
    std::size_t n = 1;
    for (int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<std::byte> b(n * 4);
    for (std::size_t i = 0; i < n; ++i) std::memcpy(b.data() + i * 4, &val, 4);
    return {name, "F32", std::move(shape), std::move(b)};
}

StEntry make_bf16_entry(const std::string& name, std::vector<int64_t> shape, float amp,
                        uint32_t salt) {
    std::size_t n = 1;
    for (int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<std::byte> b(n * 2);
    for (std::size_t i = 0; i < n; ++i) {
        const float v = amp * std::sin(static_cast<float>((i * 7 + salt) % 251) * 0.19f);
        const uint16_t h = f32_to_bf16(v);
        std::memcpy(b.data() + i * 2, &h, 2);
    }
    return {name, "BF16", std::move(shape), std::move(b)};
}

void append_fp8_block_and_ref(std::vector<StEntry>& mixed, std::vector<StEntry>& ref_bf16,
                              const std::string& stem, int rows, int cols, uint32_t salt) {
    const int br = (rows + 127) / 128;
    const int bc = (cols + 127) / 128;
    std::vector<std::byte> codes(static_cast<std::size_t>(rows) * cols);
    std::vector<float> scales(static_cast<std::size_t>(br) * bc);
    for (int r = 0; r < br; ++r) {
        for (int c = 0; c < bc; ++c) {
            scales[static_cast<std::size_t>(r * bc + c)] =
                0.015f + 0.005f * static_cast<float>((r * 3 + c + salt) % 5);
        }
    }
    std::vector<std::byte> bf16_bytes(static_cast<std::size_t>(rows) * cols * 2);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const float raw =
                2.0f * std::sin(static_cast<float>((r * 13 + c * 5 + salt) % 199) * 0.23f);
            const uint8_t q = seppia::f32_to_fp8_e4m3(raw);
            const std::size_t idx = static_cast<std::size_t>(r) * cols + static_cast<std::size_t>(c);
            codes[idx] = static_cast<std::byte>(q);
            const float sc = scales[static_cast<std::size_t>((r / 128) * bc + (c / 128))];
            const uint16_t bf = f32_to_bf16(seppia::fp8_e4m3_to_f32(q) * sc);
            std::memcpy(bf16_bytes.data() + idx * 2, &bf, 2);
        }
    }
    std::vector<std::byte> scale_bytes(scales.size() * 4);
    std::memcpy(scale_bytes.data(), scales.data(), scale_bytes.size());
    mixed.push_back({stem + ".weight", "F8_E4M3", {rows, cols}, std::move(codes)});
    mixed.push_back({stem + ".weight_scale_inv", "F32", {br, bc}, std::move(scale_bytes)});
    ref_bf16.push_back({stem + ".weight", "BF16", {rows, cols}, std::move(bf16_bytes)});
}

void append_nvfp4_and_ref(std::vector<StEntry>& mixed, std::vector<StEntry>& ref_bf16,
                          const std::string& stem, int rows, int cols, uint32_t salt) {
    const int ng = cols / 16;
    const float scale_2 = 0.02f;
    std::vector<std::byte> packed(static_cast<std::size_t>(rows) * (cols / 2));
    std::vector<std::byte> scales(static_cast<std::size_t>(rows) * ng);
    std::vector<std::byte> bf16_bytes(static_cast<std::size_t>(rows) * cols * 2);
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < ng; ++g) {
            const uint8_t sb = seppia::f32_to_fp8_e4m3(
                0.5f + 0.125f * static_cast<float>((r + g * 3 + salt) % 7));
            scales[static_cast<std::size_t>(r) * ng + static_cast<std::size_t>(g)] =
                static_cast<std::byte>(sb);
            const float eff_s = seppia::fp8_e4m3_to_f32(sb) * scale_2;
            for (int k = 0; k < 16; k += 2) {
                const uint8_t n0 = static_cast<uint8_t>((r * 5 + g * 3 + k + salt) & 0x0Fu);
                const uint8_t n1 = static_cast<uint8_t>((r * 7 + g * 11 + k + 1 + salt) & 0x0Fu);
                const std::size_t col = static_cast<std::size_t>(g * 16 + k);
                packed[static_cast<std::size_t>(r) * (cols / 2) + col / 2] =
                    static_cast<std::byte>((n1 << 4) | n0);
                const uint16_t h0 = f32_to_bf16(seppia::e2m1_nibble_to_f32(n0) * eff_s);
                const uint16_t h1 = f32_to_bf16(seppia::e2m1_nibble_to_f32(n1) * eff_s);
                const std::size_t base = (static_cast<std::size_t>(r) * cols + col) * 2;
                std::memcpy(bf16_bytes.data() + base, &h0, 2);
                std::memcpy(bf16_bytes.data() + base + 2, &h1, 2);
            }
        }
    }
    std::vector<std::byte> s2_bytes(4);
    std::memcpy(s2_bytes.data(), &scale_2, 4);
    mixed.push_back({stem + ".weight", "U8", {rows, cols / 2}, std::move(packed)});
    mixed.push_back({stem + ".weight_scale", "F8_E4M3", {rows, ng}, std::move(scales)});
    mixed.push_back({stem + ".weight_scale_2", "F32", {}, std::move(s2_bytes)});
    ref_bf16.push_back({stem + ".weight", "BF16", {rows, cols}, std::move(bf16_bytes)});
}

void write_tiny_lora(const std::filesystem::path& path, int q_dim, int hidden, int inter) {
    constexpr int k_rank = 4;
    std::vector<StEntry> ts;
    ts.push_back(make_bf16_entry("base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
                                 {k_rank, hidden}, 0.25f, 301));
    ts.push_back(make_bf16_entry("base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight",
                                 {q_dim, k_rank}, 0.25f, 302));
    ts.push_back(make_bf16_entry("base_model.model.model.language_model.layers.0.mlp.down_proj.lora_A.weight",
                                 {k_rank, inter}, 0.25f, 303));
    ts.push_back(make_bf16_entry("base_model.model.model.language_model.layers.0.mlp.down_proj.lora_B.weight",
                                 {hidden, k_rank}, 0.25f, 304));
    write_safetensors_raw(path, ts);
}

void test_mixed_modelopt_fp8_pb_wo_and_nvfp4() {
    {
        cuda::OwnedStream warm_stream = cuda::OwnedStream::create();
        kernels::blas::prewarm(0, warm_stream.get());
        cuda::sync_setup(warm_stream.get());
    }
    const auto base_dir = std::filesystem::temp_directory_path() /
                          ("seppia_mg_mixed_" + std::to_string(os::process_id()));
    const auto mixed_dir = base_dir / "mixed";
    const auto ref_dir = base_dir / "ref";
    const auto lora_path = base_dir / "adapter.safetensors";
    struct DirCleanup {
        std::filesystem::path root;
        ~DirCleanup() noexcept {
            std::error_code ec;
            std::filesystem::remove_all(root, ec);
        }
    } cleanup{base_dir};
    std::filesystem::create_directories(mixed_dir);
    std::filesystem::create_directories(ref_dir);

    constexpr int k_h = 256;
    constexpr int k_layers = 2;
    constexpr int k_qh = 16;
    constexpr int k_kvh = 1;
    constexpr int k_hd = 128;
    constexpr int k_inter = 512;
    constexpr int k_vocab = 256;
    constexpr int k_win = 32;
    constexpr int k_q_dim = k_qh * k_hd;
    constexpr int k_kv_dim = k_kvh * k_hd;

    write_muse_config(mixed_dir, k_h, k_layers, k_qh, k_kvh, k_hd, k_inter, k_vocab, k_win);
    write_muse_config(ref_dir, k_h, k_layers, k_qh, k_kvh, k_hd, k_inter, k_vocab, k_win);

    std::vector<StEntry> mixed_ts;
    std::vector<StEntry> ref_ts;
    auto push_shared = [&](StEntry e) {
        ref_ts.push_back(e);
        mixed_ts.push_back(std::move(e));
    };
    push_shared(make_bf16_entry("model.language_model.embed_tokens.weight", {k_vocab, k_h}, 0.08f, 1));
    push_shared(make_f32_entry("model.language_model.norm.weight", {k_h}, 1.0f));
    push_shared(make_bf16_entry("lm_head.weight", {k_vocab, k_h}, 0.06f, 2));

    for (int l = 0; l < k_layers; ++l) {
        const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
        const uint32_t s = static_cast<uint32_t>(100 * (l + 1));
        push_shared(make_f32_entry(p + "input_layernorm.weight", {k_h}, 0.0f));
        push_shared(make_f32_entry(p + "post_attention_layernorm.weight", {k_h}, 0.0f));
        push_shared(make_f32_entry(p + "pre_feedforward_layernorm.weight", {k_h}, 0.0f));
        push_shared(make_f32_entry(p + "post_feedforward_layernorm.weight", {k_h}, 0.0f));
        append_fp8_block_and_ref(mixed_ts, ref_ts, p + "self_attn.q_proj", k_q_dim, k_h, s + 1);
        append_fp8_block_and_ref(mixed_ts, ref_ts, p + "self_attn.k_proj", k_kv_dim, k_h, s + 2);
        append_fp8_block_and_ref(mixed_ts, ref_ts, p + "self_attn.v_proj", k_kv_dim, k_h, s + 3);
        append_fp8_block_and_ref(mixed_ts, ref_ts, p + "self_attn.gate_proj", k_q_dim, k_h, s + 4);
        append_fp8_block_and_ref(mixed_ts, ref_ts, p + "self_attn.o_proj", k_h, k_q_dim, s + 5);
        append_nvfp4_and_ref(mixed_ts, ref_ts, p + "mlp.gate_proj", k_inter, k_h, s + 6);
        append_nvfp4_and_ref(mixed_ts, ref_ts, p + "mlp.up_proj", k_inter, k_h, s + 7);
        append_nvfp4_and_ref(mixed_ts, ref_ts, p + "mlp.down_proj", k_h, k_inter, s + 8);
    }
    write_safetensors_raw(mixed_dir / "model.safetensors", mixed_ts);
    write_safetensors_raw(ref_dir / "model.safetensors", ref_ts);
    write_tiny_lora(lora_path, k_q_dim, k_h, k_inter);

    const std::array<int32_t, 4> prompt = {1, 7, 19, 43};
    auto run_mixed_pair = [&](bool verbose) {
        std::vector<float> no_lora_logits;
        for (bool with_lora : {false, true}) {
            l0::GpuContext ctx;
            models::FootprintProbeInput probe_in{};
            probe_in.model_path = mixed_dir;
            probe_in.facts = ctx.facts;
            probe_in.profile.precision.dense = weights::QuantFormat::bf16;
            probe_in.profile.precision.kv = kv::Format::bf16;
            probe_in.profile.prefill_chunk_tokens = 64;
            if (with_lora) {
                probe_in.loras.push_back({lora_path, 1.0f});
            }
            const mem::ModelFootprint fp = mg::family().probe_footprint(probe_in);
            const std::size_t probed_weights =
                fp.static_dense_bytes + fp.embed_bytes + fp.lm_head_bytes;
            SEPPIA_TEST_CHECK(probed_weights > 0);

            auto make_cfg = [&](const std::filesystem::path& dir) {
                models::RuntimeConfig cfg{};
                cfg.model_path = dir;
                cfg.facts = ctx.facts;
                cfg.profile.precision.dense = weights::QuantFormat::bf16;
                cfg.profile.precision.kv = kv::Format::bf16;
                cfg.profile.precision.paths = ctx.paths;
                cfg.profile.prefill_chunk_tokens = 64;
                cfg.max_ctx_tokens = 256;
                cfg.use_cuda_graphs = false;
                if (with_lora) {
                    cfg.loras.push_back({lora_path, 1.0f});
                }
                return cfg;
            };

            auto rt_mixed_ptr = std::make_unique<mg::Model>(make_cfg(mixed_dir), weights::edit::Plan{});
            auto rt_ref_ptr = std::make_unique<mg::Model>(make_cfg(ref_dir), weights::edit::Plan{});
            mg::Model& rt_mixed = *rt_mixed_ptr;
            mg::Model& rt_ref = *rt_ref_ptr;
            const mem::PoolConfig pool_cfg{
                .max_slots = 1,
                .kv =
                    {
                        .ctx_tokens = 256,
                        .page_tokens = seppia::kernels::attn::k_kv_page_tokens,
                        .reserved_pages = 256 / seppia::kernels::attn::k_kv_page_tokens,
                        .initial_mapped_pages = 256 / seppia::kernels::attn::k_kv_page_tokens,
                        .floor_pages = 256 / seppia::kernels::attn::k_kv_page_tokens,
                    },
                .prefill_chunk_tokens = 64,
            };
            rt_mixed.init_batch_pool(pool_cfg);
            rt_ref.init_batch_pool(pool_cfg);

            const weights::Policy pol = rt_mixed.resolved_policy();
            SEPPIA_TEST_EQ(static_cast<int>(pol.wproj.size()), k_layers);
            if (!with_lora) {
                SEPPIA_TEST_EQ(pol.wproj[0], weights::QuantFormat::fp8_block);
                SEPPIA_TEST_EQ(pol.wo[0], weights::QuantFormat::fp8_block);
                SEPPIA_TEST_EQ(pol.wproj[1], weights::QuantFormat::fp8_block);
            } else {
                SEPPIA_TEST_EQ(pol.wproj[0], weights::QuantFormat::bf16);
                SEPPIA_TEST_EQ(pol.wproj[1], weights::QuantFormat::fp8_block);
            }

            const std::size_t expected_fp8_layer =
                (static_cast<std::size_t>(k_q_dim) * k_h +
                 static_cast<std::size_t>(k_q_dim / 128) * (k_h / 128) * 4u) * 2u +
                (static_cast<std::size_t>(k_kv_dim) * k_h +
                 static_cast<std::size_t>(k_kv_dim / 128) * (k_h / 128) * 4u) * 2u +
                (static_cast<std::size_t>(k_h) * k_q_dim +
                 static_cast<std::size_t>(k_h / 128) * (k_q_dim / 128) * 4u);
            const std::size_t expected_nvfp4_layer =
                (static_cast<std::size_t>(k_inter) * (k_h / 2) +
                 static_cast<std::size_t>(k_inter) * (k_h / 16)) * 2u +
                (static_cast<std::size_t>(k_h) * (k_inter / 2) +
                 static_cast<std::size_t>(k_h) * (k_inter / 16));
            const std::size_t expected_norms =
                static_cast<std::size_t>(k_layers * 4 + 1) * static_cast<std::size_t>(k_h) * 4u;
            const std::size_t expected_embed_head =
                2u * static_cast<std::size_t>(k_vocab) * static_cast<std::size_t>(k_h) * 2u;
            if (!with_lora) {
                const std::size_t expected_weights =
                    static_cast<std::size_t>(k_layers) *
                        (expected_fp8_layer + expected_nvfp4_layer) +
                    expected_norms + expected_embed_head;
                const double diff_pct =
                    std::abs(static_cast<double>(probed_weights) -
                             static_cast<double>(expected_weights)) /
                    static_cast<double>(expected_weights);
                SEPPIA_TEST_CHECK(diff_pct <= 0.02);
            }

            const models::PrefillRequest pre_req{.tokens = prompt, .start_pos = 0};
            const models::PrefillOut pre_mixed = rt_mixed.prefill(pre_req);
            const models::PrefillOut pre_ref = rt_ref.prefill(pre_req);
            std::vector<float> got_pre(k_vocab), ref_pre(k_vocab);
            rt_mixed.download_logits(pre_mixed.last_logits_dev, got_pre);
            rt_ref.download_logits(pre_ref.last_logits_dev, ref_pre);

            const std::array<int32_t, 1> tok11{11};
            const float* dec_mixed = rt_mixed.step_logits(tok11, static_cast<int>(prompt.size()));
            const float* dec_ref = rt_ref.step_logits(tok11, static_cast<int>(prompt.size()));
            std::vector<float> got_dec(k_vocab), ref_dec(k_vocab);
            rt_mixed.download_logits(dec_mixed, got_dec);
            rt_ref.download_logits(dec_ref, ref_dec);

            auto check_parity = [with_lora, verbose](const char* stage,
                                                     const std::vector<float>& got,
                                                     const std::vector<float>& ref) {
                double num = 0.0;
                double den = 0.0;
                double max_abs = 0.0;
                for (std::size_t i = 0; i < got.size(); ++i) {
                    SEPPIA_TEST_CHECK(std::isfinite(got[i]));
                    const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
                    num += d * d;
                    den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
                    max_abs = std::max(max_abs, std::abs(d));
                }
                const double rl2 = std::sqrt(num / std::max(den, 1e-18));
                if (verbose) {
                    std::printf("  muse_glimmer mixed[%s, lora=%d]: rel_l2=%.6f max_abs=%.6f\n",
                                stage, with_lora ? 1 : 0, rl2, max_abs);
                }
                SEPPIA_TEST_CHECK(rl2 < 1e-2);
                SEPPIA_TEST_CHECK(max_abs < 2e-2);
            };
            check_parity("prefill", got_pre, ref_pre);
            check_parity("decode", got_dec, ref_dec);

            if (!with_lora) {
                no_lora_logits = got_dec;
            } else {
                double delta = 0.0;
                for (std::size_t i = 0; i < got_dec.size(); ++i) {
                    delta = std::max(delta, std::abs(static_cast<double>(got_dec[i]) -
                                                     static_cast<double>(no_lora_logits[i])));
                }
                SEPPIA_TEST_CHECK(delta > 1e-3);
            }
        }
    };
    run_mixed_pair(false);
    VramScope vram;
    run_mixed_pair(true);
    vram.check_clean("muse_glimmer_mixed_fp8_pb_wo_nvfp4");
}

class StubTapsDrafter final : public spec::Drafter {
  public:
    spec::Caps caps() const noexcept override {
        spec::Caps c{};
        c.kind = spec::Kind::dflash2;
        c.fingerprint_hash = 0xBEEFULL;
        c.tap_layers = taps_;
        c.max_tokens = 4;
        c.has_taps = true;
        return c;
    }
    spec::Proposal proposal_buffers() const noexcept override { return {}; }
    void reset(Stream) override {}
    void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
    spec::Proposal propose(int32_t, int, const spec::DraftArgs&, Stream) override { return {}; }
    spec::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                           const spec::DraftArgs&, Stream) override {
        return {};
    }
    void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                      Stream) override {}
    void save_checkpoint(Stream) override {}
    void restore_checkpoint(Stream) override {}
    spec::CheckpointSpans checkpoint_spans() override { return {}; }
    bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return false; }

  private:
    std::array<int, 2> taps_{0, 1};
};

void test_deferred_state_lifecycle_and_scratch_parity() {
    {
        cuda::OwnedStream warm_stream = cuda::OwnedStream::create();
        kernels::blas::prewarm(0, warm_stream.get());
        cuda::sync_setup(warm_stream.get());
    }
    const auto dir = std::filesystem::temp_directory_path() /
                     ("seppia_mg_deferred_" + std::to_string(os::process_id()));
    struct DirCleanup {
        std::filesystem::path root;
        ~DirCleanup() noexcept {
            std::error_code ec;
            std::filesystem::remove_all(root, ec);
        }
    } cleanup{dir};
    std::filesystem::create_directories(dir);

    constexpr int k_h = 512;
    constexpr int k_layers = 2;
    constexpr int k_qh = 16;
    constexpr int k_kvh = 1;
    constexpr int k_hd = 128;
    constexpr int k_inter = 512;
    constexpr int k_vocab = 256;
    constexpr int k_win = 32;
    constexpr int k_q_dim = k_qh * k_hd;
    constexpr int k_kv_dim = k_kvh * k_hd;

    write_muse_config(dir, k_h, k_layers, k_qh, k_kvh, k_hd, k_inter, k_vocab, k_win);
    std::vector<StEntry> ts;
    ts.push_back(make_bf16_entry("model.language_model.embed_tokens.weight", {k_vocab, k_h}, 0.08f, 1));
    ts.push_back(make_f32_entry("model.language_model.norm.weight", {k_h}, 1.0f));
    ts.push_back(make_bf16_entry("lm_head.weight", {k_vocab, k_h}, 0.06f, 2));
    for (int l = 0; l < k_layers; ++l) {
        const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
        const uint32_t s = static_cast<uint32_t>(200 * (l + 1));
        ts.push_back(make_f32_entry(p + "input_layernorm.weight", {k_h}, 0.0f));
        ts.push_back(make_f32_entry(p + "post_attention_layernorm.weight", {k_h}, 0.0f));
        ts.push_back(make_f32_entry(p + "pre_feedforward_layernorm.weight", {k_h}, 0.0f));
        ts.push_back(make_f32_entry(p + "post_feedforward_layernorm.weight", {k_h}, 0.0f));
        ts.push_back(make_bf16_entry(p + "self_attn.q_proj.weight", {k_q_dim, k_h}, 0.05f, s + 1));
        ts.push_back(make_bf16_entry(p + "self_attn.k_proj.weight", {k_kv_dim, k_h}, 0.05f, s + 2));
        ts.push_back(make_bf16_entry(p + "self_attn.v_proj.weight", {k_kv_dim, k_h}, 0.05f, s + 3));
        ts.push_back(make_bf16_entry(p + "self_attn.gate_proj.weight", {k_q_dim, k_h}, 0.05f, s + 4));
        ts.push_back(make_bf16_entry(p + "self_attn.o_proj.weight", {k_h, k_q_dim}, 0.05f, s + 5));
        ts.push_back(make_bf16_entry(p + "mlp.gate_proj.weight", {k_inter, k_h}, 0.05f, s + 6));
        ts.push_back(make_bf16_entry(p + "mlp.up_proj.weight", {k_inter, k_h}, 0.05f, s + 7));
        ts.push_back(make_bf16_entry(p + "mlp.down_proj.weight", {k_h, k_inter}, 0.05f, s + 8));
    }
    write_safetensors_raw(dir / "model.safetensors", ts);

    l0::GpuContext ctx;
    auto make_cfg = [&](kv::Format kv_fmt, bool embed_host, std::size_t vram_floor = 0) {
        models::RuntimeConfig cfg{};
        cfg.model_path = dir;
        cfg.facts = ctx.facts;
        cfg.profile.precision.dense = weights::QuantFormat::bf16;
        cfg.profile.precision.kv = kv_fmt;
        cfg.profile.precision.paths = ctx.paths;
        cfg.profile.prefill_chunk_tokens = 64;
        cfg.policy.is_embed_host = embed_host;
        cfg.max_ctx_tokens = 256;
        cfg.vram_floor_bytes = vram_floor;
        cfg.use_cuda_graphs = false;
        return cfg;
    };

    const mem::PoolConfig pool_cfg{
        .max_slots = 2,
        .kv =
            {
                .ctx_tokens = 256,
                .page_tokens = seppia::kernels::attn::k_kv_page_tokens,
                .reserved_pages = 256 / seppia::kernels::attn::k_kv_page_tokens,
                .initial_mapped_pages = 256 / seppia::kernels::attn::k_kv_page_tokens,
                .floor_pages = 256 / seppia::kernels::attn::k_kv_page_tokens,
            },
        .max_spec_verify_rows = 8,
        .prefill_chunk_tokens = 64,
    };

    {
        VramScope vram;
        {
            mg::Model rt(make_cfg(kv::Format::bf16, false), weights::edit::Plan{});
            SEPPIA_TEST_EQ(rt.kv_memory_stats().reserved_bytes, std::size_t{0});
            SEPPIA_TEST_EQ(rt.max_ctx_tokens(), 0);
            SEPPIA_TEST_CHECK(rt.build_batch_spec().supports_batch_trees);
            const std::array<int, 1> sb{1};
            const std::array<int, 1> vb{4};
            rt.warm_graphs(sb, vb);
            SEPPIA_TEST_EQ(rt.step_graph_cache_size(), std::size_t{0});
            SEPPIA_TEST_EQ(rt.step_graph_captures(), uint64_t{0});

            const std::array<int32_t, 2> toks{1, 2};
            SEPPIA_TEST_THROWS(rt.prefill_one(models::PrefillRequest{.tokens = toks}, nullptr),
                               std::runtime_error);
            SEPPIA_TEST_THROWS(rt.step_logits(toks, 0), std::runtime_error);
            SEPPIA_TEST_THROWS(rt.run_step(1), std::runtime_error);
            SEPPIA_TEST_THROWS(rt.set_inputs(toks, 0), std::runtime_error);
            SEPPIA_TEST_THROWS(rt.step_batch(nn::BatchRequest{}), std::runtime_error);
            SEPPIA_TEST_THROWS(rt.sample_logits(models::SampleRequest{}), std::runtime_error);
            const auto noop_cb = [](std::span<const int32_t>) { return true; };
            SEPPIA_TEST_THROWS(rt.run_spec_decode(models::SpecRequest{}, noop_cb),
                               std::runtime_error);
            SEPPIA_TEST_THROWS(
                rt.resize_kv(models::KvResizeRequest{.mode = models::KvResizeMode::grow,
                                                     .target_pages = 8}),
                std::runtime_error);

            StubTapsDrafter drafter;
            {
                VramScope bind_vram;
                rt.bind_drafter(&drafter);
                bind_vram.check_clean("muse_glimmer_pre_init_bind_drafter");
            }
        }
        vram.check_clean("muse_glimmer_ctor_dtor_without_init_batch_pool");
    }

    {
        VramScope vram;
        {
            mg::Model rt_host(make_cfg(kv::Format::bf16, true), weights::edit::Plan{});
            SEPPIA_TEST_EQ(rt_host.kv_memory_stats().reserved_bytes, std::size_t{0});
            SEPPIA_TEST_EQ(rt_host.max_ctx_tokens(), 0);
            SEPPIA_TEST_CHECK(rt_host.resolved_policy().is_embed_host);
            SEPPIA_TEST_EQ(rt_host.build_batch_spec().supports_batch_trees,
                           !rt_host.shared_weights().embed_on_host);
        }
        vram.check_clean("muse_glimmer_host_embed_ctor_dtor");
    }

    {
        VramScope vram;
        {
            mg::Model rt(make_cfg(kv::Format::bf16, false), weights::edit::Plan{});
            StubTapsDrafter drafter;
            rt.bind_drafter(&drafter);
            rt.init_batch_pool(pool_cfg);
            SEPPIA_TEST_CHECK(rt.kv_memory_stats().reserved_bytes > 0);
            SEPPIA_TEST_EQ(rt.max_ctx_tokens(), 256);
            {
                VramScope idem_vram;
                rt.init_batch_pool(pool_cfg);
                idem_vram.check_clean("muse_glimmer_idempotent_init_batch_pool");
            }
            rt.bind_drafter(&drafter);
            rt.bind_drafter(nullptr);
        }
        vram.check_clean("muse_glimmer_init_and_drafter_lifecycle");
    }

    for (const kv::Format kv_fmt : {kv::Format::bf16, kv::Format::seal4}) {
        for (const bool with_edit : {false, true}) {
            models::FootprintProbeInput probe_in{};
            probe_in.model_path = dir;
            probe_in.facts = ctx.facts;
            probe_in.profile.precision.dense = weights::QuantFormat::bf16;
            probe_in.profile.precision.kv = kv_fmt;
            probe_in.profile.prefill_chunk_tokens = 64;
            const mem::ModelFootprint fp = mg::family().probe_footprint(probe_in);

            weights::edit::Plan edit_plan{};
            if (with_edit) {
                edit_plan.kind = weights::edit::Kind::steer;
                edit_plan.hash = 0x1234ULL;
            }
            mg::Model rt(make_cfg(kv_fmt, false), std::move(edit_plan));
            rt.init_batch_pool(pool_cfg);
            const std::size_t live_bytes = rt.measure_prefill_scratch_bytes(64);
            SEPPIA_TEST_CHECK(live_bytes > 0);
            SEPPIA_TEST_CHECK(live_bytes <= fp.prefill.preferred_bytes);
        }
    }

    {
        const std::size_t tight_floor = ctx.facts.vram_bytes > (std::size_t{2} << 30)
                                            ? ctx.facts.vram_bytes - (std::size_t{256} << 20)
                                            : std::size_t{0};
        const std::size_t before_notes = perf::state().engine_note_count("embed_host_auto");
        perf::RequestScope perf_scope;
        mg::Model rt(make_cfg(kv::Format::bf16, false, tight_floor), weights::edit::Plan{});
        SEPPIA_TEST_CHECK(!rt.resolved_policy().is_embed_host);
        SEPPIA_TEST_CHECK(!rt.shared_weights().embed_on_host);
        SEPPIA_TEST_CHECK(rt.build_batch_spec().supports_batch_trees);
        SEPPIA_TEST_EQ(perf::state().engine_note_count("embed_host_auto"), before_notes);
        for (int i = 0; i < perf_scope.note_count; ++i) {
            SEPPIA_TEST_CHECK(perf_scope.notes[static_cast<std::size_t>(i)].tag !=
                              "embed_host_auto");
        }
    }

    {
        class TortureTapsDrafter final : public spec::Drafter {
          public:
            enum class Mode { plain_m1, linear_handoff, tree_8, wide_32 };

            TortureTapsDrafter() {
                cuda::OwnedStream st = cuda::OwnedStream::create();
                std::array<int32_t, 16> h_toks{};
                for (std::size_t i = 0; i < h_toks.size(); ++i) {
                    h_toks[i] = static_cast<int32_t>((i + 3u) % 64u);
                }
                dev_toks_ = cuda::DeviceBuffer(h_toks.size() * sizeof(int32_t));
                dev_toks_.copy_from_host_async(h_toks.data(), h_toks.size() * sizeof(int32_t),
                                               st.get());
                const auto tree = seppia::kernels::make_linear_tree_spec(8);
                dev_tree_ = cuda::DeviceBuffer(sizeof(tree));
                dev_tree_.copy_from_host_async(&tree, sizeof(tree), st.get());
                cuda::sync_setup(st.get());
            }

            void set_mode(Mode m) noexcept { mode_ = m; }

            spec::Caps caps() const noexcept override {
                spec::Caps c{};
                c.kind = spec::Kind::dflash2;
                c.fingerprint_hash = 0xFACEULL;
                c.tap_layers = taps_;
                c.max_tokens = 15;
                c.max_verify_nodes = mode_ == Mode::tree_8 ? 8 : 16;
                c.has_taps = true;
                c.supports_tree = true;
                return c;
            }
            spec::Proposal proposal_buffers() const noexcept override {
                return {.tokens_dev = static_cast<const int32_t*>(dev_toks_.data()),
                        .max_tokens = 15};
            }
            void reset(Stream) override {}
            void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
            spec::Proposal propose(int32_t, int, const spec::DraftArgs&, Stream) override {
                return make_prop();
            }
            spec::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                                   const spec::DraftArgs&, Stream) override {
                return make_prop();
            }
            void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                              Stream) override {}
            void save_checkpoint(Stream) override {}
            void restore_checkpoint(Stream) override {}
            spec::CheckpointSpans checkpoint_spans() override { return {}; }
            bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return false; }

          private:
            spec::Proposal make_prop() const noexcept {
                const auto* const toks = static_cast<const int32_t*>(dev_toks_.data());
                if (mode_ == Mode::plain_m1 || mode_ == Mode::wide_32) return {};
                if (mode_ == Mode::tree_8) {
                    return {.tokens_dev = toks,
                            .max_tokens = 7,
                            .host_count = 7,
                            .tree_spec_dev = dev_tree_.data()};
                }
                return {.tokens_dev = toks, .max_tokens = 3, .host_count = 3};
            }

            std::array<int, 2> taps_{0, 1};
            cuda::DeviceBuffer dev_toks_;
            cuda::DeviceBuffer dev_tree_;
            Mode mode_ = Mode::linear_handoff;
        };

        const bool fast_san = seppia::env::flag("SEPPIA_SANITIZER_FAST").value_or(false);
        for (const kv::Format kv_fmt : {kv::Format::bf16, kv::Format::seal4}) {
            if (fast_san && kv_fmt == kv::Format::bf16) continue;
            std::optional<VramScope> vram;
            if (!fast_san && kv_fmt == kv::Format::seal4) vram.emplace();
            {
                models::RuntimeConfig gcfg = make_cfg(kv_fmt, false);
                gcfg.use_cuda_graphs = true;
                gcfg.profile.drafter = spec::Kind::hybrid;
                mg::Model rt(gcfg, weights::edit::Plan{});
                TortureTapsDrafter drafter;
                rt.bind_drafter(&drafter);

                mem::PoolConfig pcfg = pool_cfg;
                pcfg.max_slots = fast_san ? 1 : 4;
                pcfg.checkpoint_slots = 1;
                if (!fast_san) {
                    for (const int req_rows : {-1, 0, 1, 16, nn::k_max_spec_verify_rows + 32}) {
                        pcfg.max_spec_verify_rows = req_rows;
                        rt.init_batch_pool(pcfg);
                        SEPPIA_TEST_EQ(rt.build_batch_spec().max_spec_verify_rows,
                                       std::clamp(req_rows, 0, nn::k_max_spec_verify_rows));
                    }
                    pcfg.max_spec_verify_rows = 0;
                    rt.init_batch_pool(pcfg);
                    const std::array<int, 3> sb_zero{1, 2, 4};
                    rt.warm_graphs(sb_zero, {});
                    SEPPIA_TEST_CHECK(rt.step_graph_cache_size() > 0u);
                }

                pcfg.max_spec_verify_rows = fast_san ? 8 : 64;
                rt.init_batch_pool(pcfg);
                const std::array<int, 3> sb_full{1, 2, 4};
                const std::array<int, 1> sb_fast{1};
                const std::span<const int> sb =
                    fast_san ? std::span<const int>(sb_fast) : std::span<const int>(sb_full);
                const std::array<int, 9> vb_full{2, 3, 4, 6, 8, 12, 16, 32, 64};
                const std::array<int, 1> vb_fast{8};
                const std::span<const int> vb =
                    fast_san ? std::span<const int>(vb_fast) : std::span<const int>(vb_full);
                rt.warm_graphs(sb, vb);
                SEPPIA_TEST_CHECK(rt.step_graph_cache_size() > 0u);

                const std::size_t blocked_before =
                    perf::state().engine_note_count("graph_live_capture_blocked");
                const bool off_before = perf::state().decode_graph().off.load();
                const int wide_before =
                    perf::state().wide_suffix().replays.load(std::memory_order_relaxed);
                const std::array<int32_t, 4> prompt{1, 2, 3, 4};
                const std::array<int32_t, 8> slot_pages{0, 1, 2, 3, 4, 5, 6, 7};

                const auto run_solo_mode = [&](std::span<const int32_t> req_prompt,
                                               TortureTapsDrafter::Mode mode, int max_new,
                                               spec::SuffixPool* suffix_ptr = nullptr,
                                               int32_t* out_first_tok = nullptr) {
                    rt.reset_slot(models::Model::k_all_slots);
                    drafter.set_mode(mode);
                    const models::PrefillOut pre = rt.prefill_one(
                        {.tokens = req_prompt, .start_pos = 0, .record_taps = true, .slot_id = 0,
                         .page_ids = slot_pages, .wants_logits = true},
                        &drafter);
                    Sampling sp{};
                    sp.temperature = 0.0f;
                    int produced = 0;
                    const auto on_tok = [&](std::span<const int32_t> toks) {
                        if (produced == 0 && !toks.empty() && out_first_tok != nullptr) {
                            *out_first_tok = toks[0];
                        }
                        produced += static_cast<int>(toks.size());
                        return produced < 2;
                    };
                    const auto stats = rt.run_spec_decode(
                        {.first_logits_dev = pre.last_logits_dev,
                         .start_pos = static_cast<int>(req_prompt.size()),
                         .max_new_tokens = max_new,
                         .sampling = sp,
                         .drafter = &drafter,
                         .suffix = suffix_ptr,
                         .prompt_ids = req_prompt},
                        on_tok);
                    SEPPIA_TEST_CHECK(stats.generated_tokens >= 1);
                };

                run_solo_mode(prompt, TortureTapsDrafter::Mode::plain_m1, 2);
                run_solo_mode(prompt, TortureTapsDrafter::Mode::linear_handoff, 8);
                run_solo_mode(prompt, TortureTapsDrafter::Mode::tree_8, 12);
                if (kv_fmt == kv::Format::bf16) {
                    std::array<int32_t, 60> wide_prompt{};
                    for (std::size_t i = 0; i < wide_prompt.size(); ++i) {
                        wide_prompt[i] = static_cast<int32_t>((i + 1u) % 64u);
                    }
                    int32_t wide_first_tok = 0;
                    run_solo_mode(wide_prompt, TortureTapsDrafter::Mode::plain_m1, 2, nullptr,
                                  &wide_first_tok);
                    spec::SuffixPool suffix_pool;
                    suffix_pool.init(1);
                    std::vector<int32_t> hist;
                    hist.reserve(wide_prompt.size());
                    const auto tail = std::span<const int32_t>(wide_prompt).last(12);
                    hist.insert(hist.end(), tail.begin(), tail.end());
                    hist.push_back(wide_first_tok);
                    for (int i = 0; i < 35; ++i) hist.push_back((i + 20) % 64);
                    hist.insert(hist.end(), tail.begin(), tail.end());
                    SEPPIA_TEST_EQ(hist.size(), wide_prompt.size());
                    suffix_pool.observe_slot(0, 0, hist);
                    run_solo_mode(wide_prompt, TortureTapsDrafter::Mode::wide_32, 40, &suffix_pool);
                    SEPPIA_TEST_CHECK(
                        perf::state().wide_suffix().replays.load(std::memory_order_relaxed) >
                        wide_before);
                }

                for (const int n_slots : {1, 4}) {
                    if (fast_san && n_slots > pcfg.max_slots) continue;
                    for (const bool rec_taps : {false, true}) {
                        for (const int verify_rows : {0, 8}) {
                            if (verify_rows > 0 && n_slots == 1) continue;
                            rt.reset_slot(models::Model::k_all_slots);
                            std::vector<nn::SlotInput> slots(static_cast<std::size_t>(n_slots));
                            std::vector<nn::SlotSampling> samps(static_cast<std::size_t>(n_slots));
                            std::vector<int32_t> drafts;
                            int row_off = 0;
                            for (int s = 0; s < n_slots; ++s) {
                                const std::array<int32_t, 2> spages{s * 2, s * 2 + 1};
                                rt.set_slot_pages(s, spages);
                                const int draft_k = (verify_rows > 0) ? 1 : 0;
                                slots[static_cast<std::size_t>(s)] = {
                                    .slot_id = s,
                                    .token_id = 7 + s,
                                    .seq_tokens = 2,
                                    .draft_tokens = draft_k,
                                    .offset_rows = row_off,
                                };
                                samps[static_cast<std::size_t>(s)].params.temperature = 0.0f;
                                row_off += 1 + draft_k;
                                if (draft_k > 0) drafts.push_back(9 + s);
                            }
                            const nn::BatchOut bout = rt.step_batch({
                                .bucket_slots = n_slots,
                                .verify_bucket_rows = verify_rows,
                                .active_slots = n_slots,
                                .total_rows = row_off,
                                .slots = slots,
                                .sampling = samps,
                                .draft_token_ids = drafts,
                                .record_taps = rec_taps,
                                .allow_graph = true,
                            });
                            SEPPIA_TEST_EQ(static_cast<int>(bout.slot_errors.size()), n_slots);
                            for (nn::SlotError e : bout.slot_errors) {
                                SEPPIA_TEST_EQ(e, nn::SlotError::none);
                            }
                        }
                    }
                }

                SEPPIA_TEST_EQ(perf::state().engine_note_count("graph_live_capture_blocked"),
                               blocked_before);
                if (!off_before) {
                    SEPPIA_TEST_CHECK(!perf::state().decode_graph().off.load());
                }
            }
            const auto lim = cuda::memory_ledger().probe(
                mem::Resource{mem::ResourceKind::device, 0});
            SEPPIA_TEST_EQ(lim ? lim->account.owned_bytes : std::size_t{0}, std::size_t{0});
            SEPPIA_TEST_EQ(lim ? lim->account.pending_owned_bytes : std::size_t{0}, std::size_t{0});
            if (vram.has_value()) {
                vram->check_clean("muse_glimmer_sealed_graph_torture_seal4");
            }
        }
    }
}

}  // namespace

int main() {
    if (!seppia::test::require_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_muse_glimmer", [] {
        test_swa_ring_write_stage_and_commit();
        test_post_norm_eps_mutation_proof();
        test_apply_logit_softcap_edges();
        test_apply_edit_bf16();
        test_mixed_modelopt_fp8_pb_wo_and_nvfp4();
        test_deferred_state_lifecycle_and_scratch_parity();
    });
}
