#include "core/convert.h"
#include "core/memory.h"
#include "core/perf.h"
#include "gguf_writer.h"
#include "l0_common.h"
#include "models/nemochonk/arch.h"
#include "models/nemochonk/kernels.h"
#include "models/nemochonk/vision.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace nc = seppia::models::nemochonk;
namespace knc = seppia::models::nemochonk::kernels_nc;

template <class T>
cuda::DeviceBuffer upload(const std::vector<T>& v, Stream stream) {
    cuda::DeviceBuffer buf(v.size() * sizeof(T));
    if (!v.empty()) {
        CUDA_CHECK(cudaMemcpyAsync(buf.data(), v.data(), buf.bytes(), cudaMemcpyHostToDevice,
                                   static_cast<cudaStream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    }
    return buf;
}

template <class T>
std::vector<T> download(const cuda::DeviceBuffer& buf, std::size_t count, Stream stream) {
    std::vector<T> out(count);
    if (count > 0) {
        CUDA_CHECK(cudaMemcpyAsync(out.data(), buf.data(), count * sizeof(T),
                                   cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream)));
        CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    }
    return out;
}

uint64_t fallback_note_count() {
    for (const auto& [tag, count] : perf::state().snapshot_notes()) {
        if (tag == "pixtral_fa_layout_fallback") return count;
    }
    return 0;
}

std::vector<float> cpu_attn_fp32_row(const std::vector<uint16_t>& q,
                                     const std::vector<uint16_t>& k,
                                     const std::vector<uint16_t>& v, int tokens, int heads,
                                     int head_dim, int qi) {
    const int hidden = heads * head_dim;
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    std::vector<float> row_out(static_cast<std::size_t>(hidden), 0.0f);
    std::vector<double> scores(static_cast<std::size_t>(tokens), 0.0);

    for (int h = 0; h < heads; ++h) {
        const std::size_t q_off =
            static_cast<std::size_t>(qi) * hidden + static_cast<std::size_t>(h) * head_dim;
        double m = -INFINITY;
        for (int ki = 0; ki < tokens; ++ki) {
            const std::size_t k_off =
                static_cast<std::size_t>(ki) * hidden + static_cast<std::size_t>(h) * head_dim;
            double dot = 0.0;
            for (int d = 0; d < head_dim; ++d) {
                dot += static_cast<double>(bf16_to_f32(q[q_off + d])) *
                       static_cast<double>(bf16_to_f32(k[k_off + d]));
            }
            scores[static_cast<std::size_t>(ki)] = dot * scale;
            if (scores[static_cast<std::size_t>(ki)] > m) m = scores[static_cast<std::size_t>(ki)];
        }

        double l_sum = 0.0;
        for (int ki = 0; ki < tokens; ++ki) {
            scores[static_cast<std::size_t>(ki)] =
                std::exp(scores[static_cast<std::size_t>(ki)] - m);
            l_sum += scores[static_cast<std::size_t>(ki)];
        }
        const double inv_l = 1.0 / l_sum;
        for (int d = 0; d < head_dim; ++d) {
            double acc = 0.0;
            for (int ki = 0; ki < tokens; ++ki) {
                const std::size_t v_off =
                    static_cast<std::size_t>(ki) * hidden + static_cast<std::size_t>(h) * head_dim;
                acc += scores[static_cast<std::size_t>(ki)] *
                       static_cast<double>(bf16_to_f32(v[v_off + d]));
            }
            row_out[static_cast<std::size_t>(h) * head_dim + d] = static_cast<float>(acc * inv_l);
        }
    }
    return row_out;
}

void verify_fa_case(const std::vector<uint16_t>& q, const std::vector<uint16_t>& k,
                    const std::vector<uint16_t>& v, int tokens, Stream stream,
                    bool check_all_fp32_rows) {
    constexpr int k_heads = 16;
    constexpr int k_head_dim = 128;
    constexpr int k_hidden = k_heads * k_head_dim;
    const int seq_padded = knc::pixtral_vit_attn_fa_seq_padded(tokens);
    const std::size_t elems = static_cast<std::size_t>(tokens) * k_hidden;
    const std::size_t pad_elems = static_cast<std::size_t>(k_heads) * seq_padded * k_head_dim;
    const std::size_t out_elems = static_cast<std::size_t>(seq_padded) * k_hidden;

    auto d_q = upload(q, stream);
    auto d_k = upload(k, stream);
    auto d_v = upload(v, stream);

    cuda::DeviceBuffer d_ref(elems * sizeof(uint16_t));
    knc::pixtral_vit_attn_bf16(d_q.data(), d_k.data(), d_v.data(), d_ref.data(), tokens, k_heads,
                               k_head_dim, stream);

    cuda::DeviceBuffer d_qpad(pad_elems * sizeof(uint16_t));
    cuda::DeviceBuffer d_kpad(pad_elems * sizeof(uint16_t));
    cuda::DeviceBuffer d_vpad(pad_elems * sizeof(uint16_t));
    cuda::DeviceBuffer d_out(out_elems * sizeof(uint16_t));
    CUDA_CHECK(cudaMemsetAsync(d_qpad.data(), 0xAA, d_qpad.bytes(),
                               static_cast<cudaStream_t>(stream)));
    CUDA_CHECK(cudaMemsetAsync(d_kpad.data(), 0xAA, d_kpad.bytes(),
                               static_cast<cudaStream_t>(stream)));
    CUDA_CHECK(cudaMemsetAsync(d_vpad.data(), 0xAA, d_vpad.bytes(),
                               static_cast<cudaStream_t>(stream)));
    CUDA_CHECK(
        cudaMemsetAsync(d_out.data(), 0xFF, d_out.bytes(), static_cast<cudaStream_t>(stream)));

    const uint64_t fb_before = fallback_note_count();
    knc::pixtral_vit_attn_fa_bf16(d_q.data(), d_k.data(), d_v.data(), d_out.data(), d_qpad.data(),
                                  d_kpad.data(), d_vpad.data(), tokens, seq_padded, k_heads,
                                  k_head_dim, stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    SEPPIA_TEST_EQ(fallback_note_count(), fb_before);

    const auto ref = download<uint16_t>(d_ref, elems, stream);
    const auto out = download<uint16_t>(d_out, out_elems, stream);

    float max_diff_scalar = 0.0f;
    for (std::size_t i = 0; i < elems; ++i) {
        const float a = bf16_to_f32(out[i]);
        const float b = bf16_to_f32(ref[i]);
        SEPPIA_TEST_CHECK(std::isfinite(a));
        const float diff = std::fabs(a - b);
        if (diff > max_diff_scalar) max_diff_scalar = diff;
        SEPPIA_TEST_NEAR(a, b, 5e-3f);
    }
    for (std::size_t i = elems; i < out_elems; ++i) {
        SEPPIA_TEST_EQ(out[i], std::uint16_t{0});
    }

    std::vector<int> fp32_rows;
    if (check_all_fp32_rows) {
        fp32_rows.reserve(static_cast<std::size_t>(tokens));
        for (int r = 0; r < tokens; ++r) fp32_rows.push_back(r);
    } else {
        const std::array<int, 16> candidates = {0,  1,  15, 16, 31,  32,          33,        63,
                                                64, 65, 127, 128, 129, tokens / 2, tokens - 2, tokens - 1};
        for (int r : candidates) {
            if (r >= 0 && r < tokens &&
                std::find(fp32_rows.begin(), fp32_rows.end(), r) == fp32_rows.end()) {
                fp32_rows.push_back(r);
            }
        }
    }

    float max_diff_fp32 = 0.0f;
    for (int qi : fp32_rows) {
        const auto fp32_ref = cpu_attn_fp32_row(q, k, v, tokens, k_heads, k_head_dim, qi);
        const std::size_t row_off = static_cast<std::size_t>(qi) * k_hidden;
        for (int c = 0; c < k_hidden; ++c) {
            const float a = bf16_to_f32(out[row_off + c]);
            const float b = fp32_ref[static_cast<std::size_t>(c)];
            const float diff = std::fabs(a - b);
            if (diff > max_diff_fp32) max_diff_fp32 = diff;
            SEPPIA_TEST_NEAR(a, b, 6e-3f);
        }
    }
    std::fprintf(stderr, "pixtral fa tokens=%d seq_pad=%d max_scalar=%.6f max_fp32=%.6f\n",
                 tokens, seq_padded, max_diff_scalar, max_diff_fp32);
}

void test_fa_predicate_and_padding(Stream stream) {
    SEPPIA_TEST_CHECK(knc::pixtral_vit_attn_fa_supported(16, 128));
    SEPPIA_TEST_CHECK(!knc::pixtral_vit_attn_fa_supported(16, 64));
    SEPPIA_TEST_CHECK(!knc::pixtral_vit_attn_fa_supported(16, 120));
    SEPPIA_TEST_CHECK(!knc::pixtral_vit_attn_fa_supported(8, 128));
    SEPPIA_TEST_CHECK(!knc::pixtral_vit_attn_fa_supported(32, 128));
    SEPPIA_TEST_CHECK(!knc::pixtral_vit_attn_fa_supported(2, 16));
    SEPPIA_TEST_CHECK(!knc::pixtral_vit_attn_fa_supported(0, 128));
    SEPPIA_TEST_CHECK(!knc::pixtral_vit_attn_fa_supported(-16, 128));

    SEPPIA_TEST_EQ(knc::pixtral_vit_attn_fa_seq_padded(-5), 0);
    SEPPIA_TEST_EQ(knc::pixtral_vit_attn_fa_seq_padded(0), 0);
    SEPPIA_TEST_EQ(knc::pixtral_vit_attn_fa_seq_padded(1), 64);
    SEPPIA_TEST_EQ(knc::pixtral_vit_attn_fa_seq_padded(31), 64);
    SEPPIA_TEST_EQ(knc::pixtral_vit_attn_fa_seq_padded(32), 64);
    SEPPIA_TEST_EQ(knc::pixtral_vit_attn_fa_seq_padded(63), 64);
    SEPPIA_TEST_EQ(knc::pixtral_vit_attn_fa_seq_padded(64), 64);
    SEPPIA_TEST_EQ(knc::pixtral_vit_attn_fa_seq_padded(65), 128);
    SEPPIA_TEST_EQ(knc::pixtral_vit_attn_fa_seq_padded(128), 128);
    SEPPIA_TEST_EQ(knc::pixtral_vit_attn_fa_seq_padded(129), 192);
    SEPPIA_TEST_EQ(knc::pixtral_vit_attn_fa_seq_padded(257), 320);
    SEPPIA_TEST_EQ(knc::pixtral_vit_attn_fa_seq_padded(1025), 1088);

    knc::pixtral_vit_attn_fa_bf16(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                                  0, 16, 128, stream);
    knc::pixtral_vit_attn_fa_bf16(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 16,
                                  64, 0, 128, stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
}

void test_fa_token_boundary_matrix(Stream stream, bool fast_mode) {
    constexpr int k_hidden = 16 * 128;
    const std::vector<int> full_tokens = {1,  15, 16,  31,  32,  33,  63,
                                          64, 65, 127, 128, 129, 257, 1025};
    const std::vector<int> fast_tokens = {1, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129};
    const auto& token_list = fast_mode ? fast_tokens : full_tokens;

    Rng rng(20260538);
    for (int tokens : token_list) {
        const std::size_t elems = static_cast<std::size_t>(tokens) * k_hidden;
        std::vector<uint16_t> q(elems), k(elems), v(elems);
        const float qk_scale = (tokens == 65) ? 1.25f : 0.5f;
        for (std::size_t i = 0; i < elems; ++i) {
            q[i] = f32_to_bf16(qk_scale * static_cast<float>(rng.normal()));
            k[i] = f32_to_bf16(qk_scale * static_cast<float>(rng.normal()));
            v[i] = f32_to_bf16(0.5f * static_cast<float>(rng.normal()));
        }
        verify_fa_case(q, k, v, tokens, stream, tokens <= 129);
    }
}

void test_fa_extreme_aspect_ratios(Stream stream) {
    constexpr int k_heads = 16;
    constexpr int k_head_dim = 128;
    constexpr int k_hidden = k_heads * k_head_dim;
    struct GridCase {
        int gh;
        int gw;
    };
    const std::array<GridCase, 7> grids = {{
        {2, 2},
        {64, 2},
        {66, 2},
        {2, 64},
        {2, 66},
        {34, 2},
        {2, 34},
    }};

    Rng rng(7177);
    for (const auto& g : grids) {
        const int tokens = g.gh * g.gw;
        const std::size_t elems = static_cast<std::size_t>(tokens) * k_hidden;
        std::vector<uint16_t> q(elems), k(elems), v(elems);
        for (std::size_t i = 0; i < elems; ++i) {
            q[i] = f32_to_bf16(0.5f * static_cast<float>(rng.normal()));
            k[i] = f32_to_bf16(0.5f * static_cast<float>(rng.normal()));
            v[i] = f32_to_bf16(0.5f * static_cast<float>(rng.normal()));
        }
        auto d_q = upload(q, stream);
        auto d_k = upload(k, stream);
        knc::pixtral_rope_2d_interleaved(d_q.data(), d_k.data(), g.gh, g.gw, k_heads, k_head_dim,
                                         10000.0f, stream);
        CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
        const auto q_rope = download<uint16_t>(d_q, elems, stream);
        const auto k_rope = download<uint16_t>(d_k, elems, stream);
        verify_fa_case(q_rope, k_rope, v, tokens, stream, true);
    }
}

void test_fa_alignment_and_guard_boundaries(Stream stream) {
    constexpr int k_heads = 16;
    constexpr int k_head_dim = 128;
    constexpr int k_hidden = k_heads * k_head_dim;
    constexpr int k_tokens = 33;
    const int seq_padded = knc::pixtral_vit_attn_fa_seq_padded(k_tokens);
    const std::size_t elems = static_cast<std::size_t>(k_tokens) * k_hidden;
    const std::size_t pad_elems = static_cast<std::size_t>(k_heads) * seq_padded * k_head_dim;
    const std::size_t out_elems = static_cast<std::size_t>(seq_padded) * k_hidden;
    constexpr std::size_t k_extra_bytes = 32;

    cuda::DeviceBuffer d_q(elems * sizeof(uint16_t) + k_extra_bytes);
    cuda::DeviceBuffer d_k(elems * sizeof(uint16_t) + k_extra_bytes);
    cuda::DeviceBuffer d_v(elems * sizeof(uint16_t) + k_extra_bytes);
    cuda::DeviceBuffer d_out(out_elems * sizeof(uint16_t) + k_extra_bytes);
    cuda::DeviceBuffer d_qpad(pad_elems * sizeof(uint16_t) + k_extra_bytes);
    cuda::DeviceBuffer d_kpad(pad_elems * sizeof(uint16_t) + k_extra_bytes);
    cuda::DeviceBuffer d_vpad(pad_elems * sizeof(uint16_t) + k_extra_bytes);

    auto shift = [](void* p, std::size_t bytes) -> void* {
        return static_cast<std::byte*>(p) + bytes;
    };

    SEPPIA_TEST_THROWS(knc::pixtral_vit_attn_fa_bf16(nullptr, d_k.data(), d_v.data(), d_out.data(),
                                                     d_qpad.data(), d_kpad.data(), d_vpad.data(),
                                                     k_tokens, seq_padded, k_heads, k_head_dim,
                                                     stream),
                       std::runtime_error);
    SEPPIA_TEST_THROWS(knc::pixtral_vit_attn_fa_bf16(d_q.data(), d_k.data(), d_v.data(),
                                                     d_out.data(), nullptr, d_kpad.data(),
                                                     d_vpad.data(), k_tokens, seq_padded, k_heads,
                                                     k_head_dim, stream),
                       std::runtime_error);
    SEPPIA_TEST_THROWS(knc::pixtral_vit_attn_fa_bf16(d_q.data(), d_k.data(), d_v.data(),
                                                     d_out.data(), d_qpad.data(), nullptr,
                                                     d_vpad.data(), k_tokens, seq_padded, k_heads,
                                                     k_head_dim, stream),
                       std::runtime_error);
    SEPPIA_TEST_THROWS(knc::pixtral_vit_attn_fa_bf16(d_q.data(), d_k.data(), d_v.data(),
                                                     d_out.data(), d_qpad.data(), d_kpad.data(),
                                                     nullptr, k_tokens, seq_padded, k_heads,
                                                     k_head_dim, stream),
                       std::runtime_error);

    for (std::size_t bad_off : {std::size_t{2}, std::size_t{8}}) {
        SEPPIA_TEST_THROWS(knc::pixtral_vit_attn_fa_bf16(shift(d_q.data(), bad_off), d_k.data(),
                                                         d_v.data(), d_out.data(), d_qpad.data(),
                                                         d_kpad.data(), d_vpad.data(), k_tokens,
                                                         seq_padded, k_heads, k_head_dim, stream),
                           std::runtime_error);
        SEPPIA_TEST_THROWS(knc::pixtral_vit_attn_fa_bf16(d_q.data(), shift(d_k.data(), bad_off),
                                                         d_v.data(), d_out.data(), d_qpad.data(),
                                                         d_kpad.data(), d_vpad.data(), k_tokens,
                                                         seq_padded, k_heads, k_head_dim, stream),
                           std::runtime_error);
        SEPPIA_TEST_THROWS(knc::pixtral_vit_attn_fa_bf16(d_q.data(), d_k.data(),
                                                         shift(d_v.data(), bad_off), d_out.data(),
                                                         d_qpad.data(), d_kpad.data(),
                                                         d_vpad.data(), k_tokens, seq_padded,
                                                         k_heads, k_head_dim, stream),
                           std::runtime_error);
        SEPPIA_TEST_THROWS(knc::pixtral_vit_attn_fa_bf16(d_q.data(), d_k.data(), d_v.data(),
                                                         shift(d_out.data(), bad_off),
                                                         d_qpad.data(), d_kpad.data(),
                                                         d_vpad.data(), k_tokens, seq_padded,
                                                         k_heads, k_head_dim, stream),
                           std::runtime_error);
        SEPPIA_TEST_THROWS(knc::pixtral_vit_attn_fa_bf16(d_q.data(), d_k.data(), d_v.data(),
                                                         d_out.data(),
                                                         shift(d_qpad.data(), bad_off),
                                                         d_kpad.data(), d_vpad.data(), k_tokens,
                                                         seq_padded, k_heads, k_head_dim, stream),
                           std::runtime_error);
        SEPPIA_TEST_THROWS(knc::pixtral_vit_attn_fa_bf16(d_q.data(), d_k.data(), d_v.data(),
                                                         d_out.data(), d_qpad.data(),
                                                         shift(d_kpad.data(), bad_off),
                                                         d_vpad.data(), k_tokens, seq_padded,
                                                         k_heads, k_head_dim, stream),
                           std::runtime_error);
        SEPPIA_TEST_THROWS(knc::pixtral_vit_attn_fa_bf16(d_q.data(), d_k.data(), d_v.data(),
                                                         d_out.data(), d_qpad.data(),
                                                         d_kpad.data(),
                                                         shift(d_vpad.data(), bad_off), k_tokens,
                                                         seq_padded, k_heads, k_head_dim, stream),
                           std::runtime_error);
    }

    Rng rng(1616);
    std::vector<uint16_t> q(elems), k(elems), v(elems);
    for (std::size_t i = 0; i < elems; ++i) {
        q[i] = f32_to_bf16(0.5f * static_cast<float>(rng.normal()));
        k[i] = f32_to_bf16(0.5f * static_cast<float>(rng.normal()));
        v[i] = f32_to_bf16(0.5f * static_cast<float>(rng.normal()));
    }
    CUDA_CHECK(cudaMemcpyAsync(shift(d_q.data(), 16), q.data(), elems * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
    CUDA_CHECK(cudaMemcpyAsync(shift(d_k.data(), 16), k.data(), elems * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
    CUDA_CHECK(cudaMemcpyAsync(shift(d_v.data(), 16), v.data(), elems * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
    CUDA_CHECK(cudaMemsetAsync(shift(d_out.data(), 16), 0xFF, out_elems * sizeof(uint16_t),
                               static_cast<cudaStream_t>(stream)));

    knc::pixtral_vit_attn_fa_bf16(shift(d_q.data(), 16), shift(d_k.data(), 16),
                                  shift(d_v.data(), 16), shift(d_out.data(), 16),
                                  shift(d_qpad.data(), 16), shift(d_kpad.data(), 16),
                                  shift(d_vpad.data(), 16), k_tokens, seq_padded, k_heads,
                                  k_head_dim, stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));

    std::vector<uint16_t> out(out_elems);
    CUDA_CHECK(cudaMemcpyAsync(out.data(), shift(d_out.data(), 16), out_elems * sizeof(uint16_t),
                               cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream)));
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    for (int qi : {0, 16, 32}) {
        const auto ref = cpu_attn_fp32_row(q, k, v, k_tokens, k_heads, k_head_dim, qi);
        for (int c = 0; c < k_hidden; ++c) {
            SEPPIA_TEST_NEAR(bf16_to_f32(out[static_cast<std::size_t>(qi) * k_hidden + c]),
                             ref[static_cast<std::size_t>(c)], 6e-3f);
        }
    }
    for (std::size_t i = elems; i < out_elems; ++i) SEPPIA_TEST_EQ(out[i], std::uint16_t{0});
}

void test_fa_fallback_paths_and_fp32_parity(Stream stream) {
    struct FallbackCase {
        int heads;
        int head_dim;
        int tokens;
        int seq_padded;
    };
    const std::array<FallbackCase, 7> cases = {{
        {2, 16, 33, 64},
        {4, 64, 65, 128},
        {8, 128, 17, 64},
        {16, 64, 31, 64},
        {16, 96, 15, 64},
        {16, 128, 35, 35},
        {16, 128, 35, 32},
    }};

    Rng rng(9001);
    for (const auto& tc : cases) {
        const int hidden = tc.heads * tc.head_dim;
        const std::size_t elems = static_cast<std::size_t>(tc.tokens) * hidden;
        std::vector<uint16_t> q(elems), k(elems), v(elems);
        for (std::size_t i = 0; i < elems; ++i) {
            q[i] = f32_to_bf16(0.5f * static_cast<float>(rng.normal()));
            k[i] = f32_to_bf16(0.5f * static_cast<float>(rng.normal()));
            v[i] = f32_to_bf16(0.5f * static_cast<float>(rng.normal()));
        }
        auto d_q = upload(q, stream);
        auto d_k = upload(k, stream);
        auto d_v = upload(v, stream);
        cuda::DeviceBuffer d_ref(elems * sizeof(uint16_t));
        cuda::DeviceBuffer d_out(elems * sizeof(uint16_t));
        CUDA_CHECK(
            cudaMemsetAsync(d_out.data(), 0xFF, d_out.bytes(), static_cast<cudaStream_t>(stream)));

        knc::pixtral_vit_attn_bf16(d_q.data(), d_k.data(), d_v.data(), d_ref.data(), tc.tokens,
                                   tc.heads, tc.head_dim, stream);
        const uint64_t fb_before = fallback_note_count();
        knc::pixtral_vit_attn_fa_bf16(d_q.data(), d_k.data(), d_v.data(), d_out.data(), nullptr,
                                      nullptr, nullptr, tc.tokens, tc.seq_padded, tc.heads,
                                      tc.head_dim, stream);
        CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
        SEPPIA_TEST_CHECK(fallback_note_count() > fb_before);

        const auto ref = download<uint16_t>(d_ref, elems, stream);
        const auto out = download<uint16_t>(d_out, elems, stream);
        for (std::size_t i = 0; i < elems; ++i) SEPPIA_TEST_EQ(out[i], ref[i]);

        for (int qi : {0, tc.tokens / 2, tc.tokens - 1}) {
            const auto fp32 =
                cpu_attn_fp32_row(q, k, v, tc.tokens, tc.heads, tc.head_dim, qi);
            for (int c = 0; c < hidden; ++c) {
                SEPPIA_TEST_NEAR(bf16_to_f32(out[static_cast<std::size_t>(qi) * hidden + c]),
                                 fp32[static_cast<std::size_t>(c)], 5e-3f);
            }
        }
    }
}

void write_synthetic_mmproj(const std::filesystem::path& path, const nc::VisionConfig& vcfg,
                          int llm_hidden, uint64_t seed) {
    const int patch_in = 3 * vcfg.patch_size * vcfg.patch_size;
    const int merge_in = vcfg.spatial_merge * vcfg.spatial_merge * vcfg.hidden;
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

    w.add_det_bf16_tensor("v.patch_embd.weight",
                          {static_cast<uint64_t>(patch_in), static_cast<uint64_t>(vcfg.hidden)},
                          seed, 0.12f);
    w.add_f32_tensor("v.pre_ln.weight", {static_cast<uint64_t>(vcfg.hidden)},
                     std::vector<float>(static_cast<std::size_t>(vcfg.hidden), 1.0f));
    w.add_f32_tensor("v.blk.0.ln1.weight", {static_cast<uint64_t>(vcfg.hidden)},
                     std::vector<float>(static_cast<std::size_t>(vcfg.hidden), 1.0f));
    w.add_f32_tensor("v.blk.0.ln2.weight", {static_cast<uint64_t>(vcfg.hidden)},
                     std::vector<float>(static_cast<std::size_t>(vcfg.hidden), 1.0f));
    w.add_det_bf16_tensor("v.blk.0.attn_q.weight",
                          {static_cast<uint64_t>(vcfg.hidden), static_cast<uint64_t>(vcfg.hidden)},
                          seed, 0.10f);
    w.add_det_bf16_tensor("v.blk.0.attn_k.weight",
                          {static_cast<uint64_t>(vcfg.hidden), static_cast<uint64_t>(vcfg.hidden)},
                          seed, 0.10f);
    w.add_det_bf16_tensor("v.blk.0.attn_v.weight",
                          {static_cast<uint64_t>(vcfg.hidden), static_cast<uint64_t>(vcfg.hidden)},
                          seed, 0.10f);
    w.add_det_bf16_tensor("v.blk.0.attn_out.weight",
                          {static_cast<uint64_t>(vcfg.hidden), static_cast<uint64_t>(vcfg.hidden)},
                          seed, 0.10f);
    w.add_det_bf16_tensor(
        "v.blk.0.ffn_gate.weight",
        {static_cast<uint64_t>(vcfg.hidden), static_cast<uint64_t>(vcfg.ffn_hidden)}, seed, 0.10f);
    w.add_det_bf16_tensor(
        "v.blk.0.ffn_up.weight",
        {static_cast<uint64_t>(vcfg.hidden), static_cast<uint64_t>(vcfg.ffn_hidden)}, seed, 0.10f);
    w.add_det_bf16_tensor(
        "v.blk.0.ffn_down.weight",
        {static_cast<uint64_t>(vcfg.ffn_hidden), static_cast<uint64_t>(vcfg.hidden)}, seed, 0.10f);
    w.add_f32_tensor("mm.input_norm.weight", {static_cast<uint64_t>(vcfg.hidden)},
                     std::vector<float>(static_cast<std::size_t>(vcfg.hidden), 1.0f));
    w.add_det_bf16_tensor("mm.patch_merger.weight",
                          {static_cast<uint64_t>(merge_in), static_cast<uint64_t>(vcfg.hidden)},
                          seed, 0.10f);
    w.add_det_bf16_tensor("mm.1.weight",
                          {static_cast<uint64_t>(vcfg.hidden), static_cast<uint64_t>(llm_hidden)},
                          seed, 0.15f);
    w.add_det_bf16_tensor("mm.2.weight",
                          {static_cast<uint64_t>(llm_hidden), static_cast<uint64_t>(llm_hidden)},
                          seed, 0.15f);
    w.emit_tensors(32);
    w.write_to(path);
}

void test_vision_encoder_scratch_and_aspect_ratios(const gpu::Facts& facts, Stream stream) {
    test::TempDir tmp("nc_vit_fa_encoder_l0");
    gpu::Paths paths{};

    nc::VisionConfig fb_cfg{};
    fb_cfg.num_layers = 1;
    fb_cfg.hidden = 1024;
    fb_cfg.heads = 8;
    fb_cfg.head_dim = 128;
    fb_cfg.ffn_hidden = 128;
    fb_cfg.patch_size = 14;
    fb_cfg.spatial_merge = 2;
    fb_cfg.max_image_size = 112;
    const int llm_hidden = 64;

    const std::filesystem::path fb_path = tmp.child("mmproj_fb.gguf");
    write_synthetic_mmproj(fb_path, fb_cfg, llm_hidden, 53801);
    nc::VisionEncoder fb_enc(fb_path, nc::VisionConfig{}, llm_hidden, facts, paths, stream, true);
    SEPPIA_TEST_CHECK(!knc::pixtral_vit_attn_fa_supported(fb_enc.config().heads,
                                                          fb_enc.config().head_dim));

    const std::size_t fb_scratch = fb_enc.measure_image(56, 56).temporary_bytes;
    const int n_patches_56 = 16;
    const int seq_pad_56 = knc::pixtral_vit_attn_fa_seq_padded(n_patches_56);
    const std::size_t pad_overhead =
        (3u * static_cast<std::size_t>(fb_cfg.heads) * seq_pad_56 * fb_cfg.head_dim +
         static_cast<std::size_t>(seq_pad_56 - n_patches_56) * fb_cfg.hidden) *
        sizeof(uint16_t);
    const std::size_t expected_fb_upper =
        models::vision_host::k_blas_ws_bytes +
        static_cast<std::size_t>(6u) * n_patches_56 * fb_cfg.hidden * sizeof(uint16_t) + 8192u;
    SEPPIA_TEST_CHECK(fb_scratch < expected_fb_upper);
    SEPPIA_TEST_CHECK(fb_scratch + pad_overhead > expected_fb_upper);

    nc::VisionConfig fa_cfg{};
    fa_cfg.num_layers = 1;
    fa_cfg.hidden = 2048;
    fa_cfg.heads = 16;
    fa_cfg.head_dim = 128;
    fa_cfg.ffn_hidden = 256;
    fa_cfg.patch_size = 14;
    fa_cfg.spatial_merge = 2;
    fa_cfg.max_image_size = 224;

    const std::filesystem::path fa_path = tmp.child("mmproj_fa.gguf");
    write_synthetic_mmproj(fa_path, fa_cfg, llm_hidden, 53802);
    nc::VisionEncoder fa_enc(fa_path, nc::VisionConfig{}, llm_hidden, facts, paths, stream, true);
    SEPPIA_TEST_CHECK(
        knc::pixtral_vit_attn_fa_supported(fa_enc.config().heads, fa_enc.config().head_dim));

    const std::size_t fa_scratch_56 = fa_enc.measure_image(56, 56).temporary_bytes;
    const std::size_t fa_pad_min =
        models::vision_host::k_blas_ws_bytes +
        3u * static_cast<std::size_t>(fa_cfg.heads) * seq_pad_56 * fa_cfg.head_dim *
            sizeof(uint16_t);
    SEPPIA_TEST_CHECK(fa_scratch_56 >= fa_pad_min);

    struct ImgShape {
        int h;
        int w;
    };
    for (const auto& s : std::array<ImgShape, 3>{{{56, 56}, {224, 28}, {28, 224}}}) {
        std::vector<uint8_t> rgb(static_cast<std::size_t>(s.h) * s.w * 3u);
        for (std::size_t i = 0; i < rgb.size(); ++i) {
            rgb[i] = static_cast<uint8_t>((i * 41u + 7u) & 0xFFu);
        }
        const uint64_t fb_before = fallback_note_count();
        const nc::EncodedVisionImage enc_out = fa_enc.encode(rgb.data(), s.h, s.w);
        SEPPIA_TEST_EQ(fallback_note_count(), fb_before);
        const std::size_t out_elems =
            static_cast<std::size_t>(enc_out.merged_h) * enc_out.merged_w * llm_hidden;
        const auto emb = download<uint16_t>(enc_out.patch_embeddings, out_elems, stream);
        double l2 = 0.0;
        for (uint16_t u : emb) {
            const float f = bf16_to_f32(u);
            SEPPIA_TEST_CHECK(std::isfinite(f));
            l2 += static_cast<double>(f) * static_cast<double>(f);
        }
        SEPPIA_TEST_CHECK(l2 > 1e-4);
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool fast_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--fast") == 0) fast_mode = true;
    }
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_nemochonk_vit_fa", [&] {
        GpuContext gpu;
        test_fa_predicate_and_padding(gpu.stream.get());
        test_fa_token_boundary_matrix(gpu.stream.get(), fast_mode);
        test_fa_extreme_aspect_ratios(gpu.stream.get());
        test_fa_alignment_and_guard_boundaries(gpu.stream.get());
        test_fa_fallback_paths_and_fp32_parity(gpu.stream.get());
        test_vision_encoder_scratch_and_aspect_ratios(gpu.facts, gpu.stream.get());
    });
}
