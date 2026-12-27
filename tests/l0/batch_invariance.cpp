#include "core/arena.h"
#include "core/convert.h"
#include "core/graph.h"
#include "core/memory.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/common/slot_input.h"
#include "kernels/dense/dense.h"
#include "l0_common.h"
#include "l0_q8.h"
#include "l0_quant_helpers.h"
#include "lora/lora.h"
#include "nn/ctx.h"
#include "nn/linear.h"
#include "nn/norm.h"
#include "nn/tensor.h"
#include "seppia/edit_visit.h"
#include "seppia/kv.h"
#include "seppia/weights.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace attn = seppia::kernels::attn;

std::vector<__nv_bfloat16> rand_bf16(Rng& rng, std::size_t n, double scale = 0.5) {
    std::vector<__nv_bfloat16> out(n);
    for (auto& v : out) v = __float2bfloat16_rn(static_cast<float>(scale * rng.normal()));
    return out;
}

std::vector<__half> rand_f16(Rng& rng, std::size_t n, double scale = 0.5) {
    std::vector<__half> out(n);
    for (auto& v : out) v = __float2half_rn(static_cast<float>(scale * rng.normal()));
    return out;
}

struct DenseFixture {
    const char* name = "";
    weights::Dense w{};
    DeviceArray<uint8_t> d_data;
    DeviceArray<float> d_scales;
    double max_cross_batch_diff = 0.05;
};

DenseFixture make_bf16_fixture(Rng& rng, int rows, int cols) {
    DenseFixture f;
    f.name = "bf16";
    f.max_cross_batch_diff = 0.08;
    const auto h_w = rand_bf16(rng, static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols), 0.15);
    std::vector<uint8_t> raw(h_w.size() * sizeof(__nv_bfloat16));
    std::memcpy(raw.data(), h_w.data(), raw.size());
    f.d_data = DeviceArray<uint8_t>(raw);
    f.w.data = f.d_data.get();
    f.w.rows = rows;
    f.w.cols = cols;
    f.w.format = weights::DenseFormat::bf16;
    f.w.layout = weights::DenseLayout::row_major;
    return f;
}

DenseFixture make_fp8_fixture(Rng& rng, int rows, int cols) {
    DenseFixture f;
    f.name = "fp8";
    f.max_cross_batch_diff = 0.25;
    std::vector<uint8_t> q(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
    std::vector<float> scales(static_cast<std::size_t>(rows), 1.0f);
    for (int r = 0; r < rows; ++r) {
        double max_a = 1e-6;
        std::vector<float> row(static_cast<std::size_t>(cols));
        for (int c = 0; c < cols; ++c) {
            row[static_cast<std::size_t>(c)] = static_cast<float>(0.15 * rng.normal());
            max_a = std::max(max_a, std::fabs(static_cast<double>(row[static_cast<std::size_t>(c)])));
        }
        const float sc = static_cast<float>(max_a / 448.0);
        scales[static_cast<std::size_t>(r)] = sc;
        for (int c = 0; c < cols; ++c) {
            q[static_cast<std::size_t>(r) * static_cast<std::size_t>(cols) + static_cast<std::size_t>(c)] =
                f32_to_e4m3(row[static_cast<std::size_t>(c)] / sc);
        }
    }
    f.d_data = DeviceArray<uint8_t>(q);
    f.d_scales = DeviceArray<float>(scales);
    f.w.data = f.d_data.get();
    f.w.scales = f.d_scales.get();
    f.w.rows = rows;
    f.w.cols = cols;
    f.w.format = weights::DenseFormat::fp8;
    f.w.layout = weights::DenseLayout::row_major;
    return f;
}

DenseFixture make_gguf_fixture(Rng& rng, const char* name, weights::DenseFormat fmt, int rows,
                               int cols) {
    DenseFixture f;
    f.name = name;
    f.max_cross_batch_diff = 0.25;
    const weights::Storage st = gguf_storage_of(fmt);
    const std::size_t row_bytes = weights::storage_bytes(st, static_cast<std::size_t>(cols)).value();
    std::vector<uint8_t> raw(static_cast<std::size_t>(rows) * row_bytes, 0);
    for (int r = 0; r < rows; ++r) {
        fill_gguf_row(rng, st, raw.data() + static_cast<std::size_t>(r) * row_bytes, cols, 0.15,
                      GgufProfile::dense);
    }
    f.d_data = DeviceArray<uint8_t>(raw);
    f.w.data = f.d_data.get();
    f.w.rows = rows;
    f.w.cols = cols;
    f.w.format = fmt;
    f.w.layout = weights::DenseLayout::row_major;
    return f;
}

void verify_dense_batch_invariance(const GpuContext& gpu, Rng& rng, const DenseFixture& fx) {
    constexpr std::array<int, 10> k_batches = {1, 2, 4, 8, 16, 32, 48, 64, 96, 128};
    const int rows = fx.w.rows;
    const int cols = fx.w.cols;

    const auto probe_row = rand_bf16(rng, static_cast<std::size_t>(cols), 0.5);
    const auto noise_pool = rand_bf16(rng, static_cast<std::size_t>(128 * cols), 0.5);

    nn::Linear lin{};
    lin.w = fx.w;
    lin.facts = &gpu.facts;
    lin.paths = &gpu.paths;

    std::size_t max_scratch = 0;
    for (int m : k_batches) {
        nn::Ctx meas = nn::Ctx::measure();
        auto sc = meas.scope();
        const nn::Tensor<const __nv_bfloat16> x_view{nullptr, m, cols};
        const nn::Tensor<__nv_bfloat16> y_view{nullptr, m, rows};
        lin.forward(meas, x_view, y_view);
        max_scratch = std::max(max_scratch, meas.total_bytes());
    }
    cuda::Arena scratch(std::max<std::size_t>(max_scratch + (std::size_t{4} << 20), std::size_t{8} << 20));

    std::vector<__nv_bfloat16> m1_ref;
    const nn::LinearPath m1_path = nn::pick_linear_path(fx.w, 1, gpu.facts, gpu.paths);

    for (int m : k_batches) {
        std::vector<__nv_bfloat16> x_host(static_cast<std::size_t>(m * cols));
        for (int r = 0; r < m; ++r) {
            const __nv_bfloat16* src =
                (r == 0 || r == m - 1)
                    ? probe_row.data()
                    : (noise_pool.data() + static_cast<std::size_t>(r * cols));
            std::memcpy(x_host.data() + static_cast<std::size_t>(r * cols), src,
                        static_cast<std::size_t>(cols) * sizeof(__nv_bfloat16));
        }

        DeviceArray<__nv_bfloat16> d_x(x_host);
        DeviceArray<__nv_bfloat16> d_y1(static_cast<std::size_t>(m * rows));
        DeviceArray<__nv_bfloat16> d_y2(static_cast<std::size_t>(m * rows));

        auto run_into = [&](DeviceArray<__nv_bfloat16>& d_y) {
            d_y.poison_nan(gpu.stream.get());
            CUDA_CHECK(cudaMemsetAsync(scratch.at(0), 0xA5, scratch.capacity_bytes(),
                                       gpu.stream.get()));
            nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
            auto sc = c.scope();
            lin.forward(c, nn::Tensor<const __nv_bfloat16>{d_x.get(), m, cols},
                        nn::Tensor<__nv_bfloat16>{d_y.get(), m, rows});
            gpu.sync();
        };

        run_into(d_y1);
        run_into(d_y2);
        const auto h_y1 = d_y1.download();
        const auto h_y2 = d_y2.download();

        SEPPIA_TEST_EQ(std::memcmp(h_y1.data(), h_y2.data(), h_y1.size() * sizeof(__nv_bfloat16)), 0);

        for (const auto& v : h_y1) {
            SEPPIA_TEST_CHECK(std::isfinite(to_f64(v)));
        }

        if (m == 1) {
            m1_ref = h_y1;
        } else {
            const std::size_t last_off = static_cast<std::size_t>((m - 1) * rows);
            const int intra_cmp = std::memcmp(h_y1.data(), h_y1.data() + last_off,
                                              static_cast<std::size_t>(rows) * sizeof(__nv_bfloat16));
            SEPPIA_TEST_EQ(intra_cmp, 0);

            double worst = 0.0;
            double max_ref = 1e-6;
            double dot = 0.0;
            double na = 0.0;
            double nb = 0.0;
            for (int c = 0; c < rows; ++c) {
                const double a = to_f64(m1_ref[static_cast<std::size_t>(c)]);
                const double b = to_f64(h_y1[static_cast<std::size_t>(c)]);
                worst = std::max(worst, std::fabs(a - b));
                max_ref = std::max(max_ref, std::fabs(a));
                dot += a * b;
                na += a * a;
                nb += b * b;
            }
            const double rel_max = worst / max_ref;
            const double cos_sim = dot / std::sqrt(std::max(na * nb, 1e-30));
            const nn::LinearPath cur_path = nn::pick_linear_path(fx.w, m, gpu.facts, gpu.paths);
            std::printf(
                "PASS batch_invariance[%s] M=%d path=%d->%d max_abs=%.5f rel_max=%.5f cos=%.6f intra=0-bit\n",
                fx.name, m, static_cast<int>(m1_path), static_cast<int>(cur_path), worst, rel_max,
                cos_sim);
            SEPPIA_TEST_CHECK(rel_max <= fx.max_cross_batch_diff);
            SEPPIA_TEST_CHECK(cos_sim >= 0.999);
        }
    }
}

void test_rmsnorm_fp16_bf16_batch_invariance(const GpuContext& gpu, Rng& rng) {
    constexpr int k_cols = 512;
    constexpr float k_eps = 1e-6f;
    constexpr std::array<int, 5> k_batches = {1, 2, 4, 8, 32};

    const auto probe_bf = rand_bf16(rng, k_cols, 0.5);
    const auto noise_bf = rand_bf16(rng, static_cast<std::size_t>(32 * k_cols), 0.5);
    const auto w_bf = rand_bf16(rng, k_cols, 1.0);

    const auto probe_f16 = rand_f16(rng, k_cols, 0.5);
    const auto noise_f16 = rand_f16(rng, static_cast<std::size_t>(32 * k_cols), 0.5);
    const auto w_f16 = rand_f16(rng, k_cols, 1.0);

    DeviceArray<__nv_bfloat16> d_w_bf(w_bf);
    DeviceArray<__half> d_w_f16(w_f16);
    cuda::Arena scratch(std::size_t{4} << 20);

    std::vector<__nv_bfloat16> ref_bf;
    std::vector<__half> ref_f16;

    for (int m : k_batches) {
        std::vector<__nv_bfloat16> x_bf(static_cast<std::size_t>(m * k_cols));
        std::vector<__half> x_f16(static_cast<std::size_t>(m * k_cols));
        for (int r = 0; r < m; ++r) {
            const bool is_probe = (r == 0 || r == m - 1);
            std::memcpy(x_bf.data() + static_cast<std::size_t>(r * k_cols),
                        is_probe ? probe_bf.data()
                                 : (noise_bf.data() + static_cast<std::size_t>(r * k_cols)),
                        static_cast<std::size_t>(k_cols) * sizeof(__nv_bfloat16));
            std::memcpy(x_f16.data() + static_cast<std::size_t>(r * k_cols),
                        is_probe ? probe_f16.data()
                                 : (noise_f16.data() + static_cast<std::size_t>(r * k_cols)),
                        static_cast<std::size_t>(k_cols) * sizeof(__half));
        }

        DeviceArray<__nv_bfloat16> d_x_bf(x_bf);
        DeviceArray<__half> d_x_f16(x_f16);
        nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
        {
            auto sc = c.scope();
            const nn::RmsNorm<__nv_bfloat16, __nv_bfloat16> norm{d_w_bf.get(), k_eps};
            const auto y = norm(c, nn::Tensor<const __nv_bfloat16>{d_x_bf.get(), m, k_cols});
            gpu.sync();
            std::vector<__nv_bfloat16> got(y.numel());
            CUDA_CHECK(cudaMemcpy(got.data(), y.data, y.bytes(), cudaMemcpyDeviceToHost));
            if (m == 1) {
                ref_bf = got;
            } else {
                SEPPIA_TEST_EQ(std::memcmp(got.data(), ref_bf.data(), k_cols * sizeof(__nv_bfloat16)),
                               0);
                SEPPIA_TEST_EQ(
                    std::memcmp(got.data() + static_cast<std::size_t>((m - 1) * k_cols),
                                ref_bf.data(), k_cols * sizeof(__nv_bfloat16)),
                    0);
            }
        }
        {
            auto sc = c.scope();
            const nn::RmsNorm<__half, __half> norm{d_w_f16.get(), k_eps};
            const auto y = norm(c, nn::Tensor<const __half>{d_x_f16.get(), m, k_cols});
            gpu.sync();
            std::vector<__half> got(y.numel());
            CUDA_CHECK(cudaMemcpy(got.data(), y.data, y.bytes(), cudaMemcpyDeviceToHost));
            if (m == 1) {
                ref_f16 = got;
            } else {
                SEPPIA_TEST_EQ(std::memcmp(got.data(), ref_f16.data(), k_cols * sizeof(__half)), 0);
                SEPPIA_TEST_EQ(
                    std::memcmp(got.data() + static_cast<std::size_t>((m - 1) * k_cols),
                                ref_f16.data(), k_cols * sizeof(__half)),
                    0);
            }
        }
    }
    std::printf("PASS rmsnorm_batch_invariance (bf16 & fp16, M=1..32 bit-identical)\n");
}

void test_paged_gqa_decode_batch_invariance(const GpuContext& gpu, Rng& rng) {
    const attn::GqaShape shape{16, 2, 256};
    constexpr int k_kv_len = 96;
    constexpr int k_pages = k_kv_len / attn::k_kv_page_tokens;
    constexpr int k_max_pages = 16;
    constexpr std::array<int, 4> k_batches = {1, 2, 4, 8};
    constexpr std::array<kv::Format, 3> k_formats = {
        kv::Format::bf16,
        kv::Format::fp8,
        kv::Format::int8,
    };

    const auto h_k = rand_bf16(
        rng, static_cast<std::size_t>(k_kv_len * shape.kv_heads * shape.head_dim), 0.3);
    const auto h_v = rand_bf16(
        rng, static_cast<std::size_t>(k_kv_len * shape.kv_heads * shape.head_dim), 0.3);
    const auto h_q_probe =
        rand_bf16(rng, static_cast<std::size_t>(shape.q_heads * shape.head_dim), 0.4);
    const auto h_q_noise =
        rand_bf16(rng, static_cast<std::size_t>(8 * shape.q_heads * shape.head_dim), 0.4);

    DeviceArray<__nv_bfloat16> d_k(h_k);
    DeviceArray<__nv_bfloat16> d_v(h_v);

    std::vector<int32_t> bt_single(k_max_pages, -1);
    for (int p = 0; p < k_pages; ++p) bt_single[static_cast<std::size_t>(p)] = p;
    DeviceArray<int32_t> d_bt_single(bt_single);

    const float scale = 1.0f / std::sqrt(static_cast<float>(shape.head_dim));
    const std::size_t row_elems = static_cast<std::size_t>(shape.q_heads * shape.head_dim);

    for (kv::Format fmt : k_formats) {
        const std::size_t k_stride =
            attn::gqa_k_bytes(fmt, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim);
        const std::size_t v_stride =
            attn::gqa_v_bytes(fmt, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim);
        const std::size_t aux_stride = std::max<std::size_t>(
            attn::gqa_aux_bytes(fmt, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim), 16u);

        DeviceArray<uint8_t> d_k_cache(static_cast<std::size_t>(k_pages) * k_stride);
        DeviceArray<uint8_t> d_v_cache(static_cast<std::size_t>(k_pages) * v_stride);
        DeviceArray<uint8_t> d_aux_cache(static_cast<std::size_t>(k_pages) * aux_stride);

        attn::GqaPackKvPaged pack{};
        pack.format = fmt;
        pack.k = d_k.get();
        pack.v = d_v.get();
        pack.tokens = k_kv_len;
        pack.pos0 = 0;
        pack.block_table = d_bt_single.get();
        pack.max_pages = k_max_pages;
        pack.k_cache = d_k_cache.get();
        pack.v_cache = d_v_cache.get();
        pack.aux_cache = (fmt == kv::Format::bf16) ? nullptr : d_aux_cache.get();
        pack.k_page_stride_bytes = static_cast<int64_t>(k_stride);
        pack.v_page_stride_bytes = static_cast<int64_t>(v_stride);
        pack.aux_page_stride_bytes = static_cast<int64_t>(aux_stride);
        pack.shape = shape;
        attn::gqa_pack_kv_paged(pack, gpu.stream.get());
        gpu.sync();

        std::vector<__nv_bfloat16> ref_c1;
        const std::size_t scratch_b =
            std::max<std::size_t>(attn::gqa_decode_paged_scratch_bytes(8, shape), 4096u);
        DeviceArray<uint8_t> d_scratch(scratch_b);

        for (int batch_c : k_batches) {
            std::vector<int32_t> bt(static_cast<std::size_t>(batch_c * k_max_pages), -1);
            std::vector<kernels::SlotInput> slots(static_cast<std::size_t>(batch_c));
            std::vector<__nv_bfloat16> q_batch(static_cast<std::size_t>(batch_c) * row_elems);

            for (int s = 0; s < batch_c; ++s) {
                for (int p = 0; p < k_pages; ++p) {
                    bt[static_cast<std::size_t>(s * k_max_pages + p)] = p;
                }
                slots[static_cast<std::size_t>(s)].slot_id = s;
                slots[static_cast<std::size_t>(s)].seq_tokens = k_kv_len - 1;
                slots[static_cast<std::size_t>(s)].offset_rows = s;
                slots[static_cast<std::size_t>(s)].draft_tokens = 0;
                slots[static_cast<std::size_t>(s)].new_logical_page = -1;
                slots[static_cast<std::size_t>(s)].new_page_id = -1;

                const __nv_bfloat16* q_src =
                    (s == 0 || s == batch_c - 1)
                        ? h_q_probe.data()
                        : (h_q_noise.data() + static_cast<std::size_t>(s) * row_elems);
                std::memcpy(q_batch.data() + static_cast<std::size_t>(s) * row_elems, q_src,
                            row_elems * sizeof(__nv_bfloat16));
            }

            DeviceArray<int32_t> d_bt(bt);
            DeviceArray<kernels::SlotInput> d_slots(slots);
            DeviceArray<__nv_bfloat16> d_q(q_batch);
            DeviceArray<__nv_bfloat16> d_out1(static_cast<std::size_t>(batch_c) * row_elems);
            DeviceArray<__nv_bfloat16> d_out2(static_cast<std::size_t>(batch_c) * row_elems);

            auto run_attn = [&](DeviceArray<__nv_bfloat16>& d_out) {
                d_out.poison_nan(gpu.stream.get());
                d_scratch.poison(0xA5, gpu.stream.get());
                attn::GqaDecodePaged args{};
                args.q = d_q.get();
                args.format = fmt;
                args.k_cache = d_k_cache.get();
                args.v_cache = d_v_cache.get();
                args.aux_cache = (fmt == kv::Format::bf16) ? nullptr : d_aux_cache.get();
                args.k_page_stride_bytes = static_cast<int64_t>(k_stride);
                args.v_page_stride_bytes = static_cast<int64_t>(v_stride);
                args.aux_page_stride_bytes = static_cast<int64_t>(aux_stride);
                args.block_tables = d_bt.get();
                args.max_pages_per_slot = k_max_pages;
                args.slots_dev = d_slots.get();
                args.bucket_slots = batch_c;
                args.max_rows = batch_c;
                args.scale = scale;
                args.scratch = d_scratch.get();
                args.scratch_bytes = scratch_b;
                args.out = d_out.get();
                args.shape = shape;
                args.sms = gpu.facts.sms;
                (void)attn::gqa_decode_paged(args, gpu.stream.get());
                gpu.sync();
            };

            run_attn(d_out1);
            run_attn(d_out2);
            const auto h_o1 = d_out1.download();
            const auto h_o2 = d_out2.download();
            SEPPIA_TEST_EQ(
                std::memcmp(h_o1.data(), h_o2.data(), h_o1.size() * sizeof(__nv_bfloat16)), 0);

            for (const auto& v : h_o1) SEPPIA_TEST_CHECK(std::isfinite(to_f64(v)));

            if (batch_c == 1) {
                ref_c1 = h_o1;
            } else {
                SEPPIA_TEST_EQ(
                    std::memcmp(h_o1.data(), ref_c1.data(), row_elems * sizeof(__nv_bfloat16)), 0);
                SEPPIA_TEST_EQ(
                    std::memcmp(h_o1.data() + static_cast<std::size_t>(batch_c - 1) * row_elems,
                                ref_c1.data(), row_elems * sizeof(__nv_bfloat16)),
                    0);
            }
        }
        std::printf("PASS paged_gqa_decode_batch_invariance[%s] C=1,2,4,8 bit-identical\n",
                    kv::name_of(fmt).data());
    }
}

void test_paged_gqa_decode_ragged_draft_equal_bucket_rows(const GpuContext& gpu, Rng& rng) {
    namespace attn = kernels::attn;
    constexpr int k_bucket_slots = 4;
    constexpr int k_active_slots = 3;
    constexpr int k_max_rows = 4;
    constexpr int k_pages_per_slot = 4;
    constexpr int k_total_pages = k_active_slots * k_pages_per_slot;
    constexpr attn::GqaShape shape{16, 2, 128};
    const float scale = 1.0f / std::sqrt(static_cast<float>(shape.head_dim));
    const std::size_t q_row_elems = static_cast<std::size_t>(shape.q_heads * shape.head_dim);
    const std::size_t kv_row_elems = static_cast<std::size_t>(shape.kv_heads * shape.head_dim);

    const std::array<int, k_active_slots> slot_kv_lens{32, 48, 24};
    const std::array<int, k_active_slots> slot_drafts{0, 1, 0};
    const std::array<int, k_active_slots> slot_offsets{0, 1, 3};

    std::vector<std::vector<__nv_bfloat16>> h_k(k_active_slots);
    std::vector<std::vector<__nv_bfloat16>> h_v(k_active_slots);
    for (int s = 0; s < k_active_slots; ++s) {
        const std::size_t n = static_cast<std::size_t>(slot_kv_lens[static_cast<std::size_t>(s)]) *
                              kv_row_elems;
        h_k[static_cast<std::size_t>(s)] = rand_bf16(rng, n, 0.25 + 0.15 * static_cast<double>(s));
        h_v[static_cast<std::size_t>(s)] = rand_bf16(rng, n, 0.25 + 0.15 * static_cast<double>(s));
    }
    const auto h_q = rand_bf16(rng, static_cast<std::size_t>(k_max_rows) * q_row_elems, 0.4);

    std::vector<int32_t> bt(static_cast<std::size_t>(k_bucket_slots * k_pages_per_slot), -1);
    for (int s = 0; s < k_active_slots; ++s) {
        for (int p = 0; p < k_pages_per_slot; ++p) {
            bt[static_cast<std::size_t>(s * k_pages_per_slot + p)] = s * k_pages_per_slot + p;
        }
    }

    std::array<kernels::SlotInput, k_bucket_slots> batch_slots{};
    for (int s = 0; s < k_active_slots; ++s) {
        const auto su = static_cast<std::size_t>(s);
        batch_slots[su].slot_id = s;
        batch_slots[su].seq_tokens = slot_kv_lens[su] - 1 - slot_drafts[su];
        batch_slots[su].offset_rows = slot_offsets[su];
        batch_slots[su].draft_tokens = slot_drafts[su];
        batch_slots[su].new_logical_page = -1;
        batch_slots[su].new_page_id = -1;
    }
    batch_slots[3].slot_id = -1;

    DeviceArray<int32_t> d_bt(bt);
    DeviceArray<__nv_bfloat16> d_q(h_q);
    DeviceArray<kernels::SlotInput> d_batch_slots(
        std::vector<kernels::SlotInput>(batch_slots.begin(), batch_slots.end()));
    const std::size_t scratch_b =
        std::max<std::size_t>(attn::gqa_decode_paged_scratch_bytes(k_max_rows, shape), 4096u);
    DeviceArray<uint8_t> d_scratch(scratch_b);

    for (kv::Format fmt : {kv::Format::bf16, kv::Format::fp8, kv::Format::int8}) {
        const std::size_t k_stride =
            attn::gqa_k_bytes(fmt, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim);
        const std::size_t v_stride =
            attn::gqa_v_bytes(fmt, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim);
        const std::size_t aux_stride = std::max<std::size_t>(
            attn::gqa_aux_bytes(fmt, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim), 16u);

        DeviceArray<uint8_t> d_k_cache(static_cast<std::size_t>(k_total_pages) * k_stride);
        DeviceArray<uint8_t> d_v_cache(static_cast<std::size_t>(k_total_pages) * v_stride);
        DeviceArray<uint8_t> d_aux_cache(static_cast<std::size_t>(k_total_pages) * aux_stride);

        for (int s = 0; s < k_active_slots; ++s) {
            const auto su = static_cast<std::size_t>(s);
            DeviceArray<__nv_bfloat16> d_k(h_k[su]);
            DeviceArray<__nv_bfloat16> d_v(h_v[su]);
            attn::GqaPackKvPaged pack{};
            pack.format = fmt;
            pack.k = d_k.get();
            pack.v = d_v.get();
            pack.tokens = slot_kv_lens[su];
            pack.pos0 = 0;
            pack.block_table = d_bt.get() + s * k_pages_per_slot;
            pack.max_pages = k_pages_per_slot;
            pack.k_cache = d_k_cache.get();
            pack.v_cache = d_v_cache.get();
            pack.aux_cache = (fmt == kv::Format::bf16) ? nullptr : d_aux_cache.get();
            pack.k_page_stride_bytes = static_cast<int64_t>(k_stride);
            pack.v_page_stride_bytes = static_cast<int64_t>(v_stride);
            pack.aux_page_stride_bytes = static_cast<int64_t>(aux_stride);
            pack.shape = shape;
            attn::gqa_pack_kv_paged(pack, gpu.stream.get());
        }
        gpu.sync();

        DeviceArray<__nv_bfloat16> d_batch_out(static_cast<std::size_t>(k_max_rows) * q_row_elems);
        d_batch_out.poison_nan(gpu.stream.get());
        d_scratch.poison(0xA5, gpu.stream.get());
        attn::GqaDecodePaged batch_args{};
        batch_args.q = d_q.get();
        batch_args.format = fmt;
        batch_args.k_cache = d_k_cache.get();
        batch_args.v_cache = d_v_cache.get();
        batch_args.aux_cache = (fmt == kv::Format::bf16) ? nullptr : d_aux_cache.get();
        batch_args.k_page_stride_bytes = static_cast<int64_t>(k_stride);
        batch_args.v_page_stride_bytes = static_cast<int64_t>(v_stride);
        batch_args.aux_page_stride_bytes = static_cast<int64_t>(aux_stride);
        batch_args.block_tables = d_bt.get();
        batch_args.max_pages_per_slot = k_pages_per_slot;
        batch_args.slots_dev = d_batch_slots.get();
        batch_args.bucket_slots = k_bucket_slots;
        batch_args.max_rows = k_max_rows;
        batch_args.scale = scale;
        batch_args.scratch = d_scratch.get();
        batch_args.scratch_bytes = scratch_b;
        batch_args.out = d_batch_out.get();
        batch_args.shape = shape;
        batch_args.sms = gpu.facts.sms;
        (void)attn::gqa_decode_paged(batch_args, gpu.stream.get());
        gpu.sync();
        const auto h_batch_out = d_batch_out.download();

        for (const auto& v : h_batch_out) SEPPIA_TEST_CHECK(std::isfinite(to_f64(v)));

        for (int s = 0; s < k_active_slots; ++s) {
            const auto su = static_cast<std::size_t>(s);
            const int slot_rows = 1 + slot_drafts[su];
            kernels::SlotInput solo_slot = batch_slots[su];
            solo_slot.offset_rows = 0;
            DeviceArray<kernels::SlotInput> d_solo_slot(
                std::vector<kernels::SlotInput>{solo_slot});
            DeviceArray<__nv_bfloat16> d_solo_out(
                static_cast<std::size_t>(slot_rows) * q_row_elems);
            d_solo_out.poison_nan(gpu.stream.get());
            d_scratch.poison(0x5A, gpu.stream.get());
            attn::GqaDecodePaged solo_args = batch_args;
            solo_args.q = d_q.get() + static_cast<std::size_t>(slot_offsets[su]) * q_row_elems;
            solo_args.slots_dev = d_solo_slot.get();
            solo_args.bucket_slots = 1;
            solo_args.max_rows = slot_rows;
            solo_args.out = d_solo_out.get();
            (void)attn::gqa_decode_paged(solo_args, gpu.stream.get());
            gpu.sync();
            const auto h_solo_out = d_solo_out.download();

            const auto* got_ptr =
                h_batch_out.data() + static_cast<std::size_t>(slot_offsets[su]) * q_row_elems;
            SEPPIA_TEST_EQ(
                std::memcmp(got_ptr, h_solo_out.data(),
                            static_cast<std::size_t>(slot_rows) * q_row_elems *
                                sizeof(__nv_bfloat16)),
                0);
        }
        std::printf(
            "PASS paged_gqa_decode_ragged_draft_equal_bucket_rows[%s] active=3 bucket=4 rows=4\n",
            kv::name_of(fmt).data());
    }
}

void test_lora_and_steering_batch_and_graph_invariance(const GpuContext& gpu, Rng& rng) {
    constexpr int k_dim = 2304;
    constexpr int k_rank = 8;
    constexpr std::array<int, 4> k_batches = {1, 2, 4, 8};

    const auto h_w_base = rand_bf16(rng, static_cast<std::size_t>(k_dim * k_dim), 0.08);
    const auto h_a = rand_bf16(rng, static_cast<std::size_t>(k_rank * k_dim), 0.12);
    const auto h_b = rand_bf16(rng, static_cast<std::size_t>(k_dim * k_rank), 0.12);
    const auto h_probe = rand_bf16(rng, k_dim, 0.5);
    const auto h_noise = rand_bf16(rng, static_cast<std::size_t>(8 * k_dim), 0.5);

    std::vector<float> h_steer(k_dim);
    std::vector<float> h_norm_w(k_dim, 1.0f);
    std::vector<float> h_query(k_dim, 1.0f);
    for (int i = 0; i < k_dim; ++i) {
        h_steer[static_cast<std::size_t>(i)] = static_cast<float>(0.25 * rng.normal());
    }

    DeviceArray<__nv_bfloat16> d_w_base(h_w_base);
    DeviceArray<__nv_bfloat16> d_w_work(h_w_base);
    DeviceArray<__nv_bfloat16> d_a(h_a);
    DeviceArray<__nv_bfloat16> d_b(h_b);
    DeviceArray<float> d_steer(h_steer);
    DeviceArray<float> d_norm_w(h_norm_w);
    DeviceArray<float> d_query(h_query);
    DeviceArray<float> d_base_zero(static_cast<std::size_t>(8 * k_dim));
    CUDA_CHECK(cudaMemsetAsync(d_base_zero.get(), 0,
                               static_cast<std::size_t>(8 * k_dim) * sizeof(float),
                               gpu.stream.get()));
    const uint64_t base_ptr_u64 = reinterpret_cast<uint64_t>(d_base_zero.get());
    DeviceArray<uint64_t> d_block_table(std::vector<uint64_t>{base_ptr_u64});
    gpu.sync();

    auto run_pipeline = [&](int m, float lora_scale, float steer_alpha, bool use_graph) {
        CUDA_CHECK(cudaMemcpyAsync(d_w_work.get(), d_w_base.get(),
                                   h_w_base.size() * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, gpu.stream.get()));
        if (lora_scale != 0.0f) {
            const lora::Factors f = lora::Factors::make_lora(
                reinterpret_cast<const uint16_t*>(d_a.get()),
                reinterpret_cast<const uint16_t*>(d_b.get()), k_rank, k_dim, lora_scale, 1.0f,
                1.0f);
            lora::fold_bf16(d_w_work.get(), k_dim, k_dim, std::span<const lora::Factors>(&f, 1),
                            gpu.stream.get());
        }
        gpu.sync();

        std::vector<__nv_bfloat16> x_h(static_cast<std::size_t>(m * k_dim));
        for (int r = 0; r < m; ++r) {
            const __nv_bfloat16* src =
                (r == 0 || r == m - 1)
                    ? h_probe.data()
                    : (h_noise.data() + static_cast<std::size_t>(r * k_dim));
            std::memcpy(x_h.data() + static_cast<std::size_t>(r * k_dim), src,
                        static_cast<std::size_t>(k_dim) * sizeof(__nv_bfloat16));
        }
        DeviceArray<__nv_bfloat16> d_x(x_h);
        DeviceArray<__nv_bfloat16> d_lin_out(static_cast<std::size_t>(m * k_dim));
        DeviceArray<float> d_write(static_cast<std::size_t>(m * k_dim));
        DeviceArray<float> d_partial(static_cast<std::size_t>(m * k_dim));
        DeviceArray<float> d_out_f32(static_cast<std::size_t>(m * k_dim));

        weights::Dense w{};
        w.data = d_w_work.get();
        w.rows = k_dim;
        w.cols = k_dim;
        w.format = weights::DenseFormat::bf16;
        w.layout = weights::DenseLayout::row_major;

        nn::Linear lin{};
        lin.w = w;
        lin.facts = &gpu.facts;
        lin.paths = &gpu.paths;

        nn::Ctx mc = nn::Ctx::measure();
        lin.forward(mc, {nullptr, m, k_dim}, {nullptr, m, k_dim});
        cuda::Arena scratch(std::max<std::size_t>(mc.total_bytes() + (std::size_t{2} << 20),
                                                  std::size_t{4} << 20));

        auto launch = [&] {
            nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
            lin.forward(c, {d_x.get(), m, k_dim}, {d_lin_out.get(), m, k_dim});
            kernels::dense::cast_bf16_to_f32(d_lin_out.get(), static_cast<std::size_t>(m * k_dim),
                                             d_write.get(), gpu.stream.get());
            kernels::dense::Mix mx{};
            mx.blocks = reinterpret_cast<const float* const*>(d_block_table.get());
            mx.nblocks = 1;
            mx.base = d_base_zero.get();
            mx.write = d_write.get();
            mx.partial_out = d_partial.get();
            mx.queries = d_query.get();
            mx.queries_count = 1;
            mx.norm_w = d_norm_w.get();
            mx.out_f32 = d_out_f32.get();
            mx.m = m;
            mx.hidden = k_dim;
            if (steer_alpha != 0.0f) {
                mx.visit.steer_vec = d_steer.get();
                mx.visit.steer_alpha = steer_alpha;
            }
            kernels::dense::mix(mx, gpu.paths, gpu.stream.get());
        };

        if (use_graph) {
            cuda::Graph g;
            g.capture(gpu.stream.get(), launch);
            g.instantiate(gpu.stream.get());
            d_partial.poison_nan(gpu.stream.get());
            g.launch(gpu.stream.get());
            gpu.sync();
            g.reset();
        } else {
            d_partial.poison_nan(gpu.stream.get());
            launch();
            gpu.sync();
        }
        return d_partial.download();
    };

    const auto base_c1_eager = run_pipeline(1, 0.0f, 0.0f, false);
    const auto base_c1_graph = run_pipeline(1, 0.0f, 0.0f, true);
    SEPPIA_TEST_EQ(
        std::memcmp(base_c1_eager.data(), base_c1_graph.data(), k_dim * sizeof(float)), 0);

    const auto active_c1_eager = run_pipeline(1, 0.75f, 1.5f, false);
    const auto active_c1_graph = run_pipeline(1, 0.75f, 1.5f, true);
    SEPPIA_TEST_EQ(
        std::memcmp(active_c1_eager.data(), active_c1_graph.data(), k_dim * sizeof(float)), 0);
    SEPPIA_TEST_CHECK(
        std::memcmp(active_c1_eager.data(), base_c1_eager.data(), k_dim * sizeof(float)) != 0);

    const auto neg_c1_graph = run_pipeline(1, 0.75f, -1.5f, true);
    SEPPIA_TEST_CHECK(
        std::memcmp(neg_c1_graph.data(), active_c1_graph.data(), k_dim * sizeof(float)) != 0);

    const auto restored_zero = run_pipeline(1, 0.0f, 0.0f, true);
    SEPPIA_TEST_EQ(
        std::memcmp(restored_zero.data(), base_c1_eager.data(), k_dim * sizeof(float)), 0);

    for (int c : k_batches) {
        const auto got_eager = run_pipeline(c, 0.75f, 1.5f, false);
        const auto got_graph = run_pipeline(c, 0.75f, 1.5f, true);
        SEPPIA_TEST_EQ(std::memcmp(got_eager.data(), got_graph.data(),
                                   static_cast<std::size_t>(c * k_dim) * sizeof(float)),
                       0);
        SEPPIA_TEST_EQ(
            std::memcmp(got_graph.data(),
                        got_graph.data() + static_cast<std::size_t>((c - 1) * k_dim),
                        k_dim * sizeof(float)),
            0);
        double worst = 0.0;
        for (int i = 0; i < k_dim; ++i) {
            worst = std::max(
                worst, std::fabs(static_cast<double>(got_graph[static_cast<std::size_t>(i)]) -
                                 static_cast<double>(active_c1_graph[static_cast<std::size_t>(i)])));
        }
        std::printf(
            "PASS lora_and_steering_batch_and_graph[C=%d] max_abs_vs_C1=%.6f intra=0-bit graph=0-bit\n",
            c, worst);
        SEPPIA_TEST_CHECK(worst <= 1e-3);
    }
    std::printf(
        "PASS lora_and_steering_batch_and_graph_invariance (C=1,2,4,8 + scale 0->1->-1->0 bit-identical)\n");
}

void test_s8tc_decode_and_prefill_invariance(const GpuContext& gpu, Rng& rng) {
    struct S8tcShape {
        const char* name;
        weights::DenseFormat fmt;
        int rows;
        int cols;
    };
    constexpr std::array<S8tcShape, 9> k_shapes{{
        {"q8_hc_down_260x8192", weights::DenseFormat::q8_0, 260, 8192},
        {"q8_shexp_512x2048", weights::DenseFormat::q8_0, 512, 2048},
        {"q8_shexp_dn_2048x512", weights::DenseFormat::q8_0, 2048, 512},
        {"q8_ple_8192x2048", weights::DenseFormat::q8_0, 8192, 2048},
        {"q8_gdn_9216x2048", weights::DenseFormat::q8_0, 9216, 2048},
        {"q8_gdn_out_2048x4096", weights::DenseFormat::q8_0, 2048, 4096},
        {"q8_ba_64x2048", weights::DenseFormat::q8_0, 64, 2048},
        {"q5k_qkv_12288x2048", weights::DenseFormat::q5_k, 12288, 2048},
        {"q6k_hc_up_8192x256", weights::DenseFormat::q6_k, 8192, 256},
    }};
    cuda::Arena scratch(std::size_t{64} << 20);
    for (const auto& sh : k_shapes) {
        auto fx = make_gguf_fixture(rng, sh.name, sh.fmt, sh.rows, sh.cols);
        const std::size_t sb = kernels::dense::s8tc_matrix_bytes(sh.fmt, sh.rows, sh.cols);
        SEPPIA_TEST_CHECK(sb > 0);
        DeviceArray<uint8_t> d_s8tc(sb);
        kernels::dense::repack_to_s8tc(fx.d_data.get(), sh.fmt, sh.rows, sh.cols, d_s8tc.get(),
                                       gpu.stream.get());
        gpu.sync();
        fx.d_data = std::move(d_s8tc);
        fx.w.data = fx.d_data.get();
        fx.w.layout = weights::DenseLayout::s8tc_16x32;

        for (int sim_sms : {82, 128}) {
            gpu::Facts f = gpu.facts;
            f.sms = sim_sms;
            const auto probe = rand_bf16(rng, static_cast<std::size_t>(sh.cols), 0.5);
            const auto noise = rand_bf16(rng, static_cast<std::size_t>(32 * sh.cols), 0.5);
            std::vector<__nv_bfloat16> ref_m1;
            std::vector<__nv_bfloat16> ref_m48;
            for (int m : {1, 2, 4, 6, 8, 16, 20, 24, 32, 48, 64, 75, 132}) {
                std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(m * sh.cols));
                for (int r = 0; r < m; ++r) {
                    const __nv_bfloat16* src =
                        (r == 0 || r == m - 1)
                            ? probe.data()
                            : (noise.data() + static_cast<std::size_t>((r % 32) * sh.cols));
                    std::memcpy(xh.data() + static_cast<std::size_t>(r * sh.cols), src,
                                static_cast<std::size_t>(sh.cols) * sizeof(__nv_bfloat16));
                }
                DeviceArray<__nv_bfloat16> dx(xh);
                DeviceArray<__nv_bfloat16> dy(static_cast<std::size_t>(m * sh.rows));
                dy.poison_nan(gpu.stream.get());
                nn::Linear lin{};
                lin.w = fx.w;
                lin.facts = &f;
                lin.paths = &gpu.paths;
                nn::Ctx c =
                    nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
                {
                    auto sc = c.scope();
                    lin.forward(c, {dx.get(), m, sh.cols}, {dy.get(), m, sh.rows});
                }
                gpu.sync();
                const auto hy = dy.download();
                const std::size_t row_bytes = static_cast<std::size_t>(sh.rows) * sizeof(__nv_bfloat16);
                if (m == 1) {
                    ref_m1.assign(hy.begin(), hy.begin() + sh.rows);
                } else if (m <= 32) {
                    SEPPIA_TEST_EQ(std::memcmp(ref_m1.data(), hy.data(), row_bytes), 0);
                    SEPPIA_TEST_EQ(
                        std::memcmp(ref_m1.data(),
                                    hy.data() + static_cast<std::size_t>(m - 1) * sh.rows,
                                    row_bytes),
                        0);
                } else if (m == 48) {
                    ref_m48.assign(hy.begin(), hy.begin() + sh.rows);
                    SEPPIA_TEST_EQ(
                        std::memcmp(ref_m48.data(),
                                    hy.data() + static_cast<std::size_t>(m - 1) * sh.rows,
                                    row_bytes),
                        0);
                } else {
                    SEPPIA_TEST_EQ(std::memcmp(ref_m48.data(), hy.data(), row_bytes), 0);
                    SEPPIA_TEST_EQ(
                        std::memcmp(ref_m48.data(),
                                    hy.data() + static_cast<std::size_t>(m - 1) * sh.rows,
                                    row_bytes),
                        0);
                }
            }
        }
    }
    std::printf("PASS s8tc_decode_and_prefill_invariance (9 shapes, sms=82,128, M=1..32 & 48..132 0-bit)\n");
}

void test_s8tc_fused_invariance(const GpuContext& gpu, Rng& rng) {
    auto repack = [&](DenseFixture& fx, weights::DenseFormat fmt, int rows, int cols) {
        const std::size_t sb = kernels::dense::s8tc_matrix_bytes(fmt, rows, cols);
        DeviceArray<uint8_t> d_s(sb);
        kernels::dense::repack_to_s8tc(fx.d_data.get(), fmt, rows, cols, d_s.get(),
                                       gpu.stream.get());
        gpu.sync();
        fx.d_data = std::move(d_s);
        fx.w.data = fx.d_data.get();
        fx.w.layout = weights::DenseLayout::s8tc_16x32;
    };
    auto fx_silu = make_gguf_fixture(rng, "hc_down", weights::DenseFormat::q8_0, 260, 8192);
    auto fx_gate = make_gguf_fixture(rng, "sh_g", weights::DenseFormat::q8_0, 512, 2048);
    auto fx_up = make_gguf_fixture(rng, "sh_u", weights::DenseFormat::q8_0, 512, 2048);
    auto fx_mix = make_gguf_fixture(rng, "hc_up", weights::DenseFormat::q6_k, 8192, 256);
    repack(fx_silu, weights::DenseFormat::q8_0, 260, 8192);
    repack(fx_gate, weights::DenseFormat::q8_0, 512, 2048);
    repack(fx_up, weights::DenseFormat::q8_0, 512, 2048);
    repack(fx_mix, weights::DenseFormat::q6_k, 8192, 256);

    for (int sim_sms : {82, 128}) {
        gpu::Facts f = gpu.facts;
        f.sms = sim_sms;
        const auto p8192 = rand_bf16(rng, 8192, 0.5);
        const auto n8192 = rand_bf16(rng, 32 * 8192, 0.5);
        const auto p2048 = rand_bf16(rng, 2048, 0.5);
        const auto n2048 = rand_bf16(rng, 32 * 2048, 0.5);
        const auto p256 = rand_bf16(rng, 256, 0.5);
        const auto n256 = rand_bf16(rng, 32 * 256, 0.5);
        std::vector<__nv_bfloat16> ref_silu, ref_sw, ref_mix;
        std::vector<float> ref_tail;
        for (int m : {1, 2, 5, 8, 16, 24, 32}) {
            {
                std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(m) * 8192);
                for (int r = 0; r < m; ++r) {
                    const auto* s =
                        (r == 0 || r == m - 1) ? p8192.data() : (n8192.data() + (r % 32) * 8192);
                    std::memcpy(xh.data() + static_cast<std::size_t>(r) * 8192, s, 8192 * 2);
                }
                DeviceArray<__nv_bfloat16> dx(xh), dy(static_cast<std::size_t>(m) * 256);
                DeviceArray<float> dt(static_cast<std::size_t>(m) * 4);
                kernels::dense::SiluQ8Spec sp{};
                sp.silu_rows = 256;
                sp.tail_rows = 4;
                sp.pre_scale = 0.0625f;
                sp.tail_scale = 2.0f;
                kernels::dense::gemv_silu_q8(dx.get(), m, 8192, fx_silu.w, sp, false, dy.get(),
                                             dt.get(), f, gpu.paths, gpu.stream.get());
                gpu.sync();
                const auto hy = dy.download();
                const auto ht = dt.download();
                if (m == 1) {
                    ref_silu = hy;
                    ref_tail = ht;
                } else {
                    SEPPIA_TEST_EQ(std::memcmp(ref_silu.data(), hy.data(), 256 * 2), 0);
                    SEPPIA_TEST_EQ(
                        std::memcmp(ref_silu.data(), hy.data() + (m - 1) * 256, 256 * 2), 0);
                    SEPPIA_TEST_EQ(std::memcmp(ref_tail.data(), ht.data(), 4 * sizeof(float)), 0);
                    SEPPIA_TEST_EQ(
                        std::memcmp(ref_tail.data(), ht.data() + (m - 1) * 4, 4 * sizeof(float)),
                        0);
                }
            }
            {
                std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(m) * 2048);
                for (int r = 0; r < m; ++r) {
                    const auto* s =
                        (r == 0 || r == m - 1) ? p2048.data() : (n2048.data() + (r % 32) * 2048);
                    std::memcpy(xh.data() + static_cast<std::size_t>(r) * 2048, s, 2048 * 2);
                }
                DeviceArray<__nv_bfloat16> dx(xh), dy(static_cast<std::size_t>(m) * 512);
                kernels::dense::prepare_q8_1(dx.get(), m, 2048, false, gpu.stream.get());
                kernels::dense::gemv_swiglu_bf16_prepared(dx.get(), m, 2048, fx_gate.w, fx_up.w,
                                                          dy.get(), f, gpu.paths, gpu.stream.get(),
                                                          0, -1);
                gpu.sync();
                const auto hy = dy.download();
                if (m == 1) {
                    ref_sw = hy;
                } else {
                    SEPPIA_TEST_EQ(std::memcmp(ref_sw.data(), hy.data(), 512 * 2), 0);
                    SEPPIA_TEST_EQ(
                        std::memcmp(ref_sw.data(), hy.data() + (m - 1) * 512, 512 * 2), 0);
                }
            }
            {
                std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(m) * 256);
                std::vector<__nv_bfloat16> xnh(static_cast<std::size_t>(m) * 8192);
                for (int r = 0; r < m; ++r) {
                    const auto* s =
                        (r == 0 || r == m - 1) ? p256.data() : (n256.data() + (r % 32) * 256);
                    const auto* sn =
                        (r == 0 || r == m - 1) ? p8192.data() : (n8192.data() + (r % 32) * 8192);
                    std::memcpy(xh.data() + static_cast<std::size_t>(r) * 256, s, 256 * 2);
                    std::memcpy(xnh.data() + static_cast<std::size_t>(r) * 8192, sn, 8192 * 2);
                }
                DeviceArray<__nv_bfloat16> dx(xh), dxn(xnh), dy(static_cast<std::size_t>(m) * 2048);
                kernels::dense::GatedMixSpec sp{};
                sp.groups = 4;
                sp.group_dim = 2048;
                kernels::dense::gemv_gated_mix(dx.get(), dxn.get(), m, 256, fx_mix.w, sp, false,
                                               dy.get(), f, gpu.paths, gpu.stream.get());
                gpu.sync();
                const auto hy = dy.download();
                if (m == 1) {
                    ref_mix = hy;
                } else {
                    SEPPIA_TEST_EQ(std::memcmp(ref_mix.data(), hy.data(), 2048 * 2), 0);
                    SEPPIA_TEST_EQ(
                        std::memcmp(ref_mix.data(), hy.data() + (m - 1) * 2048, 2048 * 2), 0);
                }
            }
        }
    }
    std::printf("PASS s8tc_fused_invariance (silu_q8, swiglu, gated_mix sms=82,128 M=1..32 0-bit)\n");
}

void test_gqa_solo_vs_paged_wide_invariance(const GpuContext& gpu, Rng& rng) {
    const attn::GqaShape shape{16, 2, 256};
    constexpr int k_kv_len = 84;
    constexpr int k_pages = (k_kv_len + attn::k_kv_page_tokens - 1) / attn::k_kv_page_tokens;
    constexpr int k_max_pages = 16;
    const auto h_k =
        rand_bf16(rng, static_cast<std::size_t>(k_kv_len * shape.kv_heads * shape.head_dim), 0.4);
    const auto h_v =
        rand_bf16(rng, static_cast<std::size_t>(k_kv_len * shape.kv_heads * shape.head_dim), 0.4);
    const auto h_q = rand_bf16(rng, static_cast<std::size_t>(shape.q_heads * shape.head_dim), 0.4);
    const auto h_qn =
        rand_bf16(rng, static_cast<std::size_t>(8 * shape.q_heads * shape.head_dim), 0.4);
    DeviceArray<__nv_bfloat16> d_k(h_k), d_v(h_v);
    std::vector<int32_t> bt(k_max_pages, -1);
    for (int p = 0; p < k_pages; ++p) bt[p] = p;
    DeviceArray<int32_t> d_bt(bt);
    const std::size_t k_stride =
        attn::gqa_k_bytes(kv::Format::fp8, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim);
    const std::size_t v_stride =
        attn::gqa_v_bytes(kv::Format::fp8, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim);
    const std::size_t aux_stride = std::max<std::size_t>(
        attn::gqa_aux_bytes(kv::Format::fp8, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim),
        16u);
    DeviceArray<uint8_t> d_kc(k_pages * k_stride), d_vc(k_pages * v_stride),
        d_ac(k_pages * aux_stride);
    attn::GqaPackKvPaged pk{};
    pk.format = kv::Format::fp8;
    pk.k = d_k.get();
    pk.v = d_v.get();
    pk.tokens = k_kv_len;
    pk.pos0 = 0;
    pk.block_table = d_bt.get();
    pk.max_pages = k_max_pages;
    pk.k_cache = d_kc.get();
    pk.v_cache = d_vc.get();
    pk.aux_cache = d_ac.get();
    pk.k_page_stride_bytes = static_cast<int64_t>(k_stride);
    pk.v_page_stride_bytes = static_cast<int64_t>(v_stride);
    pk.aux_page_stride_bytes = static_cast<int64_t>(aux_stride);
    pk.shape = shape;
    attn::gqa_pack_kv_paged(pk, gpu.stream.get());
    gpu.sync();

    const float scale = 1.0f / std::sqrt(static_cast<float>(shape.head_dim));
    const std::size_t row_elems = static_cast<std::size_t>(shape.q_heads * shape.head_dim);
    const std::size_t row_bytes = row_elems * sizeof(__nv_bfloat16);
    const std::size_t sb = std::max<std::size_t>(attn::gqa_decode_scratch_bytes(32, shape), 4096u);
    const std::size_t psb =
        std::max<std::size_t>(attn::gqa_decode_paged_scratch_bytes(32, shape), 4096u);
    DeviceArray<uint8_t> d_sc(sb), d_psc(psb);
    DeviceArray<uint64_t> d_tmask(
        std::vector<uint64_t>{1ULL, 3ULL, 7ULL, 15ULL, 31ULL, 63ULL, 127ULL, 255ULL});
    std::vector<int32_t> bt4(4 * k_max_pages, -1);
    for (int s = 0; s < 4; ++s) {
        for (int p = 0; p < k_pages; ++p) bt4[s * k_max_pages + p] = p;
    }
    DeviceArray<int32_t> d_bt4(bt4);

    for (int pos0 : {46, 63}) {
        std::vector<__nv_bfloat16> ref_m1;
        DeviceArray<int64_t> d_pos(std::vector<int64_t>{pos0});
        for (int use_tree : {0, 1}) {
            for (int m : {1, 5, 8, 16, 24, 32}) {
                if (use_tree && (m == 1 || m > 8)) continue;
                std::vector<__nv_bfloat16> qh(static_cast<std::size_t>(m) * row_elems);
                for (int r = 0; r < m; ++r) {
                    const auto* s = (r == 0) ? h_q.data() : (h_qn.data() + (r % 8) * row_elems);
                    std::memcpy(qh.data() + static_cast<std::size_t>(r) * row_elems, s, row_bytes);
                }
                DeviceArray<__nv_bfloat16> dq(qh), dout(static_cast<std::size_t>(m) * row_elems);
                attn::GqaDecode gd{};
                gd.q = dq.get();
                gd.m = m;
                gd.format = kv::Format::fp8;
                gd.k_cache = d_kc.get();
                gd.v_cache = d_vc.get();
                gd.aux_cache = d_ac.get();
                gd.pos_dev = d_pos.get();
                gd.max_ctx_tokens = 4096;
                gd.tree_attn_mask = use_tree ? d_tmask.get() : nullptr;
                gd.block_table = d_bt.get();
                gd.max_pages = k_max_pages;
                gd.scale = scale;
                gd.scratch = d_sc.get();
                gd.scratch_bytes = sb;
                gd.out = dout.get();
                gd.shape = shape;
                gd.sms = gpu.facts.sms;
                (void)attn::gqa_decode(gd, gpu.stream.get());
                gpu.sync();
                const auto ho = dout.download();
                if (!use_tree && m == 1) {
                    ref_m1.assign(ho.data(), ho.data() + row_elems);
                } else {
                    SEPPIA_TEST_EQ(std::memcmp(ref_m1.data(), ho.data(), row_bytes), 0);
                }
            }
        }
        for (int max_rows_p : {4, 16, 32}) {
            const int per_slot = max_rows_p / 4;
            std::vector<kernels::SlotInput> slp(4);
            std::vector<__nv_bfloat16> qp(static_cast<std::size_t>(max_rows_p) * row_elems);
            for (int s = 0; s < 4; ++s) {
                slp[s].slot_id = s;
                slp[s].seq_tokens = pos0;
                slp[s].offset_rows = s * per_slot;
                slp[s].draft_tokens = per_slot - 1;
                slp[s].new_logical_page = -1;
                slp[s].new_page_id = -1;
                for (int r = 0; r < per_slot; ++r) {
                    const auto* src = (r == 0) ? h_q.data() : (h_qn.data() + (r % 8) * row_elems);
                    std::memcpy(
                        qp.data() + static_cast<std::size_t>(s * per_slot + r) * row_elems, src,
                        row_bytes);
                }
            }
            DeviceArray<kernels::SlotInput> d_slp(slp);
            DeviceArray<__nv_bfloat16> d_qp(qp),
                d_op(static_cast<std::size_t>(max_rows_p) * row_elems);
            attn::GqaDecodePaged gp{};
            gp.q = d_qp.get();
            gp.format = kv::Format::fp8;
            gp.k_cache = d_kc.get();
            gp.v_cache = d_vc.get();
            gp.aux_cache = d_ac.get();
            gp.k_page_stride_bytes = static_cast<int64_t>(k_stride);
            gp.v_page_stride_bytes = static_cast<int64_t>(v_stride);
            gp.aux_page_stride_bytes = static_cast<int64_t>(aux_stride);
            gp.block_tables = d_bt4.get();
            gp.max_pages_per_slot = k_max_pages;
            gp.slots_dev = d_slp.get();
            gp.bucket_slots = 4;
            gp.max_rows = max_rows_p;
            gp.scale = scale;
            gp.scratch = d_psc.get();
            gp.scratch_bytes = psb;
            gp.out = d_op.get();
            gp.shape = shape;
            gp.sms = gpu.facts.sms;
            (void)attn::gqa_decode_paged(gp, gpu.stream.get());
            gpu.sync();
            const auto hop = d_op.download();
            SEPPIA_TEST_EQ(std::memcmp(ref_m1.data(), hop.data(), row_bytes), 0);
        }
    }
    std::printf("PASS gqa_solo_vs_paged_wide_invariance (pos=46,63 solo M=1..32 vs paged C=4 0-bit)\n");
}

void test_router_bf16_and_lm_head_invariance(const GpuContext& gpu, Rng& rng) {
    {
        const auto rw = rand_bf16(rng, 256 * 2048, 0.5);
        const auto ew = rand_bf16(rng, 2048, 0.5);
        const auto px = rand_bf16(rng, 2048, 0.5);
        const auto nx = rand_bf16(rng, 32 * 2048, 0.5);
        DeviceArray<__nv_bfloat16> d_rw(rw), d_ew(ew);
        const std::size_t rsb = 32u * 256u * sizeof(float);
        DeviceArray<uint8_t> d_rs(rsb);
        DeviceArray<uint32_t> d_rc(std::vector<uint32_t>{0, 0, 0, 0});
        std::vector<int32_t> ref_idx;
        std::vector<float> ref_wts;
        __nv_bfloat16 ref_ex{};
        for (int m : {1, 5, 8, 16, 24, 32}) {
            std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(m) * 2048);
            for (int r = 0; r < m; ++r) {
                const auto* s =
                    (r == 0 || r == m - 1) ? px.data() : (nx.data() + (r % 32) * 2048);
                std::memcpy(xh.data() + static_cast<std::size_t>(r) * 2048, s, 2048 * 2);
            }
            DeviceArray<__nv_bfloat16> dx(xh), dex(m);
            DeviceArray<int32_t> didx(m * 8);
            DeviceArray<float> dwts(m * 8);
            kernels::dense::Workspace rws{d_rs.get(), rsb, d_rc.get(), 16};
            kernels::dense::router(
                {.x_bf16 = dx.get(), .m = m, .w_bf16 = d_rw.get(), .idx = didx.get(),
                 .wts = dwts.get(), .hidden = 2048, .experts = 256, .top_k = 8,
                 .workspace = rws, .score = RouterScore::softmax,
                 .extra_row_w_bf16 = d_ew.get(), .extra_row_out_bf16 = dex.get()},
                gpu.facts, gpu.paths, gpu.stream.get());
            gpu.sync();
            const auto hi = didx.download();
            const auto hw = dwts.download();
            const auto he = dex.download();
            if (m == 1) {
                ref_idx.assign(hi.begin(), hi.begin() + 8);
                ref_wts.assign(hw.begin(), hw.begin() + 8);
                ref_ex = he[0];
            } else {
                SEPPIA_TEST_EQ(std::memcmp(ref_idx.data(), hi.data(), 8 * sizeof(int32_t)), 0);
                SEPPIA_TEST_EQ(
                    std::memcmp(ref_idx.data(), hi.data() + (m - 1) * 8, 8 * sizeof(int32_t)), 0);
                SEPPIA_TEST_EQ(std::memcmp(ref_wts.data(), hw.data(), 8 * sizeof(float)), 0);
                SEPPIA_TEST_EQ(
                    std::memcmp(ref_wts.data(), hw.data() + (m - 1) * 8, 8 * sizeof(float)), 0);
                SEPPIA_TEST_EQ(std::memcmp(&ref_ex, &he[0], sizeof(__nv_bfloat16)), 0);
                SEPPIA_TEST_EQ(std::memcmp(&ref_ex, &he[m - 1], sizeof(__nv_bfloat16)), 0);
            }
        }
    }
    {
        cuda::Arena scratch(std::size_t{64} << 20);
        struct BfShape {
            const char* name;
            int rows;
            int cols;
        };
        for (const BfShape& bs : {BfShape{"gdn_ba", 64, 2048}, BfShape{"ple_gate", 512, 2048},
                                  BfShape{"ple_val", 2048, 2048}, BfShape{"ple_key", 8192, 2048},
                                  BfShape{"hc_down_bf16", 256, 8192}}) {
            const auto wh = rand_bf16(rng, static_cast<std::size_t>(bs.rows) * bs.cols, 0.5);
            DeviceArray<__nv_bfloat16> dw(wh);
            weights::Dense wd{dw.get(), nullptr, nullptr, nullptr, bs.rows, bs.cols, 0,
                              weights::DenseFormat::bf16};
            const auto px = rand_bf16(rng, bs.cols, 0.5);
            const auto nx = rand_bf16(rng, 32 * bs.cols, 0.5);
            std::vector<__nv_bfloat16> ref_m1, ref_prefill;
            const std::size_t row_bytes = static_cast<std::size_t>(bs.rows) * sizeof(__nv_bfloat16);
            for (int m : {1, 4, 5, 8, 16, 24, 32, 48, 62, 64, 75, 128, 132, 152}) {
                std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(m) * bs.cols);
                for (int r = 0; r < m; ++r) {
                    const auto* s =
                        (r == 0 || r == m - 1) ? px.data() : (nx.data() + (r % 32) * bs.cols);
                    std::memcpy(xh.data() + static_cast<std::size_t>(r) * bs.cols, s, bs.cols * 2);
                }
                DeviceArray<__nv_bfloat16> dx(xh), dy(static_cast<std::size_t>(m) * bs.rows);
                nn::Ctx c =
                    nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
                nn::Linear lin{wd, nullptr, &gpu.facts, &gpu.paths};
                lin.forward(c, {dx.get(), m, bs.cols}, {dy.get(), m, bs.rows});
                gpu.sync();
                const auto hy = dy.download();
                if (m == 1) {
                    ref_m1.assign(hy.begin(), hy.begin() + bs.rows);
                } else if (m <= kernels::dense::k_native_wide_bf16_max_m) {
                    SEPPIA_TEST_EQ(std::memcmp(ref_m1.data(), hy.data(), row_bytes), 0);
                    SEPPIA_TEST_EQ(
                        std::memcmp(ref_m1.data(), hy.data() + (m - 1) * bs.rows, row_bytes), 0);
                } else if (ref_prefill.empty()) {
                    ref_prefill.assign(hy.begin(), hy.begin() + bs.rows);
                    SEPPIA_TEST_EQ(
                        std::memcmp(ref_prefill.data(), hy.data() + (m - 1) * bs.rows, row_bytes),
                        0);
                } else {
                    SEPPIA_TEST_EQ(std::memcmp(ref_prefill.data(), hy.data(), row_bytes), 0);
                    SEPPIA_TEST_EQ(
                        std::memcmp(ref_prefill.data(), hy.data() + (m - 1) * bs.rows, row_bytes),
                        0);
                }
            }
        }
    }
    {
        constexpr int k_vocab = 16384;
        constexpr int k_cols = 2048;
        auto fx_lm = make_gguf_fixture(rng, "lm_q6k", weights::DenseFormat::q6_k, k_vocab, k_cols);
        const std::size_t sb =
            kernels::dense::s8tc_matrix_bytes(weights::DenseFormat::q6_k, k_vocab, k_cols);
        DeviceArray<uint8_t> d_s(sb);
        kernels::dense::repack_to_s8tc(fx_lm.d_data.get(), weights::DenseFormat::q6_k, k_vocab,
                                       k_cols, d_s.get(), gpu.stream.get());
        gpu.sync();
        fx_lm.d_data = std::move(d_s);
        fx_lm.w.data = fx_lm.d_data.get();
        fx_lm.w.layout = weights::DenseLayout::s8tc_16x32;

        const auto px = rand_bf16(rng, k_cols, 0.5);
        const auto nx = rand_bf16(rng, 32 * k_cols, 0.5);
        DeviceArray<__nv_bfloat16> dx1(px);
        DeviceArray<float> dlog1(k_vocab);
        kernels::dense::gemv(dx1.get(), 1, k_cols, fx_lm.w, dlog1.get(), gpu.facts, gpu.paths,
                             gpu.stream.get());
        gpu.sync();
        const auto hlog1 = dlog1.download();
        int32_t ref_id = 0;
        float ref_val = -1e30f;
        for (int i = 0; i < k_vocab; ++i) {
            if (hlog1[i] > ref_val) {
                ref_val = hlog1[i];
                ref_id = i;
            }
        }
        for (int m : {1, 5, 8, 16, 24, 32}) {
            std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(m) * k_cols);
            for (int r = 0; r < m; ++r) {
                const auto* s =
                    (r == 0 || r == m - 1) ? px.data() : (nx.data() + (r % 32) * k_cols);
                std::memcpy(xh.data() + static_cast<std::size_t>(r) * k_cols, s, k_cols * 2);
            }
            DeviceArray<__nv_bfloat16> dx(xh);
            const std::size_t tsb =
                kernels::dense::s8tc_q6k_topk_scratch_bytes(m, k_cols, k_vocab, 1);
            DeviceArray<uint8_t> dsc(tsb);
            DeviceArray<int32_t> dids(m);
            DeviceArray<float> dvals(m);
            kernels::dense::s8tc_q6k_topk(dx.get(), m, fx_lm.w, k_vocab, 1, dids.get(), dvals.get(),
                                          dsc.get(), tsb, gpu.facts, gpu.paths, gpu.stream.get());
            gpu.sync();
            const auto hi = dids.download();
            const auto hv = dvals.download();
            SEPPIA_TEST_EQ(hi[0], ref_id);
            SEPPIA_TEST_EQ(hi[m - 1], ref_id);
            SEPPIA_TEST_EQ(hv[0], ref_val);
            SEPPIA_TEST_EQ(hv[m - 1], ref_val);
        }
    }
    std::printf("PASS router_bf16_and_lm_head_invariance (M=1..32 & BF16 M=48..152 0-bit)\n");
}

void test_fp8_and_bf16_prefill_cross_m_invariance(const GpuContext& gpu, Rng& rng) {
    constexpr int k_rows = 2048;
    constexpr int k_cols = 4096;
    constexpr std::array<int, 10> k_bf16_prefill_all_ms = {
        9, 16, 24, 35, 39, 44, 48, 64, 128, 159};
    constexpr std::array<int, 6> k_bf16_wide_ms = {35, 39, 44, 48, 64, 128};
    constexpr std::array<int, 5> k_bf16_prefill_ms = {129, 132, 144, 159, 192};
    constexpr std::array<int, 6> k_fp8_prefill_ms = {35, 39, 44, 48, 64, 159};
    const auto probe_row = rand_bf16(rng, k_cols, 0.5);
    const auto noise_pool = rand_bf16(rng, static_cast<std::size_t>(192) * k_cols, 0.5);
    cuda::Arena scratch(std::size_t{48} << 20);

    auto check_fixture = [&](const DenseFixture& fx, std::span<const int> ms,
                             bool allow_native_wide = true) {
        nn::Linear lin{fx.w, nullptr, &gpu.facts, &gpu.paths};
        lin.allow_native_wide = allow_native_wide;
        const nn::LinearPath ref_path =
            nn::pick_linear_path(fx.w, ms[0], gpu.facts, gpu.paths, true, nullptr, true,
                                 allow_native_wide);
        std::vector<__nv_bfloat16> ref_row;
        const std::size_t row_bytes = static_cast<std::size_t>(fx.w.rows) * sizeof(__nv_bfloat16);
        for (int m : ms) {
            const nn::LinearPath path =
                nn::pick_linear_path(fx.w, m, gpu.facts, gpu.paths, true, nullptr, true,
                                     allow_native_wide);
            SEPPIA_TEST_EQ(path, ref_path);
            std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(m) * fx.w.cols);
            for (int r = 0; r < m; ++r) {
                const bool is_probe = (r == 0 || (m > 15 && r == 15) || r == m - 1);
                const auto* src =
                    is_probe ? probe_row.data()
                             : (noise_pool.data() + static_cast<std::size_t>(r) * fx.w.cols);
                std::memcpy(xh.data() + static_cast<std::size_t>(r) * fx.w.cols, src,
                            static_cast<std::size_t>(fx.w.cols) * sizeof(__nv_bfloat16));
            }
            DeviceArray<__nv_bfloat16> dx(xh), dy(static_cast<std::size_t>(m) * fx.w.rows);
            nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
            lin.forward(c, {dx.get(), m, fx.w.cols}, {dy.get(), m, fx.w.rows});
            gpu.sync();
            const auto hy = dy.download();
            if (ref_row.empty()) {
                ref_row.assign(hy.begin(), hy.begin() + fx.w.rows);
            }
            SEPPIA_TEST_EQ(std::memcmp(ref_row.data(), hy.data(), row_bytes), 0);
            if (m > 15) {
                SEPPIA_TEST_EQ(std::memcmp(ref_row.data(), hy.data() + 15 * fx.w.rows, row_bytes),
                               0);
            }
            SEPPIA_TEST_EQ(std::memcmp(ref_row.data(), hy.data() + (m - 1) * fx.w.rows, row_bytes),
                           0);
        }
    };

    const auto bf16_fx = make_bf16_fixture(rng, k_rows, k_cols);
    check_fixture(bf16_fx, k_bf16_prefill_all_ms, false);
    check_fixture(make_bf16_fixture(rng, 260, k_cols), k_bf16_prefill_all_ms, false);
    check_fixture(bf16_fx, k_bf16_wide_ms, true);
    check_fixture(bf16_fx, k_bf16_prefill_ms, true);
    if (gpu.facts.has_fp8) {
        check_fixture(make_fp8_fixture(rng, k_rows, k_cols), k_fp8_prefill_ms, true);
    }
    std::printf("PASS fp8_and_bf16_prefill_cross_m_invariance (2048x4096 & 260x4096 M=9..192 0-bit)\n");
}

void test_long_ctx_and_seal42_spec_batch_invariance(const GpuContext& gpu, Rng& rng) {
    const attn::GqaShape shape{16, 2, 256};
    const float scale = 1.0f / std::sqrt(static_cast<float>(shape.head_dim));
    const std::size_t row_elems = static_cast<std::size_t>(shape.q_heads * shape.head_dim);
    const std::size_t row_bytes = row_elems * sizeof(__nv_bfloat16);

    const auto h_q_probe = rand_bf16(rng, row_elems, 0.4);
    const auto h_q_noise = rand_bf16(rng, 8u * row_elems, 0.4);

    for (int kv_len : {1024, 2560}) {
        const int pages = kv_len / attn::k_kv_page_tokens;
        const int max_pages = pages + 4;
        const auto h_k = rand_bf16(
            rng, static_cast<std::size_t>(kv_len * shape.kv_heads * shape.head_dim), 0.3);
        const auto h_v = rand_bf16(
            rng, static_cast<std::size_t>(kv_len * shape.kv_heads * shape.head_dim), 0.3);
        DeviceArray<__nv_bfloat16> d_k(h_k), d_v(h_v);
        std::vector<int32_t> bt1(static_cast<std::size_t>(max_pages), -1);
        for (int p = 0; p < pages; ++p) bt1[static_cast<std::size_t>(p)] = p;
        DeviceArray<int32_t> d_bt1(bt1);

        for (kv::Format fmt : {kv::Format::bf16, kv::Format::fp8, kv::Format::int8}) {
            const std::size_t k_stride =
                attn::gqa_k_bytes(fmt, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim);
            const std::size_t v_stride =
                attn::gqa_v_bytes(fmt, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim);
            const std::size_t aux_stride = std::max<std::size_t>(
                attn::gqa_aux_bytes(fmt, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim),
                16u);
            DeviceArray<uint8_t> d_kc(static_cast<std::size_t>(pages) * k_stride);
            DeviceArray<uint8_t> d_vc(static_cast<std::size_t>(pages) * v_stride);
            DeviceArray<uint8_t> d_ac(static_cast<std::size_t>(pages) * aux_stride);

            attn::GqaPackKvPaged pk{};
            pk.format = fmt;
            pk.k = d_k.get();
            pk.v = d_v.get();
            pk.tokens = kv_len;
            pk.pos0 = 0;
            pk.block_table = d_bt1.get();
            pk.max_pages = max_pages;
            pk.k_cache = d_kc.get();
            pk.v_cache = d_vc.get();
            pk.aux_cache = (fmt == kv::Format::bf16) ? nullptr : d_ac.get();
            pk.k_page_stride_bytes = static_cast<int64_t>(k_stride);
            pk.v_page_stride_bytes = static_cast<int64_t>(v_stride);
            pk.aux_page_stride_bytes = static_cast<int64_t>(aux_stride);
            pk.shape = shape;
            attn::gqa_pack_kv_paged(pk, gpu.stream.get());
            gpu.sync();

            const std::size_t psb =
                std::max<std::size_t>(attn::gqa_decode_paged_scratch_bytes(32, shape), 4096u);
            DeviceArray<uint8_t> d_psc(psb);
            const int pos0 = kv_len - 8;
            std::vector<__nv_bfloat16> ref_mb1;
            for (int batch_c : {1, 4}) {
                for (int slot_m : {1, 4, 8}) {
                    const int max_rows = batch_c * slot_m;
                    std::vector<int32_t> bt(static_cast<std::size_t>(batch_c * max_pages), -1);
                    std::vector<kernels::SlotInput> sl(static_cast<std::size_t>(batch_c));
                    std::vector<__nv_bfloat16> qb(static_cast<std::size_t>(max_rows) * row_elems);
                    for (int s = 0; s < batch_c; ++s) {
                        for (int p = 0; p < pages; ++p) {
                            bt[static_cast<std::size_t>(s * max_pages + p)] = p;
                        }
                        sl[static_cast<std::size_t>(s)].slot_id = s;
                        sl[static_cast<std::size_t>(s)].seq_tokens = pos0;
                        sl[static_cast<std::size_t>(s)].offset_rows = s * slot_m;
                        sl[static_cast<std::size_t>(s)].draft_tokens = slot_m - 1;
                        sl[static_cast<std::size_t>(s)].new_logical_page = -1;
                        sl[static_cast<std::size_t>(s)].new_page_id = -1;
                        for (int r = 0; r < slot_m; ++r) {
                            const auto* src =
                                (r == 0) ? h_q_probe.data()
                                         : (h_q_noise.data() + static_cast<std::size_t>(r) * row_elems);
                            std::memcpy(
                                qb.data() + static_cast<std::size_t>(s * slot_m + r) * row_elems,
                                src, row_bytes);
                        }
                    }
                    DeviceArray<int32_t> d_bt(bt);
                    DeviceArray<kernels::SlotInput> d_sl(sl);
                    DeviceArray<__nv_bfloat16> d_q(qb),
                        d_out(static_cast<std::size_t>(max_rows) * row_elems);
                    d_out.poison_nan(gpu.stream.get());
                    d_psc.poison(0xA5, gpu.stream.get());
                    attn::GqaDecodePaged gp{};
                    gp.q = d_q.get();
                    gp.format = fmt;
                    gp.k_cache = d_kc.get();
                    gp.v_cache = d_vc.get();
                    gp.aux_cache = (fmt == kv::Format::bf16) ? nullptr : d_ac.get();
                    gp.k_page_stride_bytes = static_cast<int64_t>(k_stride);
                    gp.v_page_stride_bytes = static_cast<int64_t>(v_stride);
                    gp.aux_page_stride_bytes = static_cast<int64_t>(aux_stride);
                    gp.block_tables = d_bt.get();
                    gp.max_pages_per_slot = max_pages;
                    gp.slots_dev = d_sl.get();
                    gp.bucket_slots = batch_c;
                    gp.max_rows = max_rows;
                    gp.max_slot_m = slot_m;
                    gp.scale = scale;
                    gp.scratch = d_psc.get();
                    gp.scratch_bytes = psb;
                    gp.out = d_out.get();
                    gp.shape = shape;
                    gp.sms = gpu.facts.sms;
                    (void)attn::gqa_decode_paged(gp, gpu.stream.get());
                    gpu.sync();
                    const auto ho = d_out.download();
                    if (batch_c == 1 && slot_m == 1) {
                        ref_mb1.assign(ho.data(), ho.data() + row_elems);
                    } else {
                        SEPPIA_TEST_EQ(std::memcmp(ref_mb1.data(), ho.data(), row_bytes), 0);
                        SEPPIA_TEST_EQ(
                            std::memcmp(
                                ref_mb1.data(),
                                ho.data() + static_cast<std::size_t>((batch_c - 1) * slot_m) *
                                                row_elems,
                                row_bytes),
                            0);
                    }
                }
            }
        }
    }

    {
        constexpr int k_seal_len = 1024;
        const int pages = k_seal_len / attn::k_kv_page_tokens;
        const int max_pages = pages + 4;
        const auto h_k = rand_bf16(
            rng, static_cast<std::size_t>(k_seal_len * shape.kv_heads * shape.head_dim), 0.3);
        const auto h_v = rand_bf16(
            rng, static_cast<std::size_t>(k_seal_len * shape.kv_heads * shape.head_dim), 0.3);
        DeviceArray<__nv_bfloat16> d_k(h_k), d_v(h_v);
        const kv::Format fmt = kv::Format::seal42;
        const std::size_t k_stride =
            attn::gqa_k_bytes(fmt, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim);
        const std::size_t v_stride =
            attn::gqa_v_bytes(fmt, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim);
        const std::size_t aux_stride =
            attn::gqa_aux_bytes(fmt, attn::k_kv_page_tokens, shape.kv_heads, shape.head_dim);
        const std::size_t sink_b = attn::gqa_seal_sink_bytes(shape.kv_heads, shape.head_dim);
        const std::size_t win_b = attn::gqa_seal_win_bytes(shape.kv_heads, shape.head_dim);

        DeviceArray<uint8_t> d_kc(static_cast<std::size_t>(pages) * k_stride);
        DeviceArray<uint8_t> d_vc(static_cast<std::size_t>(pages) * v_stride);
        DeviceArray<uint8_t> d_ac(static_cast<std::size_t>(pages) * aux_stride);
        DeviceArray<uint8_t> d_ks(4u * sink_b), d_vs(4u * sink_b);
        DeviceArray<uint8_t> d_kw(4u * win_b), d_vw(4u * win_b);
        std::vector<int32_t> bt1(static_cast<std::size_t>(max_pages), -1);
        for (int p = 0; p < pages; ++p) bt1[static_cast<std::size_t>(p)] = p;
        DeviceArray<int32_t> d_bt1(bt1);

        attn::GqaPackKvPaged pk{};
        pk.format = fmt;
        pk.k = d_k.get();
        pk.v = d_v.get();
        pk.tokens = k_seal_len;
        pk.pos0 = 0;
        pk.block_table = d_bt1.get();
        pk.max_pages = max_pages;
        pk.k_cache = d_kc.get();
        pk.v_cache = d_vc.get();
        pk.aux_cache = d_ac.get();
        pk.k_sink = d_ks.get();
        pk.v_sink = d_vs.get();
        pk.k_win = d_kw.get();
        pk.v_win = d_vw.get();
        pk.k_page_stride_bytes = static_cast<int64_t>(k_stride);
        pk.v_page_stride_bytes = static_cast<int64_t>(v_stride);
        pk.aux_page_stride_bytes = static_cast<int64_t>(aux_stride);
        pk.shape = shape;
        attn::gqa_pack_kv_paged(pk, gpu.stream.get());
        for (int s = 1; s < 4; ++s) {
            CUDA_CHECK(cudaMemcpyAsync(d_ks.get() + static_cast<std::size_t>(s) * sink_b,
                                       d_ks.get(), sink_b, cudaMemcpyDeviceToDevice,
                                       gpu.stream.get()));
            CUDA_CHECK(cudaMemcpyAsync(d_vs.get() + static_cast<std::size_t>(s) * sink_b,
                                       d_vs.get(), sink_b, cudaMemcpyDeviceToDevice,
                                       gpu.stream.get()));
            CUDA_CHECK(cudaMemcpyAsync(d_kw.get() + static_cast<std::size_t>(s) * win_b,
                                       d_kw.get(), win_b, cudaMemcpyDeviceToDevice,
                                       gpu.stream.get()));
            CUDA_CHECK(cudaMemcpyAsync(d_vw.get() + static_cast<std::size_t>(s) * win_b,
                                       d_vw.get(), win_b, cudaMemcpyDeviceToDevice,
                                       gpu.stream.get()));
        }
        gpu.sync();

        const std::size_t sb =
            std::max<std::size_t>(attn::gqa_decode_scratch_bytes(8, shape), 4096u);
        const std::size_t psb =
            std::max<std::size_t>(attn::gqa_decode_paged_scratch_bytes(32, shape), 4096u);
        DeviceArray<uint8_t> d_sc(sb), d_psc(psb);

        for (int pos0 : {365, 1005}) {
            DeviceArray<int64_t> d_pos(std::vector<int64_t>{pos0});
            std::vector<__nv_bfloat16> ref_solo_m1;
            for (int m : {1, 4, 8}) {
                std::vector<__nv_bfloat16> qh(static_cast<std::size_t>(m) * row_elems);
                for (int r = 0; r < m; ++r) {
                    const auto* src =
                        (r == 0) ? h_q_probe.data()
                                 : (h_q_noise.data() + static_cast<std::size_t>(r) * row_elems);
                    std::memcpy(qh.data() + static_cast<std::size_t>(r) * row_elems, src,
                                row_bytes);
                }
                DeviceArray<__nv_bfloat16> dq(qh), dout(static_cast<std::size_t>(m) * row_elems);
                attn::GqaDecode gd{};
                gd.q = dq.get();
                gd.m = m;
                gd.format = fmt;
                gd.k_cache = d_kc.get();
                gd.v_cache = d_vc.get();
                gd.aux_cache = d_ac.get();
                gd.k_sink = d_ks.get();
                gd.v_sink = d_vs.get();
                gd.k_win = d_kw.get();
                gd.v_win = d_vw.get();
                gd.pos_dev = d_pos.get();
                gd.max_ctx_tokens = k_seal_len;
                gd.block_table = d_bt1.get();
                gd.max_pages = max_pages;
                gd.scale = scale;
                gd.scratch = d_sc.get();
                gd.scratch_bytes = sb;
                gd.out = dout.get();
                gd.shape = shape;
                gd.sms = gpu.facts.sms;
                (void)attn::gqa_decode(gd, gpu.stream.get());
                gpu.sync();
                const auto ho = dout.download();
                if (m == 1) {
                    ref_solo_m1.assign(ho.data(), ho.data() + row_elems);
                } else {
                    SEPPIA_TEST_EQ(std::memcmp(ref_solo_m1.data(), ho.data(), row_bytes), 0);
                }
            }

            std::vector<__nv_bfloat16> ref_paged_m1;
            for (int batch_c : {1, 4}) {
                for (int slot_m : {1, 4, 8}) {
                    const int max_rows = batch_c * slot_m;
                    std::vector<int32_t> bt(static_cast<std::size_t>(batch_c * max_pages), -1);
                    std::vector<kernels::SlotInput> sl(static_cast<std::size_t>(batch_c));
                    std::vector<__nv_bfloat16> qb(static_cast<std::size_t>(max_rows) * row_elems);
                    for (int s = 0; s < batch_c; ++s) {
                        for (int p = 0; p < pages; ++p) {
                            bt[static_cast<std::size_t>(s * max_pages + p)] = p;
                        }
                        sl[static_cast<std::size_t>(s)].slot_id = s;
                        sl[static_cast<std::size_t>(s)].seq_tokens = pos0;
                        sl[static_cast<std::size_t>(s)].offset_rows = s * slot_m;
                        sl[static_cast<std::size_t>(s)].draft_tokens = slot_m - 1;
                        sl[static_cast<std::size_t>(s)].new_logical_page = -1;
                        sl[static_cast<std::size_t>(s)].new_page_id = -1;
                        for (int r = 0; r < slot_m; ++r) {
                            const auto* src =
                                (r == 0) ? h_q_probe.data()
                                         : (h_q_noise.data() + static_cast<std::size_t>(r) * row_elems);
                            std::memcpy(
                                qb.data() + static_cast<std::size_t>(s * slot_m + r) * row_elems,
                                src, row_bytes);
                        }
                    }
                    DeviceArray<int32_t> d_bt(bt);
                    DeviceArray<kernels::SlotInput> d_sl(sl);
                    DeviceArray<__nv_bfloat16> d_q(qb),
                        d_out(static_cast<std::size_t>(max_rows) * row_elems);
                    attn::GqaDecodePaged gp{};
                    gp.q = d_q.get();
                    gp.format = fmt;
                    gp.k_cache = d_kc.get();
                    gp.v_cache = d_vc.get();
                    gp.aux_cache = d_ac.get();
                    gp.k_sink_base = d_ks.get();
                    gp.v_sink_base = d_vs.get();
                    gp.k_win_base = d_kw.get();
                    gp.v_win_base = d_vw.get();
                    gp.sink_slot_stride_bytes = static_cast<int64_t>(sink_b);
                    gp.win_slot_stride_bytes = static_cast<int64_t>(win_b);
                    gp.k_page_stride_bytes = static_cast<int64_t>(k_stride);
                    gp.v_page_stride_bytes = static_cast<int64_t>(v_stride);
                    gp.aux_page_stride_bytes = static_cast<int64_t>(aux_stride);
                    gp.block_tables = d_bt.get();
                    gp.max_pages_per_slot = max_pages;
                    gp.slots_dev = d_sl.get();
                    gp.bucket_slots = batch_c;
                    gp.max_rows = max_rows;
                    gp.max_slot_m = slot_m;
                    gp.scale = scale;
                    gp.scratch = d_psc.get();
                    gp.scratch_bytes = psb;
                    gp.out = d_out.get();
                    gp.shape = shape;
                    gp.sms = gpu.facts.sms;
                    (void)attn::gqa_decode_paged(gp, gpu.stream.get());
                    gpu.sync();
                    const auto ho = d_out.download();
                    if (batch_c == 1 && slot_m == 1) {
                        ref_paged_m1.assign(ho.data(), ho.data() + row_elems);
                        SEPPIA_TEST_EQ(std::memcmp(ref_solo_m1.data(), ref_paged_m1.data(), row_bytes),
                                       0);
                    } else {
                        SEPPIA_TEST_EQ(std::memcmp(ref_paged_m1.data(), ho.data(), row_bytes), 0);
                    }
                }
            }
        }
    }
    std::printf("PASS long_ctx_and_seal42_spec_batch_invariance (ctx=1024,2560 mb=1v4 M=1v4v8 0-bit)\n");
}

void test_row_major_q5k_q6k_q8_0_bit_batch_invariance(const GpuContext& gpu, Rng& rng) {
    struct RowMajorCase {
        const char* name;
        weights::DenseFormat fmt;
        int rows;
        int cols;
        bool split_q8;
    };
    const std::array<RowMajorCase, 7> cases{{
        {"q5_k_512x2048", weights::DenseFormat::q5_k, 512, 2048, false},
        {"q5_k_2048x2048", weights::DenseFormat::q5_k, 2048, 2048, false},
        {"q6_k_512x2048", weights::DenseFormat::q6_k, 512, 2048, false},
        {"q6_k_2048x2048", weights::DenseFormat::q6_k, 2048, 2048, false},
        {"q8_0_split_smallk_512x1024", weights::DenseFormat::q8_0, 512, 1024, true},
        {"q8_0_split_2048x2048", weights::DenseFormat::q8_0, 2048, 2048, true},
        {"q8_0_raw_512x2048", weights::DenseFormat::q8_0, 512, 2048, false},
    }};
    cuda::Arena scratch(std::size_t{64} << 20);
    for (const RowMajorCase& tc : cases) {
        DenseFixture fx;
        DeviceArray<uint16_t> d_q8_scales;
        if (tc.split_q8) {
            fx.name = tc.name;
            const std::size_t n_elems = static_cast<std::size_t>(tc.rows) * tc.cols;
            const std::size_t n_blocks = n_elems / 32u;
            std::vector<uint8_t> qs(n_elems);
            std::vector<uint16_t> ds(n_blocks);
            for (std::size_t b = 0; b < n_blocks; ++b) {
                const float sc = static_cast<float>(0.01 + 0.02 * std::fabs(rng.normal()));
                const __half h = __float2half_rn(sc);
                std::memcpy(&ds[b], &h, sizeof(uint16_t));
                for (int j = 0; j < 32; ++j) {
                    const int v = std::clamp(static_cast<int>(std::lround(40.0 * rng.normal())),
                                             -127, 127);
                    qs[b * 32u + static_cast<std::size_t>(j)] = static_cast<uint8_t>(v);
                }
            }
            fx.d_data = DeviceArray<uint8_t>(qs);
            d_q8_scales = DeviceArray<uint16_t>(ds);
            fx.w.data = fx.d_data.get();
            fx.w.scales = d_q8_scales.get();
            fx.w.rows = tc.rows;
            fx.w.cols = tc.cols;
            fx.w.format = weights::DenseFormat::q8_0;
            fx.w.layout = weights::DenseLayout::row_major;
        } else {
            fx = make_gguf_fixture(rng, tc.name, tc.fmt, tc.rows, tc.cols);
        }

        const auto px = rand_bf16(rng, static_cast<std::size_t>(tc.cols), 0.5);
        const auto nx = rand_bf16(rng, static_cast<std::size_t>(8 * tc.cols), 0.5);
        const std::size_t row_bytes = static_cast<std::size_t>(tc.rows) * sizeof(__nv_bfloat16);
        std::vector<__nv_bfloat16> ref_m1;
        for (int m : {1, 2, 4, 8}) {
            std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(m * tc.cols));
            for (int r = 0; r < m; ++r) {
                const auto* src = (r == 0 || r == m - 1)
                                      ? px.data()
                                      : (nx.data() + static_cast<std::size_t>(r * tc.cols));
                std::memcpy(xh.data() + static_cast<std::size_t>(r * tc.cols), src,
                            static_cast<std::size_t>(tc.cols) * sizeof(__nv_bfloat16));
            }
            DeviceArray<__nv_bfloat16> dx(xh), dy(static_cast<std::size_t>(m * tc.rows));
            dy.poison_nan(gpu.stream.get());
            nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
            nn::Linear lin{fx.w, nullptr, &gpu.facts, &gpu.paths};
            lin.forward(c, {dx.get(), m, tc.cols}, {dy.get(), m, tc.rows});
            gpu.sync();
            const auto hy = dy.download();
            for (const auto& v : hy) SEPPIA_TEST_CHECK(std::isfinite(to_f64(v)));
            if (m == 1) {
                ref_m1.assign(hy.begin(), hy.begin() + tc.rows);
            } else {
                SEPPIA_TEST_EQ(std::memcmp(ref_m1.data(), hy.data(), row_bytes), 0);
                SEPPIA_TEST_EQ(std::memcmp(ref_m1.data(), hy.data() + (m - 1) * tc.rows, row_bytes),
                               0);
            }
        }
        std::printf("PASS row_major_batch_invariance[%s] (M=1,2,4,8 0-bit)\n", tc.name);
    }
}

void test_qsa_score_and_select_batch_invariance(const GpuContext& gpu, Rng& rng) {
    constexpr int k_q_heads = 4;
    constexpr int k_head_dim = attn::k_qsa_head_dim;
    constexpr int k_ratio = 16;
    constexpr int k_budget = 2048;
    constexpr int k_top_blocks = k_budget / k_ratio;
    constexpr int k_max_pages = 256;
    constexpr int k_bpp = attn::k_kv_page_tokens / k_ratio;
    constexpr int k_max_blocks = k_max_pages * k_bpp;
    constexpr int k_pos0 = 3915;

    std::vector<int32_t> h_bt(k_max_pages);
    for (int p = 0; p < k_max_pages; ++p) h_bt[static_cast<std::size_t>(p)] = k_max_pages - 1 - p;
    DeviceArray<int32_t> d_bt(h_bt);

    std::vector<uint8_t> h_pool(static_cast<std::size_t>(k_max_blocks) * k_head_dim);
    for (int b = 0; b < k_max_blocks; ++b) {
        for (int c = 0; c < k_head_dim; ++c) {
            h_pool[static_cast<std::size_t>(b) * k_head_dim + c] =
                f32_to_e4m3(static_cast<float>(0.5 * rng.normal()));
        }
    }
    DeviceArray<uint8_t> d_pool(h_pool);

    const std::size_t q_row_elems = static_cast<std::size_t>(k_q_heads) * k_head_dim;
    const auto probe_q = rand_bf16(rng, q_row_elems, 0.5);
    const auto noise_q = rand_bf16(rng, 64u * q_row_elems, 0.5);
    std::vector<uint16_t> probe_u16(q_row_elems);
    std::vector<uint16_t> noise_u16(64u * q_row_elems);
    std::memcpy(probe_u16.data(), probe_q.data(), q_row_elems * sizeof(uint16_t));
    std::memcpy(noise_u16.data(), noise_q.data(), 64u * q_row_elems * sizeof(uint16_t));

    std::vector<int32_t> ref_blocks;
    int32_t ref_count = 0;
    for (int m : {1, 4, 5, 6, 7, 8, 16, 64}) {
        std::vector<uint16_t> hq(static_cast<std::size_t>(m) * q_row_elems);
        for (int r = 0; r < m; ++r) {
            const uint16_t* src =
                (r == 0) ? probe_u16.data()
                         : (noise_u16.data() + static_cast<std::size_t>(r % 64) * q_row_elems);
            std::memcpy(hq.data() + static_cast<std::size_t>(r) * q_row_elems, src,
                        q_row_elems * sizeof(uint16_t));
        }
        DeviceArray<uint16_t> dq(hq);
        DeviceArray<int32_t> d_sel(static_cast<std::size_t>(m) * k_top_blocks);
        DeviceArray<int32_t> d_cnt(static_cast<std::size_t>(m));
        const std::size_t ws_bytes = attn::qsa_index_select_scratch_bytes(m, k_max_blocks);
        DeviceArray<uint8_t> d_ws(ws_bytes);

        kernels::TreeSpec tree{};
        tree.num_nodes = std::min(m, kernels::k_max_tree_nodes);
        for (int i = 0; i < tree.num_nodes; ++i) {
            tree.parent[i] = static_cast<int8_t>(i == 0 ? -1 : ((m == 5 && i == 2) ? 0 : (i - 1)));
            tree.depth[i] =
                static_cast<uint8_t>(i == 0 ? 0 : (tree.depth[tree.parent[i]] + 1));
        }
        DeviceArray<kernels::TreeSpec> d_tree(std::vector<kernels::TreeSpec>{tree});

        attn::QsaIndexSelect args{};
        args.q_idx = dq.get();
        args.k_pool_fp8 = d_pool.get();
        args.m = m;
        args.q_heads = k_q_heads;
        args.head_dim = k_head_dim;
        args.compress_ratio = k_ratio;
        args.budget_tokens = k_budget;
        args.pos0 = k_pos0;
        args.max_blocks = k_max_blocks;
        args.scratch = d_ws.get();
        args.scratch_bytes = ws_bytes;
        args.selected_blocks = d_sel.get();
        args.selected_counts = d_cnt.get();
        args.tree_mode = (m <= 8);
        args.sort_output = true;
        args.block_table = d_bt.get();
        args.max_pages = k_max_pages;
        args.tree_spec = (m <= 8) ? d_tree.get() : nullptr;

        attn::qsa_index_select(args, gpu.stream.get());
        gpu.sync();
        const auto h_sel = d_sel.download();
        const auto h_cnt = d_cnt.download();
        if (m == 1) {
            ref_count = h_cnt[0];
            SEPPIA_TEST_EQ(ref_count, k_top_blocks);
            ref_blocks.assign(h_sel.begin(), h_sel.begin() + k_top_blocks);
        } else {
            SEPPIA_TEST_EQ(h_cnt[0], ref_count);
            SEPPIA_TEST_EQ(
                std::memcmp(ref_blocks.data(), h_sel.data(),
                            static_cast<std::size_t>(k_top_blocks) * sizeof(int32_t)),
                0);
        }
    }

    std::vector<int32_t> h_bts(static_cast<std::size_t>(2 * k_max_pages));
    std::memcpy(h_bts.data(), h_bt.data(), static_cast<std::size_t>(k_max_pages) * sizeof(int32_t));
    std::memcpy(h_bts.data() + k_max_pages, h_bt.data(),
                static_cast<std::size_t>(k_max_pages) * sizeof(int32_t));
    DeviceArray<int32_t> d_bts(h_bts);

    for (int draft : {0, 4}) {
        const int max_rows = 2 * (1 + draft);
        std::vector<kernels::SlotInput> h_slots(2);
        h_slots[0].slot_id = 0;
        h_slots[0].seq_tokens = k_pos0;
        h_slots[0].offset_rows = 0;
        h_slots[0].draft_tokens = draft;
        h_slots[1].slot_id = 1;
        h_slots[1].seq_tokens = k_pos0;
        h_slots[1].offset_rows = 1 + draft;
        h_slots[1].draft_tokens = draft;
        DeviceArray<kernels::SlotInput> d_slots(h_slots);

        std::vector<uint16_t> hq(static_cast<std::size_t>(max_rows) * q_row_elems);
        for (int r = 0; r < max_rows; ++r) {
            const uint16_t* src =
                (r == 0) ? probe_u16.data()
                         : (noise_u16.data() + static_cast<std::size_t>(r % 64) * q_row_elems);
            std::memcpy(hq.data() + static_cast<std::size_t>(r) * q_row_elems, src,
                        q_row_elems * sizeof(uint16_t));
        }
        DeviceArray<uint16_t> dq(hq);
        DeviceArray<int32_t> d_sel(static_cast<std::size_t>(max_rows) * k_top_blocks);
        DeviceArray<int32_t> d_cnt(static_cast<std::size_t>(max_rows));
        const std::size_t ws_bytes =
            attn::qsa_index_select_slots_scratch_bytes(max_rows, k_max_blocks);
        DeviceArray<uint8_t> d_ws(ws_bytes);

        attn::QsaIndexSelectSlots sargs{};
        sargs.q_idx = dq.get();
        sargs.k_pool_fp8 = d_pool.get();
        sargs.block_tables = d_bts.get();
        sargs.max_pages_per_slot = k_max_pages;
        sargs.slots_dev = d_slots.get();
        sargs.bucket_slots = 2;
        sargs.max_rows = max_rows;
        sargs.q_heads = k_q_heads;
        sargs.head_dim = k_head_dim;
        sargs.compress_ratio = k_ratio;
        sargs.budget_tokens = k_budget;
        sargs.max_blocks = k_max_blocks;
        sargs.read_only_verify = true;
        sargs.scratch = d_ws.get();
        sargs.scratch_bytes = ws_bytes;
        sargs.selected_blocks = d_sel.get();
        sargs.selected_counts = d_cnt.get();
        sargs.sort_output = true;

        attn::qsa_index_select_slots(sargs, gpu.stream.get());
        gpu.sync();
        const auto h_sel = d_sel.download();
        const auto h_cnt = d_cnt.download();
        SEPPIA_TEST_EQ(h_cnt[0], ref_count);
        SEPPIA_TEST_EQ(std::memcmp(ref_blocks.data(), h_sel.data(),
                                   static_cast<std::size_t>(k_top_blocks) * sizeof(int32_t)),
                       0);
    }
    std::printf(
        "PASS qsa_score_and_select_batch_invariance (m=1,4,5,6,7,8,16,64 + slots draft=0,4 0-bit)\n");
}

void test_nvfp4_mx_mma_sms_and_m_invariance(const GpuContext& gpu, Rng& rng) {
    struct Shape {
        const char* name;
        int rows;
        int cols;
    };
    const std::array<Shape, 3> shapes{{
        {"qkvg_1024x1024", 1024, 1024},
        {"o_proj_2048x1024", 2048, 1024},
        {"mlp_4096x1024", 4096, 1024},
    }};
    cuda::Arena scratch(std::size_t{32} << 20);
    for (const Shape& sh : shapes) {
        const int sc_cols = sh.cols / 16;
        std::vector<uint8_t> codes(static_cast<std::size_t>(sh.rows) * (sh.cols / 2));
        std::vector<uint8_t> sc(static_cast<std::size_t>(sh.rows) * sc_cols);
        for (int r = 0; r < sh.rows; ++r) {
            for (int sb = 0; sb < sc_cols; ++sb) {
                sc[static_cast<std::size_t>(r) * sc_cols + sb] =
                    f32_to_e4m3(static_cast<float>(rng.uniform(0.25, 2.0))) & 0x7Fu;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t lo = static_cast<uint8_t>(rng.next() & 0xFu);
                    const uint8_t hi = static_cast<uint8_t>(rng.next() & 0xFu);
                    codes[static_cast<std::size_t>(r) * (sh.cols / 2) + sb * 8 + j] =
                        static_cast<uint8_t>(lo | (hi << 4));
                }
            }
        }
        DeviceArray<uint8_t> d_codes(codes);
        DeviceArray<uint8_t> d_sc(sc);
        weights::Dense w{};
        w.data = d_codes.get();
        w.scales = d_sc.get();
        w.rows = sh.rows;
        w.cols = sh.cols;
        w.format = weights::DenseFormat::nvfp4;
        w.layout = weights::DenseLayout::row_major;
        w.nvfp4_act_mode = weights::Nvfp4ActMode::a16_only;
        w.global_scale = 0.25f;

        const auto px = rand_bf16(rng, static_cast<std::size_t>(sh.cols), 0.5);
        const auto nx = rand_bf16(rng, static_cast<std::size_t>(32 * sh.cols), 0.5);
        std::vector<__nv_bfloat16> ref_m1;
        for (int sim_sms : {128, 170, 188}) {
            gpu::Facts f = gpu.facts;
            f.sms = sim_sms;
            for (int m : {1, 2, 3, 4, 8, 12, 16, 24, 32}) {
                std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(m) * sh.cols);
                for (int r = 0; r < m; ++r) {
                    const auto* src = (r == 0 || r == m - 1)
                                          ? px.data()
                                          : (nx.data() + static_cast<std::size_t>(r % 32) * sh.cols);
                    std::memcpy(xh.data() + static_cast<std::size_t>(r) * sh.cols, src,
                                static_cast<std::size_t>(sh.cols) * sizeof(__nv_bfloat16));
                }
                DeviceArray<__nv_bfloat16> dx(xh), dy(static_cast<std::size_t>(m) * sh.rows);
                dy.poison_nan(gpu.stream.get());
                nn::Ctx c =
                    nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), gpu.stream.get());
                nn::Linear lin{w, nullptr, &f, &gpu.paths};
                lin.forward(c, {dx.get(), m, sh.cols}, {dy.get(), m, sh.rows});
                gpu.sync();
                const auto hy = dy.download();
                for (const auto& v : hy) SEPPIA_TEST_CHECK(std::isfinite(to_f64(v)));
                if (sim_sms == 128 && m == 1) {
                    ref_m1.assign(hy.begin(), hy.begin() + sh.rows);
                } else {
                    const std::size_t row_bytes =
                        static_cast<std::size_t>(sh.rows) * sizeof(__nv_bfloat16);
                    SEPPIA_TEST_EQ(
                        std::memcmp(hy.data(), hy.data() + static_cast<std::size_t>(m - 1) * sh.rows,
                                    row_bytes),
                        0);
                    double worst = 0.0;
                    for (int i = 0; i < sh.rows; ++i) {
                        worst = std::max(worst,
                                         std::fabs(to_f64(hy[static_cast<std::size_t>(i)]) -
                                                   to_f64(ref_m1[static_cast<std::size_t>(i)])));
                    }
                    SEPPIA_TEST_CHECK(worst <= 0.125);
                }
            }
        }
        std::printf("PASS nvfp4_mx_mma_sms_and_m_invariance[%s] (sms=128,170,188 M=1..32)\n",
                    sh.name);
    }
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("batch_invariance", [] {
        GpuContext gpu;
        TestQ8Workspace q8_ws(gpu.stream.get());
        Rng rng(0xB47C41A1ULL);

        constexpr int k_rows = 512;
        constexpr int k_cols = 512;
        const auto bf16_fx = make_bf16_fixture(rng, k_rows, k_cols);
        const auto fp8_fx = make_fp8_fixture(rng, k_rows, k_cols);
        const auto q8_fx = make_gguf_fixture(rng, "q8_0", weights::DenseFormat::q8_0, k_rows, k_cols);
        const auto q4_fx = make_gguf_fixture(rng, "q4_0", weights::DenseFormat::q4_0, k_rows, k_cols);
        const auto iq4_fx =
            make_gguf_fixture(rng, "iq4_xs", weights::DenseFormat::iq4_xs, k_rows, k_cols);

        verify_dense_batch_invariance(gpu, rng, bf16_fx);
        verify_dense_batch_invariance(gpu, rng, fp8_fx);
        verify_dense_batch_invariance(gpu, rng, q8_fx);
        verify_dense_batch_invariance(gpu, rng, q4_fx);
        verify_dense_batch_invariance(gpu, rng, iq4_fx);

        test_rmsnorm_fp16_bf16_batch_invariance(gpu, rng);
        test_paged_gqa_decode_batch_invariance(gpu, rng);
        test_paged_gqa_decode_ragged_draft_equal_bucket_rows(gpu, rng);
        test_lora_and_steering_batch_and_graph_invariance(gpu, rng);
        test_s8tc_decode_and_prefill_invariance(gpu, rng);
        test_s8tc_fused_invariance(gpu, rng);
        test_gqa_solo_vs_paged_wide_invariance(gpu, rng);
        test_router_bf16_and_lm_head_invariance(gpu, rng);
        test_fp8_and_bf16_prefill_cross_m_invariance(gpu, rng);
        test_long_ctx_and_seal42_spec_batch_invariance(gpu, rng);
        test_row_major_q5k_q6k_q8_0_bit_batch_invariance(gpu, rng);
        test_qsa_score_and_select_batch_invariance(gpu, rng);
        test_nvfp4_mx_mma_sms_and_m_invariance(gpu, rng);
        gpu.sync();
    });
}
