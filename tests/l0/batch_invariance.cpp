#include "core/arena.h"
#include "core/convert.h"
#include "core/graph.h"
#include "core/memory.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/common/slot_input.h"
#include "kernels/dense/dense.h"
#include "l0_common.h"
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

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("batch_invariance", [] {
        GpuContext gpu;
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
        test_lora_and_steering_batch_and_graph_invariance(gpu, rng);
        gpu.sync();
    });
}
