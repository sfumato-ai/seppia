#include "l0_common.h"

#include "core/cuda/graph.h"
#include "core/host/safetensors.h"
#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "models/inkling2/arch.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <vector>

using namespace seppia;
using namespace seppia::kernels;
using namespace seppia::test::l0;

namespace {

constexpr int k_hidden = seppia::models::inkling2::k_hidden;
std::filesystem::path find_model_safetensors() {
    const char* env = std::getenv("SEPPIA_MODEL_PATH");
    if (env == nullptr || env[0] == '\0') return {};
    return std::filesystem::path(env) / "model-00001-of-00001.safetensors";
}

float median(std::vector<float>& samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

struct WeightBundle {
    DeviceArray<uint8_t> data;
    DeviceArray<float> scales;
    weights::Dense desc{};
};

WeightBundle make_weights(const DeviceArray<uint16_t>& w_bf16_dev, int rows,
                          weights::DenseFormat fmt, Stream stream) {
    WeightBundle b{};
    b.desc.rows = rows;
    b.desc.cols = k_hidden;
    b.desc.format = fmt;
    if (fmt == weights::DenseFormat::bf16) {
        b.data = DeviceArray<uint8_t>(static_cast<std::size_t>(rows) * k_hidden * sizeof(uint16_t));
        CUDA_CHECK(cudaMemcpyAsync(b.data.get(), w_bf16_dev.get(), b.data.bytes(),
                                   cudaMemcpyDeviceToDevice, stream));
    } else {
        b.data = DeviceArray<uint8_t>(static_cast<std::size_t>(rows) * k_hidden);
        b.scales = DeviceArray<float>(static_cast<std::size_t>(rows));
        if (fmt == weights::DenseFormat::int8) {
            dense::quantize_int8_rows(w_bf16_dev.get(), rows, k_hidden, b.data.get(),
                                      b.scales.get(), stream);
        } else {
            dense::quantize_fp8_rows(w_bf16_dev.get(), rows, k_hidden, b.data.get(), b.scales.get(),
                                     stream);
        }
        b.desc.scales = b.scales.get();
    }
    b.desc.data = b.data.get();
    cuda::sync_setup(stream);
    return b;
}

void run_synthetic_suite(const GpuContext& ctx) {
    Rng rng(20261202);
    const int rows = 4096;
    std::vector<float> w_host = randn(rng, static_cast<std::size_t>(rows) * k_hidden, 0.02);
    for (int r = 0; r < rows; ++r) {
        double nrm = 0.0;
        for (int c = 0; c < k_hidden; ++c) {
            const double v = w_host[static_cast<std::size_t>(r) * k_hidden + c];
            nrm += v * v;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(nrm));
        for (int c = 0; c < k_hidden; ++c) w_host[static_cast<std::size_t>(r) * k_hidden + c] *= inv;
    }
    for (int c = 0; c < k_hidden; ++c) {
        w_host[static_cast<std::size_t>(77) * k_hidden + c] =
            w_host[static_cast<std::size_t>(13) * k_hidden + c];
    }

    DeviceArray<uint16_t> w_bf16(to_bf16(w_host));
    const auto idx_bytes = head::pruned::index_bytes(rows, k_hidden);
    DeviceArray<uint8_t> idx_buf(idx_bytes.total_bytes);
    const head::pruned::Index idx =
        head::pruned::bind_index(idx_buf.get(), idx_buf.bytes(), rows, k_hidden);

    const std::size_t ws_bytes = head::pruned::workspace_bytes(8, rows);
    DeviceArray<uint8_t> ws_buf(ws_bytes);
    const head::pruned::Workspace ws{ws_buf.get(), ws_buf.bytes()};

    const auto hws_b = head::workspace_bytes(8);
    DeviceArray<uint8_t> hws_scratch(hws_b.scratch_bytes);
    DeviceArray<uint32_t> hws_cnt(hws_b.counter_bytes / sizeof(uint32_t));
    const head::Workspace hws{hws_scratch.get(), hws_scratch.bytes(), hws_cnt.get(),
                              hws_cnt.bytes()};

    DeviceArray<float> ref_logits(static_cast<std::size_t>(8) * rows);
    DeviceArray<int32_t> ref_out(8);
    DeviceArray<int32_t> got_out(8);
    DeviceArray<int32_t> got_topk_ids(static_cast<std::size_t>(8) * head::pruned::k_max_top_k);
    DeviceArray<float> got_topk_vals(static_cast<std::size_t>(8) * head::pruned::k_max_top_k);
    DeviceArray<head::pruned::Stats> stats_dev(1);

    for (weights::DenseFormat fmt :
         {weights::DenseFormat::int8, weights::DenseFormat::fp8, weights::DenseFormat::bf16}) {
        WeightBundle wb = make_weights(w_bf16, rows, fmt, ctx.stream.get());
        head::pruned::build(wb.desc, idx, ctx.stream.get());
        ctx.sync();

        for (int m : {1, 2, 3, 4, 5, 6, 7, 8}) {
            std::vector<float> x_host(static_cast<std::size_t>(m) * k_hidden, 0.0f);
            for (int r = 0; r < m; ++r) {
                if (r == 0 && m == 3) {
                    continue;
                }
                std::vector<float> v = randn(rng, k_hidden, 1.0);
                const int target = (r == 0) ? 77 : ((r * 317 + 19) % rows);
                const float boost = (r == 1 && m == 4) ? -5.0f : 18.0f;
                for (int c = 0; c < k_hidden; ++c) {
                    const float wv = w_host[static_cast<std::size_t>(target) * k_hidden + c];
                    x_host[static_cast<std::size_t>(r) * k_hidden + c] = v[c] + boost * wv;
                }
                if (r == 1 && m == 4) {
                    for (int c = 0; c < k_hidden; ++c) {
                        x_host[static_cast<std::size_t>(r) * k_hidden + c] *= 0.01f;
                    }
                }
            }

            DeviceArray<uint16_t> x_dev(to_bf16(x_host));
            dense::head(x_dev.get(), m, wb.desc, ref_logits.get(), ctx.facts, ctx.paths,
                        ctx.stream.get());
            head::argmax(ref_logits.get(), m, rows, rows, ref_out.get(), hws, ctx.stream.get());
            head::pruned::argmax(x_dev.get(), m, wb.desc, idx, got_out.get(), ws, ctx.stream.get(),
                                 stats_dev.get());
            ctx.sync();

            const auto r_vec = ref_out.download();
            const auto g_vec = got_out.download();
            for (int i = 0; i < m; ++i) {
                SEPPIA_TEST_EQ(g_vec[static_cast<std::size_t>(i)],
                               r_vec[static_cast<std::size_t>(i)]);
            }

            dense::gemv(x_dev.get(), m, k_hidden, wb.desc, ref_logits.get(), ctx.facts, ctx.paths,
                        ctx.stream.get());
            ctx.sync();
            const auto logits_host = ref_logits.download();
            for (int top_k : {1, 8, 16, 32}) {
                head::pruned::topk(x_dev.get(), m, top_k, wb.desc, idx, got_topk_ids.get(),
                                   got_topk_vals.get(), ws, ctx.stream.get(), stats_dev.get());
                ctx.sync();
                const auto tk_ids = got_topk_ids.download();
                const auto tk_vals = got_topk_vals.download();
                for (int row_i = 0; row_i < m; ++row_i) {
                    std::vector<std::pair<float, int32_t>> ref_row(static_cast<std::size_t>(rows));
                    const float* rptr =
                        logits_host.data() + static_cast<std::size_t>(row_i) * rows;
                    for (int v = 0; v < rows; ++v) {
                        const float rv = (rptr[v] == 0.0f) ? 0.0f : rptr[v];
                        ref_row[static_cast<std::size_t>(v)] = {rv, v};
                    }
                    auto cmp = [](const std::pair<float, int32_t>& a,
                                  const std::pair<float, int32_t>& b) {
                        if (a.first != b.first) return a.first > b.first;
                        return a.second < b.second;
                    };
                    std::partial_sort(ref_row.begin(), ref_row.begin() + top_k, ref_row.end(), cmp);
                    for (int k = 0; k < top_k; ++k) {
                        const std::size_t off =
                            static_cast<std::size_t>(row_i) * static_cast<std::size_t>(top_k) +
                            static_cast<std::size_t>(k);
                        SEPPIA_TEST_EQ(tk_ids[off], ref_row[static_cast<std::size_t>(k)].second);
                        const float rv_ref = ref_row[static_cast<std::size_t>(k)].first;
                        const float rv_got = tk_vals[off];
                        const float mag = std::max(std::fabs(rv_ref), std::fabs(rv_got));
                        const float ulp = (mag == 0.0f) ? 0.0f : std::ldexp(1.0f, std::ilogb(mag) - 7);
                        SEPPIA_TEST_CHECK(std::fabs(rv_got - rv_ref) <= ulp);
                    }
                }
            }
        }
    }
    std::printf("PASS synthetic exactness (argmax + topk k=1,8,16,32, int8/fp8/bf16, M=1..8, ties, zero-vec)\n");
}

void run_real_inkling_suite(const GpuContext& ctx) {
    const std::filesystem::path model_st = find_model_safetensors();
    if (model_st.empty() || !std::filesystem::exists(model_st)) {
        std::printf("SKIP real Inkling-2-Mini bench (SEPPIA_MODEL_PATH not set or missing safetensors)\n");
        return;
    }

    safetensors::File sf(model_st);
    const auto& t = sf.require("model.llm.unembed.weight");
    const int rows = seppia::models::inkling2::k_vocab_padded;
    const int copy_rows = seppia::models::inkling2::k_vocab_unpadded;
    SEPPIA_TEST_CHECK(t.shape.size() == 2 && t.shape[0] >= copy_rows && t.shape[1] == k_hidden);

    DeviceArray<uint16_t> w_bf16(static_cast<std::size_t>(rows) * k_hidden);
    CUDA_CHECK(cudaMemcpy(w_bf16.get(), t.data,
                          static_cast<std::size_t>(copy_rows) * k_hidden * sizeof(uint16_t),
                          cudaMemcpyHostToDevice));

    std::vector<uint16_t> h_all_bf16;
    const char* xf_env = std::getenv("SEPPIA_PRUNED_XF_PATH");
    const std::filesystem::path xf_path = (xf_env != nullptr && xf_env[0] != '\0') ? std::filesystem::path(xf_env) : std::filesystem::path{};
    if (!xf_path.empty() && std::filesystem::exists(xf_path)) {
        std::ifstream in(xf_path, std::ios::binary | std::ios::ate);
        const std::size_t bytes = static_cast<std::size_t>(in.tellg());
        in.seekg(0);
        h_all_bf16.resize(bytes / sizeof(uint16_t));
        in.read(reinterpret_cast<char*>(h_all_bf16.data()), static_cast<std::streamsize>(bytes));
    } else {
        Rng rng(9911);
        const int n_syn = 32;
        std::vector<float> h_f(static_cast<std::size_t>(n_syn) * k_hidden);
        const auto* w_raw = reinterpret_cast<const uint16_t*>(t.data);
        for (int n = 0; n < n_syn; ++n) {
            const int tok = (n * 5413 + 77) % rows;
            for (int c = 0; c < k_hidden; ++c) {
                const float wv = bf16_to_f32(w_raw[static_cast<std::size_t>(tok) * k_hidden + c]);
                h_f[static_cast<std::size_t>(n) * k_hidden + c] =
                    static_cast<float>(rng.normal() * 3.5) + 48.0f * wv;
            }
        }
        h_all_bf16 = to_bf16(h_f);
    }
    const int n_vecs = static_cast<int>(h_all_bf16.size() / k_hidden);
    SEPPIA_TEST_CHECK(n_vecs >= 8);

    const auto idx_bytes = head::pruned::index_bytes(rows, k_hidden);
    DeviceArray<uint8_t> idx_buf(idx_bytes.total_bytes);
    const head::pruned::Index idx =
        head::pruned::bind_index(idx_buf.get(), idx_buf.bytes(), rows, k_hidden);

    const std::size_t ws_bytes = head::pruned::workspace_bytes(8, rows);
    DeviceArray<uint8_t> ws_buf(ws_bytes);
    const head::pruned::Workspace ws{ws_buf.get(), ws_buf.bytes()};

    const auto hws_b = head::workspace_bytes(8);
    DeviceArray<uint8_t> hws_scratch(hws_b.scratch_bytes);
    DeviceArray<uint32_t> hws_cnt(hws_b.counter_bytes / sizeof(uint32_t));
    const head::Workspace hws{hws_scratch.get(), hws_scratch.bytes(), hws_cnt.get(),
                              hws_cnt.bytes()};

    DeviceArray<float> ref_logits(static_cast<std::size_t>(8) * rows);
    DeviceArray<int32_t> ref_out(8);
    DeviceArray<int32_t> got_out(8);
    DeviceArray<head::pruned::Stats> stats_dev(1);

    std::printf("Inkling-2-Mini real unembed: rows=%d cols=%d n_hidden=%d index=%.1f MiB ws=%.1f MiB\n",
                rows, k_hidden, n_vecs, static_cast<double>(idx_bytes.total_bytes) / (1024.0 * 1024.0),
                static_cast<double>(ws_bytes) / (1024.0 * 1024.0));

    for (weights::DenseFormat fmt : {weights::DenseFormat::int8, weights::DenseFormat::fp8, weights::DenseFormat::bf16}) {
        WeightBundle wb = make_weights(w_bf16, rows, fmt, ctx.stream.get());

        cuda::Event ev0 = cuda::Event::create(0);
        cuda::Event ev1 = cuda::Event::create(0);
        ev0.record(ctx.stream.get());
        head::pruned::build(wb.desc, idx, ctx.stream.get());
        ev1.record(ctx.stream.get());
        ctx.sync();
        float build_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&build_ms, ev0.get(), ev1.get()));

        int total_checked = 0;
        int mismatches = 0;
        double sum_s2 = 0.0;
        double sum_s3 = 0.0;
        double sum_s4 = 0.0;

        for (int n = 0; n < n_vecs; ++n) {
            DeviceArray<uint16_t> x_dev(
                std::span<const uint16_t>(h_all_bf16.data() + static_cast<std::size_t>(n) * k_hidden,
                                          k_hidden));
            dense::head(x_dev.get(), 1, wb.desc, ref_logits.get(), ctx.facts, ctx.paths,
                        ctx.stream.get());
            head::argmax(ref_logits.get(), 1, rows, rows, ref_out.get(), hws, ctx.stream.get());
            head::pruned::argmax(x_dev.get(), 1, wb.desc, idx, got_out.get(), ws, ctx.stream.get(),
                                 stats_dev.get());
            ctx.sync();

            const int32_t r_id = ref_out.download()[0];
            const int32_t g_id = got_out.download()[0];
            const auto st = stats_dev.download()[0];
            sum_s2 += static_cast<double>(st.surv2_rows) / static_cast<double>(rows);
            sum_s3 += static_cast<double>(st.surv3_rows) / static_cast<double>(rows);
            sum_s4 += static_cast<double>(st.surv4_rows) / static_cast<double>(rows);
            ++total_checked;
            if (r_id != g_id) {
                ++mismatches;
                std::printf("MISMATCH fmt=%.*s vec=%d ref=%d got=%d\n",
                            static_cast<int>(weights::name_of(fmt).size()),
                            weights::name_of(fmt).data(), n, r_id, g_id);
            }
        }
        SEPPIA_TEST_EQ(mismatches, 0);

        for (int m : {1, 2, 4, 8}) {
            const int groups = n_vecs / m;
            int g_mism = 0;
            for (int g = 0; g < groups; ++g) {
                DeviceArray<uint16_t> x_dev(std::span<const uint16_t>(
                    h_all_bf16.data() + static_cast<std::size_t>(g * m) * k_hidden,
                    static_cast<std::size_t>(m) * k_hidden));
                dense::head(x_dev.get(), m, wb.desc, ref_logits.get(), ctx.facts, ctx.paths,
                            ctx.stream.get());
                head::argmax(ref_logits.get(), m, rows, rows, ref_out.get(), hws, ctx.stream.get());
                head::pruned::argmax(x_dev.get(), m, wb.desc, idx, got_out.get(), ws,
                                     ctx.stream.get(), stats_dev.get());
                ctx.sync();
                const auto rv = ref_out.download();
                const auto gv = got_out.download();
                for (int i = 0; i < m; ++i) {
                    if (rv[static_cast<std::size_t>(i)] != gv[static_cast<std::size_t>(i)]) {
                        ++g_mism;
                    }
                }
            }
            SEPPIA_TEST_EQ(g_mism, 0);

            std::vector<float> base_samples;
            std::vector<float> pruned_samples;
            const int n_bench = std::min(groups, 24);
            const int reps = 5;
            for (int g = 0; g < n_bench; ++g) {
                DeviceArray<uint16_t> x_dev(std::span<const uint16_t>(
                    h_all_bf16.data() + static_cast<std::size_t>(g * m) * k_hidden,
                    static_cast<std::size_t>(m) * k_hidden));
                for (int w_it = 0; w_it < 2; ++w_it) {
                    dense::head(x_dev.get(), m, wb.desc, ref_logits.get(), ctx.facts, ctx.paths,
                                ctx.stream.get());
                    head::argmax(ref_logits.get(), m, rows, rows, ref_out.get(), hws,
                                 ctx.stream.get());
                    head::pruned::argmax(x_dev.get(), m, wb.desc, idx, got_out.get(), ws,
                                         ctx.stream.get());
                }
                ctx.sync();
                for (int it = 0; it < reps; ++it) {
                    ev0.record(ctx.stream.get());
                    dense::head(x_dev.get(), m, wb.desc, ref_logits.get(), ctx.facts, ctx.paths,
                                ctx.stream.get());
                    head::argmax(ref_logits.get(), m, rows, rows, ref_out.get(), hws,
                                 ctx.stream.get());
                    ev1.record(ctx.stream.get());
                    ctx.sync();
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0.get(), ev1.get()));
                    base_samples.push_back(ms * 1000.0f);

                    ev0.record(ctx.stream.get());
                    head::pruned::argmax(x_dev.get(), m, wb.desc, idx, got_out.get(), ws,
                                         ctx.stream.get());
                    ev1.record(ctx.stream.get());
                    ctx.sync();
                    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0.get(), ev1.get()));
                    pruned_samples.push_back(ms * 1000.0f);
                }
            }
            const float b_us = median(base_samples);
            const float p_us = median(pruned_samples);
            std::printf("  fmt=%-4.*s M=%d | mismatch=0/%d | base=%6.1f us | pruned=%6.1f us | speedup=%.2fx\n",
                        static_cast<int>(weights::name_of(fmt).size()),
                        weights::name_of(fmt).data(), m, groups * m, b_us, p_us, b_us / p_us);
        }

        if (fmt == weights::DenseFormat::int8) {
            DeviceArray<uint16_t> x_dev(
                std::span<const uint16_t>(h_all_bf16.data(), static_cast<std::size_t>(4) * k_hidden));
            cuda::Graph g;
            g.capture(ctx.stream.get(), [&] {
                head::pruned::argmax(x_dev.get(), 4, wb.desc, idx, got_out.get(), ws,
                                     ctx.stream.get());
            });
            g.instantiate(ctx.stream.get());
            g.launch(ctx.stream.get());
            dense::head(x_dev.get(), 4, wb.desc, ref_logits.get(), ctx.facts, ctx.paths,
                        ctx.stream.get());
            head::argmax(ref_logits.get(), 4, rows, rows, ref_out.get(), hws, ctx.stream.get());
            ctx.sync();
            SEPPIA_TEST_CHECK(got_out.download() == ref_out.download());

            constexpr int k_df_m = 7;
            constexpr int k_df_k = 16;
            if (n_vecs >= k_df_m) {
                DeviceArray<uint16_t> x7(
                    std::span<const uint16_t>(h_all_bf16.data(),
                                              static_cast<std::size_t>(k_df_m) * k_hidden));
                DeviceArray<int32_t> tk_ids_dev(static_cast<std::size_t>(k_df_m) * k_df_k);
                DeviceArray<float> tk_vals_dev(static_cast<std::size_t>(k_df_m) * k_df_k);
                cuda::Graph gk;
                gk.capture(ctx.stream.get(), [&] {
                    head::pruned::topk(x7.get(), k_df_m, k_df_k, wb.desc, idx, tk_ids_dev.get(),
                                       tk_vals_dev.get(), ws, ctx.stream.get(), stats_dev.get());
                });
                gk.instantiate(ctx.stream.get());
                gk.launch(ctx.stream.get());
                dense::gemv(x7.get(), k_df_m, k_hidden, wb.desc, ref_logits.get(), ctx.facts,
                            ctx.paths, ctx.stream.get());
                ctx.sync();
                const auto tk_ids = tk_ids_dev.download();
                const auto tk_vals = tk_vals_dev.download();
                const auto lhost = ref_logits.download();
                for (int row_i = 0; row_i < k_df_m; ++row_i) {
                    std::vector<std::pair<float, int32_t>> ref_row(static_cast<std::size_t>(rows));
                    const float* rptr = lhost.data() + static_cast<std::size_t>(row_i) * rows;
                    for (int v = 0; v < rows; ++v) {
                        const float rv = (rptr[v] == 0.0f) ? 0.0f : rptr[v];
                        ref_row[static_cast<std::size_t>(v)] = {rv, v};
                    }
                    auto cmp = [](const std::pair<float, int32_t>& a,
                                  const std::pair<float, int32_t>& b) {
                        if (a.first != b.first) return a.first > b.first;
                        return a.second < b.second;
                    };
                    std::partial_sort(ref_row.begin(), ref_row.begin() + k_df_k, ref_row.end(),
                                      cmp);
                    for (int k = 0; k < k_df_k; ++k) {
                        const std::size_t off =
                            static_cast<std::size_t>(row_i) * k_df_k + static_cast<std::size_t>(k);
                        SEPPIA_TEST_EQ(tk_ids[off], ref_row[static_cast<std::size_t>(k)].second);
                        const float rv_ref = ref_row[static_cast<std::size_t>(k)].first;
                        const float rv_got = tk_vals[off];
                        const float mag = std::max(std::fabs(rv_ref), std::fabs(rv_got));
                        const float ulp = (mag == 0.0f) ? 0.0f : std::ldexp(1.0f, std::ilogb(mag) - 7);
                        SEPPIA_TEST_CHECK(std::fabs(rv_got - rv_ref) <= ulp);
                    }
                }
                const auto tk_st = stats_dev.download()[0];
                std::vector<float> tk_base, tk_pruned;
                const int n_blocks = dense::gemv_topk_blocks(rows);
                DeviceArray<float> st_vals(static_cast<std::size_t>(k_df_m) * n_blocks * k_df_k);
                DeviceArray<int32_t> st_ids(static_cast<std::size_t>(k_df_m) * n_blocks * k_df_k);
                for (int w_it = 0; w_it < 2; ++w_it) {
                    dense::gemv_topk(x7.get(), k_df_m, k_hidden, wb.desc, rows, k_df_k,
                                     st_vals.get(), st_ids.get(), ctx.facts, ctx.paths,
                                     ctx.stream.get());
                    gk.launch(ctx.stream.get());
                }
                ctx.sync();
                for (int it = 0; it < 5; ++it) {
                    ev0.record(ctx.stream.get());
                    dense::gemv_topk(x7.get(), k_df_m, k_hidden, wb.desc, rows, k_df_k,
                                     st_vals.get(), st_ids.get(), ctx.facts, ctx.paths,
                                     ctx.stream.get());
                    ev1.record(ctx.stream.get());
                    ctx.sync();
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0.get(), ev1.get()));
                    tk_base.push_back(ms * 1000.0f);

                    ev0.record(ctx.stream.get());
                    gk.launch(ctx.stream.get());
                    ev1.record(ctx.stream.get());
                    ctx.sync();
                    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0.get(), ev1.get()));
                    tk_pruned.push_back(ms * 1000.0f);
                }
                const float tb = median(tk_base);
                const float tp = median(tk_pruned);
                std::printf("  topk int8 M=%d k=%d | mismatch=0/%d | gemv_topk=%6.1f us | pruned_topk=%6.1f us | speedup=%.2fx | surv4=%.2f%%\n",
                            k_df_m, k_df_k, k_df_m * k_df_k, tb, tp, tb / tp,
                            100.0 * static_cast<double>(tk_st.surv4_rows) / static_cast<double>(rows));
            }
        }

        std::printf("PASS real fmt=%.*s (build=%.1f ms): 0/%d mismatches | surv2=%.2f%% surv3=%.2f%% surv4=%.2f%% (pruned=%.2f%%)\n",
                    static_cast<int>(weights::name_of(fmt).size()), weights::name_of(fmt).data(),
                    build_ms, total_checked, 100.0 * sum_s2 / n_vecs, 100.0 * sum_s3 / n_vecs,
                    100.0 * sum_s4 / n_vecs, 100.0 * (1.0 - sum_s4 / n_vecs));
    }
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_pruned_unembed", [] {
        GpuContext ctx;
        run_synthetic_suite(ctx);
        run_real_inkling_suite(ctx);
    });
}
