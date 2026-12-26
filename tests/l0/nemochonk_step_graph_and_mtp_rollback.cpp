#include "core/arena.h"
#include "core/convert.h"
#include "core/gguf.h"
#include "core/graph.h"
#include "core/heap.h"
#include "gguf_writer.h"
#include "l0_common.h"
#include "l0_q8.h"
#include "models/nemochonk/internal.h"
#include "models/nemochonk/load.h"
#include "models/nemochonk/probe.h"
#include "nn/ctx.h"
#include "nn/head.h"
#include "nn/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace nc = seppia::models::nemochonk;

template <class T>
cuda::DeviceBuffer upload(const std::vector<T>& v) {
    cuda::DeviceBuffer buf(v.size() * sizeof(T));
    if (!v.empty()) CUDA_CHECK(cudaMemcpy(buf.data(), v.data(), buf.bytes(), cudaMemcpyHostToDevice));
    return buf;
}

void test_step_graph_key_and_io_fallback() {
    nc::StepGraphKey k1{};
    k1.bucket_rows = 1;
    k1.bucket_slots = 1;
    k1.head_kind = nc::StepHeadKind::dense_logits;
    k1.step_kind = nc::StepKind::linear_decode;
    k1.flags = static_cast<uint16_t>(nc::k_step_paged_kv);

    nc::StepGraphKey k2 = k1;
    SEPPIA_TEST_CHECK(k1 == k2);
    k2.flags |= static_cast<uint16_t>(nc::k_step_sparse_dsa);
    SEPPIA_TEST_CHECK(!(k1 == k2));
    k2 = k1;
    k2.step_kind = nc::StepKind::mtp_propose;
    k2.mtp_steps = 3;
    SEPPIA_TEST_CHECK(!(k1 == k2));

    nc::StepGraphKey k_q4 = k2;
    k_q4.flags |= static_cast<uint16_t>(nc::k_step_mtp_q4_head);
    SEPPIA_TEST_CHECK(!(k2 == k_q4));

    for (const uint16_t flag : {static_cast<uint16_t>(nc::k_step_tree_verify),
                                static_cast<uint16_t>(nc::k_step_record_taps),
                                static_cast<uint16_t>(nc::k_step_mtp_shortlist_narrow),
                                static_cast<uint16_t>(nc::k_step_mtp_shortlist_128k)}) {
        nc::StepGraphKey kf = k2;
        kf.flags |= flag;
        SEPPIA_TEST_CHECK(!(k2 == kf));
    }

    nc::StepGraphKey k_keys{};
    k_keys.bucket_rows = 2;
    k_keys.bucket_slots = 1;
    k_keys.head_kind = nc::StepHeadKind::none;
    k_keys.step_kind = nc::StepKind::mtp_propose;
    k_keys.mtp_steps = 0;
    SEPPIA_TEST_CHECK(!(k_keys == k_q4));
    nc::StepGraphKey k_keys_last = k_keys;
    k_keys_last.mtp_steps = 1;
    SEPPIA_TEST_CHECK(!(k_keys == k_keys_last));

    SEPPIA_TEST_EQ(nc::pick_step_row_bucket(1), 1);
    SEPPIA_TEST_EQ(nc::pick_step_row_bucket(3), 4);
    SEPPIA_TEST_EQ(nc::pick_step_row_bucket(8), 8);
    SEPPIA_TEST_EQ(nc::pick_step_row_bucket(12), 16);
    SEPPIA_TEST_EQ(nc::pick_step_row_bucket(20), 20);
    SEPPIA_TEST_EQ(nc::pick_step_row_bucket(24), 24);
    SEPPIA_TEST_EQ(nc::pick_step_row_bucket(32), 32);
    SEPPIA_TEST_EQ(nc::pick_step_row_bucket(48), 48);
    SEPPIA_TEST_EQ(nc::pick_step_row_bucket(50), 64);

    nc::StepIoBuffer buf;
    buf.allocate(false);
    SEPPIA_TEST_CHECK(buf.in_host() != nullptr && buf.out_host() != nullptr);
    buf.in_host()->tokens[0] = 42;
    SEPPIA_TEST_EQ(buf.in_host()->tokens[0], 42);

    nc::StepIoBuffer fb;
    fb.allocate(true);
    SEPPIA_TEST_CHECK(!fb.is_mapped);
    SEPPIA_TEST_CHECK(fb.in_host() != nullptr && fb.out_host() != nullptr);
    SEPPIA_TEST_CHECK(fb.in_mapped_dev() == nullptr);
    fb.in_host()->pos[0] = 123;
    SEPPIA_TEST_EQ(fb.in_host()->pos[0], 123);
}

void test_stacked_proj_group_equivalence(bool fast_mode, const GpuContext& gpu) {
    Rng rng(404);
    const gpu::Facts& facts = gpu.facts;
    const gpu::Paths& paths = gpu.paths;
    const Stream stream = gpu.stream.get();
    const int cols = 256;
    const std::array<int, 4> slice_rows{64, 128, 64, 32};
    std::vector<std::vector<uint16_t>> host_w(slice_rows.size());
    std::vector<cuda::DeviceBuffer> dev_w;
    std::vector<std::pair<weights::Dense, bool>> items;
    std::vector<std::vector<uint8_t>> dummy_scales(slice_rows.size());

    for (std::size_t i = 0; i < slice_rows.size(); ++i) {
        host_w[i].resize(static_cast<std::size_t>(slice_rows[i]) * cols);
        for (uint16_t& v : host_w[i]) v = seppia::f32_to_bf16(static_cast<float>(0.1 * rng.normal()));
        dev_w.push_back(upload(host_w[i]));
        weights::Dense d{dev_w.back().data(), nullptr, nullptr, nullptr, slice_rows[i], cols, 0,
                         weights::DenseFormat::bf16};
        items.emplace_back(d, i == 2);
    }

    cuda::Heap heap = cuda::Heap::make_fallback();
    const nc::StackedProjGroup grp =
        nc::build_stacked_proj_group(heap, items, dummy_scales, stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    SEPPIA_TEST_EQ(grp.runs.size(), std::size_t{3});

    const std::vector<int> row_counts = fast_mode ? std::vector<int>{1, 4} : std::vector<int>{1, 4, 16};
    for (int rows : row_counts) {
        std::vector<uint16_t> host_x(static_cast<std::size_t>(rows) * cols);
        for (uint16_t& v : host_x) v = seppia::f32_to_bf16(static_cast<float>(0.5 * rng.normal()));
        auto d_x = upload(host_x);
        nn::Tensor<const __nv_bfloat16> tx{static_cast<const __nv_bfloat16*>(d_x.data()), rows,
                                           cols};

        std::array<__nv_bfloat16*, 4> outs{};
        nn::Ctx meas = nn::Ctx::measure();
        grp.forward(meas, tx, facts, paths, outs, 2);
        cuda::Arena arena(std::max<std::size_t>(meas.total_bytes(), 4096));
        nn::Ctx c = nn::Ctx::over(arena.data(), arena.capacity_bytes(), stream);
        grp.forward(c, tx, facts, paths, outs, 2);
        CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));

        for (std::size_t s = 0; s < slice_rows.size(); ++s) {
            const int sr = slice_rows[s];
            std::vector<uint16_t> got(static_cast<std::size_t>(rows) * sr);
            const int row_stride = (rows > 1 && s < 2) ? (slice_rows[0] + slice_rows[1]) : sr;
            if (row_stride == sr) {
                CUDA_CHECK(cudaMemcpy(got.data(), outs[s], got.size() * sizeof(uint16_t),
                                      cudaMemcpyDeviceToHost));
            } else {
                CUDA_CHECK(cudaMemcpy2D(got.data(), static_cast<std::size_t>(sr) * sizeof(uint16_t),
                                        outs[s],
                                        static_cast<std::size_t>(row_stride) * sizeof(uint16_t),
                                        static_cast<std::size_t>(sr) * sizeof(uint16_t),
                                        static_cast<std::size_t>(rows), cudaMemcpyDeviceToHost));
            }

            for (int r = 0; r < rows; ++r) {
                for (int o = 0; o < sr; ++o) {
                    double acc = 0.0;
                    for (int k = 0; k < cols; ++k) {
                        acc += static_cast<double>(
                                   seppia::bf16_to_f32(host_x[static_cast<std::size_t>(r) * cols + k])) *
                               static_cast<double>(
                                   seppia::bf16_to_f32(host_w[s][static_cast<std::size_t>(o) * cols + k]));
                    }
                    SEPPIA_TEST_NEAR(seppia::bf16_to_f32(got[static_cast<std::size_t>(r) * sr + o]),
                                     static_cast<float>(acc), 5e-2f);
                }
            }
        }
    }
}

void test_stacked_proj_group_q8_0_equivalence(const GpuContext& gpu) {
    Rng rng(505);
    const gpu::Facts& facts = gpu.facts;
    const gpu::Paths& paths = gpu.paths;
    const Stream stream = gpu.stream.get();
    TestQ8Workspace q8_ws(stream);
    const int cols = 256;
    const int n_blks = cols / 32;
    const std::array<int, 3> slice_rows{32, 64, 16};
    std::vector<cuda::DeviceBuffer> dev_qs;
    std::vector<cuda::DeviceBuffer> dev_ds;
    std::vector<std::pair<weights::Dense, bool>> items;
    std::vector<std::vector<uint8_t>> dummy_scales(slice_rows.size());

    for (std::size_t i = 0; i < slice_rows.size(); ++i) {
        std::vector<int8_t> hq(static_cast<std::size_t>(slice_rows[i]) * cols);
        std::vector<uint16_t> hd(static_cast<std::size_t>(slice_rows[i]) * n_blks);
        for (int8_t& v : hq) v = static_cast<int8_t>(std::clamp(static_cast<int>(rng.normal() * 40.0), -127, 127));
        for (uint16_t& s : hd) s = seppia::f32_to_f16(0.01f * (1.0f + std::fabs(static_cast<float>(rng.normal()))));
        dev_qs.push_back(upload(hq));
        dev_ds.push_back(upload(hd));
        weights::Dense d{dev_qs.back().data(), dev_ds.back().data(), nullptr, nullptr,
                         slice_rows[i], cols, 0, weights::DenseFormat::q8_0};
        items.emplace_back(d, false);
    }

    cuda::Heap heap = cuda::Heap::make_fallback();
    const nc::StackedProjGroup grp =
        nc::build_stacked_proj_group(heap, items, dummy_scales, stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    SEPPIA_TEST_EQ(grp.runs.size(), std::size_t{1});
    SEPPIA_TEST_EQ(grp.runs[0].rows, 112);

    std::vector<uint16_t> host_x(static_cast<std::size_t>(cols));
    for (uint16_t& v : host_x) v = seppia::f32_to_bf16(static_cast<float>(0.5 * rng.normal()));
    auto d_x = upload(host_x);
    nn::Tensor<const __nv_bfloat16> tx{static_cast<const __nv_bfloat16*>(d_x.data()), 1, cols};

    std::array<__nv_bfloat16*, 3> outs{};
    nn::Ctx meas = nn::Ctx::measure();
    grp.forward(meas, tx, facts, paths, outs, 0);
    cuda::Arena arena(std::max<std::size_t>(meas.total_bytes(), 4096));
    nn::Ctx c = nn::Ctx::over(arena.data(), arena.capacity_bytes(), stream);
    grp.forward(c, tx, facts, paths, outs, 0);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));

    for (std::size_t i = 0; i < slice_rows.size(); ++i) {
        const int sr = slice_rows[i];
        cuda::DeviceBuffer ref_dev(static_cast<std::size_t>(sr) * sizeof(uint16_t));
        nn::Linear lin{items[i].first, nullptr, &facts, &paths};
        nn::Ctx mc = nn::Ctx::measure();
        lin.forward(mc, tx, nn::Tensor<__nv_bfloat16>{static_cast<__nv_bfloat16*>(ref_dev.data()), 1, sr});
        cuda::Arena ra(std::max<std::size_t>(mc.total_bytes(), 4096));
        nn::Ctx rc = nn::Ctx::over(ra.data(), ra.capacity_bytes(), stream);
        lin.forward(rc, tx, nn::Tensor<__nv_bfloat16>{static_cast<__nv_bfloat16*>(ref_dev.data()), 1, sr});
        CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));

        std::vector<uint16_t> got(static_cast<std::size_t>(sr));
        std::vector<uint16_t> ref(static_cast<std::size_t>(sr));
        CUDA_CHECK(cudaMemcpy(got.data(), outs[i], got.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ref.data(), ref_dev.data(), ref.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        for (int r = 0; r < sr; ++r) {
            SEPPIA_TEST_EQ(got[static_cast<std::size_t>(r)], ref[static_cast<std::size_t>(r)]);
        }
    }
}

void test_mtp_q4_s8tc_draft_head_graph_parity(const GpuContext& gpu) {
    const gpu::Facts& facts = gpu.facts;
    if (facts.cc_major < 8) return;
    Rng rng(606);
    const gpu::Paths& paths = gpu.paths;
    const Stream stream = gpu.stream.get();
    TestQ8Workspace q8_ws(stream);
    const int vocab = 512;
    const int cols = 256;

    std::vector<uint16_t> host_w(static_cast<std::size_t>(vocab) * cols);
    for (uint16_t& v : host_w) v = seppia::f32_to_bf16(static_cast<float>(0.25 * rng.normal()));
    const int peak_row = 137;
    std::vector<uint16_t> host_x(static_cast<std::size_t>(cols));
    for (int k = 0; k < cols; ++k) {
        const float xv = static_cast<float>(0.5 * rng.normal());
        host_x[static_cast<std::size_t>(k)] = seppia::f32_to_bf16(xv);
        host_w[static_cast<std::size_t>(peak_row) * cols + k] = seppia::f32_to_bf16(xv * 2.0f);
    }

    auto d_w = upload(host_w);
    auto d_x = upload(host_x);
    weights::Dense bf16_head{};
    bf16_head.data = d_w.data();
    bf16_head.rows = vocab;
    bf16_head.cols = cols;
    bf16_head.format = weights::DenseFormat::bf16;
    bf16_head.layout = weights::DenseLayout::row_major;

    const std::size_t q4_raw_bytes =
        static_cast<std::size_t>(vocab) * static_cast<std::size_t>(cols / 32) * 18u;
    const std::size_t s8tc_bytes =
        kernels::dense::s8tc_matrix_bytes(weights::DenseFormat::q4_0, vocab, cols);
    SEPPIA_TEST_CHECK(s8tc_bytes > 0);

    cuda::Arena q4_raw(q4_raw_bytes);
    cuda::Arena q4_s8tc(s8tc_bytes);
    kernels::dense::pack_dense_to_q4_0(bf16_head, q4_raw.data(), stream);
    kernels::dense::repack_to_s8tc(q4_raw.data(), weights::DenseFormat::q4_0, vocab, cols,
                                   q4_s8tc.data(), stream);
    kernels::dense::q8_1_prewarm_scratch(stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));

    weights::Dense q4_head{};
    q4_head.data = q4_s8tc.data();
    q4_head.rows = vocab;
    q4_head.cols = cols;
    q4_head.format = weights::DenseFormat::q4_0;
    q4_head.layout = weights::DenseLayout::s8tc_16x32;

    cuda::DeviceBuffer d_ref_logits(static_cast<std::size_t>(vocab) * sizeof(float));
    cuda::DeviceBuffer d_q4_logits(static_cast<std::size_t>(vocab) * sizeof(float));
    nn::Tensor<const __nv_bfloat16> tx{static_cast<const __nv_bfloat16*>(d_x.data()), 1, cols};
    nn::Tensor<float> ref_out{static_cast<float*>(d_ref_logits.data()), 1, vocab};
    nn::Tensor<float> q4_out{static_cast<float*>(d_q4_logits.data()), 1, vocab};

    nn::LmHead ref_lm{bf16_head, &facts, &paths};
    nn::LmHead q4_lm{q4_head, &facts, &paths};
    nn::Ctx m_ref = nn::Ctx::measure();
    ref_lm.forward(m_ref, tx, ref_out);
    nn::Ctx m_q4 = nn::Ctx::measure();
    q4_lm.forward(m_q4, tx, q4_out);
    cuda::Arena ws(std::max(std::max(m_ref.total_bytes(), m_q4.total_bytes()), std::size_t{4096}));

    nn::Ctx rc = nn::Ctx::over(ws.data(), ws.capacity_bytes(), stream);
    ref_lm.forward(rc, tx, ref_out);

    cuda::Graph graph;
    graph.capture(stream, [&] {
        nn::Ctx gc = nn::Ctx::over(ws.data(), ws.capacity_bytes(), stream);
        q4_lm.forward(gc, tx, q4_out);
    });
    graph.instantiate();
    graph.launch(stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));

    std::vector<float> h_ref(static_cast<std::size_t>(vocab));
    std::vector<float> h_q4(static_cast<std::size_t>(vocab));
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref_logits.data(), h_ref.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_q4.data(), d_q4_logits.data(), h_q4.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));

    int ref_arg = 0;
    int q4_arg = 0;
    double dot = 0.0;
    double nr = 0.0;
    double nq = 0.0;
    for (int i = 0; i < vocab; ++i) {
        const auto ui = static_cast<std::size_t>(i);
        if (h_ref[ui] > h_ref[static_cast<std::size_t>(ref_arg)]) ref_arg = i;
        if (h_q4[ui] > h_q4[static_cast<std::size_t>(q4_arg)]) q4_arg = i;
        dot += static_cast<double>(h_ref[ui]) * static_cast<double>(h_q4[ui]);
        nr += static_cast<double>(h_ref[ui]) * static_cast<double>(h_ref[ui]);
        nq += static_cast<double>(h_q4[ui]) * static_cast<double>(h_q4[ui]);
    }
    const double cos_sim = dot / std::sqrt(nr * nq);
    SEPPIA_TEST_EQ(ref_arg, peak_row);
    SEPPIA_TEST_EQ(q4_arg, peak_row);
    SEPPIA_TEST_CHECK(cos_sim > 0.99);

    const auto narrow_slice = weights::slice_rows(q4_head, 0, 256);
    SEPPIA_TEST_CHECK(narrow_slice.has_value());
    SEPPIA_TEST_EQ(narrow_slice->rows, 256);
    SEPPIA_TEST_EQ(narrow_slice->data, q4_head.data);
    cuda::DeviceBuffer d_narrow_logits(std::size_t{256} * sizeof(float));
    nn::Tensor<float> narrow_out{static_cast<float*>(d_narrow_logits.data()), 1, 256};
    nn::LmHead narrow_lm{*narrow_slice, &facts, &paths};
    nn::Ctx nc_ctx = nn::Ctx::over(ws.data(), ws.capacity_bytes(), stream);
    narrow_lm.forward(nc_ctx, tx, narrow_out);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    std::vector<float> h_narrow(256);
    CUDA_CHECK(cudaMemcpy(h_narrow.data(), d_narrow_logits.data(), h_narrow.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    for (int i = 0; i < 256; ++i) {
        SEPPIA_TEST_NEAR(h_narrow[static_cast<std::size_t>(i)], h_q4[static_cast<std::size_t>(i)],
                         1e-4f);
    }

    cuda::DeviceBuffer d_nv_codes(static_cast<std::size_t>(vocab) * static_cast<std::size_t>(cols) / 2u);
    cuda::DeviceBuffer d_nv_scales(static_cast<std::size_t>(vocab) * static_cast<std::size_t>(cols) / 16u);
    float gs = 0.0f;
    nc::kernels_nc::pack_bf16_to_nvfp4(d_w.data(), vocab, cols,
                                       static_cast<uint8_t*>(d_nv_codes.data()),
                                       static_cast<uint8_t*>(d_nv_scales.data()), &gs, stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    SEPPIA_TEST_CHECK(gs > 0.0f && std::isfinite(gs));
    weights::Dense nv_head{};
    nv_head.data = d_nv_codes.data();
    nv_head.scales = d_nv_scales.data();
    nv_head.rows = vocab;
    nv_head.cols = cols;
    nv_head.global_scale = gs;
    nv_head.format = weights::DenseFormat::nvfp4;
    nv_head.layout = weights::DenseLayout::row_major;
    cuda::DeviceBuffer d_nv_dq(static_cast<std::size_t>(vocab) * static_cast<std::size_t>(cols) *
                               sizeof(uint16_t));
    kernels::dense::dequant_rows(nv_head, static_cast<__nv_bfloat16*>(d_nv_dq.data()), stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    std::vector<uint16_t> h_nv_dq(static_cast<std::size_t>(vocab) * static_cast<std::size_t>(cols));
    CUDA_CHECK(cudaMemcpy(h_nv_dq.data(), d_nv_dq.data(), h_nv_dq.size() * sizeof(uint16_t),
                          cudaMemcpyDeviceToHost));
    double nv_dot = 0.0, nv_nr = 0.0, nv_nq = 0.0;
    for (std::size_t i = 0; i < host_w.size(); ++i) {
        const double a = seppia::bf16_to_f32(host_w[i]);
        const double b = seppia::bf16_to_f32(h_nv_dq[i]);
        nv_dot += a * b;
        nv_nr += a * a;
        nv_nq += b * b;
    }
    SEPPIA_TEST_CHECK(nv_dot / std::sqrt(nv_nr * nv_nq) > 0.96);
}

void test_dflash2_fused_tap_and_tree_compact_parity(const GpuContext& gpu) {
    Rng rng(707);
    const Stream stream = gpu.stream.get();
    const int rows = 8;
    const int dim = 256;
    const int num_taps = 5;
    const int tap_slot = 2;
    const int tap_stride = num_taps * dim;

    std::vector<float> h_streams(static_cast<std::size_t>(rows) * 3u * dim);
    std::vector<float> h_mix(9);
    std::vector<float> h_write(3);
    std::vector<float> h_read(3);
    std::vector<float> h_norm(static_cast<std::size_t>(dim));
    std::vector<uint16_t> h_upd(static_cast<std::size_t>(rows) * dim);
    for (float& v : h_streams) v = static_cast<float>(0.4 * rng.normal());
    for (float& v : h_mix) v = static_cast<float>(0.3 * rng.normal());
    for (float& v : h_write) v = static_cast<float>(0.3 * rng.normal());
    for (float& v : h_read) v = static_cast<float>(0.3 * rng.normal());
    for (float& v : h_norm) v = 1.0f + static_cast<float>(0.1 * rng.normal());
    for (uint16_t& v : h_upd) v = seppia::f32_to_bf16(static_cast<float>(0.3 * rng.normal()));

    auto d_streams_fused = upload(h_streams);
    auto d_streams_ref = upload(h_streams);
    auto d_mix = upload(h_mix);
    auto d_write = upload(h_write);
    auto d_read = upload(h_read);
    auto d_norm = upload(h_norm);
    auto d_upd = upload(h_upd);
    cuda::DeviceBuffer d_out_fused(static_cast<std::size_t>(rows) * dim * sizeof(uint16_t));
    cuda::DeviceBuffer d_out_ref(static_cast<std::size_t>(rows) * dim * sizeof(uint16_t));
    cuda::DeviceBuffer d_taps_fused(static_cast<std::size_t>(rows) * tap_stride * sizeof(uint16_t));
    cuda::DeviceBuffer d_taps_ref(static_cast<std::size_t>(rows) * tap_stride * sizeof(uint16_t));
    CUDA_CHECK(cudaMemsetAsync(d_taps_fused.data(), 0, d_taps_fused.bytes(),
                               static_cast<cudaStream_t>(stream)));
    CUDA_CHECK(cudaMemsetAsync(d_taps_ref.data(), 0, d_taps_ref.bytes(),
                               static_cast<cudaStream_t>(stream)));

    auto* tap_fused_ptr = static_cast<__nv_bfloat16*>(d_taps_fused.data()) +
                          static_cast<std::size_t>(tap_slot) * dim;
    auto* tap_ref_ptr =
        static_cast<__nv_bfloat16*>(d_taps_ref.data()) + static_cast<std::size_t>(tap_slot) * dim;

    const nc::kernels_nc::WideResOutSpec o_fused{
        .read_w3 = static_cast<const float*>(d_read.data()),
        .norm_w = static_cast<const float*>(d_norm.data()),
        .out_bf16 = d_out_fused.data(),
        .tap_bf16 = tap_fused_ptr,
        .tap_stride_elems = tap_stride,
    };
    nc::kernels_nc::wide_res_write_mix_read_norm(
        static_cast<float*>(d_streams_fused.data()), static_cast<const float*>(d_mix.data()),
        static_cast<const float*>(d_write.data()), d_upd.data(), nullptr, nullptr, o_fused, nullptr,
        rows, dim, 1e-5f, stream, false);

    nc::kernels_nc::wide_res_write_mix(static_cast<float*>(d_streams_ref.data()),
                                       static_cast<const float*>(d_mix.data()),
                                       static_cast<const float*>(d_write.data()), d_upd.data(),
                                       nullptr, rows, dim, stream, nullptr, false);
    nc::kernels_nc::wide_res_read_bf16(static_cast<const float*>(d_streams_ref.data()),
                                       static_cast<const float*>(d_read.data()), tap_ref_ptr,
                                       tap_stride, rows, dim, stream, false);
    nc::kernels_nc::wide_res_read_norm(static_cast<const float*>(d_streams_ref.data()),
                                       static_cast<const float*>(d_read.data()),
                                       static_cast<const float*>(d_norm.data()), d_out_ref.data(),
                                       rows, dim, 1e-5f, stream, nullptr, nullptr, false, false);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));

    std::vector<uint16_t> h_tap_fused(static_cast<std::size_t>(rows) * tap_stride);
    std::vector<uint16_t> h_tap_ref(static_cast<std::size_t>(rows) * tap_stride);
    CUDA_CHECK(cudaMemcpy(h_tap_fused.data(), d_taps_fused.data(), d_taps_fused.bytes(),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_tap_ref.data(), d_taps_ref.data(), d_taps_ref.bytes(),
                          cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < h_tap_fused.size(); ++i) {
        SEPPIA_TEST_EQ(h_tap_fused[i], h_tap_ref[i]);
    }

    kernels::TreeCommit tc{};
    tc.count = 4;
    tc.path[0] = 0;
    tc.path[1] = 2;
    tc.path[2] = 5;
    tc.path[3] = 7;
    auto d_tc = upload(std::vector<kernels::TreeCommit>{tc});
    cuda::DeviceBuffer d_taps_compact(static_cast<std::size_t>(rows) * tap_stride *
                                      sizeof(uint16_t));
    nc::kernels_nc::compact_taps_rows_bf16(
        d_taps_fused.data(), d_taps_compact.data(),
        static_cast<const kernels::TreeCommit*>(d_tc.data()), tap_stride, stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));

    std::vector<uint16_t> h_taps_compact(static_cast<std::size_t>(tc.count) * tap_stride);
    CUDA_CHECK(cudaMemcpy(h_taps_compact.data(), d_taps_compact.data(),
                          h_taps_compact.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    for (int i = 0; i < tc.count; ++i) {
        const int src_row = tc.path[i];
        for (int e = 0; e < tap_stride; ++e) {
            SEPPIA_TEST_EQ(
                h_taps_compact[static_cast<std::size_t>(i) * tap_stride + e],
                h_tap_fused[static_cast<std::size_t>(src_row) * tap_stride + e]);
        }
    }

    const int idx_hd = 64;
    const int idx_row_bytes = idx_hd;
    const int pos0 = 5;
    std::vector<uint8_t> h_pool0(static_cast<std::size_t>(pos0 + rows) * idx_row_bytes);
    std::vector<uint8_t> h_pool1(static_cast<std::size_t>(pos0 + rows) * idx_row_bytes);
    for (std::size_t i = 0; i < h_pool0.size(); ++i) {
        h_pool0[i] = static_cast<uint8_t>((i * 17u + 3u) & 0xFFu);
        h_pool1[i] = static_cast<uint8_t>((i * 31u + 11u) & 0xFFu);
    }
    auto d_pool0 = upload(h_pool0);
    auto d_pool1 = upload(h_pool1);
    std::array<uint8_t*, 2> pools_host{static_cast<uint8_t*>(d_pool0.data()),
                                       static_cast<uint8_t*>(d_pool1.data())};
    nc::kernels_nc::compact_qsa_idx_pool(pools_host.data(), 2, pos0, idx_hd, nullptr, 0,
                                         static_cast<const kernels::TreeCommit*>(d_tc.data()),
                                         stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    std::vector<uint8_t> got_p0(h_pool0.size());
    std::vector<uint8_t> got_p1(h_pool1.size());
    CUDA_CHECK(cudaMemcpy(got_p0.data(), d_pool0.data(), got_p0.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_p1.data(), d_pool1.data(), got_p1.size(), cudaMemcpyDeviceToHost));
    for (int i = 0; i < tc.count; ++i) {
        const std::size_t dst_off = static_cast<std::size_t>(pos0 + i) * idx_row_bytes;
        const std::size_t src_off = static_cast<std::size_t>(pos0 + tc.path[i]) * idx_row_bytes;
        for (int b = 0; b < idx_row_bytes; ++b) {
            SEPPIA_TEST_EQ(got_p0[dst_off + b], h_pool0[src_off + b]);
            SEPPIA_TEST_EQ(got_p1[dst_off + b], h_pool1[src_off + b]);
        }
    }

    nc::kernels_nc::GdpShape gs{};
    gs.heads = 4;
    gs.qk_dim = 128;
    gs.v_dim = 64;
    gs.num_updates = 3;
    gs.conv_k = 4;
    const int ch = gs.channels();
    const std::size_t rec_elems =
        static_cast<std::size_t>(gs.heads) * gs.qk_dim * gs.v_dim;
    std::vector<uint16_t> h_qkv(static_cast<std::size_t>(rows) * ch);
    std::vector<uint16_t> h_a(static_cast<std::size_t>(rows) * gs.heads);
    std::vector<uint16_t> h_b(static_cast<std::size_t>(rows) * gs.num_updates * gs.heads);
    std::vector<float> h_neg_a(static_cast<std::size_t>(gs.heads), -0.5f);
    std::vector<float> h_dt_b(static_cast<std::size_t>(gs.heads), 0.1f);
    std::vector<float> h_rec0(rec_elems);
    for (uint16_t& v : h_qkv) v = seppia::f32_to_bf16(static_cast<float>(0.2 * rng.normal()));
    for (uint16_t& v : h_a) v = seppia::f32_to_bf16(static_cast<float>(0.2 * rng.normal()));
    for (uint16_t& v : h_b) v = seppia::f32_to_bf16(static_cast<float>(0.2 * rng.normal()));
    for (float& v : h_rec0) v = static_cast<float>(0.1 * rng.normal());

    const std::vector<uint8_t> h_parent{255, 0, 0, 1, 2, 2, 4, 5};
    auto d_qkv = upload(h_qkv);
    auto d_a = upload(h_a);
    auto d_b = upload(h_b);
    auto d_neg_a = upload(h_neg_a);
    auto d_dt_b = upload(h_dt_b);
    auto d_parent = upload(h_parent);
    auto d_rec_tree = upload(h_rec0);
    auto d_rec_seq = upload(h_rec0);
    cuda::DeviceBuffer d_gdp_tree_out(static_cast<std::size_t>(rows) * gs.out_dim() *
                                      sizeof(uint16_t));
    cuda::DeviceBuffer d_gdp_seq_out(static_cast<std::size_t>(tc.count) * gs.out_dim() *
                                     sizeof(uint16_t));

    nc::kernels_nc::gdp_decode(d_qkv.data(), d_a.data(), d_b.data(),
                               static_cast<const float*>(d_neg_a.data()),
                               static_cast<const float*>(d_dt_b.data()),
                               static_cast<float*>(d_rec_tree.data()), d_gdp_tree_out.data(), rows,
                               gs, false, static_cast<const uint8_t*>(d_parent.data()), stream);
    for (int step = 0; step < tc.count; ++step) {
        const int r = tc.path[step];
        nc::kernels_nc::gdp_decode(
            static_cast<const uint16_t*>(d_qkv.data()) + static_cast<std::size_t>(r) * ch,
            static_cast<const uint16_t*>(d_a.data()) + static_cast<std::size_t>(r) * gs.heads,
            static_cast<const uint16_t*>(d_b.data()) +
                static_cast<std::size_t>(r) * gs.num_updates * gs.heads,
            static_cast<const float*>(d_neg_a.data()), static_cast<const float*>(d_dt_b.data()),
            static_cast<float*>(d_rec_seq.data()),
            static_cast<uint16_t*>(d_gdp_seq_out.data()) +
                static_cast<std::size_t>(step) * gs.out_dim(),
            1, gs, true, nullptr, stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));

    std::vector<uint16_t> h_tree_out(static_cast<std::size_t>(rows) * gs.out_dim());
    std::vector<uint16_t> h_seq_out(static_cast<std::size_t>(tc.count) * gs.out_dim());
    CUDA_CHECK(cudaMemcpy(h_tree_out.data(), d_gdp_tree_out.data(), d_gdp_tree_out.bytes(),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_seq_out.data(), d_gdp_seq_out.data(), d_gdp_seq_out.bytes(),
                          cudaMemcpyDeviceToHost));
    for (int step = 0; step < tc.count; ++step) {
        const int r = tc.path[step];
        for (int o = 0; o < gs.out_dim(); ++o) {
            SEPPIA_TEST_NEAR(
                seppia::bf16_to_f32(h_tree_out[static_cast<std::size_t>(r) * gs.out_dim() + o]),
                seppia::bf16_to_f32(h_seq_out[static_cast<std::size_t>(step) * gs.out_dim() + o]),
                2e-2f);
        }
    }
}

void test_mtp_step_graph_no_slot_overwrite(const GpuContext& gpu) {
    Rng rng(20261221);
    const Stream stream = gpu.stream.get();
    const int vocab = 1024;
    const int hidden = 512;
    constexpr int k_steps = 6;

    std::vector<uint16_t> h_unembed(static_cast<std::size_t>(vocab) * hidden);
    for (uint16_t& v : h_unembed) v = seppia::f32_to_bf16(static_cast<float>(0.08 * rng.normal()));
    const std::array<int32_t, k_steps + 1> chain_a{11, 137, 293, 419, 613, 787, 941};
    const std::array<int32_t, k_steps + 1> chain_b{23, 181, 331, 509, 677, 829, 997};
    for (int r = 0; r < vocab; ++r) {
        double nrm = 0.0;
        for (int c = 0; c < hidden; ++c) {
            const float v = seppia::bf16_to_f32(h_unembed[static_cast<std::size_t>(r) * hidden + c]);
            nrm += static_cast<double>(v) * static_cast<double>(v);
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(std::max(nrm, 1e-6)));
        for (int c = 0; c < hidden; ++c) {
            const float v =
                seppia::bf16_to_f32(h_unembed[static_cast<std::size_t>(r) * hidden + c]) * inv;
            h_unembed[static_cast<std::size_t>(r) * hidden + c] = seppia::f32_to_bf16(v);
        }
    }

    std::vector<uint16_t> h_embed(static_cast<std::size_t>(vocab) * hidden, 0u);
    auto wire_chain = [&](const std::array<int32_t, k_steps + 1>& chain, float base_boost) {
        for (int d = 0; d < k_steps; ++d) {
            const int32_t src_tok = chain[static_cast<std::size_t>(d)];
            const int32_t dst_tok = chain[static_cast<std::size_t>(d + 1)];
            const float boost = base_boost + 1.5f * static_cast<float>(d);
            for (int c = 0; c < hidden; ++c) {
                const float wv = seppia::bf16_to_f32(
                    h_unembed[static_cast<std::size_t>(dst_tok) * hidden + c]);
                h_embed[static_cast<std::size_t>(src_tok) * hidden + c] =
                    seppia::f32_to_bf16(boost * wv);
            }
        }
    };
    wire_chain(chain_a, 8.0f);
    wire_chain(chain_b, 9.0f);

    auto d_unembed = upload(h_unembed);
    auto d_embed = upload(h_embed);
    weights::Dense w_unembed{};
    w_unembed.data = d_unembed.data();
    w_unembed.rows = vocab;
    w_unembed.cols = hidden;
    w_unembed.format = weights::DenseFormat::bf16;

    weights::Dense w_embed{};
    w_embed.data = d_embed.data();
    w_embed.rows = vocab;
    w_embed.cols = hidden;
    w_embed.format = weights::DenseFormat::bf16;

    const auto idx_bytes = kernels::head::pruned::index_bytes(vocab, hidden);
    const std::size_t ws_bytes = kernels::head::pruned::workspace_bytes(1, vocab);
    cuda::Arena idx_arena(idx_bytes.total_bytes);
    cuda::Arena ws_arena(ws_bytes);
    const auto mode = kernels::head::pruned::default_mma_mode(gpu.facts.cc_major);
    auto idx = kernels::head::pruned::bind_index(idx_arena.data(), idx_arena.capacity_bytes(),
                                                 vocab, hidden, gpu.facts.sms, mode);
    const kernels::head::pruned::Workspace pws{ws_arena.data(), ws_arena.capacity_bytes()};
    kernels::head::pruned::build(w_unembed, idx, stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));

    struct StepOutPair {
        int32_t tok = 0;
        float prob = 0.0f;
    };
    static_assert(sizeof(StepOutPair) == 8);

    cuda::Arena io_arena(4096);
    auto* ibase = static_cast<std::byte*>(io_arena.data());
    auto* dev_step_tok = reinterpret_cast<int32_t*>(ibase);
    auto* dev_step_out = reinterpret_cast<StepOutPair*>(ibase + 256);
    auto* dev_h0 = reinterpret_cast<__nv_bfloat16*>(ibase + 512);
    auto* dev_h1 = reinterpret_cast<__nv_bfloat16*>(ibase + 512 + hidden * sizeof(uint16_t));
    auto* dev_prop_tokens = reinterpret_cast<int32_t*>(ibase + 512 + 2 * hidden * sizeof(uint16_t));

    auto pinned_opt = cuda::try_pin(512);
    SEPPIA_TEST_CHECK(pinned_opt.has_value());
    auto* host_tok_in = reinterpret_cast<int32_t*>(pinned_opt->data());
    auto* host_out = reinterpret_cast<StepOutPair*>(pinned_opt->data() + 64);

    cuda::Arena scratch(std::size_t{1} << 20);
    model::GraphCache<nc::StepGraphKey, std::monostate, nc::k_step_graph_cache_cap> graph_cache;

    auto run_chain = [&](int32_t anchor, bool use_graph, std::array<int32_t, k_steps>& out_toks,
                         std::array<float, k_steps>& out_probs) {
        int32_t cur_tok = anchor;
        for (int d = 0; d < k_steps; ++d) {
            *host_tok_in = cur_tok;
            CUDA_CHECK(cudaMemcpyAsync(dev_step_tok, host_tok_in, sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
            __nv_bfloat16* h_out = ((d + 1) & 1) ? dev_h1 : dev_h0;
            auto emit = [&](nn::Ctx& c) {
                nn::Embedding{w_embed, nullptr, &gpu.paths, 1e-5f}.forward(
                    c, dev_step_tok, 1, nn::Tensor<__nv_bfloat16>{h_out, 1, hidden});
                kernels::head::pruned::argmax(h_out, 1, w_unembed, idx, &dev_step_out->tok, pws,
                                              c.stream, nullptr, 30.0f, &dev_step_out->prob);
            };
            if (use_graph) {
                nc::StepGraphKey key{};
                key.bucket_rows = 1;
                key.bucket_slots = 1;
                key.head_kind = nc::StepHeadKind::pruned_argmax;
                key.step_kind = nc::StepKind::mtp_propose;
                key.flags = static_cast<uint16_t>(nc::k_step_mtp_early_stop);
                key.mtp_steps = (d == 0) ? uint8_t{0} : static_cast<uint8_t>(1 + (d & 1));
                const auto res = model::capture_or_replay(
                    graph_cache, key, static_cast<cudaStream_t>(stream), [&] {
                        nn::Ctx c = nn::Ctx::over(scratch.data(), scratch.capacity_bytes(), stream);
                        emit(c);
                    });
                SEPPIA_TEST_CHECK(res.status != model::GraphReplay::fallback);
            } else {
                nn::Ctx c = nn::Ctx::over(scratch.data(), scratch.capacity_bytes(), stream);
                emit(c);
            }
            CUDA_CHECK(cudaMemcpyAsync(host_out, dev_step_out, sizeof(StepOutPair),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
            cur_tok = host_out->tok;
            out_toks[static_cast<std::size_t>(d)] = cur_tok;
            out_probs[static_cast<std::size_t>(d)] = host_out->prob;
        }
        std::copy_n(out_toks.data(), k_steps, host_tok_in);
        CUDA_CHECK(cudaMemcpyAsync(dev_prop_tokens, host_tok_in,
                                   static_cast<std::size_t>(k_steps) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    };

    for (const auto& chain : {chain_a, chain_b}) {
        std::array<int32_t, k_steps> eager_toks{}, graph_toks{};
        std::array<float, k_steps> eager_probs{}, graph_probs{};
        run_chain(chain[0], false, eager_toks, eager_probs);
        run_chain(chain[0], true, graph_toks, graph_probs);
        for (int d = 0; d < k_steps; ++d) {
            const auto ud = static_cast<std::size_t>(d);
            SEPPIA_TEST_EQ(eager_toks[ud], chain[ud + 1]);
            SEPPIA_TEST_EQ(graph_toks[ud], eager_toks[ud]);
            SEPPIA_TEST_CHECK(graph_probs[ud] == eager_probs[ud]);
            SEPPIA_TEST_CHECK(std::isfinite(graph_probs[ud]) && graph_probs[ud] > 0.5f &&
                              graph_probs[ud] <= 1.0f);
        }
        std::array<int32_t, k_steps> dev_uploaded{};
        CUDA_CHECK(cudaMemcpy(dev_uploaded.data(), dev_prop_tokens,
                              static_cast<std::size_t>(k_steps) * sizeof(int32_t),
                              cudaMemcpyDeviceToHost));
        for (int d = 0; d < k_steps; ++d) {
            SEPPIA_TEST_EQ(dev_uploaded[static_cast<std::size_t>(d)],
                           graph_toks[static_cast<std::size_t>(d)]);
        }
    }

    draft::DraftCostModel pol(false);
    SEPPIA_TEST_CHECK(!pol.should_continue_chain(1, 1, 2, 3, 1.99, 0.99, 0.0, false));
    SEPPIA_TEST_CHECK(!pol.should_continue_chain(1, 1, 2, 3, 1.99, 0.99, 0.0, true));

    nc::StepGraphKey k_steps1{};
    k_steps1.bucket_rows = 1;
    k_steps1.bucket_slots = 1;
    k_steps1.head_kind = nc::StepHeadKind::pruned_argmax;
    k_steps1.step_kind = nc::StepKind::mtp_propose;
    k_steps1.flags = 0;
    k_steps1.mtp_steps = 1;

    nc::StepGraphKey k_early0 = k_steps1;
    k_early0.flags = static_cast<uint16_t>(nc::k_step_mtp_early_stop);
    k_early0.mtp_steps = 0;
    nc::StepGraphKey k_early1 = k_early0;
    k_early1.mtp_steps = 1;
    SEPPIA_TEST_CHECK(!(k_steps1 == k_early0));
    SEPPIA_TEST_CHECK(!(k_steps1 == k_early1));

    for (const auto& chain : {chain_a, chain_b}) {
        *host_tok_in = chain[0];
        CUDA_CHECK(cudaMemcpyAsync(dev_step_tok, host_tok_in, sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        const auto res = model::capture_or_replay(
            graph_cache, k_steps1, static_cast<cudaStream_t>(stream), [&] {
                nn::Ctx c = nn::Ctx::over(scratch.data(), scratch.capacity_bytes(), stream);
                nn::Embedding{w_embed, nullptr, &gpu.paths, 1e-5f}.forward(
                    c, dev_step_tok, 1, nn::Tensor<__nv_bfloat16>{dev_h1, 1, hidden});
                kernels::head::pruned::argmax(dev_h1, 1, w_unembed, idx, dev_prop_tokens, pws,
                                              c.stream, nullptr, 30.0f, nullptr);
            });
        SEPPIA_TEST_CHECK(res.status != model::GraphReplay::fallback);
        CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
        int32_t got_tok = -1;
        CUDA_CHECK(cudaMemcpy(&got_tok, dev_prop_tokens, sizeof(int32_t), cudaMemcpyDeviceToHost));
        SEPPIA_TEST_EQ(got_tok, chain[1]);
    }

    graph_cache.clear(stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
}

void test_spilled_iq3_xxs_gguf_prefill_decode_and_policy(const GpuContext& gpu) {
    struct TensorRec {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t ggml_type;
        std::vector<std::byte> data;
    };
    auto make_f32 = [](std::size_t n, float val, uint32_t salt = 0) {
        std::vector<std::byte> out(n * 4);
        for (std::size_t i = 0; i < n; ++i) {
            const float v =
                salt == 0 ? val : (val * (0.9f + 0.1f * std::sin(static_cast<float>((i + salt) % 31))));
            std::memcpy(out.data() + i * 4, &v, 4);
        }
        return out;
    };
    auto make_iq3_xxs = [](std::size_t rows, std::size_t cols, uint32_t salt) {
        const std::size_t blocks = rows * (cols / 256);
        std::vector<std::byte> out(blocks * 98);
        const uint16_t d_f16 = seppia::f32_to_f16(0.0625f);
        uint32_t s = 0x9E3779B9u ^ salt;
        for (std::size_t b = 0; b < blocks; ++b) {
            auto* p = reinterpret_cast<uint8_t*>(out.data() + b * 98);
            for (std::size_t i = 0; i < 98; ++i) {
                s = s * 1664525u + 1013904223u;
                p[i] = static_cast<uint8_t>(s >> 24);
            }
            std::memcpy(p, &d_f16, 2);
        }
        return out;
    };

    constexpr int k_h = 512;
    constexpr int k_vocab = 256;
    constexpr int k_qh = 4;
    constexpr int k_kvh = 1;
    constexpr int k_hd = 256;
    constexpr int k_gdp_h = 4;
    constexpr int k_gdp_qk = 128;
    constexpr int k_gdp_v = 64;
    constexpr int k_gdp_r = 3;
    constexpr int k_conv_k = 4;
    constexpr int k_idx_h = 4;
    constexpr int k_idx_d = 128;
    constexpr int k_idx_topk = 32;
    constexpr int k_dense_inter = 512;
    constexpr int k_moe_inter = 256;
    constexpr int k_moe_latent = 256;
    constexpr int k_experts = 24;
    constexpr int k_topk = 6;
    constexpr int k_blocks = 4;
    constexpr uint32_t k_iq3_xxs_type = 18;

    std::vector<TensorRec> ts;
    auto add = [&](std::string name, std::vector<uint64_t> dims, uint32_t tt, std::vector<std::byte> d) {
        ts.push_back({std::move(name), std::move(dims), tt, std::move(d)});
    };

    add("token_embd.weight", {k_h, k_vocab}, k_iq3_xxs_type, make_iq3_xxs(k_vocab, k_h, 1));
    add("output.weight", {k_h, k_vocab}, k_iq3_xxs_type, make_iq3_xxs(k_vocab, k_h, 2));
    add("output_norm.weight", {k_h}, 0, make_f32(k_h, 1.0f));
    add("hc_head_read.weight", {3}, 0, make_f32(3, 0.33f));

    auto add_wide_hc = [&](const std::string& pfx, const std::string& kind) {
        add(pfx + "hc_" + kind + "_read.weight", {3}, 0, make_f32(3, 0.33f));
        add(pfx + "hc_" + kind + "_write.weight", {3}, 0, make_f32(3, 0.33f));
        std::vector<float> mat(9, 0.0f);
        mat[0] = mat[4] = mat[8] = 0.95f;
        std::vector<std::byte> mb(9 * 4);
        std::memcpy(mb.data(), mat.data(), mb.size());
        add(pfx + "hc_" + kind + "_mix.weight", {3, 3}, 0, std::move(mb));
    };

    const int ch_gdp = k_gdp_h * k_gdp_qk + k_gdp_r * k_gdp_h * k_gdp_qk + k_gdp_r * k_gdp_h * k_gdp_v;
    auto add_gdp = [&](int b, uint32_t salt) {
        const std::string p = "blk." + std::to_string(b) + ".";
        add_wide_hc(p, "attn");
        add(p + "attn_norm.weight", {k_h}, 0, make_f32(k_h, 1.0f));
        add(p + "attn_q.weight", {k_h, static_cast<uint64_t>(k_gdp_h * k_gdp_qk)}, k_iq3_xxs_type,
            make_iq3_xxs(k_gdp_h * k_gdp_qk, k_h, salt + 1));
        add(p + "attn_k.weight", {k_h, static_cast<uint64_t>(k_gdp_r * k_gdp_h * k_gdp_qk)},
            k_iq3_xxs_type, make_iq3_xxs(k_gdp_r * k_gdp_h * k_gdp_qk, k_h, salt + 2));
        add(p + "attn_v.weight", {k_h, static_cast<uint64_t>(k_gdp_r * k_gdp_h * k_gdp_v)},
            k_iq3_xxs_type, make_iq3_xxs(k_gdp_r * k_gdp_h * k_gdp_v, k_h, salt + 3));
        add(p + "attn_gate.weight", {k_h, static_cast<uint64_t>(k_gdp_h * k_gdp_v)}, k_iq3_xxs_type,
            make_iq3_xxs(k_gdp_h * k_gdp_v, k_h, salt + 4));
        add(p + "ssm_alpha.weight", {k_h, static_cast<uint64_t>(k_gdp_h)}, k_iq3_xxs_type,
            make_iq3_xxs(k_gdp_h, k_h, salt + 5));
        add(p + "ssm_beta.weight", {k_h, static_cast<uint64_t>(k_gdp_r * k_gdp_h)}, k_iq3_xxs_type,
            make_iq3_xxs(k_gdp_r * k_gdp_h, k_h, salt + 6));
        add(p + "attn_output.weight", {static_cast<uint64_t>(k_gdp_h * k_gdp_v), k_h}, k_iq3_xxs_type,
            make_iq3_xxs(k_h, k_gdp_h * k_gdp_v, salt + 7));
        add(p + "ssm_conv1d.weight", {k_conv_k, static_cast<uint64_t>(ch_gdp)}, 0,
            make_f32(static_cast<std::size_t>(k_conv_k) * ch_gdp, 0.1f, salt + 8));
        add(p + "ssm_a.weight", {static_cast<uint64_t>(k_gdp_h)}, 0, make_f32(k_gdp_h, -0.5f));
        add(p + "ssm_dt.bias", {static_cast<uint64_t>(k_gdp_h)}, 0, make_f32(k_gdp_h, 0.1f));
        add(p + "ssm_norm.weight", {static_cast<uint64_t>(k_gdp_h * k_gdp_v)}, 0,
            make_f32(k_gdp_h * k_gdp_v, 1.0f));
    };
    auto add_dsa = [&](int b, uint32_t salt) {
        const std::string p = "blk." + std::to_string(b) + ".";
        add_wide_hc(p, "attn");
        add(p + "attn_norm.weight", {k_h}, 0, make_f32(k_h, 1.0f));
        add(p + "attn_q.weight", {k_h, static_cast<uint64_t>(k_qh * k_hd)}, k_iq3_xxs_type,
            make_iq3_xxs(k_qh * k_hd, k_h, salt + 1));
        add(p + "attn_k.weight", {k_h, static_cast<uint64_t>(k_kvh * k_hd)}, k_iq3_xxs_type,
            make_iq3_xxs(k_kvh * k_hd, k_h, salt + 2));
        add(p + "attn_v.weight", {k_h, static_cast<uint64_t>(k_kvh * k_hd)}, k_iq3_xxs_type,
            make_iq3_xxs(k_kvh * k_hd, k_h, salt + 3));
        add(p + "attn_output.weight", {static_cast<uint64_t>(k_qh * k_hd), k_h}, k_iq3_xxs_type,
            make_iq3_xxs(k_h, k_qh * k_hd, salt + 4));
        add(p + "indexer.attn_q_b.weight", {k_h, static_cast<uint64_t>(k_idx_h * k_idx_d)},
            k_iq3_xxs_type, make_iq3_xxs(k_idx_h * k_idx_d, k_h, salt + 5));
        add(p + "indexer.attn_k.weight", {k_h, static_cast<uint64_t>(k_idx_d)}, k_iq3_xxs_type,
            make_iq3_xxs(k_idx_d, k_h, salt + 6));
        add(p + "indexer.proj.weight", {k_h, static_cast<uint64_t>(k_idx_h)}, k_iq3_xxs_type,
            make_iq3_xxs(k_idx_h, k_h, salt + 7));
        add(p + "indexer.q_norm.weight", {k_h}, 0, make_f32(k_h, 1.0f));
        add(p + "indexer.q_norm.bias", {k_h}, 0, make_f32(k_h, 0.0f));
        add(p + "indexer.k_norm.weight", {static_cast<uint64_t>(k_idx_d)}, 0, make_f32(k_idx_d, 1.0f));
        add(p + "indexer.k_norm.bias", {static_cast<uint64_t>(k_idx_d)}, 0, make_f32(k_idx_d, 0.0f));
    };
    auto add_dense = [&](int b, uint32_t salt) {
        const std::string p = "blk." + std::to_string(b) + ".";
        add_wide_hc(p, "ffn");
        add(p + "ffn_norm.weight", {k_h}, 0, make_f32(k_h, 1.0f));
        add(p + "ffn_up.weight", {k_h, static_cast<uint64_t>(k_dense_inter)}, k_iq3_xxs_type,
            make_iq3_xxs(k_dense_inter, k_h, salt + 1));
        add(p + "ffn_down.weight", {static_cast<uint64_t>(k_dense_inter), k_h}, k_iq3_xxs_type,
            make_iq3_xxs(k_h, k_dense_inter, salt + 2));
    };
    auto add_moe = [&](int b, uint32_t salt) {
        const std::string p = "blk." + std::to_string(b) + ".";
        add_wide_hc(p, "ffn");
        add(p + "ffn_norm.weight", {k_h}, 0, make_f32(k_h, 1.0f));
        add(p + "hc_moe_read.weight", {3}, 0, make_f32(3, 0.33f));
        add(p + "ffn_pre_exp_norm.weight", {k_h}, 0, make_f32(k_h, 1.0f));
        add(p + "ffn_routed_norm.weight", {static_cast<uint64_t>(k_moe_latent)}, 0,
            make_f32(k_moe_latent, 1.0f));
        add(p + "ffn_gate_inp.weight", {k_h, static_cast<uint64_t>(k_experts)}, 0,
            make_f32(static_cast<std::size_t>(k_experts) * k_h, 0.02f, salt + 1));
        add(p + "exp_probs_b.bias", {static_cast<uint64_t>(k_experts)}, 0, make_f32(k_experts, 0.0f));
        add(p + "ffn_latent_down.weight", {k_h, static_cast<uint64_t>(k_moe_latent)}, k_iq3_xxs_type,
            make_iq3_xxs(k_moe_latent, k_h, salt + 2));
        add(p + "ffn_latent_up.weight", {static_cast<uint64_t>(k_moe_latent), k_h}, k_iq3_xxs_type,
            make_iq3_xxs(k_h, k_moe_latent, salt + 3));
        add(p + "ffn_up_shexp.weight", {k_h, static_cast<uint64_t>(k_moe_inter)}, k_iq3_xxs_type,
            make_iq3_xxs(k_moe_inter, k_h, salt + 4));
        add(p + "ffn_down_shexp.weight", {static_cast<uint64_t>(k_moe_inter), k_h}, k_iq3_xxs_type,
            make_iq3_xxs(k_h, k_moe_inter, salt + 5));
        add(p + "ffn_up_exps.weight",
            {static_cast<uint64_t>(k_moe_latent), static_cast<uint64_t>(k_moe_inter),
             static_cast<uint64_t>(k_experts)},
            k_iq3_xxs_type,
            make_iq3_xxs(static_cast<std::size_t>(k_experts) * k_moe_inter, k_moe_latent, salt + 6));
        add(p + "ffn_down_exps.weight",
            {static_cast<uint64_t>(k_moe_inter), static_cast<uint64_t>(k_moe_latent),
             static_cast<uint64_t>(k_experts)},
            k_iq3_xxs_type,
            make_iq3_xxs(static_cast<std::size_t>(k_experts) * k_moe_latent, k_moe_inter, salt + 7));
    };

    add_gdp(0, 100);
    add_dense(0, 150);
    add_dsa(1, 200);
    add_moe(1, 250);
    add_gdp(2, 300);
    add_moe(2, 350);
    add_gdp(3, 400);
    add_moe(3, 450);

    test::GgufWriter kv;
    uint64_t kv_cnt = 0;
    auto kv_str = [&](std::string_view k, std::string_view v) {
        kv.kv_header(k, gguf::ValueType::string);
        kv.str(v);
        ++kv_cnt;
    };
    auto kv_u32 = [&](std::string_view k, uint32_t v) {
        kv.kv_header(k, gguf::ValueType::uint32);
        kv.pod<uint32_t>(v);
        ++kv_cnt;
    };
    auto kv_f32 = [&](std::string_view k, float v) {
        kv.kv_header(k, gguf::ValueType::float32);
        kv.pod<float>(v);
        ++kv_cnt;
    };
    auto kv_u32_arr = [&](std::string_view k, const std::vector<uint32_t>& vs) {
        kv.kv_header(k, gguf::ValueType::array);
        kv.pod<uint32_t>(static_cast<uint32_t>(gguf::ValueType::uint32));
        kv.pod<uint64_t>(vs.size());
        for (uint32_t x : vs) kv.pod<uint32_t>(x);
        ++kv_cnt;
    };

    kv_str("general.architecture", "nemochonk");
    kv_u32("general.alignment", 32);
    kv_u32("nemochonk.block_count", k_blocks);
    kv_u32("nemochonk.context_length", 4096);
    kv_u32("nemochonk.embedding_length", k_h);
    kv_u32("nemochonk.vocab_size", k_vocab);
    kv_u32("nemochonk.attention.head_count", k_qh);
    kv_u32_arr("nemochonk.attention.head_count_kv", {0, k_kvh, 0, 0});
    kv_u32_arr("nemochonk.feed_forward_length", {k_dense_inter, 0, 0, 0});
    kv_u32_arr("nemochonk.expert_feed_forward_length", {0, k_moe_inter, k_moe_inter, k_moe_inter});
    kv_u32("nemochonk.attention.key_length", k_hd);
    kv_u32("nemochonk.attention.value_length", k_hd);
    kv_f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
    kv_f32("nemochonk.attention.layer_norm_epsilon", 1e-6f);
    kv_u32("nemochonk.expert_count", k_experts);
    kv_u32("nemochonk.expert_used_count", k_topk);
    kv_u32("nemochonk.expert_shared_count", 1);
    kv_f32("nemochonk.expert_weights_scale", 3.16f);
    kv_u32("nemochonk.moe_latent_size", k_moe_latent);
    kv_str("nemochonk.router_bias_space", "score");
    kv_u32("nemochonk.hyper_connection.count", 3);
    kv_u32("nemochonk.attention.indexer.head_count", k_idx_h);
    kv_u32("nemochonk.attention.indexer.key_length", k_idx_d);
    kv_u32("nemochonk.attention.indexer.top_k", k_idx_topk);
    kv_u32("nemochonk.ssm.conv_kernel", k_conv_k);
    kv_u32("nemochonk.ssm.group_count", k_gdp_h);
    kv_u32("nemochonk.ssm.state_size", k_gdp_qk);
    kv_u32("nemochonk.ssm.time_step_rank", k_gdp_h);
    kv_u32("nemochonk.ssm.inner_size", k_gdp_h * k_gdp_v);

    test::TempDir tmp("nemochonk_iq3_spill");
    const auto gguf_path = tmp.path() / "nemochonk_iq3_xxs.gguf";
    {
        test::GgufWriter w;
        w.raw("GGUF", 4);
        w.pod<uint32_t>(3);
        w.pod<uint64_t>(ts.size());
        w.pod<uint64_t>(kv_cnt);
        w.raw(kv.buf.data(), kv.buf.size());
        std::size_t off = 0;
        for (const auto& t : ts) {
            w.str(t.name);
            w.pod<uint32_t>(static_cast<uint32_t>(t.dims.size()));
            for (uint64_t d : t.dims) w.pod<uint64_t>(d);
            w.pod<uint32_t>(t.ggml_type);
            w.pod<uint64_t>(off);
            off = (off + t.data.size() + 31u) & ~std::size_t{31u};
        }
        w.pad_to(32);
        const std::size_t data_base = w.buf.size();
        std::size_t cur = 0;
        for (const auto& t : ts) {
            w.buf.resize(data_base + cur, std::byte{0});
            w.raw(t.data.data(), t.data.size());
            cur = (cur + t.data.size() + 31u) & ~std::size_t{31u};
        }
        w.write_to(gguf_path);
    }

    gguf::File gf(gguf_path);
    ModelConfig mcfg = nc::family().default_config();
    nc::family().parse_gguf(gf, "nemochonk", mcfg);

    std::vector<int32_t> prompt(30);
    for (int i = 0; i < 30; ++i) prompt[static_cast<std::size_t>(i)] = (i * 7 + 3) % k_vocab;

    auto run_cfg = [&](bool spill, int slots, int fs) {
        models::RuntimeConfig rcfg{};
        rcfg.model_path = gguf_path;
        rcfg.model = mcfg;
        rcfg.facts = gpu.facts;
        rcfg.profile = gpu::pick(gpu.facts, gpu::Preset::auto_pick);
        rcfg.profile.precision.kv = kv::Format::int8;
        rcfg.profile.is_embed_host = spill;
        rcfg.policy.wproj.assign(static_cast<std::size_t>(k_blocks), rcfg.profile.precision.dense);
        rcfg.policy.wo.assign(static_cast<std::size_t>(k_blocks), rcfg.profile.precision.dense);
        rcfg.policy.w13_expert.assign(static_cast<std::size_t>(k_blocks),
                                      rcfg.profile.precision.w13_expert);
        rcfg.policy.w2_expert.assign(static_cast<std::size_t>(k_blocks),
                                     rcfg.profile.precision.w2_expert);
        rcfg.max_ctx_tokens = 128;
        rcfg.cap_ctx_tokens = 128;
        rcfg.kv_grow = false;
        rcfg.use_cuda_graphs = true;
        if (spill) {
            rcfg.memory_plan.resolved_spill_mode = SpillMode::gpu;
            rcfg.memory_plan.has_spilled_experts = true;
            auto mk = [](int layer, int pv, int fslots, int ram) {
                gpu::LayerExpertPlan lp{};
                lp.layer = layer;
                lp.primary_vram_slots = pv;
                lp.fetch_scratch_slots = fslots;
                lp.ram_slots = ram;
                return lp;
            };
            rcfg.memory_plan.expert_layers = {
                mk(1, k_experts, 0, 0),
                mk(2, slots, fs, k_experts - slots),
                mk(3, slots, fs, k_experts - slots),
            };
        }

        nc::NemochonkRuntime rt(rcfg, edit::Plan{});
        const auto& rp = rt.resolved_policy();
        SEPPIA_TEST_EQ(rp.wproj.size(), static_cast<std::size_t>(k_blocks));
        SEPPIA_TEST_EQ(rp.w13_expert.size(), static_cast<std::size_t>(k_blocks));
        SEPPIA_TEST_EQ(rp.w2_expert.size(), static_cast<std::size_t>(k_blocks));
        for (int b = 0; b < k_blocks; ++b) {
            SEPPIA_TEST_CHECK(rp.wproj[static_cast<std::size_t>(b)] == weights::DenseFormat::iq3_xxs);
            SEPPIA_TEST_CHECK(rp.wo[static_cast<std::size_t>(b)] == weights::DenseFormat::iq3_xxs);
            SEPPIA_TEST_CHECK(rp.w13_expert[static_cast<std::size_t>(b)] ==
                              weights::ExpertFormat::iq3_xxs);
            SEPPIA_TEST_CHECK(rp.w2_expert[static_cast<std::size_t>(b)] ==
                              weights::ExpertFormat::iq3_xxs);
        }
        SEPPIA_TEST_CHECK(rp.embed ==
                          (spill ? weights::DenseFormat::bf16 : weights::DenseFormat::iq3_xxs));
        SEPPIA_TEST_CHECK(rp.head == weights::DenseFormat::iq3_xxs);
        SEPPIA_TEST_EQ(rp.is_embed_host, spill);

        models::PrefillRequest req{};
        req.tokens = prompt;
        const auto pr = rt.prefill(req);
        SEPPIA_TEST_EQ(pr.processed_tokens, static_cast<int>(prompt.size()));
        std::vector<float> pre_logits(static_cast<std::size_t>(k_vocab));
        rt.copy_logits_to_host(pr.last_logits_dev, pre_logits);
        const float* dec0 = rt.decode_logits(5, static_cast<int>(prompt.size()));
        std::vector<float> dec_logits(static_cast<std::size_t>(k_vocab));
        rt.copy_logits_to_host(dec0, dec_logits);
        for (float v : pre_logits) SEPPIA_TEST_CHECK(std::isfinite(v));
        for (float v : dec_logits) SEPPIA_TEST_CHECK(std::isfinite(v));
        return std::pair{std::move(pre_logits), std::move(dec_logits)};
    };

    const auto [ref_pre, ref_dec] = run_cfg(false, k_experts, 0);
    for (auto [slots, fs] : std::array<std::pair<int, int>, 2>{{{6, 0}, {0, 6}}}) {
        const auto [got_pre, got_dec] = run_cfg(true, slots, fs);
        double num_pre = 0.0, den_pre = 0.0;
        double num_dec = 0.0, den_dec = 0.0;
        for (std::size_t i = 0; i < ref_pre.size(); ++i) {
            const double dp = static_cast<double>(got_pre[i]) - static_cast<double>(ref_pre[i]);
            num_pre += dp * dp;
            den_pre += static_cast<double>(ref_pre[i]) * static_cast<double>(ref_pre[i]);
            const double dd = static_cast<double>(got_dec[i]) - static_cast<double>(ref_dec[i]);
            num_dec += dd * dd;
            den_dec += static_cast<double>(ref_dec[i]) * static_cast<double>(ref_dec[i]);
        }
        SEPPIA_TEST_CHECK(den_pre > 0.0 && std::sqrt(num_pre / den_pre) < 1e-3);
        SEPPIA_TEST_CHECK(den_dec > 0.0 && std::sqrt(num_dec / den_dec) < 1e-3);
    }

    {
        models::RuntimeConfig bcfg{};
        bcfg.model_path = gguf_path;
        bcfg.model = mcfg;
        bcfg.facts = gpu.facts;
        bcfg.profile = gpu::pick(gpu.facts, gpu::Preset::auto_pick);
        bcfg.profile.precision.kv = kv::Format::int8;
        bcfg.policy.wproj.assign(static_cast<std::size_t>(k_blocks), bcfg.profile.precision.dense);
        bcfg.policy.wo.assign(static_cast<std::size_t>(k_blocks), bcfg.profile.precision.dense);
        bcfg.policy.w13_expert.assign(static_cast<std::size_t>(k_blocks),
                                      bcfg.profile.precision.w13_expert);
        bcfg.policy.w2_expert.assign(static_cast<std::size_t>(k_blocks),
                                     bcfg.profile.precision.w2_expert);
        bcfg.max_ctx_tokens = 128;
        bcfg.cap_ctx_tokens = 128;
        bcfg.kv_grow = false;
        bcfg.use_cuda_graphs = true;

        nc::NemochonkRuntime rt(bcfg, edit::Plan{});
        models::PoolConfig pcfg{};
        pcfg.max_slots = 2;
        pcfg.reserved_kv_pages = 16;
        pcfg.initial_kv_pages = 16;
        pcfg.checkpoint_slots = 1;
        pcfg.max_spec_verify_rows = 8;
        rt.init_batch_pool(pcfg);

        const std::array<int, 2> slot_buckets{1, 2};
        const std::array<int, 2> verify_buckets{4, 8};
        rt.warm_batch_graphs(slot_buckets, verify_buckets);
        const std::size_t warmed = rt.step_graph_cache_size();
        SEPPIA_TEST_CHECK(warmed > 0);
        SEPPIA_TEST_CHECK(rt.step_graph_captures() > 0);

        const std::array<int32_t, 2> pages_s0{0, 1};
        const std::array<int32_t, 2> pages_s1{2, 3};
        rt.set_slot_pages(0, pages_s0);
        rt.set_slot_pages(1, pages_s1);
        for (int sid = 0; sid < 2; ++sid) {
            models::PrefillRequest preq{};
            preq.tokens = std::span<const int32_t>(prompt.data(), 8);
            preq.slot_id = sid;
            preq.page_ids = sid == 0 ? std::span<const int32_t>(pages_s0)
                                     : std::span<const int32_t>(pages_s1);
            preq.total_seq_tokens = 8;
            (void)rt.prefill(preq);
        }

        models::SlotSampling greedy{};
        greedy.params.temperature = 0.0f;
        std::array<models::SlotInput, 2> slots{};
        slots[0] = models::SlotInput{
            .slot_id = 0, .token_id = 5, .seq_tokens = 8, .draft_tokens = 0, .offset_rows = 0};
        slots[1] = models::SlotInput{
            .slot_id = 1, .token_id = 7, .seq_tokens = 8, .draft_tokens = 0, .offset_rows = 1};
        const std::array<models::SlotSampling, 2> samps{greedy, greedy};

        models::BatchRequest req_c1{};
        req_c1.bucket_slots = 1;
        req_c1.active_slots = 1;
        req_c1.total_rows = 1;
        req_c1.slots = std::span<const models::SlotInput>(slots.data(), 1);
        req_c1.sampling = std::span<const models::SlotSampling>(samps.data(), 1);
        req_c1.allow_graph = true;
        const models::BatchResult res_c1 = rt.step_batch(req_c1);
        SEPPIA_TEST_CHECK(!res_c1.was_graph_capture);
        SEPPIA_TEST_EQ(res_c1.slot_accepted_tokens.size(), std::size_t{1});
        SEPPIA_TEST_EQ(res_c1.slot_accepted_tokens[0], 1);

        slots[0].seq_tokens = 9;
        models::BatchRequest req_c2{};
        req_c2.bucket_slots = 2;
        req_c2.active_slots = 2;
        req_c2.total_rows = 2;
        req_c2.slots = slots;
        req_c2.sampling = samps;
        req_c2.allow_graph = true;
        const models::BatchResult res_c2 = rt.step_batch(req_c2);
        SEPPIA_TEST_CHECK(!res_c2.was_graph_capture);
        SEPPIA_TEST_EQ(res_c2.slot_accepted_tokens.size(), std::size_t{2});
        SEPPIA_TEST_EQ(res_c2.slot_accepted_tokens[0], 1);
        SEPPIA_TEST_EQ(res_c2.slot_accepted_tokens[1], 1);

        rt.clear_caches();
        SEPPIA_TEST_EQ(rt.step_graph_cache_size(), std::size_t{0});
        SEPPIA_TEST_THROWS(
            rt.warm_batch_graphs(slot_buckets, verify_buckets, std::size_t{1} << 60),
            admission::Exhausted);
        SEPPIA_TEST_EQ(rt.step_graph_cache_size(), std::size_t{0});
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool fast_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--fast") == 0) fast_mode = true;
    }
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("nemochonk_step_graph_and_mtp_rollback", [&] {
        GpuContext gpu;
        test_step_graph_key_and_io_fallback();
        test_stacked_proj_group_equivalence(fast_mode, gpu);
        test_stacked_proj_group_q8_0_equivalence(gpu);
        test_mtp_q4_s8tc_draft_head_graph_parity(gpu);
        test_dflash2_fused_tap_and_tree_compact_parity(gpu);
        test_mtp_step_graph_no_slot_overwrite(gpu);
        test_spilled_iq3_xxs_gguf_prefill_decode_and_policy(gpu);
    });
}
