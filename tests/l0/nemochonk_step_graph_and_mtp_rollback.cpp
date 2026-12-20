#include "core/arena.h"
#include "core/convert.h"
#include "core/graph.h"
#include "core/heap.h"
#include "l0_common.h"
#include "models/nemochonk/internal.h"
#include "models/nemochonk/load.h"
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
                                static_cast<uint16_t>(nc::k_step_device_drafts),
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
    });
}
