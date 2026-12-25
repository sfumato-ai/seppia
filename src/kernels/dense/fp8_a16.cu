#include "kernels/dense/fp8_a16.cuh"

#include "kernels/dense/gemv_common.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::dense {
namespace {

using namespace fp8_a16;

WeightView make_weight_view(const weights::Dense& w) {
    return WeightView{
        .w0 = static_cast<const uint8_t*>(w.data),
        .s0 = static_cast<const float*>(w.scales),
        .w1 = nullptr,
        .s1 = nullptr,
        .row_map = w.row_map,
        .rows = w.rows,
        .cols = w.cols,
    };
}

WeightView make_pair_weight_view(const weights::Dense& w_gate, const weights::Dense& w_up) {
    if (w_up.data == nullptr) {
        SEPPIA_CHECK((w_gate.rows & 1) == 0, "dense::fp8_a16_swiglu: stacked rows must be even");
        const int half = w_gate.rows >> 1;
        const auto* base_w = static_cast<const uint8_t*>(w_gate.data);
        const auto* base_s = static_cast<const float*>(w_gate.scales);
        return WeightView{
            .w0 = base_w,
            .s0 = base_s,
            .w1 = base_w + static_cast<std::size_t>(half) * static_cast<std::size_t>(w_gate.cols),
            .s1 = base_s + half,
            .row_map = nullptr,
            .rows = half,
            .cols = w_gate.cols,
        };
    }
    SEPPIA_CHECK(w_gate.rows == w_up.rows && w_gate.cols == w_up.cols &&
                     w_up.format == weights::DenseFormat::fp8 &&
                     w_up.layout == weights::DenseLayout::row_major && w_up.scales != nullptr &&
                     w_up.row_map == nullptr,
                 "dense::fp8_a16_swiglu: mismatched gate/up FP8 weights");
    return WeightView{
        .w0 = static_cast<const uint8_t*>(w_gate.data),
        .s0 = static_cast<const float*>(w_gate.scales),
        .w1 = static_cast<const uint8_t*>(w_up.data),
        .s1 = static_cast<const float*>(w_up.scales),
        .row_map = nullptr,
        .rows = w_gate.rows,
        .cols = w_gate.cols,
    };
}

void validate_fp8_dense(const weights::Dense& w, bool allow_row_map) {
    weights::validate_dense(w, 0, allow_row_map);
    SEPPIA_CHECK(w.format == weights::DenseFormat::fp8 &&
                     w.layout == weights::DenseLayout::row_major && w.scales != nullptr,
                 "dense::fp8_a16: requires row_major DenseFormat::fp8 with row scales");
}

template <bool HasAdd, bool HasBias, bool DstIsF32>
void dispatch_residual_streams(const __nv_bfloat16* x, int m, const WeightView& wv,
                               const ResidualSpec& spec, const Fp8A16Workspace& ws,
                               const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    auto make_epi = [&](auto streams_c) {
        constexpr int k_s = decltype(streams_c)::value;
        return ScaledResidualAdd<HasAdd, HasBias, DstIsF32, k_s>{
            .dst = spec.dst,
            .stream_weights = spec.stream_weights,
            .rows = wv.rows,
            .stream_count = spec.stream_count,
            .add_bf16 = static_cast<const __nv_bfloat16*>(spec.add_bf16),
            .add_gate_logit = spec.add_gate_logit,
            .add_gate_is_f32 = spec.add_gate_is_f32,
            .bias_vec = spec.bias_vec,
        };
    };
    if (spec.stream_count == 1) {
        launch_epilogue(x, m, wv, wv.rows, make_epi(std::integral_constant<int, 1>{}), ws, facts,
                        paths, stream);
    } else if (spec.stream_count == 4) {
        launch_epilogue(x, m, wv, wv.rows, make_epi(std::integral_constant<int, 4>{}), ws, facts,
                        paths, stream);
    } else {
        launch_epilogue(x, m, wv, wv.rows, make_epi(std::integral_constant<int, 0>{}), ws, facts,
                        paths, stream);
    }
}

template <int M, l2::Evict Evict>
__global__ void __launch_bounds__(128, 4)
fp8_proj_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales,
                const int32_t* __restrict__ row_map, int rows, int cols,
                const __nv_bfloat16* __restrict__ xin, const int* __restrict__ segments, int nseg,
                float* __restrict__ out, uint32_t zero_opaque) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= rows) return;

    const int* seg_coh = pdl_coherent(segments);
    int in_idx = -1;
    for (int s = 0; s < nseg; ++s) {
        const int b = seg_coh[3 * s];
        const int e = seg_coh[3 * s + 1];
        if (row >= b && row < e) {
            in_idx = seg_coh[3 * s + 2];
            break;
        }
    }
    if (in_idx < 0) return;

    const int wr = (row_map != nullptr) ? ld_ro_weight_i32(row_map + row) : row;
    const uint8_t* wrp = w + static_cast<std::size_t>(wr) * static_cast<std::size_t>(cols);
    const uint64_t wpol = l2::policy<Evict>();
    const int phases = cols >> 8;

    uint2 cur = (phases > 0)
                    ? l2::ld_stream_u2_256b<Evict>(wrp + static_cast<std::size_t>(lane) * 8u, wpol)
                    : make_uint2(0u, 0u);
    pdl_wait_fenced(zero_opaque);
    pdl_launch_dependents();

    const __nv_bfloat16* const xbase =
        pdl_coherent(xin) + static_cast<std::size_t>(in_idx) * M * cols;
    float acc[M] = {};
#pragma unroll 1
    for (int ph = 0; ph < phases; ++ph) {
        uint2 nxt = make_uint2(0u, 0u);
        if (ph + 1 < phases) {
            nxt = l2::ld_stream_u2_256b<Evict>(
                wrp + (static_cast<std::size_t>(ph + 1) * 32u + lane) * 8u, wpol);
        }
        const float2 w0 = e4m3x2_word_to_f32x2(cur.x, false);
        const float2 w1 = e4m3x2_word_to_f32x2(cur.x, true);
        const float2 w2 = e4m3x2_word_to_f32x2(cur.y, false);
        const float2 w3 = e4m3x2_word_to_f32x2(cur.y, true);
        const std::size_t col = static_cast<std::size_t>(ph) * 256u + static_cast<std::size_t>(lane) * 8u;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4 xv = *reinterpret_cast<const uint4*>(
                xbase + static_cast<std::size_t>(m) * cols + col);
            float a = acc[m];
            a = fmaf(w0.x, bf16_lo_to_f32(xv.x), a);
            a = fmaf(w0.y, bf16_hi_to_f32(xv.x), a);
            a = fmaf(w1.x, bf16_lo_to_f32(xv.y), a);
            a = fmaf(w1.y, bf16_hi_to_f32(xv.y), a);
            a = fmaf(w2.x, bf16_lo_to_f32(xv.z), a);
            a = fmaf(w2.y, bf16_hi_to_f32(xv.z), a);
            a = fmaf(w3.x, bf16_lo_to_f32(xv.w), a);
            a = fmaf(w3.y, bf16_hi_to_f32(xv.w), a);
            acc[m] = a;
        }
        cur = nxt;
    }

    const float sc = ld_ro_weight_f32(scales + wr);
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float tot = warp_reduce_sum(acc[m]) * sc;
        if (lane == 0) out[static_cast<std::size_t>(m) * rows + row] = round_bf16(tot);
    }
}

template <int M, bool Tree, l2::Evict Evict>
__global__ void __launch_bounds__(128, 4)
fp8_proj_conv_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales, int rows,
                     int cols, const __nv_bfloat16* __restrict__ x, const float* __restrict__ conv_w,
                     float* __restrict__ conv_state, float* __restrict__ out,
                     float* __restrict__ conv_hist, const uint64_t* __restrict__ tree_mask,
                     uint32_t zero_opaque) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int c = static_cast<int>(blockIdx.x) * 4 + warp;
    if (c >= rows) return;

    const uint8_t* wrp = w + static_cast<std::size_t>(c) * static_cast<std::size_t>(cols);
    const uint64_t wpol = l2::policy<Evict>();
    const int phases = cols >> 8;

    uint2 cur = (phases > 0)
                    ? l2::ld_stream_u2_256b<Evict>(wrp + static_cast<std::size_t>(lane) * 8u, wpol)
                    : make_uint2(0u, 0u);
    pdl_wait_fenced(zero_opaque);
    pdl_launch_dependents();

    const __nv_bfloat16* const act = pdl_coherent(x);
    float acc[M] = {};
#pragma unroll 1
    for (int ph = 0; ph < phases; ++ph) {
        uint2 nxt = make_uint2(0u, 0u);
        if (ph + 1 < phases) {
            nxt = l2::ld_stream_u2_256b<Evict>(
                wrp + (static_cast<std::size_t>(ph + 1) * 32u + lane) * 8u, wpol);
        }
        const float2 w0 = e4m3x2_word_to_f32x2(cur.x, false);
        const float2 w1 = e4m3x2_word_to_f32x2(cur.x, true);
        const float2 w2 = e4m3x2_word_to_f32x2(cur.y, false);
        const float2 w3 = e4m3x2_word_to_f32x2(cur.y, true);
        const std::size_t col = static_cast<std::size_t>(ph) * 256u + static_cast<std::size_t>(lane) * 8u;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4 xv = *reinterpret_cast<const uint4*>(
                act + static_cast<std::size_t>(m) * cols + col);
            float a = acc[m];
            a = fmaf(w0.x, bf16_lo_to_f32(xv.x), a);
            a = fmaf(w0.y, bf16_hi_to_f32(xv.x), a);
            a = fmaf(w1.x, bf16_lo_to_f32(xv.y), a);
            a = fmaf(w1.y, bf16_hi_to_f32(xv.y), a);
            a = fmaf(w2.x, bf16_lo_to_f32(xv.z), a);
            a = fmaf(w2.y, bf16_hi_to_f32(xv.z), a);
            a = fmaf(w3.x, bf16_lo_to_f32(xv.w), a);
            a = fmaf(w3.y, bf16_hi_to_f32(xv.w), a);
            acc[m] = a;
        }
        cur = nxt;
    }

    const float sc = ld_ro_weight_f32(scales + c);
    float vals[M];
#pragma unroll
    for (int m = 0; m < M; ++m) vals[m] = warp_reduce_sum(acc[m]) * sc;

    if (lane == 0) {
        detail::ConvEpiState<M, Tree> epi{act, conv_w, pdl_coherent(conv_state), out, conv_hist,
                                         pdl_coherent(tree_mask)};
        epi.store_row(c, vals);
    }
}

template <int M>
void launch_fp8_proj_m(const void* xin_bf16, const weights::Dense& w, const int* segments,
                       int nseg, float* out, bool use_pdl, bool use_l2, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>((w.rows + 3) / 4));
    const auto* wp = static_cast<const uint8_t*>(w.data);
    const auto* sc = static_cast<const float*>(w.scales);
    const auto* xp = static_cast<const __nv_bfloat16*>(xin_bf16);
    if (use_l2) {
        CUDA_CHECK(pdl_launch(fp8_proj_kernel<M, l2::Evict::first>, grid, dim3(128), 0, stream,
                              use_pdl, wp, sc, w.row_map, w.rows, w.cols, xp, segments, nseg, out,
                              0u));
    } else {
        CUDA_CHECK(pdl_launch(fp8_proj_kernel<M, l2::Evict::none>, grid, dim3(128), 0, stream,
                              use_pdl, wp, sc, w.row_map, w.rows, w.cols, xp, segments, nseg, out,
                              0u));
    }
}

template <int M, bool Tree>
void launch_fp8_proj_conv_mt(const void* x_bf16, const weights::Dense& w, const float* conv_w,
                             float* conv_state, float* out, float* conv_hist,
                             const uint64_t* tree_mask, bool use_pdl, bool use_l2,
                             cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>((w.rows + 3) / 4));
    const auto* wp = static_cast<const uint8_t*>(w.data);
    const auto* sc = static_cast<const float*>(w.scales);
    const auto* xp = static_cast<const __nv_bfloat16*>(x_bf16);
    if (use_l2) {
        CUDA_CHECK(pdl_launch(fp8_proj_conv_kernel<M, Tree, l2::Evict::first>, grid, dim3(128), 0,
                              stream, use_pdl, wp, sc, w.rows, w.cols, xp, conv_w, conv_state, out,
                              conv_hist, tree_mask, 0u));
    } else {
        CUDA_CHECK(pdl_launch(fp8_proj_conv_kernel<M, Tree, l2::Evict::none>, grid, dim3(128), 0,
                              stream, use_pdl, wp, sc, w.rows, w.cols, xp, conv_w, conv_state, out,
                              conv_hist, tree_mask, 0u));
    }
}

}  // namespace

bool supports_fp8_a16(const weights::Dense& w, int m) noexcept {
    return m >= 1 && m <= k_fp8_a16_max_m && w.format == weights::DenseFormat::fp8 &&
           w.layout == weights::DenseLayout::row_major && w.data != nullptr &&
           w.scales != nullptr && w.rows > 0 && w.cols > 0 && (w.cols % 16) == 0;
}

std::size_t fp8_a16_scratch_bytes(int rows, int cols, int m, const gpu::Facts& facts,
                                  bool pair_rows) noexcept {
    if (rows <= 0 || cols <= 0 || m <= 1) return 0;
    const int eff_m = std::min(m, k_fp8_a16_max_m);
    return split_k_bytes(rows, cols, eff_m, facts.sms, pair_rows, false, facts.has_clusters);
}

void fp8_a16_bf16(const void* x_bf16, int m, const weights::Dense& w, void* out_bf16, int out_ld,
                  const Fp8A16Workspace& ws, const gpu::Facts& facts, const gpu::Paths& paths,
                  Stream stream, DenseEpilogue epi) {
    SEPPIA_CHECK(x_bf16 != nullptr && out_bf16 != nullptr && m > 0,
                 "dense::fp8_a16_bf16: invalid argument");
    validate_fp8_dense(w, true);
    const int ld = (out_ld > 0) ? out_ld : w.rows;
    SEPPIA_CHECK(ld >= w.rows, "dense::fp8_a16_bf16: out_ld < w.rows");
    const WeightView wv = make_weight_view(w);
    const auto* xp = static_cast<const __nv_bfloat16*>(x_bf16);
    auto* dst = static_cast<uint16_t*>(out_bf16);
    if (m > k_fp8_a16_max_m) note_fallback_once("m_gt_32_chunked");
    for (int off = 0; off < m; off += k_fp8_a16_max_m) {
        const int cur = std::min(k_fp8_a16_max_m, m - off);
        uint16_t* dst_off = dst + static_cast<std::size_t>(off) * ld;
        const __nv_bfloat16* x_off = xp + static_cast<std::size_t>(off) * w.cols;
        if (epi.kind == DenseEpilogueKind::add_residual) {
            StoreBf16<DenseEpilogueKind::add_residual> out_epi{dst_off, ld, 0.0f};
            launch_epilogue(x_off, cur, wv, w.rows, out_epi, ws, facts, paths, stream);
        } else if (epi.kind == DenseEpilogueKind::squared_relu_tanh) {
            StoreBf16<DenseEpilogueKind::squared_relu_tanh> out_epi{dst_off, ld, epi.act_clamp};
            launch_epilogue(x_off, cur, wv, w.rows, out_epi, ws, facts, paths, stream);
        } else {
            StoreBf16<DenseEpilogueKind::none> out_epi{dst_off, ld, 0.0f};
            launch_epilogue(x_off, cur, wv, w.rows, out_epi, ws, facts, paths, stream);
        }
    }
}

void fp8_a16_f32(const void* x_bf16, int m, const weights::Dense& w, float* out_f32, int out_ld,
                 bool round_to_bf16, float logit_softcap, const Fp8A16Workspace& ws,
                 const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(x_bf16 != nullptr && out_f32 != nullptr && m > 0,
                 "dense::fp8_a16_f32: invalid argument");
    validate_fp8_dense(w, true);
    const int ld = (out_ld > 0) ? out_ld : w.rows;
    SEPPIA_CHECK(ld >= w.rows, "dense::fp8_a16_f32: out_ld < w.rows");
    const WeightView wv = make_weight_view(w);
    const auto* xp = static_cast<const __nv_bfloat16*>(x_bf16);
    if (m > k_fp8_a16_max_m) note_fallback_once("m_gt_32_chunked");
    for (int off = 0; off < m; off += k_fp8_a16_max_m) {
        const int cur = std::min(k_fp8_a16_max_m, m - off);
        StoreF32 epi{out_f32 + static_cast<std::size_t>(off) * ld, ld, round_to_bf16, logit_softcap};
        launch_epilogue(xp + static_cast<std::size_t>(off) * w.cols, cur, wv, w.rows, epi, ws,
                        facts, paths, stream);
    }
}

void fp8_a16_swiglu_bf16(const void* x_bf16, int m, const weights::Dense& w_gate,
                         const weights::Dense& w_up, void* out_bf16, int out_ld,
                         const Fp8A16Workspace& ws, const gpu::Facts& facts,
                         const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(x_bf16 != nullptr && out_bf16 != nullptr && m > 0,
                 "dense::fp8_a16_swiglu_bf16: invalid argument");
    validate_fp8_dense(w_gate, false);
    const WeightView wv = make_pair_weight_view(w_gate, w_up);
    const int ld = (out_ld > 0) ? out_ld : wv.rows;
    SEPPIA_CHECK(ld >= wv.rows, "dense::fp8_a16_swiglu_bf16: out_ld < out_rows");
    const auto* xp = static_cast<const __nv_bfloat16*>(x_bf16);
    auto* dst = static_cast<uint16_t*>(out_bf16);
    if (m > k_fp8_a16_max_m) note_fallback_once("m_gt_32_chunked");
    for (int off = 0; off < m; off += k_fp8_a16_max_m) {
        const int cur = std::min(k_fp8_a16_max_m, m - off);
        SwiGlu epi{dst + static_cast<std::size_t>(off) * ld, ld};
        launch_epilogue(xp + static_cast<std::size_t>(off) * wv.cols, cur, wv, wv.rows, epi, ws,
                        facts, paths, stream);
    }
}

void fp8_a16_silu_tail(const void* x_bf16, int m, const weights::Dense& w, const SiluQ8Spec& spec,
                       void* silu_bf16_out, float* tail_out, const Fp8A16Workspace& ws,
                       const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(x_bf16 != nullptr && silu_bf16_out != nullptr && m > 0 && spec.silu_rows > 0 &&
                     spec.tail_rows >= 0 && (spec.silu_rows + spec.tail_rows) == w.rows,
                 "dense::fp8_a16_silu_tail: invalid argument");
    validate_fp8_dense(w, true);
    const WeightView wv = make_weight_view(w);
    const auto* xp = static_cast<const __nv_bfloat16*>(x_bf16);
    auto* silu_u16 = static_cast<uint16_t*>(silu_bf16_out);
    if (m > k_fp8_a16_max_m) note_fallback_once("m_gt_32_chunked");
    for (int off = 0; off < m; off += k_fp8_a16_max_m) {
        const int cur = std::min(k_fp8_a16_max_m, m - off);
        SiluTail epi{
            .silu_dst = silu_u16 + static_cast<std::size_t>(off) * spec.silu_rows,
            .tail_dst = tail_out ? (tail_out + static_cast<std::size_t>(off) * spec.tail_rows) : nullptr,
            .silu_rows = spec.silu_rows,
            .tail_rows = spec.tail_rows,
            .pre_scale = spec.pre_scale,
            .tail_scale = spec.tail_scale,
        };
        launch_epilogue(xp + static_cast<std::size_t>(off) * w.cols, cur, wv, w.rows, epi, ws,
                        facts, paths, stream);
    }
}

void fp8_a16_sigmoid_gate_add(const void* x_bf16, int m, const weights::Dense& w,
                              const SigmoidGateSpec& spec, const Fp8A16Workspace& ws,
                              const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(x_bf16 != nullptr && spec.dst != nullptr && spec.gate_logit != nullptr && m > 0 &&
                     spec.gate_stride > 0,
                 "dense::fp8_a16_sigmoid_gate_add: invalid argument");
    validate_fp8_dense(w, true);
    const int ld = (spec.ld > 0) ? spec.ld : w.rows;
    SEPPIA_CHECK(ld >= w.rows, "dense::fp8_a16_sigmoid_gate_add: ld < w.rows");
    const WeightView wv = make_weight_view(w);
    const auto* xp = static_cast<const __nv_bfloat16*>(x_bf16);
    if (m > k_fp8_a16_max_m) note_fallback_once("m_gt_32_chunked");
    for (int off = 0; off < m; off += k_fp8_a16_max_m) {
        const int cur = std::min(k_fp8_a16_max_m, m - off);
        void* dst_off =
            spec.dst_is_f32
                ? static_cast<void*>(static_cast<float*>(spec.dst) +
                                     static_cast<std::size_t>(off) * ld)
                : static_cast<void*>(static_cast<uint16_t*>(spec.dst) +
                                     static_cast<std::size_t>(off) * ld);
        const void* gate_off =
            spec.gate_is_f32
                ? static_cast<const void*>(static_cast<const float*>(spec.gate_logit) +
                                           static_cast<std::size_t>(off) * spec.gate_stride)
                : static_cast<const void*>(static_cast<const uint16_t*>(spec.gate_logit) +
                                           static_cast<std::size_t>(off) * spec.gate_stride);
        SigmoidGateAdd epi{
            .dst = dst_off,
            .gate_logit = gate_off,
            .gate_stride = spec.gate_stride,
            .ld = ld,
            .dst_is_f32 = spec.dst_is_f32,
            .gate_is_f32 = spec.gate_is_f32,
            .add_to_dst = spec.add_to_dst,
        };
        launch_epilogue(xp + static_cast<std::size_t>(off) * w.cols, cur, wv, w.rows, epi, ws,
                        facts, paths, stream);
    }
}

void fp8_a16_gated_mix(const void* x_bf16, const void* xn_bf16, int m, const weights::Dense& w,
                       const GatedMixSpec& spec, void* out_bf16, const Fp8A16Workspace& ws,
                       const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(x_bf16 != nullptr && xn_bf16 != nullptr && out_bf16 != nullptr && m > 0 &&
                     spec.groups == 4 && spec.group_dim > 0 &&
                     spec.groups * spec.group_dim == w.rows && !spec.emit_q8,
                 "dense::fp8_a16_gated_mix: invalid argument");
    validate_fp8_dense(w, false);
    const WeightView wv = make_weight_view(w);
    const auto* xp = static_cast<const __nv_bfloat16*>(x_bf16);
    const auto* xn = static_cast<const __nv_bfloat16*>(xn_bf16);
    auto* dst = static_cast<uint16_t*>(out_bf16);
    auto* tap = static_cast<uint16_t*>(spec.tap_out);
    if (m > k_fp8_a16_max_m) note_fallback_once("m_gt_32_chunked");
    for (int off = 0; off < m; off += k_fp8_a16_max_m) {
        const int cur = std::min(k_fp8_a16_max_m, m - off);
        GatedMix epi{
            .dst = dst + static_cast<std::size_t>(off) * spec.group_dim,
            .xn = xn + static_cast<std::size_t>(off) * 4u * spec.group_dim,
            .tap_out = tap ? (tap + static_cast<std::size_t>(off) * spec.tap_row_elems) : nullptr,
            .tap_row_elems = spec.tap_row_elems,
            .tap_col_offset = spec.tap_col_offset,
            .group_dim = spec.group_dim,
        };
        launch_epilogue(xp + static_cast<std::size_t>(off) * w.cols, cur, wv, spec.group_dim, epi,
                        ws, facts, paths, stream);
    }
}

void fp8_a16_scaled_residual_add(const void* x_bf16, int m, const weights::Dense& w,
                                 const ResidualSpec& spec, const Fp8A16Workspace& ws,
                                 const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(x_bf16 != nullptr && spec.dst != nullptr && spec.stream_weights != nullptr &&
                     m > 0 && spec.stream_count > 0 &&
                     ((spec.add_bf16 == nullptr) == (spec.add_gate_logit == nullptr)),
                 "dense::fp8_a16_scaled_residual_add: invalid argument");
    validate_fp8_dense(w, true);
    const WeightView wv = make_weight_view(w);
    const auto* xp = static_cast<const __nv_bfloat16*>(x_bf16);
    const bool has_add = (spec.add_bf16 != nullptr);
    const bool has_bias = (spec.bias_vec != nullptr);
    if (m > k_fp8_a16_max_m) note_fallback_once("m_gt_32_chunked");
    for (int off = 0; off < m; off += k_fp8_a16_max_m) {
        const int cur = std::min(k_fp8_a16_max_m, m - off);
        ResidualSpec slice = spec;
        const std::size_t dst_stride =
            static_cast<std::size_t>(spec.stream_count) * static_cast<std::size_t>(w.rows);
        slice.dst = spec.dst_is_f32
                        ? static_cast<void*>(static_cast<float*>(spec.dst) +
                                             static_cast<std::size_t>(off) * dst_stride)
                        : static_cast<void*>(static_cast<uint16_t*>(spec.dst) +
                                             static_cast<std::size_t>(off) * dst_stride);
        slice.stream_weights =
            spec.stream_weights + static_cast<std::size_t>(off) * spec.stream_count;
        if (has_add) {
            slice.add_bf16 = static_cast<const uint16_t*>(spec.add_bf16) +
                             static_cast<std::size_t>(off) * w.rows;
            slice.add_gate_logit =
                spec.add_gate_is_f32
                    ? static_cast<const void*>(static_cast<const float*>(spec.add_gate_logit) + off)
                    : static_cast<const void*>(static_cast<const uint16_t*>(spec.add_gate_logit) +
                                               off);
        }
        const __nv_bfloat16* x_slice = xp + static_cast<std::size_t>(off) * w.cols;
        if (spec.dst_is_f32) {
            if (has_add && has_bias) {
                dispatch_residual_streams<true, true, true>(x_slice, cur, wv, slice, ws, facts,
                                                            paths, stream);
            } else if (has_add) {
                dispatch_residual_streams<true, false, true>(x_slice, cur, wv, slice, ws, facts,
                                                             paths, stream);
            } else if (has_bias) {
                dispatch_residual_streams<false, true, true>(x_slice, cur, wv, slice, ws, facts,
                                                             paths, stream);
            } else {
                dispatch_residual_streams<false, false, true>(x_slice, cur, wv, slice, ws, facts,
                                                              paths, stream);
            }
        } else {
            if (has_add && has_bias) {
                dispatch_residual_streams<true, true, false>(x_slice, cur, wv, slice, ws, facts,
                                                             paths, stream);
            } else if (has_add) {
                dispatch_residual_streams<true, false, false>(x_slice, cur, wv, slice, ws, facts,
                                                              paths, stream);
            } else if (has_bias) {
                dispatch_residual_streams<false, true, false>(x_slice, cur, wv, slice, ws, facts,
                                                              paths, stream);
            } else {
                dispatch_residual_streams<false, false, false>(x_slice, cur, wv, slice, ws, facts,
                                                               paths, stream);
            }
        }
    }
}

namespace detail {

void fp8_a16_proj(const void* xin_bf16, int m, const weights::Dense& w, const int* segments,
                  int nseg, float* out, const gpu::Facts& facts, const gpu::Paths& paths,
                  Stream stream) {
    validate_fp8_dense(w, true);
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    dispatch_m(m, "dense::proj: m must be in 1..8", [&](auto mc) {
        launch_fp8_proj_m<decltype(mc)::value>(xin_bf16, w, segments, nseg, out, use_pdl, use_l2,
                                               stream);
    });
}

void fp8_a16_proj_conv(const void* x_bf16, int m, const weights::Dense& w, const float* conv_w,
                       float* conv_state, float* out, float* conv_hist, const uint64_t* tree_mask,
                       const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    validate_fp8_dense(w, false);
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    const bool is_tree = (tree_mask != nullptr && m > 1);
    dispatch_m(m, "dense::proj_conv: m must be in 1..8", [&](auto mc) {
        constexpr int k_m = decltype(mc)::value;
        if (is_tree) {
            launch_fp8_proj_conv_mt<k_m, true>(x_bf16, w, conv_w, conv_state, out, conv_hist,
                                               tree_mask, use_pdl, use_l2, stream);
        } else {
            launch_fp8_proj_conv_mt<k_m, false>(x_bf16, w, conv_w, conv_state, out, conv_hist,
                                                nullptr, use_pdl, use_l2, stream);
        }
    });
}

}  // namespace detail

}  // namespace seppia::kernels::dense
