#include "nn/linear.h"

#include "core/check.h"
#include "core/math.h"
#include "core/perf.h"
#include "cuda/check.h"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "nn/internal.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace seppia::nn {
namespace {

void copy_unpad_bf16(Bf16* dst, const Bf16* src, int rows, int cols, int src_ld, Stream stream) {
    const std::size_t row_bytes = static_cast<std::size_t>(cols) * sizeof(Bf16);
    CUDA_CHECK(cudaMemcpy2DAsync(dst, row_bytes, src,
                                 static_cast<std::size_t>(src_ld) * sizeof(Bf16), row_bytes,
                                 static_cast<std::size_t>(rows), cudaMemcpyDeviceToDevice, stream));
}

template <class T>
void zero_pad_tail(T* base, int valid_rows, int pad_rows, int row_elems, Stream stream) {
    if (pad_rows <= valid_rows) return;
    CUDA_CHECK(cudaMemsetAsync(
        base + static_cast<std::size_t>(valid_rows) * row_elems, 0,
        static_cast<std::size_t>(pad_rows - valid_rows) * row_elems * sizeof(T), stream));
}

bool can_block_scaled_lt(const weights::Dense& w, int step, const gpu::Facts& facts) noexcept {
    if (w.format == weights::QuantFormat::nvfp4) {
        return facts.has_block_scaled_mma && kernels::blas::supports_nvfp4_gemm();
    }
    return kernels::dense::supports_mxfp8_cublaslt_shape(w, step, facts) &&
           kernels::blas::supports_mxfp8_gemm();
}

bool is_unexpected_dequant_fallback(const weights::Dense& w, int step,
                                    const gpu::Facts& facts) noexcept {
    if (w.format == weights::QuantFormat::bf16) return false;
    const bool is_block_scaled_fmt = weights::has_cap(w.format, weights::QuantCap::block_scaled);
    const int w8a8_min_m = (w.format == weights::QuantFormat::int8) ? 33 : 64;
    const bool expect_w8a8 =
        w.row_map == nullptr && w.rows >= 512 && (w.cols % 32) == 0 &&
        ((w.format == weights::QuantFormat::int8 && w.cols >= 512 &&
          w.layout == weights::DenseLayout::row_major && w.scales != nullptr &&
          w.zeros == nullptr && w.group_elems == 0 &&
          (w.data == nullptr || (reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u)) ||
         (w.format != weights::QuantFormat::int8 && w.cols >= 1024 &&
          supports_row_dequant_8bit_format(w)));
    const bool expect_prefill_fast =
        (facts.has_fp8 && step >= 64 && w.rows >= 64 && w.cols >= 256 && (w.cols % 16) == 0 &&
         (w.format == weights::QuantFormat::fp8 || supports_row_dequant_8bit_format(w))) ||
        (facts.cc_major >= 8 && step >= w8a8_min_m && expect_w8a8);
    return step <= kernels::dense::k_max_decode_m ||
           (w.format == weights::QuantFormat::exl3 && step < 64 &&
            kernels::dense::supports_gemv(w, 1)) ||
           (facts.has_block_scaled_mma && is_block_scaled_fmt) || expect_prefill_fast ||
           w.row_map != nullptr;
}

bool can_fuse_epilogue(LinearPath path, const Linear& lin) noexcept {
    if (lin.has_bias()) return false;
    switch (path) {
        case LinearPath::gemv:
            return lin.w.format != weights::QuantFormat::exl3;
        case LinearPath::mx_mma:
        case LinearPath::fp8_a16:
        case LinearPath::block_gemm_120a:
        case LinearPath::small_gemm_q8:
            return true;
        case LinearPath::bf16_row1:
        case LinearPath::mxfp8_lt:
        case LinearPath::nvfp4_lt:
        case LinearPath::native_fp8:
        case LinearPath::native_wide:
        case LinearPath::q8_tc:
        case LinearPath::fp8_dequant:
        case LinearPath::w8a8:
        case LinearPath::bf16_dequant:
            return false;
    }
    SEPPIA_UNREACHABLE();
}

bool uses_prequant_act(LinearPath path, const weights::Dense& w,
                       const QuantAct* prefill_act) noexcept {
    if (prefill_act == nullptr || !prefill_act->valid()) return false;
    switch (path) {
        case LinearPath::mxfp8_lt:
            return prefill_act->kind == weights::ActMode::mxfp8;
        case LinearPath::nvfp4_lt:
            return prefill_act->kind == weights::ActMode::nvfp4;
        case LinearPath::native_fp8:
        case LinearPath::fp8_dequant:
            return prefill_act->kind == weights::ActMode::fp8;
        case LinearPath::w8a8:
            return prefill_act->kind == weights::ActMode::int8;
        case LinearPath::q8_tc:
            return prefill_act->kind == weights::ActMode::q8_tc;
        case LinearPath::small_gemm_q8:
            return prefill_act->kind == weights::ActMode::q8_small &&
                   (!kernels::dense::q8_1_needs_sum(w.format) || prefill_act->has_sum);
        case LinearPath::bf16_row1:
        case LinearPath::block_gemm_120a:
        case LinearPath::mx_mma:
        case LinearPath::fp8_a16:
        case LinearPath::gemv:
        case LinearPath::native_wide:
        case LinearPath::bf16_dequant:
            return false;
    }
    SEPPIA_UNREACHABLE();
}

void apply_post_epilogue(const Linear& lin, Ctx& c, Tensor<Bf16> gemm_dst, Tensor<Bf16> slice_dst,
                         Tensor<Bf16> y_tmp, int n, detail::OutKind out_kind,
                         kernels::dense::DenseEpilogue epi, bool fuse_add_h, bool fuse_sqrelu) {
    if (lin.has_bias()) {
        kernels::norm::add_bias(detail::as_bf16(gemm_dst.data), detail::as_bf16(lin.bias), n,
                                lin.out_features(), c.stream);
    }
    if (epi.kind == kernels::dense::DenseEpilogueKind::squared_relu_tanh && !fuse_sqrelu) {
        kernels::norm::squared_relu_tanh(detail::as_bf16(gemm_dst.data), gemm_dst.numel(),
                                         epi.act_clamp, c.stream);
    }
    if (out_kind == detail::OutKind::add_h && !fuse_add_h) add_inplace(c, slice_dst, y_tmp);
}

void run_bf16_fallback_chunk(const Linear& lin, Ctx& c, Tensor<const Bf16> in, Tensor<Bf16> gemm_dst,
                             int n, const void* w_bf16, bool dequant_w, bool pad_bf16_n,
                             int bf16_n_pad, Workspace blas_ws, const gpu::Facts& facts,
                             const gpu::Paths& paths) {
    const int in_cols = lin.in_features();
    const int out_cols = lin.out_features();
    auto fb_sc = c.scope();
    const void* w_ptr = w_bf16;
    if (dequant_w) {
        auto w_tmp = c.alloc<Bf16>(out_cols, in_cols);
        kernels::dense::dequant_rows(lin.w, w_tmp.data, c.stream);
        w_ptr = w_tmp.data;
    }
    auto y_pad = pad_bf16_n ? c.alloc<Bf16>(n, bf16_n_pad) : Tensor<Bf16>{};
    Tensor<Bf16> out_mat = pad_bf16_n ? y_pad : gemm_dst;
    const int n_gemm = pad_bf16_n ? bf16_n_pad : out_cols;
    kernels::blas::bf16_gemm(in.data, in_cols, w_ptr, in_cols, out_mat.data, n_gemm, false, n,
                             n_gemm, in_cols, blas_ws.data, blas_ws.bytes, c.stream,
                             paths.prefill_gemm, facts.sms);
    if (pad_bf16_n) copy_unpad_bf16(gemm_dst.data, y_pad.data, n, out_cols, bf16_n_pad, c.stream);
}

void run_gemv_chunk(const Linear& lin, Ctx& c, Tensor<const Bf16> in, int n,
                    detail::OutKind out_kind, Tensor<Bf16> slice_dst, Tensor<float> y_f32,
                    Workspace exl3_ws, Tensor<Bf16> y_tmp, kernels::dense::DenseEpilogue req_epi,
                    kernels::dense::DenseEpilogue kernel_epi, bool fuse_add_h, bool fuse_sqrelu,
                    const gpu::Facts& facts, const gpu::Paths& paths) {
    const int in_cols = lin.in_features();
    const int out_cols = lin.out_features();
    if (out_kind == detail::OutKind::write_y || fuse_add_h) {
        if (lin.w.format == weights::QuantFormat::exl3) {
            kernels::dense::exl3_gemv(in.data, n, lin.w, nullptr, slice_dst.data, exl3_ws.data,
                                      exl3_ws.bytes, facts.sms, c.stream);
        } else {
            kernels::dense::gemv_bf16(in.data, n, in_cols, lin.w, slice_dst.data, facts, paths,
                                      c.stream, kernel_epi, c.q8_ws);
        }
        if (lin.has_bias()) {
            kernels::norm::add_bias(detail::as_bf16(slice_dst.data), detail::as_bf16(lin.bias), n,
                                    out_cols, c.stream);
        }
        if (req_epi.kind == kernels::dense::DenseEpilogueKind::squared_relu_tanh && !fuse_sqrelu) {
            kernels::norm::squared_relu_tanh(detail::as_bf16(slice_dst.data), slice_dst.numel(),
                                             req_epi.act_clamp, c.stream);
        }
        return;
    }
    if (lin.w.format == weights::QuantFormat::exl3) {
        kernels::dense::exl3_gemv(in.data, n, lin.w, y_f32.data, nullptr, exl3_ws.data,
                                  exl3_ws.bytes, facts.sms, c.stream);
    } else {
        kernels::dense::gemv(in.data, n, in_cols, lin.w, y_f32.data, facts, paths, c.stream,
                             c.q8_ws);
    }
    if (lin.has_bias()) {
        kernels::norm::f32_to_bf16(y_f32.data, detail::as_bf16(y_tmp.data), y_f32.numel(),
                                   c.stream);
        kernels::norm::add_bias(detail::as_bf16(y_tmp.data), detail::as_bf16(lin.bias), n, out_cols,
                                c.stream);
        add_inplace(c, slice_dst, y_tmp);
    } else {
        kernels::norm::add_f32_to_bf16(detail::as_bf16(slice_dst.data), y_f32.data, y_f32.numel(),
                                       c.stream);
    }
}

void run_linear(const Linear& lin, Ctx& c, RmsNormRef norm, Tensor<const Bf16> x,
                detail::OutKind out_kind, Tensor<Bf16> dst_buf, const QuantAct* prefill_act,
                kernels::dense::DenseEpilogue epi = {}) {
    if (epi.kind == kernels::dense::DenseEpilogueKind::add_residual) {
        out_kind = detail::OutKind::add_h;
        epi = {};
    }
    SEPPIA_CHECK(!(out_kind == detail::OutKind::add_h &&
                   epi.kind != kernels::dense::DenseEpilogueKind::none),
                 "nn::Linear: cannot combine add_to with activation epilogue");
    SEPPIA_CHECK(!norm.active() || prefill_act == nullptr,
                 "nn::Linear: prefill_act cannot be combined with fused RmsNorm");
    const int rows = x.rows;
    const int in_cols = lin.in_features();
    const int out_cols = lin.out_features();
    if (x.cols != in_cols) throw std::invalid_argument("Linear: input cols mismatch");
    if (dst_buf.rows != rows || dst_buf.cols != out_cols) {
        throw std::invalid_argument(out_kind == detail::OutKind::write_y
                                        ? "Linear::forward: output shape mismatch"
                                        : "Linear::add_to: hidden shape mismatch");
    }
    if (rows <= 0 || in_cols <= 0 || out_cols <= 0) return;

    const bool has_prefill_act = (prefill_act != nullptr && prefill_act->valid());
    if (has_prefill_act) {
        SEPPIA_CHECK(prefill_act->rows == rows && prefill_act->cols == in_cols,
                     "nn::Linear: prefill_act shape mismatch");
        if (!c.is_measuring()) {
            SEPPIA_CHECK(prefill_act->data != nullptr, "nn::Linear: null prefill_act data");
        }
    }

    const gpu::Facts& facts = detail::resolve_facts(lin.facts);
    const gpu::Paths& paths = detail::resolve_paths(lin.paths);
    const int init_step = has_prefill_act ? rows : detail::effective_chunk(rows, lin.chunk_rows);
    const bool x_aligned16 =
        c.is_measuring() || norm.active() || (reinterpret_cast<std::uintptr_t>(x.data) & 15u) == 0u;
    const bool allow_block_scaled_lt =
        c.is_measuring() ? true : can_block_scaled_lt(lin.w, init_step, facts);
    const LinearStepPlan plan =
        pick_linear_step({.w = lin.w,
                          .rows = rows,
                          .facts = facts,
                          .paths = paths,
                          .x_aligned16 = x_aligned16,
                          .prefill_act = has_prefill_act ? prefill_act : nullptr,
                          .allow_block_scaled_lt = allow_block_scaled_lt,
                          .allow_native_wide = lin.allow_native_wide,
                          .prefer_a16_decode = lin.prefer_a16_decode},
                         lin.chunk_rows);
    const int step = plan.step;
    const LinearPath path = plan.path;

    const bool reuse_prequant = uses_prequant_act(path, lin.w, has_prefill_act ? prefill_act : nullptr);
    if (has_prefill_act && !reuse_prequant) {
        SEPPIA_CHECK(prefill_act->has_bf16_source, "nn::Linear: fallback requires valid BF16 source");
    }

    const bool fuse_epi = can_fuse_epilogue(path, lin);
    const bool fuse_add_h = (out_kind == detail::OutKind::add_h) && fuse_epi;
    const bool fuse_sqrelu = (epi.kind == kernels::dense::DenseEpilogueKind::squared_relu_tanh) &&
                             (out_kind == detail::OutKind::write_y) && fuse_epi;
    const kernels::dense::DenseEpilogue kernel_epi =
        fuse_add_h ? kernels::dense::DenseEpilogue{.kind = kernels::dense::DenseEpilogueKind::add_residual}
                   : (fuse_sqrelu ? epi : kernels::dense::DenseEpilogue{});
    const bool need_y_tmp =
        out_kind == detail::OutKind::add_h && !fuse_add_h &&
        (path != LinearPath::gemv || lin.has_bias());

    auto require_bf16_source = [&]() {
        SEPPIA_CHECK(x.data != nullptr && (prefill_act == nullptr || prefill_act->has_bf16_source),
                     "nn::Linear: fallback requires valid BF16 source");
    };

    auto prepare_input = [&](int r0, int n, Tensor<Bf16>& norm_tmp) -> Tensor<const Bf16> {
        Tensor<const Bf16> in = (x.data != nullptr) ? x.slice(r0, n) : Tensor<const Bf16>{};
        if (norm.active()) {
            norm.apply(c, in, norm_tmp);
            in = norm_tmp;
        }
        return in;
    };

    auto outer = c.scope();
    switch (path) {
        case LinearPath::bf16_row1: {
            for (int r0 = 0; r0 < rows; r0 += step) {
                auto tmp = c.scope();
                const int n = std::min(step, rows - r0);
                auto norm_tmp = norm.active() ? c.alloc<Bf16>(n, in_cols) : Tensor<Bf16>{};
                auto y_tmp = need_y_tmp ? c.alloc<Bf16>(n, out_cols) : Tensor<Bf16>{};
                if (c.is_measuring()) continue;
                auto in = prepare_input(r0, n, norm_tmp);
                auto slice_dst = dst_buf.slice(r0, n);
                auto gemm_dst = (out_kind == detail::OutKind::write_y) ? slice_dst : y_tmp;
                require_bf16_source();
                kernels::dense::bf16_row1_dot(in.data, n, lin.w, gemm_dst.data, c.stream);
                apply_post_epilogue(lin, c, gemm_dst, slice_dst, y_tmp, n, out_kind, epi, false,
                                    false);
            }
            return;
        }
        case LinearPath::gemv: {
            const int gemv_max_m =
                (lin.w.format == weights::QuantFormat::exl3) ? 16 : kernels::dense::k_max_decode_m;
            const bool need_y_f32 = (out_kind != detail::OutKind::write_y) && !fuse_add_h;
            for (int r0 = 0; r0 < rows; r0 += step) {
                auto tmp = c.scope();
                const int n = std::min(step, rows - r0);
                const int gemv_n = std::min(n, gemv_max_m);
                auto norm_tmp = norm.active() ? c.alloc<Bf16>(n, in_cols) : Tensor<Bf16>{};
                auto y_f32 = need_y_f32 ? c.alloc<float>(gemv_n, out_cols) : Tensor<float>{};
                std::size_t exl3_ws_bytes = 0;
                if (lin.w.format == weights::QuantFormat::exl3) {
                    exl3_ws_bytes = kernels::dense::exl3_gemv_scratch_bytes(gemv_n, lin.w, facts.sms);
                    const int rem = n % gemv_max_m;
                    if (n > gemv_max_m && rem != 0) {
                        exl3_ws_bytes = std::max(
                            exl3_ws_bytes,
                            kernels::dense::exl3_gemv_scratch_bytes(rem, lin.w, facts.sms));
                    }
                }
                auto exl3_ws = exl3_ws_bytes > 0 ? c.alloc_ws(exl3_ws_bytes) : Workspace{};
                auto y_tmp = need_y_tmp ? c.alloc<Bf16>(gemv_n, out_cols) : Tensor<Bf16>{};
                if (c.is_measuring()) continue;
                auto in = prepare_input(r0, n, norm_tmp);
                auto slice_dst = dst_buf.slice(r0, n);
                require_bf16_source();
                for (int g0 = 0; g0 < n; g0 += gemv_max_m) {
                    const int gn = std::min(gemv_max_m, n - g0);
                    auto yf = need_y_f32 ? y_f32.slice(0, gn) : Tensor<float>{};
                    auto yt = need_y_tmp ? y_tmp.slice(0, gn) : Tensor<Bf16>{};
                    run_gemv_chunk(lin, c, in.slice(g0, gn), gn, out_kind, slice_dst.slice(g0, gn),
                                   yf, exl3_ws, yt, epi, kernel_epi, fuse_add_h, fuse_sqrelu, facts,
                                   paths);
                }
            }
            return;
        }
        case LinearPath::block_gemm_120a: {
            for (int r0 = 0; r0 < rows; r0 += step) {
                auto tmp = c.scope();
                const int n = std::min(step, rows - r0);
                auto norm_tmp = norm.active() ? c.alloc<Bf16>(n, in_cols) : Tensor<Bf16>{};
                auto bg_ws = c.alloc_ws(kernels::dense::block_gemm_120a_scratch_bytes(lin.w, n));
                auto y_tmp = need_y_tmp ? c.alloc<Bf16>(n, out_cols) : Tensor<Bf16>{};
                if (c.is_measuring()) continue;
                auto in = prepare_input(r0, n, norm_tmp);
                auto slice_dst = dst_buf.slice(r0, n);
                auto gemm_dst =
                    (out_kind == detail::OutKind::write_y || fuse_add_h) ? slice_dst : y_tmp;
                require_bf16_source();
                kernels::dense::block_gemm_120a(in.data, n, lin.w, gemm_dst.data, bg_ws.data,
                                                bg_ws.bytes, facts, paths, c.stream, kernel_epi,
                                                !lin.prefer_a16_decode);
                apply_post_epilogue(lin, c, gemm_dst, slice_dst, y_tmp, n, out_kind, epi,
                                    fuse_add_h, fuse_sqrelu);
            }
            return;
        }
        case LinearPath::mx_mma: {
            for (int r0 = 0; r0 < rows; r0 += step) {
                auto tmp = c.scope();
                const int n = std::min(step, rows - r0);
                auto norm_tmp = norm.active() ? c.alloc<Bf16>(n, in_cols) : Tensor<Bf16>{};
                const std::size_t ws_b =
                    kernels::dense::mx_mma_scratch_bytes(out_cols, in_cols, n, facts);
                auto mx_ws = ws_b > 0 ? c.alloc_ws(ws_b) : Workspace{};
                auto y_tmp = need_y_tmp ? c.alloc<Bf16>(n, out_cols) : Tensor<Bf16>{};
                if (c.is_measuring()) continue;
                auto in = prepare_input(r0, n, norm_tmp);
                auto slice_dst = dst_buf.slice(r0, n);
                auto gemm_dst =
                    (out_kind == detail::OutKind::write_y || fuse_add_h) ? slice_dst : y_tmp;
                require_bf16_source();
                const kernels::dense::MxMmaWorkspace mws{mx_ws.data, mx_ws.bytes};
                kernels::dense::mx_mma_bf16(in.data, n, lin.w, gemm_dst.data, facts, paths,
                                            c.stream, mws, kernel_epi);
                apply_post_epilogue(lin, c, gemm_dst, slice_dst, y_tmp, n, out_kind, epi,
                                    fuse_add_h, fuse_sqrelu);
            }
            return;
        }
        case LinearPath::fp8_a16: {
            for (int r0 = 0; r0 < rows; r0 += step) {
                auto tmp = c.scope();
                const int n = std::min(step, rows - r0);
                auto norm_tmp = norm.active() ? c.alloc<Bf16>(n, in_cols) : Tensor<Bf16>{};
                const std::size_t ws_b =
                    kernels::dense::fp8_a16_scratch_bytes(out_cols, in_cols, n, facts);
                auto fws_buf = ws_b > 0 ? c.alloc_ws(ws_b) : Workspace{};
                auto y_tmp = need_y_tmp ? c.alloc<Bf16>(n, out_cols) : Tensor<Bf16>{};
                if (c.is_measuring()) continue;
                auto in = prepare_input(r0, n, norm_tmp);
                auto slice_dst = dst_buf.slice(r0, n);
                auto gemm_dst =
                    (out_kind == detail::OutKind::write_y || fuse_add_h) ? slice_dst : y_tmp;
                require_bf16_source();
                const kernels::dense::Fp8A16Workspace fws{fws_buf.data, fws_buf.bytes};
                kernels::dense::fp8_a16_bf16(in.data, n, lin.w, gemm_dst.data, out_cols, fws, facts,
                                             paths, c.stream, kernel_epi);
                apply_post_epilogue(lin, c, gemm_dst, slice_dst, y_tmp, n, out_kind, epi,
                                    fuse_add_h, fuse_sqrelu);
            }
            return;
        }
        case LinearPath::native_wide: {
            for (int r0 = 0; r0 < rows; r0 += step) {
                auto tmp = c.scope();
                const int n = std::min(step, rows - r0);
                auto norm_tmp = norm.active() ? c.alloc<Bf16>(n, in_cols) : Tensor<Bf16>{};
                auto y_tmp = need_y_tmp ? c.alloc<Bf16>(n, out_cols) : Tensor<Bf16>{};
                if (c.is_measuring()) continue;
                auto in = prepare_input(r0, n, norm_tmp);
                auto slice_dst = dst_buf.slice(r0, n);
                auto gemm_dst = (out_kind == detail::OutKind::write_y) ? slice_dst : y_tmp;
                require_bf16_source();
                kernels::dense::gemv_bf16_wide(in.data, n, in_cols, lin.w, gemm_dst.data, facts,
                                               paths, c.stream, c.q8_ws);
                apply_post_epilogue(lin, c, gemm_dst, slice_dst, y_tmp, n, out_kind, epi, false,
                                    false);
            }
            return;
        }
        case LinearPath::q8_tc: {
            for (int r0 = 0; r0 < rows; r0 += step) {
                auto tmp = c.scope();
                const int n = std::min(step, rows - r0);
                auto norm_tmp = norm.active() ? c.alloc<Bf16>(n, in_cols) : Tensor<Bf16>{};
                auto y_tmp = need_y_tmp ? c.alloc<Bf16>(n, out_cols) : Tensor<Bf16>{};
                auto x_i8 = reuse_prequant ? Tensor<int8_t>{} : c.alloc<int8_t>(n, in_cols);
                auto x_d = reuse_prequant ? Tensor<float>{} : c.alloc<float>(n, in_cols / 32);
                if (c.is_measuring()) continue;
                auto in = prepare_input(r0, n, norm_tmp);
                auto slice_dst = dst_buf.slice(r0, n);
                auto gemm_dst = (out_kind == detail::OutKind::write_y) ? slice_dst : y_tmp;
                const void* x_q_ptr = reuse_prequant ? prefill_act->data : x_i8.data;
                const float* x_d_ptr =
                    reuse_prequant ? static_cast<const float*>(prefill_act->scales) : x_d.data;
                if (!reuse_prequant) {
                    require_bf16_source();
                    kernels::dense::quantize_act_q8_tc(in.data, n, in_cols, x_i8.data, x_d.data,
                                                       c.stream);
                }
                kernels::dense::q8_tc_gemm(
                    kernels::dense::Q8TcGemm{.x_i8 = x_q_ptr,
                                             .x_d = x_d_ptr,
                                             .w = &lin.w,
                                             .y_bf16 = gemm_dst.data,
                                             .ldy = out_cols,
                                             .m = n},
                    facts, c.stream);
                apply_post_epilogue(lin, c, gemm_dst, slice_dst, y_tmp, n, out_kind, epi, false,
                                    false);
            }
            return;
        }
        case LinearPath::small_gemm_q8: {
            const int decode_strip =
                lin.prefer_a16_decode
                    ? (kernel_epi.kind != kernels::dense::DenseEpilogueKind::none
                           ? 16
                           : kernels::dense::k_max_batch_decode_m)
                    : 0;
            const int eff_step = (decode_strip > 0) ? std::min(step, decode_strip) : step;
            const bool strip_reuse_prequant = reuse_prequant && (eff_step >= rows);
            for (int r0 = 0; r0 < rows; r0 += eff_step) {
                auto tmp = c.scope();
                const int n = std::min(eff_step, rows - r0);
                auto norm_tmp = norm.active() ? c.alloc<Bf16>(n, in_cols) : Tensor<Bf16>{};
                auto y_tmp = need_y_tmp ? c.alloc<Bf16>(n, out_cols) : Tensor<Bf16>{};
                const bool use_gemv = (decode_strip > 0) && (n <= kernels::dense::k_max_decode_m);
                auto qws = (strip_reuse_prequant || use_gemv)
                               ? Workspace{}
                               : c.alloc_ws(kernels::dense::small_gemm_q8_scratch_bytes(n, in_cols));
                if (c.is_measuring()) continue;
                auto in = prepare_input(r0, n, norm_tmp);
                auto slice_dst = dst_buf.slice(r0, n);
                auto gemm_dst =
                    (out_kind == detail::OutKind::write_y || fuse_add_h) ? slice_dst : y_tmp;
                if (!strip_reuse_prequant) require_bf16_source();
                if (use_gemv) {
                    kernels::dense::gemv_bf16(in.data, n, in_cols, lin.w, gemm_dst.data, facts,
                                              paths, c.stream, kernel_epi, c.q8_ws);
                } else {
                    kernels::dense::small_gemm_bf16(
                        in.data, n, in_cols, lin.w, gemm_dst.data,
                        strip_reuse_prequant ? const_cast<void*>(prefill_act->data) : qws.data,
                        strip_reuse_prequant ? prefill_act->ws_bytes : qws.bytes,
                        strip_reuse_prequant, facts, paths, c.stream, kernel_epi, c.q8_ws);
                }
                apply_post_epilogue(lin, c, gemm_dst, slice_dst, y_tmp, n, out_kind, epi,
                                    fuse_add_h, fuse_sqrelu);
            }
            return;
        }
        case LinearPath::w8a8: {
            const bool w_native_i8 = (lin.w.format == weights::QuantFormat::int8);
            const bool unpack_native_i8 = w_native_i8 && step >= 1024;
            auto w_i8_buf =
                (!w_native_i8 || unpack_native_i8) ? c.alloc<int8_t>(out_cols, in_cols)
                                                   : Tensor<int8_t>{};
            auto w_i8_scales = !w_native_i8 ? c.alloc<float>(out_cols, 1) : Tensor<float>{};
            const void* w_i8_ptr = (w_native_i8 && !unpack_native_i8) ? lin.w.data : w_i8_buf.data;
            const float* w_i8_scales_ptr =
                w_native_i8 ? static_cast<const float*>(lin.w.scales) : w_i8_scales.data;
            if (!w_native_i8) {
                if (lin.w.format == weights::QuantFormat::exl3) {
                    auto dq_sc = c.scope();
                    auto stage = c.alloc_ws(kernels::dense::exl3_dequant_fp8_stage_bytes(lin.w));
                    if (!c.is_measuring()) {
                        kernels::dense::exl3_dequant_int8_rows(lin.w, w_i8_buf.data,
                                                               w_i8_scales.data, stage.data,
                                                               stage.bytes, c.stream);
                    }
                } else if (!c.is_measuring()) {
                    kernels::dense::dequant_int8_rows(lin.w, w_i8_buf.data, w_i8_scales.data,
                                                      c.stream);
                }
            } else if (unpack_native_i8 && !c.is_measuring()) {
                kernels::dense::unpack_int8_rows(lin.w, w_i8_buf.data, out_cols, c.stream);
            }
            for (int r0 = 0; r0 < rows; r0 += step) {
                auto tmp = c.scope();
                const int n = std::min(step, rows - r0);
                auto norm_tmp = norm.active() ? c.alloc<Bf16>(n, in_cols) : Tensor<Bf16>{};
                auto y_tmp = need_y_tmp ? c.alloc<Bf16>(n, out_cols) : Tensor<Bf16>{};
                auto x_i8 = reuse_prequant ? Tensor<int8_t>{} : c.alloc<int8_t>(n, in_cols);
                auto x_scales = reuse_prequant ? Tensor<float>{} : c.alloc<float>(n, 1);
                if (c.is_measuring()) continue;
                auto in = prepare_input(r0, n, norm_tmp);
                auto slice_dst = dst_buf.slice(r0, n);
                auto gemm_dst = (out_kind == detail::OutKind::write_y) ? slice_dst : y_tmp;
                const void* x_q_ptr = reuse_prequant ? prefill_act->data : x_i8.data;
                const float* x_s_ptr =
                    reuse_prequant ? static_cast<const float*>(prefill_act->scales) : x_scales.data;
                if (!reuse_prequant) {
                    require_bf16_source();
                    kernels::dense::quantize_act_int8(in.data, 1, n, n, in_cols, x_i8.data,
                                                      x_scales.data, c.stream);
                }
                kernels::dense::w8a8_gemm(
                    kernels::dense::W8A8Gemm{.x_i8 = x_q_ptr,
                                             .ldx = in_cols,
                                             .w_i8 = w_i8_ptr,
                                             .ldw = in_cols,
                                             .x_scales = x_s_ptr,
                                             .w_scales = w_i8_scales_ptr,
                                             .y_bf16 = gemm_dst.data,
                                             .ldy = out_cols,
                                             .m = n,
                                             .n = out_cols,
                                             .k = in_cols,
                                             .w_sign_mag = w_native_i8 && !unpack_native_i8},
                    facts, c.stream);
                apply_post_epilogue(lin, c, gemm_dst, slice_dst, y_tmp, n, out_kind, epi, false,
                                    false);
            }
            return;
        }
        case LinearPath::mxfp8_lt: {
            auto blas_ws = c.alloc_ws(lin.blas_workspace_bytes);
            for (int r0 = 0; r0 < rows; r0 += step) {
                auto tmp = c.scope();
                const int n = std::min(step, rows - r0);
                auto norm_tmp = norm.active() ? c.alloc<Bf16>(n, in_cols) : Tensor<Bf16>{};
                auto y_tmp = need_y_tmp ? c.alloc<Bf16>(n, out_cols) : Tensor<Bf16>{};
                const bool run_mx = (n >= kernels::dense::k_mxfp8_lt_min_m);
                const int m_pad = run_mx ? math::align_up(n, 16) : 0;
                if (c.is_measuring()) {
                    if (run_mx) {
                        auto mx_sc = c.scope();
                        if (!reuse_prequant) {
                            (void)c.alloc<uint8_t>(m_pad, in_cols);
                            (void)c.alloc_ws(
                                kernels::dense::mxfp8_swizzled_scale_bytes(m_pad, in_cols));
                        }
                        if (m_pad != n) (void)c.alloc<Bf16>(m_pad, out_cols);
                    }
                    if (prefill_act == nullptr || prefill_act->has_bf16_source) {
                        auto fb_sc = c.scope();
                        (void)c.alloc<Bf16>(out_cols, in_cols);
                    }
                    continue;
                }
                auto in = prepare_input(r0, n, norm_tmp);
                auto slice_dst = dst_buf.slice(r0, n);
                auto gemm_dst = (out_kind == detail::OutKind::write_y) ? slice_dst : y_tmp;
                bool done = false;
                if (run_mx) {
                    auto mx_sc = c.scope();
                    auto x_fp8 = reuse_prequant ? Tensor<uint8_t>{} : c.alloc<uint8_t>(m_pad, in_cols);
                    auto x_sc_ws = reuse_prequant
                                       ? Workspace{}
                                       : c.alloc_ws(kernels::dense::mxfp8_swizzled_scale_bytes(
                                             m_pad, in_cols));
                    auto y_pad = (m_pad != n) ? c.alloc<Bf16>(m_pad, out_cols) : Tensor<Bf16>{};
                    const void* x_q = reuse_prequant ? prefill_act->data : x_fp8.data;
                    const void* x_s = reuse_prequant ? prefill_act->scales : x_sc_ws.data;
                    if (!reuse_prequant) {
                        require_bf16_source();
                        kernels::dense::quantize_mxfp8_rows(
                            in.data, n, m_pad, in_cols, x_fp8.data, nullptr,
                            static_cast<uint8_t*>(x_sc_ws.data), c.stream);
                    }
                    Tensor<Bf16> mx_dst = (m_pad != n) ? y_pad : gemm_dst;
                    if (kernels::blas::mxfp8_gemm(x_q, x_s, in_cols, lin.w.data,
                                                  lin.w.swizzled_scales, in_cols, mx_dst.data,
                                                  out_cols, m_pad, out_cols, in_cols, blas_ws.data,
                                                  blas_ws.bytes, c.stream)) {
                        if (m_pad != n) {
                            CUDA_CHECK(cudaMemcpyAsync(
                                gemm_dst.data, mx_dst.data,
                                static_cast<std::size_t>(n) * out_cols * sizeof(Bf16),
                                cudaMemcpyDeviceToDevice, c.stream));
                        }
                        done = true;
                    } else {
                        require_bf16_source();
                        perf::state().note("mxfp8_gemm_fallback",
                                           "nn::Linear mxfp8_gemm unsupported; using bf16");
                    }
                }
                if (!done) {
                    require_bf16_source();
                    run_bf16_fallback_chunk(lin, c, in, gemm_dst, n, lin.w.data, true, false,
                                            out_cols, blas_ws, facts, paths);
                }
                apply_post_epilogue(lin, c, gemm_dst, slice_dst, y_tmp, n, out_kind, epi, false,
                                    false);
            }
            return;
        }
        case LinearPath::nvfp4_lt: {
            if (!c.is_measuring()) weights::validate_dense(lin.w, in_cols, false);
            const bool need_w_swz = (lin.w.swizzled_scales == nullptr);
            auto w_sc_ws =
                need_w_swz
                    ? c.alloc_ws(kernels::dense::nvfp4_swizzled_scale_bytes(out_cols, in_cols))
                    : Workspace{};
            auto blas_ws = c.alloc_ws(lin.blas_workspace_bytes);
            const void* w_scales_ptr = need_w_swz ? w_sc_ws.data : lin.w.swizzled_scales;
            if (!c.is_measuring() && need_w_swz) {
                kernels::dense::swizzle_nvfp4_scales_128x4(
                    static_cast<const uint8_t*>(lin.w.scales), out_cols, in_cols,
                    static_cast<uint8_t*>(w_sc_ws.data), c.stream);
            }
            for (int r0 = 0; r0 < rows; r0 += step) {
                auto tmp = c.scope();
                const int n = std::min(step, rows - r0);
                auto norm_tmp = norm.active() ? c.alloc<Bf16>(n, in_cols) : Tensor<Bf16>{};
                auto y_tmp = need_y_tmp ? c.alloc<Bf16>(n, out_cols) : Tensor<Bf16>{};
                const int m_pad = math::align_up(n, 16);
                if (c.is_measuring()) {
                    {
                        auto nv_sc = c.scope();
                        if (!reuse_prequant) {
                            (void)c.alloc<uint8_t>(m_pad, in_cols / 2);
                            (void)c.alloc_ws(
                                kernels::dense::nvfp4_swizzled_scale_bytes(m_pad, in_cols));
                        }
                        if (m_pad != n) (void)c.alloc<Bf16>(m_pad, out_cols);
                    }
                    if (prefill_act == nullptr || prefill_act->has_bf16_source) {
                        auto fb_sc = c.scope();
                        (void)c.alloc<Bf16>(out_cols, in_cols);
                    }
                    continue;
                }
                auto in = prepare_input(r0, n, norm_tmp);
                auto slice_dst = dst_buf.slice(r0, n);
                auto gemm_dst = (out_kind == detail::OutKind::write_y) ? slice_dst : y_tmp;
                bool done = false;
                {
                    auto nv_sc = c.scope();
                    auto x_fp4 =
                        reuse_prequant ? Tensor<uint8_t>{} : c.alloc<uint8_t>(m_pad, in_cols / 2);
                    auto x_sc_ws = reuse_prequant
                                       ? Workspace{}
                                       : c.alloc_ws(kernels::dense::nvfp4_swizzled_scale_bytes(
                                             m_pad, in_cols));
                    auto y_pad = (m_pad != n) ? c.alloc<Bf16>(m_pad, out_cols) : Tensor<Bf16>{};
                    const void* x_q = reuse_prequant ? prefill_act->data : x_fp4.data;
                    const void* x_s = reuse_prequant ? prefill_act->scales : x_sc_ws.data;
                    if (!reuse_prequant) {
                        require_bf16_source();
                        kernels::dense::quantize_bf16_to_nvfp4_swz(
                            in.data, n, in_cols, 1.0f / lin.w.act.scale, x_fp4.data,
                            static_cast<uint8_t*>(x_sc_ws.data), c.stream);
                    }
                    Tensor<Bf16> nv_dst = (m_pad != n) ? y_pad : gemm_dst;
                    if (kernels::blas::nvfp4_gemm(
                            x_q, x_s, in_cols, lin.w.data, w_scales_ptr, in_cols, nv_dst.data,
                            out_cols, m_pad, out_cols, in_cols,
                            lin.w.global_scale * lin.w.act.scale, blas_ws.data, blas_ws.bytes,
                            c.stream)) {
                        if (m_pad != n) {
                            CUDA_CHECK(cudaMemcpyAsync(
                                gemm_dst.data, nv_dst.data,
                                static_cast<std::size_t>(n) * out_cols * sizeof(Bf16),
                                cudaMemcpyDeviceToDevice, c.stream));
                        }
                        done = true;
                    } else {
                        require_bf16_source();
                        perf::state().note("nvfp4_lt_fallback",
                                           "nn::Linear nvfp4_gemm unsupported; using bf16");
                    }
                }
                if (!done) {
                    require_bf16_source();
                    run_bf16_fallback_chunk(lin, c, in, gemm_dst, n, lin.w.data, true, false,
                                            out_cols, blas_ws, facts, paths);
                }
                apply_post_epilogue(lin, c, gemm_dst, slice_dst, y_tmp, n, out_kind, epi, false,
                                    false);
            }
            return;
        }
        case LinearPath::native_fp8:
        case LinearPath::fp8_dequant: {
            const bool is_native_fp8 = (path == LinearPath::native_fp8);
            const int fp8_n_pad = math::align_up(out_cols, 16);
            const bool pad_fp8_n = (fp8_n_pad != out_cols);
            const bool zero_copy_w = is_native_fp8 && !pad_fp8_n;
            auto w_fp8_buf = !zero_copy_w ? c.alloc<uint8_t>(fp8_n_pad, in_cols) : Tensor<uint8_t>{};
            auto w_fp8_sc_buf =
                (!is_native_fp8 || pad_fp8_n) ? c.alloc<float>(fp8_n_pad, 1) : Tensor<float>{};
            auto blas_ws = c.alloc_ws(lin.blas_workspace_bytes);
            const void* w_fp8_ptr = zero_copy_w ? lin.w.data : w_fp8_buf.data;
            const float* w_fp8_scales =
                zero_copy_w ? static_cast<const float*>(lin.w.scales) : w_fp8_sc_buf.data;
            if (!is_native_fp8 && lin.w.format == weights::QuantFormat::exl3) {
                auto dq_sc = c.scope();
                auto stage = c.alloc_ws(kernels::dense::exl3_dequant_fp8_stage_bytes(lin.w));
                if (!c.is_measuring()) {
                    kernels::dense::exl3_dequant_fp8_rows(lin.w, w_fp8_buf.data, w_fp8_sc_buf.data,
                                                          stage.data, stage.bytes, c.stream);
                }
            } else if (!c.is_measuring() && !zero_copy_w) {
                if (is_native_fp8) {
                    const std::size_t valid_bytes = static_cast<std::size_t>(out_cols) * in_cols;
                    CUDA_CHECK(cudaMemcpyAsync(w_fp8_buf.data, lin.w.data, valid_bytes,
                                               cudaMemcpyDeviceToDevice, c.stream));
                    CUDA_CHECK(cudaMemcpyAsync(w_fp8_sc_buf.data, lin.w.scales,
                                               static_cast<std::size_t>(out_cols) * sizeof(float),
                                               cudaMemcpyDeviceToDevice, c.stream));
                } else {
                    kernels::dense::dequant_fp8_rows(lin.w, w_fp8_buf.data, w_fp8_sc_buf.data,
                                                     c.stream);
                }
                zero_pad_tail(w_fp8_buf.data, out_cols, fp8_n_pad, in_cols, c.stream);
                zero_pad_tail(w_fp8_sc_buf.data, out_cols, fp8_n_pad, 1, c.stream);
            }
            for (int r0 = 0; r0 < rows; r0 += step) {
                auto tmp = c.scope();
                const int n = std::min(step, rows - r0);
                auto norm_tmp = norm.active() ? c.alloc<Bf16>(n, in_cols) : Tensor<Bf16>{};
                auto y_tmp = need_y_tmp ? c.alloc<Bf16>(n, out_cols) : Tensor<Bf16>{};
                const bool run_fp8 = (n >= 16);
                const int m_pad = run_fp8 ? math::align_up(n, 16) : 0;
                const bool pad_y_fp8 = run_fp8 && (m_pad != n || pad_fp8_n);
                if (c.is_measuring()) {
                    if (run_fp8) {
                        auto fp8_sc = c.scope();
                        if (!reuse_prequant) {
                            (void)c.alloc<uint8_t>(m_pad, in_cols);
                            (void)c.alloc<float>(m_pad, 1);
                        }
                        if (pad_y_fp8) (void)c.alloc<Bf16>(m_pad, fp8_n_pad);
                    }
                    if (prefill_act == nullptr || prefill_act->has_bf16_source) {
                        auto fb_sc = c.scope();
                        (void)c.alloc<Bf16>(out_cols, in_cols);
                    }
                    continue;
                }
                auto in = prepare_input(r0, n, norm_tmp);
                auto slice_dst = dst_buf.slice(r0, n);
                auto gemm_dst = (out_kind == detail::OutKind::write_y) ? slice_dst : y_tmp;
                bool done = false;
                if (run_fp8) {
                    auto fp8_sc = c.scope();
                    auto x_fp8 =
                        reuse_prequant ? Tensor<uint8_t>{} : c.alloc<uint8_t>(m_pad, in_cols);
                    auto x_scales = reuse_prequant ? Tensor<float>{} : c.alloc<float>(m_pad, 1);
                    auto y_pad = pad_y_fp8 ? c.alloc<Bf16>(m_pad, fp8_n_pad) : Tensor<Bf16>{};
                    const void* x_q = reuse_prequant ? prefill_act->data : x_fp8.data;
                    const float* x_s = reuse_prequant
                                           ? static_cast<const float*>(prefill_act->scales)
                                           : x_scales.data;
                    if (!reuse_prequant) {
                        require_bf16_source();
                        kernels::dense::quantize_act_fp8(in.data, n, in_cols, x_fp8.data,
                                                         x_scales.data, c.stream);
                        zero_pad_tail(x_fp8.data, n, m_pad, in_cols, c.stream);
                    }
                    Tensor<Bf16> fp8_dst = pad_y_fp8 ? y_pad : gemm_dst;
                    if (kernels::blas::fp8_gemm(x_q, in_cols, w_fp8_ptr, in_cols, fp8_dst.data,
                                                fp8_n_pad, false, m_pad, fp8_n_pad, in_cols, false,
                                                blas_ws.data, blas_ws.bytes, c.stream,
                                                paths.prefill_gemm, facts.sms)) {
                        if (!pad_y_fp8 && (out_cols % 8) == 0) {
                            kernels::dense::scale_bf16_rows_cols(gemm_dst.data, out_cols, x_s,
                                                                 w_fp8_scales, n, out_cols,
                                                                 c.stream);
                        } else {
                            kernels::dense::scale_bf16_unpad(fp8_dst.data, fp8_n_pad, gemm_dst.data,
                                                             out_cols, x_s, w_fp8_scales, n,
                                                             out_cols, c.stream);
                        }
                        done = true;
                    } else {
                        require_bf16_source();
                        perf::state().note("fp8_gemm_fallback",
                                           "nn::Linear fp8_gemm unsupported; using bf16");
                    }
                }
                if (!done) {
                    require_bf16_source();
                    run_bf16_fallback_chunk(lin, c, in, gemm_dst, n, lin.w.data, true, false,
                                            out_cols, blas_ws, facts, paths);
                }
                apply_post_epilogue(lin, c, gemm_dst, slice_dst, y_tmp, n, out_kind, epi, false,
                                    false);
            }
            return;
        }
        case LinearPath::bf16_dequant: {
            if (!c.is_measuring() && is_unexpected_dequant_fallback(lin.w, step, facts)) {
                perf::state().note("dense_dequant_fallback",
                                   "nn::Linear accelerated format fell back to bf16 dequant");
            }
            const bool need_dequant =
                (lin.w.format != weights::QuantFormat::bf16 || lin.w.row_map != nullptr);
            const bool pad_bf16_n =
                (out_cols % 8) != 0 && step > kernels::dense::k_max_decode_m && out_cols <= 1024 &&
                in_cols >= 256 && (in_cols % 16) == 0 &&
                (need_dequant ||
                 (lin.w.format == weights::QuantFormat::bf16 &&
                  lin.w.layout == weights::DenseLayout::row_major && lin.w.row_map == nullptr));
            const int bf16_n_pad = pad_bf16_n ? math::align_up(out_cols, 8) : out_cols;
            auto w_bf16_buf =
                (need_dequant || pad_bf16_n) ? c.alloc<Bf16>(bf16_n_pad, in_cols) : Tensor<Bf16>{};
            auto blas_ws = c.alloc_ws(lin.blas_workspace_bytes);
            const void* w_bf16 = lin.w.data;
            if (!c.is_measuring() && (need_dequant || pad_bf16_n)) {
                if (need_dequant) {
                    kernels::dense::dequant_rows(lin.w, w_bf16_buf.data, c.stream);
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(
                        w_bf16_buf.data, lin.w.data,
                        static_cast<std::size_t>(out_cols) * in_cols * sizeof(Bf16),
                        cudaMemcpyDeviceToDevice, c.stream));
                }
                if (pad_bf16_n) {
                    zero_pad_tail(w_bf16_buf.data, out_cols, bf16_n_pad, in_cols, c.stream);
                }
                w_bf16 = w_bf16_buf.data;
            }
            for (int r0 = 0; r0 < rows; r0 += step) {
                auto tmp = c.scope();
                const int n = std::min(step, rows - r0);
                auto norm_tmp = norm.active() ? c.alloc<Bf16>(n, in_cols) : Tensor<Bf16>{};
                auto y_tmp = need_y_tmp ? c.alloc<Bf16>(n, out_cols) : Tensor<Bf16>{};
                auto y_bf16_pad = pad_bf16_n ? c.alloc<Bf16>(n, bf16_n_pad) : Tensor<Bf16>{};
                if (c.is_measuring()) continue;
                auto in = prepare_input(r0, n, norm_tmp);
                auto slice_dst = dst_buf.slice(r0, n);
                auto gemm_dst = (out_kind == detail::OutKind::write_y) ? slice_dst : y_tmp;
                require_bf16_source();
                Tensor<Bf16> out_mat = pad_bf16_n ? y_bf16_pad : gemm_dst;
                const int n_gemm = pad_bf16_n ? bf16_n_pad : out_cols;
                kernels::blas::bf16_gemm(in.data, in_cols, w_bf16, in_cols, out_mat.data, n_gemm,
                                         false, n, n_gemm, in_cols, blas_ws.data, blas_ws.bytes,
                                         c.stream, paths.prefill_gemm, facts.sms);
                if (pad_bf16_n) {
                    copy_unpad_bf16(gemm_dst.data, y_bf16_pad.data, n, out_cols, bf16_n_pad,
                                    c.stream);
                }
                apply_post_epilogue(lin, c, gemm_dst, slice_dst, y_tmp, n, out_kind, epi, false,
                                    false);
            }
            return;
        }
    }
    SEPPIA_UNREACHABLE();
}

}  // namespace

QuantAct prepare_quant_act(Ctx& c, Tensor<const Bf16> x,
                           std::span<const weights::Dense* const> ws, const gpu::Facts& facts,
                           const gpu::Paths& paths) {
    if (x.rows <= kernels::dense::k_max_decode_m || x.cols < 256 || (x.cols % 16) != 0) return {};
    int mx_n = 0;
    int q8tc_n = 0;
    int fp8_n = 0;
    int i8_n = 0;
    int small_n = 0;
    bool small_sum = false;
    const bool allow_small =
        facts.cc_major >= 8 && x.rows <= kernels::dense::k_small_gemm_max_m && (x.cols & 255) == 0;

    for (const weights::Dense* w : ws) {
        if (w == nullptr || w->data == nullptr) continue;
        const bool allow_lt = can_block_scaled_lt(*w, x.rows, facts);
        switch (preferred_quant_act_kind(*w, x.rows, facts, paths, allow_lt)) {
            case weights::ActMode::mxfp8:
                ++mx_n;
                break;
            case weights::ActMode::q8_tc:
                ++q8tc_n;
                break;
            case weights::ActMode::fp8:
                ++fp8_n;
                break;
            case weights::ActMode::int8:
                if ((x.cols % 32) == 0) ++i8_n;
                break;
            case weights::ActMode::q8_small:
                if (allow_small) {
                    ++small_n;
                    small_sum = small_sum || kernels::dense::q8_1_needs_sum(w->format);
                }
                break;
            case weights::ActMode::auto_pick:
            case weights::ActMode::a16:
            case weights::ActMode::nvfp4:
            case weights::ActMode::f32:
            case weights::ActMode::q8_0:
            case weights::ActMode::q8_k:
            case weights::ActMode::exl3_had128:
            case weights::ActMode::none:
                break;
        }
    }

    if (mx_n >= 2) {
        const int m_pad = math::align_up(x.rows, 16);
        auto x_fp8 = c.alloc<uint8_t>(m_pad, x.cols);
        auto x_sc_ws = c.alloc_ws(kernels::dense::mxfp8_swizzled_scale_bytes(m_pad, x.cols));
        if (!c.is_measuring()) {
            kernels::dense::quantize_mxfp8_rows(x.data, x.rows, m_pad, x.cols, x_fp8.data, nullptr,
                                                static_cast<uint8_t*>(x_sc_ws.data), c.stream);
        }
        return QuantAct{weights::ActMode::mxfp8, x_fp8.data, x_sc_ws.data, 0, x.rows, x.cols,
                        false, true};
    }
    if (q8tc_n >= 2) {
        auto x_i8 = c.alloc<int8_t>(x.rows, x.cols);
        auto x_d = c.alloc<float>(x.rows, x.cols / 32);
        if (!c.is_measuring()) {
            kernels::dense::quantize_act_q8_tc(x.data, x.rows, x.cols, x_i8.data, x_d.data,
                                               c.stream);
        }
        return QuantAct{weights::ActMode::q8_tc, x_i8.data, x_d.data, 0, x.rows, x.cols, false,
                        true};
    }
    if (fp8_n >= 2) {
        const int m_pad = math::align_up(x.rows, 16);
        auto x_fp8 = c.alloc<uint8_t>(m_pad, x.cols);
        auto x_scales = c.alloc<float>(m_pad, 1);
        if (!c.is_measuring()) {
            kernels::dense::quantize_act_fp8(x.data, x.rows, x.cols, x_fp8.data, x_scales.data,
                                             c.stream);
            zero_pad_tail(x_fp8.data, x.rows, m_pad, x.cols, c.stream);
        }
        return QuantAct{weights::ActMode::fp8, x_fp8.data, x_scales.data, 0, x.rows, x.cols, false,
                        true};
    }
    if (i8_n >= 2) {
        auto x_i8 = c.alloc<int8_t>(x.rows, x.cols);
        auto x_scales = c.alloc<float>(x.rows, 1);
        if (!c.is_measuring()) {
            kernels::dense::quantize_act_int8(x.data, 1, x.rows, x.rows, x.cols, x_i8.data,
                                              x_scales.data, c.stream);
        }
        return QuantAct{weights::ActMode::int8, x_i8.data, x_scales.data, 0, x.rows, x.cols, false,
                        true};
    }
    if (allow_small && small_n >= 2) {
        auto qws = c.alloc_ws(kernels::dense::small_gemm_q8_scratch_bytes(x.rows, x.cols));
        if (!c.is_measuring()) {
            kernels::dense::prepare_small_gemm_q8(x.data, x.rows, x.cols, small_sum, qws.data,
                                                  qws.bytes, c.stream);
        }
        return QuantAct{weights::ActMode::q8_small, qws.data, nullptr, qws.bytes, x.rows, x.cols,
                        small_sum, true};
    }
    return {};
}

void Linear::forward(Ctx& c, Tensor<const Bf16> x, Tensor<Bf16> y,
                     const QuantAct* prefill_act) const {
    run_linear(*this, c, {}, x, detail::OutKind::write_y, y, prefill_act);
}

void Linear::forward_with_epilogue(Ctx& c, Tensor<const Bf16> x, Tensor<Bf16> y,
                                   kernels::dense::DenseEpilogue epi,
                                   const QuantAct* prefill_act) const {
    run_linear(*this, c, {}, x, detail::OutKind::write_y, y, prefill_act, epi);
}

void Linear::forward(Ctx& c, RmsNormRef norm, Tensor<const Bf16> x, Tensor<Bf16> y) const {
    run_linear(*this, c, norm, x, detail::OutKind::write_y, y, nullptr);
}

void Linear::add_to(Ctx& c, Tensor<const Bf16> x, Tensor<Bf16> h,
                    const QuantAct* prefill_act) const {
    run_linear(*this, c, {}, x, detail::OutKind::add_h, h, prefill_act);
}

void Linear::add_to(Ctx& c, RmsNormRef norm, Tensor<const Bf16> x, Tensor<Bf16> h) const {
    run_linear(*this, c, norm, x, detail::OutKind::add_h, h, nullptr);
}

bool any_dp4a_weight(int tokens, std::span<const weights::Dense* const> ws) noexcept {
    if (tokens <= 0 || tokens > kernels::dense::k_max_batch_decode_m) return false;
    for (const weights::Dense* w : ws) {
        if (w != nullptr && w->data != nullptr && kernels::dense::can_prepare_q8_1(*w, tokens)) {
            return true;
        }
    }
    return false;
}

bool prepare_shared_q8(Ctx& c, Tensor<const Bf16> x,
                       std::span<const weights::Dense* const> ws) {
    if (c.is_measuring() || x.rows <= 0 || x.rows > kernels::dense::k_max_batch_decode_m) {
        return false;
    }
    int n_dp4a = 0;
    bool needs_sum = false;
    for (const weights::Dense* w : ws) {
        if (w == nullptr || w->data == nullptr || !kernels::dense::can_prepare_q8_1(*w, x.rows)) {
            continue;
        }
        ++n_dp4a;
        needs_sum = needs_sum || kernels::dense::q8_1_needs_sum(w->format);
    }
    if (n_dp4a < 2) return false;
    kernels::dense::prepare_q8_1(x.data, x.rows, x.cols, needs_sum, c.q8_ws, c.stream);
    return true;
}

void run_dense_proj(Ctx& c, Tensor<const Bf16> x, const weights::Dense& w, Tensor<Bf16> out,
                    const gpu::Facts& facts, const gpu::Paths& paths, bool x_q8_ready,
                    int q8_slot, bool prefer_a16_decode) {
    const int m = x.rows;
    if (m <= 0) return;
    if (x_q8_ready && kernels::dense::can_prepare_q8_1(w, m)) {
        if (!c.is_measuring()) {
            kernels::dense::gemv_bf16_prepared(x.data, m, w.cols, w, out.data, facts, paths,
                                               c.stream, q8_slot, c.q8_ws);
        }
        return;
    }
    Linear lin{w, nullptr, &facts, &paths};
    lin.prefer_a16_decode = prefer_a16_decode;
    lin.forward(c, x, out);
}

}  // namespace seppia::nn
