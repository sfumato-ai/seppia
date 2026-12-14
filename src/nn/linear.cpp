#include "nn/linear.h"

#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "nn/nn_internal.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>

namespace seppia::nn {
namespace {

void run_linear(const Linear& lin, Ctx& c, detail::NormSpec norm, Tensor<const __nv_bfloat16> x,
                detail::OutKind out_kind, Tensor<__nv_bfloat16> dst_buf) {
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

    const gpu::Facts& facts = detail::resolve_facts(lin.facts);
    const gpu::Paths& paths = detail::resolve_paths(lin.paths);

    const int step = detail::effective_chunk(rows, lin.chunk_rows);
    const bool use_gemv = kernels::dense::supports_gemv(lin.w, step);
    const bool use_native_fp8 =
        !use_gemv && facts.has_fp8 && lin.w.format == weights::DenseFormat::fp8 &&
        lin.w.layout == weights::DenseLayout::row_major && lin.w.row_map == nullptr &&
        lin.w.scales != nullptr && lin.w.zeros == nullptr && lin.w.group_elems == 0 &&
        step >= 64 && out_cols >= 64 && (out_cols % 16) == 0 && in_cols >= 256 &&
        (in_cols % 16) == 0;
    const bool pad_bf16_n =
        !use_gemv && !use_native_fp8 && lin.w.format == weights::DenseFormat::bf16 &&
        lin.w.layout == weights::DenseLayout::row_major && lin.w.row_map == nullptr &&
        (out_cols % 8) != 0 && step >= 64 && out_cols <= 1024 && in_cols >= 256 &&
        (in_cols % 16) == 0;
    const int bf16_n_pad = pad_bf16_n ? math::align_up(out_cols, 8) : out_cols;
    const bool need_dequant =
        !use_gemv && !use_native_fp8 &&
        (lin.w.format != weights::DenseFormat::bf16 || lin.w.row_map != nullptr);
    const bool need_y_tmp = out_kind == detail::OutKind::add_h && (!use_gemv || lin.has_bias());

    auto outer = c.scope();
    auto w_dequant =
        need_dequant ? c.alloc<__nv_bfloat16>(out_cols, in_cols) : Tensor<__nv_bfloat16>{};
    auto w_bf16_pad =
        pad_bf16_n ? c.alloc<__nv_bfloat16>(bf16_n_pad, in_cols) : Tensor<__nv_bfloat16>{};
    auto blas_ws = !use_gemv ? c.alloc_ws(lin.blas_workspace_bytes) : Workspace{};
    const void* w_bf16 = lin.w.data;
    if (need_dequant && !c.is_measuring()) {
        kernels::dense::dequant_rows(lin.w, w_dequant.data, c.stream);
        w_bf16 = w_dequant.data;
    } else if (pad_bf16_n && !c.is_measuring()) {
        const std::size_t valid_bytes =
            static_cast<std::size_t>(out_cols) * in_cols * sizeof(__nv_bfloat16);
        const std::size_t tail_bytes =
            static_cast<std::size_t>(bf16_n_pad - out_cols) * in_cols * sizeof(__nv_bfloat16);
        CUDA_CHECK(cudaMemcpyAsync(w_bf16_pad.data, lin.w.data, valid_bytes,
                                   cudaMemcpyDeviceToDevice, c.stream));
        CUDA_CHECK(cudaMemsetAsync(
            w_bf16_pad.data + static_cast<std::size_t>(out_cols) * in_cols, 0, tail_bytes,
            c.stream));
        w_bf16 = w_bf16_pad.data;
    }

    for (int r0 = 0; r0 < rows; r0 += step) {
        auto tmp = c.scope();
        const int n = std::min(step, rows - r0);
        auto norm_tmp = norm.active() ? c.alloc<__nv_bfloat16>(n, in_cols) : Tensor<__nv_bfloat16>{};
        auto y_f32 = use_gemv ? c.alloc<float>(n, out_cols) : Tensor<float>{};
        auto exl3_ws = (use_gemv && lin.w.format == weights::DenseFormat::exl3)
                           ? c.alloc_ws(kernels::dense::exl3_gemv_scratch_bytes(n, lin.w, facts.sms))
                           : Workspace{};
        auto y_tmp = need_y_tmp ? c.alloc<__nv_bfloat16>(n, out_cols) : Tensor<__nv_bfloat16>{};
        const bool run_fp8 = use_native_fp8 && n >= 64;
        const int m_pad = run_fp8 ? math::align_up(n, 16) : 0;
        const bool pad_y_fp8 = run_fp8 && (m_pad != n);
        auto y_bf16_pad =
            pad_bf16_n ? c.alloc<__nv_bfloat16>(n, bf16_n_pad) : Tensor<__nv_bfloat16>{};
        if (c.is_measuring()) {
            if (run_fp8) {
                auto fp8_sc = c.scope();
                (void)c.alloc<uint8_t>(m_pad, in_cols);
                (void)c.alloc<float>(m_pad, 1);
                (void)c.alloc<__nv_bfloat16>(m_pad, out_cols);
            }
            if (use_native_fp8) {
                auto fb_sc = c.scope();
                (void)c.alloc<__nv_bfloat16>(out_cols, in_cols);
            }
            continue;
        }

        Tensor<const __nv_bfloat16> in = x.slice(r0, n);
        if (norm.active()) {
            norm.apply(c, in, norm_tmp);
            in = norm_tmp;
        }

        auto slice_dst = dst_buf.slice(r0, n);
        if (use_gemv) {
            if (lin.w.format == weights::DenseFormat::exl3) {
                kernels::dense::exl3_gemv(in.data, n, lin.w, y_f32.data, nullptr, exl3_ws.data,
                                          exl3_ws.bytes, facts.sms, c.stream);
            } else {
                kernels::dense::gemv(in.data, n, in_cols, lin.w, y_f32.data, facts, paths, c.stream);
            }
            if (out_kind == detail::OutKind::write_y) {
                kernels::norm::f32_to_bf16(y_f32.data, slice_dst.data, y_f32.numel(), c.stream);
                if (lin.has_bias()) {
                    kernels::norm::add_bias(slice_dst.data, lin.bias, n, out_cols, c.stream);
                }
            } else if (lin.has_bias()) {
                kernels::norm::f32_to_bf16(y_f32.data, y_tmp.data, y_f32.numel(), c.stream);
                kernels::norm::add_bias(y_tmp.data, lin.bias, n, out_cols, c.stream);
                add_inplace(c, slice_dst, y_tmp);
            } else {
                kernels::norm::add_f32_to_bf16(slice_dst.data, y_f32.data, y_f32.numel(), c.stream);
            }
            continue;
        }

        Tensor<__nv_bfloat16> gemm_dst =
            (out_kind == detail::OutKind::write_y) ? slice_dst : y_tmp;
        bool gemm_done = false;
        if (run_fp8) {
            auto fp8_sc = c.scope();
            auto x_fp8 = c.alloc<uint8_t>(m_pad, in_cols);
            auto x_scales = c.alloc<float>(m_pad, 1);
            auto y_fp8_pad =
                pad_y_fp8 ? c.alloc<__nv_bfloat16>(m_pad, out_cols) : Tensor<__nv_bfloat16>{};
            kernels::dense::quantize_act_fp8(in.data, n, in_cols, x_fp8.data, x_scales.data,
                                             c.stream);
            if (pad_y_fp8) {
                CUDA_CHECK(cudaMemsetAsync(
                    x_fp8.data + static_cast<std::size_t>(n) * in_cols, 0,
                    static_cast<std::size_t>(m_pad - n) * in_cols, c.stream));
            }
            Tensor<__nv_bfloat16> fp8_dst = pad_y_fp8 ? y_fp8_pad : gemm_dst;
            if (kernels::blas::fp8_gemm(x_fp8.data, in_cols, lin.w.data, in_cols, fp8_dst.data,
                                        out_cols, false, m_pad, out_cols, in_cols, false,
                                        blas_ws.data, blas_ws.bytes, c.stream, paths.prefill_gemm,
                                        facts.sms)) {
                kernels::dense::scale_bf16_rows_cols(fp8_dst.data, out_cols, x_scales.data,
                                                     static_cast<const float*>(lin.w.scales), n,
                                                     out_cols, c.stream);
                if (pad_y_fp8) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        gemm_dst.data, fp8_dst.data,
                        static_cast<std::size_t>(n) * out_cols * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, c.stream));
                }
                gemm_done = true;
            } else {
                perf::state().note("fp8_gemm_fallback", "nn::Linear fp8_gemm unsupported; using bf16");
            }
        }
        if (!gemm_done) {
            const void* w_ptr = w_bf16;
            if (use_native_fp8) {
                auto fb_sc = c.scope();
                auto w_tmp = c.alloc<__nv_bfloat16>(out_cols, in_cols);
                kernels::dense::dequant_rows(lin.w, w_tmp.data, c.stream);
                w_ptr = w_tmp.data;
                kernels::blas::bf16_gemm(in.data, in_cols, w_ptr, in_cols, gemm_dst.data, out_cols,
                                         false, n, out_cols, in_cols, blas_ws.data, blas_ws.bytes,
                                         c.stream, paths.prefill_gemm, facts.sms);
            } else if (pad_bf16_n) {
                kernels::blas::bf16_gemm(in.data, in_cols, w_ptr, in_cols, y_bf16_pad.data,
                                         bf16_n_pad, false, n, bf16_n_pad, in_cols, blas_ws.data,
                                         blas_ws.bytes, c.stream, paths.prefill_gemm, facts.sms);
                CUDA_CHECK(cudaMemcpy2DAsync(
                    gemm_dst.data, static_cast<std::size_t>(out_cols) * sizeof(__nv_bfloat16),
                    y_bf16_pad.data, static_cast<std::size_t>(bf16_n_pad) * sizeof(__nv_bfloat16),
                    static_cast<std::size_t>(out_cols) * sizeof(__nv_bfloat16),
                    static_cast<std::size_t>(n), cudaMemcpyDeviceToDevice, c.stream));
            } else {
                kernels::blas::bf16_gemm(in.data, in_cols, w_ptr, in_cols, gemm_dst.data, out_cols,
                                         false, n, out_cols, in_cols, blas_ws.data, blas_ws.bytes,
                                         c.stream, paths.prefill_gemm, facts.sms);
            }
        }
        if (lin.has_bias()) kernels::norm::add_bias(gemm_dst.data, lin.bias, n, out_cols, c.stream);
        if (out_kind == detail::OutKind::add_h) add_inplace(c, slice_dst, y_tmp);
    }
}

}

void Linear::forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> y) const {
    run_linear(*this, c, {}, x, detail::OutKind::write_y, y);
}

void Linear::forward(Ctx& c, const RmsNorm<__nv_bfloat16>& norm, Tensor<const __nv_bfloat16> x,
                     Tensor<__nv_bfloat16> y) const {
    run_linear(*this, c, detail::NormSpec::from(norm), x, detail::OutKind::write_y, y);
}

void Linear::forward(Ctx& c, const RmsNorm<__nv_bfloat16, float>& norm,
                     Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> y) const {
    run_linear(*this, c, detail::NormSpec::from(norm), x, detail::OutKind::write_y, y);
}

void Linear::add_to(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> h) const {
    run_linear(*this, c, {}, x, detail::OutKind::add_h, h);
}

void Linear::add_to(Ctx& c, const RmsNorm<__nv_bfloat16>& norm, Tensor<const __nv_bfloat16> x,
                    Tensor<__nv_bfloat16> h) const {
    run_linear(*this, c, detail::NormSpec::from(norm), x, detail::OutKind::add_h, h);
}

void Linear::add_to(Ctx& c, const RmsNorm<__nv_bfloat16, float>& norm,
                    Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> h) const {
    run_linear(*this, c, detail::NormSpec::from(norm), x, detail::OutKind::add_h, h);
}

}
