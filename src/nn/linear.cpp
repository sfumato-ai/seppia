#include "nn/linear.h"

#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "nn/nn_internal.h"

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
    const bool need_dequant =
        !use_gemv && (lin.w.format != weights::DenseFormat::bf16 || lin.w.row_map != nullptr);
    const bool need_y_tmp = out_kind == detail::OutKind::add_h && (!use_gemv || lin.has_bias());

    auto outer = c.scope();
    auto w_dequant =
        need_dequant ? c.alloc<__nv_bfloat16>(out_cols, in_cols) : Tensor<__nv_bfloat16>{};
    auto blas_ws = !use_gemv ? c.alloc_ws(lin.blas_workspace_bytes) : Workspace{};
    const void* w_bf16 = lin.w.data;
    if (need_dequant && !c.is_measuring()) {
        kernels::dense::dequant_rows(lin.w, w_dequant.data, c.stream);
        w_bf16 = w_dequant.data;
    }

    for (int r0 = 0; r0 < rows; r0 += step) {
        auto tmp = c.scope();
        const int n = std::min(step, rows - r0);
        auto norm_tmp = norm.active() ? c.alloc<__nv_bfloat16>(n, in_cols) : Tensor<__nv_bfloat16>{};
        auto y_f32 = use_gemv ? c.alloc<float>(n, out_cols) : Tensor<float>{};
        auto y_tmp = need_y_tmp ? c.alloc<__nv_bfloat16>(n, out_cols) : Tensor<__nv_bfloat16>{};
        if (c.is_measuring()) continue;

        Tensor<const __nv_bfloat16> in = x.slice(r0, n);
        if (norm.active()) {
            norm.apply(c, in, norm_tmp);
            in = norm_tmp;
        }

        auto slice_dst = dst_buf.slice(r0, n);
        if (use_gemv) {
            kernels::dense::gemv(in.data, n, in_cols, lin.w, y_f32.data, facts, paths, c.stream);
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
        kernels::blas::bf16_gemm(in.data, in_cols, w_bf16, in_cols, gemm_dst.data, out_cols, false,
                                 n, out_cols, in_cols, blas_ws.data, blas_ws.bytes, c.stream,
                                 paths.prefill_gemm, facts.sms);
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
