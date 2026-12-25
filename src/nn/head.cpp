#include "nn/head.h"

#include "core/check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "nn/nn_internal.h"

#include <algorithm>
#include <optional>
#include <stdexcept>

namespace seppia::nn {

namespace {
constexpr int k_head_strip_max_rows = 128;
constexpr int k_head_vocab_strip_rows = 16384;

std::optional<weights::Dense> slice_head_vocab_strip(const weights::Dense& w, int row_off,
                                                     int chunk_rows) noexcept {
    if (w.row_map != nullptr) {
        if (w.layout != weights::DenseLayout::row_major || row_off < 0 || chunk_rows <= 0 ||
            row_off > w.rows - chunk_rows) {
            return std::nullopt;
        }
        weights::Dense sub = w;
        sub.rows = chunk_rows;
        sub.row_map = w.row_map + row_off;
        return sub;
    }
    if (w.layout == weights::DenseLayout::s8tc_16x32) {
        const weights::FormatSpec spec = weights::dense_spec(w.format);
        if (row_off < 0 || chunk_rows <= 0 || row_off > w.rows - chunk_rows ||
            w.scales != nullptr || w.zeros != nullptr || w.group_elems != 0 ||
            spec.s8tc_tile_bytes == 0 || (w.cols % 32) != 0 || (w.cols % spec.qk) != 0 ||
            (row_off % 16) != 0) {
            return std::nullopt;
        }
        weights::Dense sub = w;
        sub.rows = chunk_rows;
        sub.swizzled_scales = nullptr;
        if (w.data != nullptr) {
            const std::size_t row_tile_bytes =
                static_cast<std::size_t>(w.cols / 32) * spec.s8tc_tile_bytes;
            sub.data = static_cast<const std::byte*>(w.data) +
                       static_cast<std::size_t>(row_off / 16) * row_tile_bytes;
        }
        return sub;
    }
    return weights::slice_rows(w, row_off, chunk_rows, true);
}
}  // namespace

HeadPath pick_head_path(const weights::Dense& w, int rows, const gpu::Facts& facts,
                        const gpu::Paths& paths, bool allow_mxfp8_lt) noexcept {
    if (w.format == weights::DenseFormat::exl3 && kernels::dense::exl3_supports_gemv(w, 1)) {
        return HeadPath::exl3_gemv;
    }
    if (allow_mxfp8_lt && kernels::dense::supports_mxfp8_cublaslt_shape(w, rows, facts)) {
        return HeadPath::mxfp8_lt;
    }
    if (kernels::dense::supports_block_gemm_120a(w, rows, facts, paths)) {
        return HeadPath::block_gemm_120a;
    }
    if (rows <= kernels::dense::k_mx_mma_max_m &&
        kernels::dense::supports_mx_mma(w, rows, facts, paths)) {
        return HeadPath::mx_mma;
    }
    if (rows <= kernels::dense::k_max_decode_m && w.cols == kernels::dense::k_head_hidden &&
        kernels::dense::supports_gemv(w, rows)) {
        return HeadPath::head_gemv;
    }
    if (kernels::dense::supports_fp8_a16(w, rows)) return HeadPath::fp8_a16;
    if (kernels::dense::supports_gemv(w, rows)) return HeadPath::gemv;
    if (facts.cc_major >= 8 && rows <= k_head_strip_max_rows &&
        kernels::dense::supports_small_gemm_q8(
            w, std::min(rows, kernels::dense::k_small_gemm_max_m))) {
        return HeadPath::small_gemm_q8_strip;
    }
    if (rows <= k_head_strip_max_rows &&
        kernels::dense::supports_mx_mma(
            w, std::min(rows, kernels::dense::k_mx_mma_max_m), facts, paths)) {
        return HeadPath::mx_mma_strip;
    }
    if (w.format != weights::DenseFormat::bf16 && rows <= k_head_strip_max_rows &&
        kernels::dense::supports_gemv(w, std::min(rows, kernels::dense::k_max_decode_m))) {
        return HeadPath::gemv_strip;
    }
    return HeadPath::bf16_dequant;
}

void LmHead::forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<float> logits) const {
    if (x.rows != logits.rows || x.cols != in_features() || logits.cols != vocab_size()) {
        throw std::invalid_argument("LmHead::forward: shape mismatch");
    }
    if (x.empty() || vocab_size() <= 0) return;

    const gpu::Facts& f = detail::resolve_facts(facts);
    const gpu::Paths& p = detail::resolve_paths(paths);
    HeadPath path = pick_head_path(w, x.rows, f, p, kernels::blas::supports_mxfp8_gemm());

    for (;;) {
        switch (path) {
            case HeadPath::mxfp8_lt: {
                auto tmp = c.scope();
                const int m_pad = math::align_up(x.rows, 16);
                auto x_fp8 = c.alloc<uint8_t>(m_pad, in_features());
                auto x_sc_ws =
                    c.alloc_ws(kernels::dense::mxfp8_swizzled_scale_bytes(m_pad, in_features()));
                auto y_bf16 = c.alloc<__nv_bfloat16>(m_pad, vocab_size());
                auto blas_ws = c.alloc_ws(blas_workspace_bytes);
                if (c.is_measuring()) {
                    path = pick_head_path(w, x.rows, f, p, false);
                    continue;
                }
                kernels::dense::quantize_mxfp8_rows(x.data, x.rows, m_pad, in_features(),
                                                    x_fp8.data, nullptr,
                                                    static_cast<uint8_t*>(x_sc_ws.data), c.stream);
                if (kernels::blas::mxfp8_gemm(x_fp8.data, x_sc_ws.data, in_features(), w.data,
                                              w.swizzled_scales, in_features(), y_bf16.data,
                                              vocab_size(), m_pad, vocab_size(), in_features(),
                                              blas_ws.data, blas_ws.bytes, c.stream)) {
                    kernels::norm::bf16_to_f32(y_bf16.data, logits.data, logits.numel(), c.stream);
                    return;
                }
                perf::state().note("mxfp8_gemm_fallback",
                                   "nn::LmHead mxfp8_gemm unsupported; using bf16");
                path = pick_head_path(w, x.rows, f, p, false);
                continue;
            }
            case HeadPath::exl3_gemv: {
                auto tmp = c.scope();
                auto ws = c.alloc_ws(kernels::dense::exl3_gemv_scratch_bytes(x.rows, w, f.sms));
                if (c.is_measuring()) return;
                kernels::dense::exl3_gemv(x.data, x.rows, w, logits.data, nullptr, ws.data,
                                          ws.bytes, f.sms, c.stream);
                return;
            }
            case HeadPath::block_gemm_120a: {
                auto tmp = c.scope();
                auto y_bf16 = c.alloc<__nv_bfloat16>(x.rows, vocab_size());
                auto ws = c.alloc_ws(kernels::dense::block_gemm_120a_scratch_bytes(w, x.rows));
                if (c.is_measuring()) return;
                kernels::dense::block_gemm_120a(x.data, x.rows, w, y_bf16.data, ws.data, ws.bytes,
                                                f, p, c.stream);
                kernels::norm::bf16_to_f32(y_bf16.data, logits.data, logits.numel(), c.stream);
                return;
            }
            case HeadPath::mx_mma: {
                auto tmp = c.scope();
                auto y_bf16 = c.alloc<__nv_bfloat16>(x.rows, vocab_size());
                const std::size_t mx_ws_bytes =
                    kernels::dense::mx_mma_scratch_bytes(w.rows, w.cols, x.rows, f);
                auto mx_ws = mx_ws_bytes > 0 ? c.alloc_ws(mx_ws_bytes) : Workspace{};
                if (c.is_measuring()) return;
                const kernels::dense::MxMmaWorkspace mws{mx_ws.data, mx_ws.bytes};
                kernels::dense::mx_mma_bf16(x.data, x.rows, w, y_bf16.data, f, p, c.stream, mws);
                kernels::norm::bf16_to_f32(y_bf16.data, logits.data, logits.numel(), c.stream);
                return;
            }
            case HeadPath::head_gemv: {
                if (c.is_measuring()) return;
                kernels::dense::head(x.data, x.rows, w, logits.data, f, p, c.stream);
                return;
            }
            case HeadPath::fp8_a16: {
                auto tmp = c.scope();
                const std::size_t ws_bytes =
                    kernels::dense::fp8_a16_scratch_bytes(w.rows, w.cols, x.rows, f);
                auto ws = ws_bytes > 0 ? c.alloc_ws(ws_bytes) : Workspace{};
                if (c.is_measuring()) return;
                const kernels::dense::Fp8A16Workspace fws{ws.data, ws.bytes};
                kernels::dense::fp8_a16_f32(x.data, x.rows, w, logits.data, logits.cols, false,
                                            0.0f, fws, f, p, c.stream);
                return;
            }
            case HeadPath::gemv: {
                if (c.is_measuring()) return;
                kernels::dense::gemv(x.data, x.rows, in_features(), w, logits.data, f, p, c.stream);
                return;
            }
            case HeadPath::small_gemm_q8_strip: {
                const int strip_rows = std::min(x.rows, kernels::dense::k_small_gemm_max_m);
                auto tmp = c.scope();
                auto y_bf16 = c.alloc<__nv_bfloat16>(strip_rows, vocab_size());
                auto qws = c.alloc_ws(
                    kernels::dense::small_gemm_q8_scratch_bytes(strip_rows, in_features()));
                if (c.is_measuring()) return;
                const auto cols_u = static_cast<std::size_t>(in_features());
                const auto vocab_u = static_cast<std::size_t>(vocab_size());
                for (int off = 0; off < x.rows; off += strip_rows) {
                    const int chunk = std::min(strip_rows, x.rows - off);
                    kernels::dense::small_gemm_bf16(
                        x.data + static_cast<std::size_t>(off) * cols_u, chunk, in_features(), w,
                        y_bf16.data, qws.data, qws.bytes, false, f, p, c.stream);
                    kernels::norm::bf16_to_f32(
                        y_bf16.data, logits.data + static_cast<std::size_t>(off) * vocab_u,
                        static_cast<std::size_t>(chunk) * vocab_u, c.stream);
                }
                return;
            }
            case HeadPath::mx_mma_strip: {
                const int strip_rows = std::min(x.rows, kernels::dense::k_mx_mma_max_m);
                auto tmp = c.scope();
                auto y_bf16 = c.alloc<__nv_bfloat16>(strip_rows, vocab_size());
                std::size_t mx_ws_bytes = 0;
                for (int off = 0; off < x.rows; off += strip_rows) {
                    const int chunk = std::min(strip_rows, x.rows - off);
                    mx_ws_bytes = std::max(
                        mx_ws_bytes,
                        kernels::dense::mx_mma_scratch_bytes(w.rows, w.cols, chunk, f));
                }
                auto mx_ws = mx_ws_bytes > 0 ? c.alloc_ws(mx_ws_bytes) : Workspace{};
                if (c.is_measuring()) return;
                const kernels::dense::MxMmaWorkspace mws{mx_ws.data, mx_ws.bytes};
                const auto cols_u = static_cast<std::size_t>(in_features());
                const auto vocab_u = static_cast<std::size_t>(vocab_size());
                for (int off = 0; off < x.rows; off += strip_rows) {
                    const int chunk = std::min(strip_rows, x.rows - off);
                    kernels::dense::mx_mma_bf16(
                        x.data + static_cast<std::size_t>(off) * cols_u, chunk, w, y_bf16.data, f,
                        p, c.stream, mws);
                    kernels::norm::bf16_to_f32(
                        y_bf16.data, logits.data + static_cast<std::size_t>(off) * vocab_u,
                        static_cast<std::size_t>(chunk) * vocab_u, c.stream);
                }
                return;
            }
            case HeadPath::gemv_strip: {
                if (c.is_measuring()) return;
                const auto cols_u = static_cast<std::size_t>(in_features());
                const auto vocab_u = static_cast<std::size_t>(vocab_size());
                for (int off = 0; off < x.rows; off += kernels::dense::k_max_decode_m) {
                    const int chunk = std::min(kernels::dense::k_max_decode_m, x.rows - off);
                    kernels::dense::gemv(x.data + static_cast<std::size_t>(off) * cols_u, chunk,
                                         in_features(), w,
                                         logits.data + static_cast<std::size_t>(off) * vocab_u, f,
                                         p, c.stream);
                }
                return;
            }
            case HeadPath::bf16_dequant: {
                auto tmp = c.scope();
                const bool need_dequant =
                    (w.format != weights::DenseFormat::bf16 || w.row_map != nullptr);
                const bool use_vocab_strip =
                    need_dequant && vocab_size() > k_head_vocab_strip_rows &&
                    slice_head_vocab_strip(w, 0, k_head_vocab_strip_rows).has_value();
                const int dequant_rows_n = use_vocab_strip ? k_head_vocab_strip_rows : vocab_size();
                auto w_dequant = need_dequant
                                     ? c.alloc<__nv_bfloat16>(dequant_rows_n, in_features())
                                     : Tensor<__nv_bfloat16>{};
                auto blas_ws = c.alloc_ws(blas_workspace_bytes);
                if (c.is_measuring()) return;

                if (use_vocab_strip) {
                    perf::state().note("head_dequant_fallback",
                                       "nn::LmHead fell back to bf16 dequant");
                    for (int off = 0; off < vocab_size(); off += k_head_vocab_strip_rows) {
                        const int chunk = std::min(k_head_vocab_strip_rows, vocab_size() - off);
                        const auto sub = slice_head_vocab_strip(w, off, chunk);
                        SEPPIA_CHECK(sub.has_value(), "nn::LmHead: failed to slice vocab strip");
                        kernels::dense::dequant_rows(*sub, w_dequant.data, c.stream);
                        kernels::blas::bf16_gemm(x.data, in_features(), w_dequant.data,
                                                 in_features(), logits.data + off, vocab_size(),
                                                 true, x.rows, chunk, in_features(), blas_ws.data,
                                                 blas_ws.bytes, c.stream, p.prefill_gemm, f.sms);
                    }
                    return;
                }

                const void* w_bf16 = w.data;
                if (need_dequant) {
                    perf::state().note("head_dequant_fallback",
                                       "nn::LmHead fell back to bf16 dequant");
                    kernels::dense::dequant_rows(w, w_dequant.data, c.stream);
                    w_bf16 = w_dequant.data;
                }
                kernels::blas::bf16_gemm(x.data, in_features(), w_bf16, in_features(), logits.data,
                                         vocab_size(), true, x.rows, vocab_size(), in_features(),
                                         blas_ws.data, blas_ws.bytes, c.stream, p.prefill_gemm,
                                         f.sms);
                return;
            }
        }
        SEPPIA_UNREACHABLE();
    }
}

void Sampler::argmax(Ctx& c, Tensor<const float> logits, std::int32_t* out,
                     std::int64_t stride_elems, const kernels::head::Workspace& ws) const {
    if (logits.empty()) return;
    auto tmp = c.scope();
    auto hws = ws;
    if (!detail::bind_scratch(c, hws, kernels::head::workspace_bytes(logits.rows))) return;
    const std::int64_t stride = stride_elems > 0 ? stride_elems : logits.cols;
    kernels::head::argmax(logits.data, logits.rows, logits.cols, stride, out, hws, c.stream);
}

void Sampler::sample(Ctx& c, Tensor<const float> logits, kernels::head::SamplerRng& rng,
                     std::int32_t* out, std::int64_t stride_elems,
                     const kernels::head::Workspace& ws) const {
    if (logits.empty()) return;
    auto tmp = c.scope();
    auto hws = ws;
    if (!detail::bind_scratch(c, hws, kernels::head::workspace_bytes(logits.rows))) return;
    const std::int64_t stride = stride_elems > 0 ? stride_elems : logits.cols;
    kernels::head::sample(logits.data, logits.rows, logits.cols, stride, params, rng, out, hws,
                          c.stream);
}

void Sampler::verify(Ctx& c, Tensor<const float> target_logits, const draft::Proposal& proposal,
                     kernels::head::SamplerRng& rng, kernels::head::AcceptResult* out,
                     std::int64_t stride_elems, const kernels::head::VerifyScratch& verify_scratch,
                     const kernels::head::Workspace& ws) const {
    if (target_logits.empty()) return;
    auto tmp = c.scope();
    auto hws = ws;
    const bool live =
        detail::bind_scratch(c, hws, kernels::head::workspace_bytes(target_logits.rows));
    kernels::head::VerifyScratch vsc = verify_scratch;
    if (vsc.probs_f32 == nullptr && params.temperature > 0.0f) {
        auto probs_ws =
            c.alloc_ws(kernels::head::verify_probs_bytes(target_logits.rows, target_logits.cols));
        auto resid_ws = c.alloc_ws(kernels::head::verify_resid_bytes(target_logits.cols));
        vsc.probs_f32 = static_cast<float*>(probs_ws.data);
        vsc.resid_f32 = static_cast<float*>(resid_ws.data);
    }
    if (!live) return;
    const std::int64_t stride = stride_elems > 0 ? stride_elems : target_logits.cols;
    kernels::head::verify_accept(target_logits.data, target_logits.rows, target_logits.cols, stride,
                                 proposal, params, rng, vsc, out, hws, c.stream);
}

}
