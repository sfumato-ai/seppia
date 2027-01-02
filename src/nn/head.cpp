#include "nn/head.h"

#include "core/check.h"
#include "core/math.h"
#include "core/perf.h"
#include "cuda/check.h"
#include "kernels/dense/dense.h"
#include "kernels/head/topk_lm_head.h"
#include "kernels/norm/norm.h"
#include "nn/internal.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <optional>
#include <stdexcept>

namespace seppia::nn {

namespace {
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
        const weights::FormatSpec spec = weights::format_spec(w.format);
        if (row_off < 0 || chunk_rows <= 0 || row_off > w.rows - chunk_rows ||
            w.scales != nullptr || w.zeros != nullptr || w.group_elems != 0 ||
            spec.dense_s8tc_tile_bytes == 0 || (w.cols % 32) != 0 || (w.cols % spec.qk) != 0 ||
            (row_off % 16) != 0) {
            return std::nullopt;
        }
        weights::Dense sub = w;
        sub.rows = chunk_rows;
        sub.swizzled_scales = nullptr;
        if (w.data != nullptr) {
            const std::size_t row_tile_bytes =
                static_cast<std::size_t>(w.cols / 32) * spec.dense_s8tc_tile_bytes;
            sub.data = static_cast<const std::byte*>(w.data) +
                       static_cast<std::size_t>(row_off / 16) * row_tile_bytes;
        }
        return sub;
    }
    return weights::slice_rows(w, row_off, chunk_rows, true);
}
}  // namespace

void LmHead::forward(Ctx& c, Tensor<const Bf16> x, Tensor<float> logits) const {
    if (x.rows != logits.rows || x.cols != in_features() || logits.cols != vocab_size()) {
        throw std::invalid_argument("LmHead::forward: shape mismatch");
    }
    if (x.empty() || vocab_size() <= 0) return;

    const gpu::Facts& f = detail::resolve_facts(facts);
    const gpu::Paths& p = detail::resolve_paths(paths);
    const bool x_aligned16 = (reinterpret_cast<std::uintptr_t>(x.data) & 15u) == 0u;
    HeadPath path = pick_head_path({.w = w,
                                    .rows = x.rows,
                                    .facts = f,
                                    .paths = p,
                                    .allow_mxfp8_lt = kernels::blas::supports_mxfp8_gemm(),
                                    .x_aligned16 = x_aligned16});
    const auto finalize_logits = [&] {
        if (!c.is_measuring() && (output_multiplier != 1.0f || softcap > 0.0f)) {
            kernels::head::apply_logit_softcap(logits.data, logits.numel(), output_multiplier,
                                               softcap, c.stream);
        }
    };

    for (;;) {
        switch (path) {
            case HeadPath::mxfp8_lt: {
                auto tmp = c.scope();
                const int m_pad = math::align_up(x.rows, 16);
                auto x_fp8 = c.alloc<uint8_t>(m_pad, in_features());
                auto x_sc_ws =
                    c.alloc_ws(kernels::dense::mxfp8_swizzled_scale_bytes(m_pad, in_features()));
                auto y_bf16 = c.alloc<Bf16>(m_pad, vocab_size());
                auto blas_ws = c.alloc_ws(blas_workspace_bytes);
                if (c.is_measuring()) {
                    path = pick_head_path({.w = w,
                                       .rows = x.rows,
                                       .facts = f,
                                       .paths = p,
                                       .allow_mxfp8_lt = false,
                                       .x_aligned16 = x_aligned16});
                    continue;
                }
                kernels::dense::quantize_mxfp8_rows(x.data, x.rows, m_pad, in_features(),
                                                    x_fp8.data, nullptr,
                                                    static_cast<uint8_t*>(x_sc_ws.data), c.stream);
                if (kernels::blas::mxfp8_gemm(x_fp8.data, x_sc_ws.data, in_features(), w.data,
                                              w.swizzled_scales, in_features(), y_bf16.data,
                                              vocab_size(), m_pad, vocab_size(), in_features(),
                                              blas_ws.data, blas_ws.bytes, c.stream)) {
                    kernels::norm::bf16_to_f32(detail::as_bf16(y_bf16.data), logits.data,
                                               logits.numel(), c.stream);
                    finalize_logits();
                    return;
                }
                perf::state().note("mxfp8_gemm_fallback",
                                   "nn::LmHead mxfp8_gemm unsupported; using bf16");
                path = pick_head_path({.w = w,
                                       .rows = x.rows,
                                       .facts = f,
                                       .paths = p,
                                       .allow_mxfp8_lt = false,
                                       .x_aligned16 = x_aligned16});
                continue;
            }
            case HeadPath::exl3_gemv: {
                auto tmp = c.scope();
                auto ws = c.alloc_ws(kernels::dense::exl3_gemv_scratch_bytes(x.rows, w, f.sms));
                if (c.is_measuring()) return;
                kernels::dense::exl3_gemv(x.data, x.rows, w, logits.data, nullptr, ws.data,
                                          ws.bytes, f.sms, c.stream);
                finalize_logits();
                return;
            }
            case HeadPath::block_gemm_120a: {
                auto tmp = c.scope();
                auto y_bf16 = c.alloc<Bf16>(x.rows, vocab_size());
                auto ws = c.alloc_ws(kernels::dense::block_gemm_120a_scratch_bytes(w, x.rows));
                if (c.is_measuring()) return;
                kernels::dense::block_gemm_120a(x.data, x.rows, w, y_bf16.data, ws.data, ws.bytes,
                                                f, p, c.stream);
                kernels::norm::bf16_to_f32(detail::as_bf16(y_bf16.data), logits.data,
                                           logits.numel(), c.stream);
                finalize_logits();
                return;
            }
            case HeadPath::mx_mma: {
                auto tmp = c.scope();
                auto y_bf16 = c.alloc<Bf16>(x.rows, vocab_size());
                const std::size_t mx_ws_bytes =
                    kernels::dense::mx_mma_scratch_bytes(w.rows, w.cols, x.rows, f);
                auto mx_ws = mx_ws_bytes > 0 ? c.alloc_ws(mx_ws_bytes) : Workspace{};
                if (c.is_measuring()) return;
                const kernels::dense::MxMmaWorkspace mws{mx_ws.data, mx_ws.bytes};
                kernels::dense::mx_mma_bf16(x.data, x.rows, w, y_bf16.data, f, p, c.stream, mws);
                kernels::norm::bf16_to_f32(detail::as_bf16(y_bf16.data), logits.data,
                                           logits.numel(), c.stream);
                finalize_logits();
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
                finalize_logits();
                return;
            }
            case HeadPath::gemv: {
                if (c.is_measuring()) return;
                kernels::dense::gemv(x.data, x.rows, in_features(), w, logits.data, f, p, c.stream,
                                     c.q8_ws);
                finalize_logits();
                return;
            }
            case HeadPath::small_gemm_q8_strip: {
                const int strip_rows = std::min(x.rows, kernels::dense::k_small_gemm_max_m);
                auto tmp = c.scope();
                auto y_bf16 = c.alloc<Bf16>(strip_rows, vocab_size());
                auto qws = c.alloc_ws(
                    kernels::dense::small_gemm_q8_scratch_bytes(strip_rows, in_features()));
                if (c.is_measuring()) return;
                const auto cols_u = static_cast<std::size_t>(in_features());
                const auto vocab_u = static_cast<std::size_t>(vocab_size());
                for (int off = 0; off < x.rows; off += strip_rows) {
                    const int chunk = std::min(strip_rows, x.rows - off);
                    kernels::dense::small_gemm_bf16(
                        x.data + static_cast<std::size_t>(off) * cols_u, chunk, in_features(), w,
                        y_bf16.data, qws.data, qws.bytes, false, f, p, c.stream, {}, c.q8_ws);
                    kernels::norm::bf16_to_f32(
                        detail::as_bf16(y_bf16.data),
                        logits.data + static_cast<std::size_t>(off) * vocab_u,
                        static_cast<std::size_t>(chunk) * vocab_u, c.stream);
                }
                finalize_logits();
                return;
            }
            case HeadPath::mx_mma_strip: {
                const int strip_rows = std::min(x.rows, kernels::dense::k_mx_mma_max_m);
                auto tmp = c.scope();
                auto y_bf16 = c.alloc<Bf16>(strip_rows, vocab_size());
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
                        detail::as_bf16(y_bf16.data),
                        logits.data + static_cast<std::size_t>(off) * vocab_u,
                        static_cast<std::size_t>(chunk) * vocab_u, c.stream);
                }
                finalize_logits();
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
                                         p, c.stream, c.q8_ws);
                }
                finalize_logits();
                return;
            }
            case HeadPath::bf16_dequant: {
                auto tmp = c.scope();
                const bool need_dequant =
                    (w.format != weights::QuantFormat::bf16 || w.row_map != nullptr);
                const bool use_vocab_strip =
                    need_dequant && vocab_size() > k_head_vocab_strip_rows &&
                    slice_head_vocab_strip(w, 0, k_head_vocab_strip_rows).has_value();
                const int dequant_rows_n = use_vocab_strip ? k_head_vocab_strip_rows : vocab_size();
                auto w_dequant =
                    need_dequant ? c.alloc<Bf16>(dequant_rows_n, in_features()) : Tensor<Bf16>{};
                auto x_aligned =
                    !x_aligned16 ? c.alloc<Bf16>(x.rows, in_features()) : Tensor<Bf16>{};
                auto blas_ws = c.alloc_ws(blas_workspace_bytes);
                if (c.is_measuring()) return;

                const void* x_ptr = x.data;
                if (!x_aligned16) {
                    CUDA_CHECK(cudaMemcpyAsync(x_aligned.data, x.data, x.numel() * sizeof(Bf16),
                                               cudaMemcpyDeviceToDevice, c.stream));
                    x_ptr = x_aligned.data;
                }

                if (use_vocab_strip) {
                    perf::state().note("head_dequant_fallback",
                                       "nn::LmHead fell back to bf16 dequant");
                    for (int off = 0; off < vocab_size(); off += k_head_vocab_strip_rows) {
                        const int chunk = std::min(k_head_vocab_strip_rows, vocab_size() - off);
                        const auto sub = slice_head_vocab_strip(w, off, chunk);
                        SEPPIA_CHECK(sub.has_value(), "nn::LmHead: failed to slice vocab strip");
                        kernels::dense::dequant_rows(*sub, w_dequant.data, c.stream);
                        kernels::blas::bf16_gemm(x_ptr, in_features(), w_dequant.data,
                                                 in_features(), logits.data + off, vocab_size(),
                                                 true, x.rows, chunk, in_features(), blas_ws.data,
                                                 blas_ws.bytes, c.stream, p.prefill_gemm, f.sms);
                    }
                    finalize_logits();
                    return;
                }

                const void* w_bf16 = w.data;
                if (need_dequant) {
                    perf::state().note("head_dequant_fallback",
                                       "nn::LmHead fell back to bf16 dequant");
                    kernels::dense::dequant_rows(w, w_dequant.data, c.stream);
                    w_bf16 = w_dequant.data;
                }
                kernels::blas::bf16_gemm(x_ptr, in_features(), w_bf16, in_features(), logits.data,
                                         vocab_size(), true, x.rows, vocab_size(), in_features(),
                                         blas_ws.data, blas_ws.bytes, c.stream, p.prefill_gemm,
                                         f.sms);
                finalize_logits();
                return;
            }
        }
        SEPPIA_UNREACHABLE();
    }
}

void LmHead::topk(Ctx& c, Tensor<const Bf16> x, const HeadTopkArgs& args) const {
    if (x.cols != in_features()) throw std::invalid_argument("LmHead::topk: shape mismatch");
    if (x.empty() || effective_vocab() <= 0 || args.top_k <= 0) return;

    const gpu::Facts& f = detail::resolve_facts(facts);
    const gpu::Paths& p = detail::resolve_paths(paths);
    weights::Dense hw = w;
    if (args.row_map != nullptr) hw.row_map = args.row_map;
    if (args.strip_map != nullptr) {
        hw.strip_map = args.strip_map;
        hw.map_strips = args.map_strips;
    }
    const int eff_vocab = effective_vocab();
    const int mask_limit = args.mask_limit > 0 ? args.mask_limit : eff_vocab;
    const std::int32_t* const merge_row_map = hw.row_map;
    const int top_k = args.top_k;
    auto sc = c.scope();

    switch (args.mode) {
        case FastHeadMode::s8tc_q6k_topk: {
            auto ws = c.alloc_ws(kernels::dense::s8tc_q6k_topk_scratch_bytes(
                x.rows, in_features(), mask_limit, top_k));
            if (c.is_measuring()) return;
            kernels::dense::s8tc_q6k_topk(x.data, x.rows, hw, mask_limit, top_k, args.ids_out,
                                          top_k == 1 ? nullptr : args.vals_out, ws.data, ws.bytes,
                                          f, p, c.stream);
            if (args.vals_out != nullptr && top_k > 1 &&
                (output_multiplier != 1.0f || softcap > 0.0f)) {
                kernels::head::apply_logit_softcap(
                    args.vals_out, static_cast<std::size_t>(x.rows) * static_cast<std::size_t>(top_k),
                    output_multiplier, softcap, c.stream);
            }
            return;
        }
        case FastHeadMode::exl3_gemv_topk: {
            const int n_blocks = kernels::dense::exl3_gemv_topk_blocks(hw, mask_limit);
            auto stage_vals = c.alloc<float>(x.rows, n_blocks * top_k);
            auto stage_ids = c.alloc<std::int32_t>(x.rows, n_blocks * top_k);
            auto exl3_ws =
                c.alloc_ws(kernels::dense::exl3_gemv_scratch_bytes(x.rows, hw, f.sms, mask_limit));
            auto dummy_vals =
                (args.vals_out == nullptr) ? c.alloc<float>(x.rows, top_k) : Tensor<float>{};
            if (c.is_measuring()) return;
            kernels::dense::exl3_gemv_topk(x.data, x.rows, hw, mask_limit, top_k, stage_vals.data,
                                           stage_ids.data, exl3_ws.data, exl3_ws.bytes, f.sms,
                                           c.stream);
            kernels::head::topk_merge(stage_vals.data, stage_ids.data, x.rows, n_blocks, top_k,
                                      output_multiplier, softcap, args.ids_out,
                                      args.vals_out != nullptr ? args.vals_out : dummy_vals.data,
                                      c.stream, merge_row_map);
            return;
        }
        case FastHeadMode::gemv_topk: {
            constexpr int k_gemv_topk_chunk_rows = 32;
            const int n_blocks = kernels::dense::gemv_topk_blocks(mask_limit);
            auto stage_vals = c.alloc<float>(x.rows, n_blocks * top_k);
            auto stage_ids = c.alloc<std::int32_t>(x.rows, n_blocks * top_k);
            auto dummy_vals =
                (args.vals_out == nullptr) ? c.alloc<float>(x.rows, top_k) : Tensor<float>{};
            if (c.is_measuring()) return;
            const auto cols_u = static_cast<std::size_t>(in_features());
            const auto stage_row_u =
                static_cast<std::size_t>(n_blocks) * static_cast<std::size_t>(top_k);
            for (int off = 0; off < x.rows; off += k_gemv_topk_chunk_rows) {
                const int chunk = std::min(k_gemv_topk_chunk_rows, x.rows - off);
                kernels::dense::gemv_topk(
                    x.data + static_cast<std::size_t>(off) * cols_u, chunk, in_features(), hw,
                    mask_limit, top_k, stage_vals.data + static_cast<std::size_t>(off) * stage_row_u,
                    stage_ids.data + static_cast<std::size_t>(off) * stage_row_u, f, p, c.stream);
            }
            kernels::head::topk_merge(stage_vals.data, stage_ids.data, x.rows, n_blocks, top_k,
                                      output_multiplier, softcap, args.ids_out,
                                      args.vals_out != nullptr ? args.vals_out : dummy_vals.data,
                                      c.stream, merge_row_map);
            return;
        }
        case FastHeadMode::q6k_topk: {
            const int n_blocks = kernels::head::q6k_topk_blocks(mask_limit);
            const int n_q8_blocks = in_features() >> 5;
            auto q8_qs = c.alloc<std::int32_t>(x.rows, n_q8_blocks * 8);
            auto q8_d = c.alloc<float>(x.rows, n_q8_blocks);
            auto stage_vals = c.alloc<float>(x.rows, n_blocks * top_k);
            auto stage_ids = c.alloc<std::int32_t>(x.rows, n_blocks * top_k);
            auto dummy_vals =
                (args.vals_out == nullptr) ? c.alloc<float>(x.rows, top_k) : Tensor<float>{};
            if (c.is_measuring()) return;
            kernels::head::q6k_lm_head_topk(x.data, x.rows, in_features(), hw, mask_limit, top_k,
                                            q8_qs.data, q8_d.data, stage_vals.data, stage_ids.data,
                                            c.stream);
            kernels::head::topk_merge(stage_vals.data, stage_ids.data, x.rows, n_blocks, top_k,
                                      output_multiplier, softcap, args.ids_out,
                                      args.vals_out != nullptr ? args.vals_out : dummy_vals.data,
                                      c.stream, merge_row_map);
            return;
        }
        case FastHeadMode::pruned_argmax:
        case FastHeadMode::pruned_topk: {
            const int strip_rows = (args.prob_out != nullptr)
                                       ? kernels::head::pruned::k_max_rows
                                       : kernels::head::pruned::k_max_batch_rows;
            const int max_chunk = std::min(strip_rows, x.rows);
            const bool need_wide_ws = max_chunk > kernels::head::pruned::k_max_rows;
            auto wide_ws_buf = need_wide_ws
                                   ? c.alloc_ws(kernels::head::pruned::workspace_bytes(
                                         max_chunk, eff_vocab, in_features()))
                                   : Workspace{};
            if (c.is_measuring()) return;
            SEPPIA_CHECK(args.pruned != nullptr && args.pruned->ready,
                         "LmHead::topk: pruned handle not ready");
            const kernels::head::pruned::Workspace pws =
                need_wide_ws ? kernels::head::pruned::Workspace{wide_ws_buf.data, wide_ws_buf.bytes}
                             : args.pruned->ws;
            const int pruned_limit =
                (args.mask_limit > 0) ? std::min(args.mask_limit, args.pruned->weights.rows)
                                      : std::min(eff_vocab, args.pruned->weights.rows);
            const auto cols_u = static_cast<std::size_t>(in_features());
            const auto tk_u = static_cast<std::size_t>(top_k);
            for (int off = 0; off < x.rows; off += strip_rows) {
                const int slice_m = std::min(strip_rows, x.rows - off);
                const auto* h_ptr = x.data + static_cast<std::size_t>(off) * cols_u;
                if (args.mode == FastHeadMode::pruned_argmax || top_k == 1) {
                    kernels::head::pruned::argmax(
                        h_ptr, slice_m, args.pruned->weights, args.pruned->index,
                        args.ids_out + off, pws, c.stream, nullptr, softcap,
                        args.prob_out != nullptr ? (args.prob_out + off) : nullptr, pruned_limit);
                } else {
                    kernels::head::pruned::topk(
                        h_ptr, slice_m, top_k, args.pruned->weights, args.pruned->index,
                        args.ids_out + static_cast<std::size_t>(off) * tk_u,
                        args.vals_out + static_cast<std::size_t>(off) * tk_u, pws, c.stream,
                        nullptr, args.round_bf16_out, args.active_k_dev);
                }
            }
            if (args.mode == FastHeadMode::pruned_topk && args.vals_out != nullptr && top_k > 1 &&
                (output_multiplier != 1.0f || softcap > 0.0f)) {
                kernels::head::apply_logit_softcap(
                    args.vals_out, static_cast<std::size_t>(x.rows) * tk_u, output_multiplier,
                    softcap, c.stream);
            }
            return;
        }
    }
    SEPPIA_UNREACHABLE();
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

void Sampler::verify(Ctx& c, Tensor<const float> target_logits, const spec::Proposal& proposal,
                     kernels::head::SamplerRng& rng, kernels::head::Acceptance* out,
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
