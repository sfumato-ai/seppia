#include "nn/head.h"

#include "core/cuda/check.h"
#include "kernels/dense/dense.h"
#include "seppia/arch.h"

#include <cuda_runtime_api.h>

#include <stdexcept>

namespace seppia::nn {
namespace {

bool can_use_dense_gemv(const weights::Dense& w, int rows) noexcept {
  if (rows <= 0 || rows > kernels::dense::k_max_decode_m) return false;
  const bool native = w.format == weights::DenseFormat::bf16 ||
                      w.format == weights::DenseFormat::fp8 ||
                      w.format == weights::DenseFormat::int8;
  if (!native) return true;
  return w.cols == 2304 || w.cols == 3072 || w.cols == 9216;
}

kernels::head::Workspace bind_head_ws(Ctx& c, int rows, const kernels::head::Workspace& given) {
  if (given.scratch != nullptr) return given;
  const auto wb = kernels::head::workspace_bytes(rows);
  auto scratch = c.alloc_ws(wb.scratch_bytes);
  Workspace ctr{};
  const bool alloc_ctr = (given.counters == nullptr && wb.counter_bytes > 0);
  if (alloc_ctr) ctr = c.alloc_ws(wb.counter_bytes);
  if (c.is_measuring()) return {};
  if (alloc_ctr) CUDA_CHECK(cudaMemsetAsync(ctr.data, 0, ctr.bytes, c.stream));
  kernels::head::Workspace out = given;
  out.scratch = scratch.data;
  out.scratch_bytes = scratch.bytes;
  if (alloc_ctr) {
    out.counters = static_cast<std::uint32_t*>(ctr.data);
    out.counter_bytes = ctr.bytes;
  }
  return out;
}

}

void LmHead::forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<float> logits) const {
  if (x.rows != logits.rows || x.cols != in_features() || logits.cols != vocab_size())
    throw std::invalid_argument("LmHead::forward: shape mismatch");
  if (x.empty() || vocab_size() <= 0) return;

  const gpu::Facts default_facts{};
  const gpu::Paths default_paths{};
  const gpu::Facts& f = facts ? *facts : default_facts;
  const gpu::Paths& p = paths ? *paths : default_paths;

  if (x.rows <= kernels::dense::k_max_decode_m && in_features() == arch::k_hidden) {
    if (c.is_measuring()) return;
    kernels::dense::head(x.data, x.rows, w, logits.data, f, p, c.stream);
    return;
  }
  if (can_use_dense_gemv(w, x.rows)) {
    if (c.is_measuring()) return;
    kernels::dense::gemv(x.data, x.rows, in_features(), w, logits.data, f, p, c.stream);
    return;
  }

  auto tmp = c.scope();
  const bool need_dequant = (w.format != weights::DenseFormat::bf16 || w.row_map != nullptr);
  auto w_dequant =
      need_dequant ? c.alloc<__nv_bfloat16>(vocab_size(), in_features()) : Tensor<__nv_bfloat16>{};
  auto blas_ws = c.alloc_ws(blas_workspace_bytes);
  if (c.is_measuring()) return;

  const void* w_bf16 = w.data;
  if (need_dequant) {
    kernels::dense::dequant_rows(w, w_dequant.data, c.stream);
    w_bf16 = w_dequant.data;
  }
  kernels::blas::bf16_gemm(x.data, in_features(), w_bf16, in_features(), logits.data, vocab_size(),
                           true, x.rows, vocab_size(), in_features(), blas_ws.data, blas_ws.bytes,
                           c.stream, p.prefill_gemm, f.sms);
}

void LmHead::argmax_pruned(Ctx& c, Tensor<const __nv_bfloat16> x, std::int32_t* out,
                           kernels::head::pruned::Stats* stats_dev) const {
  if (x.empty()) return;
  if (!has_pruned_index() || x.cols != pruned_index.cols ||
      x.rows > kernels::head::pruned::k_max_rows)
    throw std::invalid_argument("LmHead::argmax_pruned: invalid shape or pruned index");

  auto tmp = c.scope();
  auto ws = c.alloc_ws(kernels::head::pruned::workspace_bytes(x.rows, pruned_index.rows));
  if (c.is_measuring()) return;
  kernels::head::pruned::argmax(x.data, x.rows, w, pruned_index, out,
                                kernels::head::pruned::Workspace{ws.data, ws.bytes}, c.stream,
                                stats_dev);
}

void Sampler::argmax(Ctx& c, Tensor<const float> logits, std::int32_t* out,
                     std::int64_t stride_elems, const kernels::head::Workspace& ws) const {
  if (logits.empty()) return;
  auto tmp = c.scope();
  const auto hws = bind_head_ws(c, logits.rows, ws);
  if (c.is_measuring()) return;
  const std::int64_t stride = stride_elems > 0 ? stride_elems : logits.cols;
  kernels::head::argmax(logits.data, logits.rows, logits.cols, stride, out, hws, c.stream);
}

void Sampler::sample(Ctx& c, Tensor<const float> logits, kernels::head::SamplerRng& rng,
                     std::int32_t* out, std::int64_t stride_elems,
                     const kernels::head::Workspace& ws) const {
  if (logits.empty()) return;
  auto tmp = c.scope();
  const auto hws = bind_head_ws(c, logits.rows, ws);
  if (c.is_measuring()) return;
  const std::int64_t stride = stride_elems > 0 ? stride_elems : logits.cols;
  kernels::head::sample(logits.data, logits.rows, logits.cols, stride, params, rng, out, hws,
                        c.stream);
}

void Sampler::probs(Ctx& c, Tensor<const float> logits, Tensor<float> out_probs,
                    std::int64_t stride_elems, const kernels::head::Workspace& ws) const {
  if (logits.rows != out_probs.rows || logits.cols != out_probs.cols)
    throw std::invalid_argument("Sampler::probs: shape mismatch");
  if (logits.empty()) return;
  auto tmp = c.scope();
  const auto hws = bind_head_ws(c, logits.rows, ws);
  if (c.is_measuring()) return;
  const std::int64_t stride = stride_elems > 0 ? stride_elems : logits.cols;
  kernels::head::sampling_probs(logits.data, logits.rows, logits.cols, stride, params,
                                out_probs.data, hws, c.stream);
}

void Sampler::verify(Ctx& c, Tensor<const float> target_logits, const draft::Proposal& proposal,
                     kernels::head::SamplerRng& rng, kernels::head::AcceptResult* out,
                     std::int64_t stride_elems,
                     const kernels::head::VerifyScratch& verify_scratch,
                     const kernels::head::Workspace& ws) const {
  if (target_logits.empty()) return;
  auto tmp = c.scope();
  const auto hws = bind_head_ws(c, target_logits.rows, ws);
  kernels::head::VerifyScratch vsc = verify_scratch;
  if (vsc.probs_f32 == nullptr && params.temperature > 0.0f) {
    auto probs_ws = c.alloc_ws(kernels::head::verify_probs_bytes(target_logits.rows, target_logits.cols));
    auto resid_ws = c.alloc_ws(kernels::head::verify_resid_bytes(target_logits.cols));
    vsc.probs_f32 = static_cast<float*>(probs_ws.data);
    vsc.resid_f32 = static_cast<float*>(resid_ws.data);
  }
  if (c.is_measuring()) return;
  const std::int64_t stride = stride_elems > 0 ? stride_elems : target_logits.cols;
  kernels::head::verify_accept(target_logits.data, target_logits.rows, target_logits.cols, stride,
                               proposal, params, rng, vsc, out, hws, c.stream);
}

}
