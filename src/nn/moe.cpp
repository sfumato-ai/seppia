#include "nn/moe.h"

#include "core/cuda/check.h"

#include <cuda_runtime_api.h>

#include <stdexcept>

namespace seppia::nn {
namespace {

template <class Fp8Fn, class Int8Fn, class Bf16Fn>
void run_prefill_stage(Ctx& c, const weights::Expert& experts, weights::ExpertFormat fmt,
                       weights::GateUpLayout layout, bool is_gate_up, const std::uint16_t* in_bf16,
                       int q_rows, int q_cols, int tokens, const kernels::moe::RouteWork& work,
                       std::uint16_t* out_bf16, const gpu::Facts& facts, Fp8Fn fp8_fn,
                       Int8Fn int8_fn, Bf16Fn bf16_fn) {
  const bool use_fp8 = kernels::moe::wgemm_fp8_supported(fmt, layout, is_gate_up, facts);
  const bool use_int8 =
      !use_fp8 && !facts.has_fp8 && kernels::moe::wgemm_int8_supported(fmt, layout, is_gate_up, facts);
  auto tmp = c.scope();
  if (use_fp8) {
    auto q_codes = c.alloc<std::uint8_t>(q_rows, q_cols);
    auto q_scales = c.alloc<float>(q_rows, 1);
    if (c.is_measuring()) return;
    kernels::moe::quantize_fp8(in_bf16, q_rows, q_cols, q_codes.data, q_scales.data, c.stream);
    fp8_fn(experts, q_codes.data, q_scales.data, tokens, work, out_bf16, facts, c.stream);
  } else if (use_int8) {
    auto q_codes = c.alloc<std::int8_t>(q_rows, q_cols);
    auto q_scales = c.alloc<float>(q_rows, 1);
    if (c.is_measuring()) return;
    kernels::moe::quantize_int8(in_bf16, q_rows, q_cols, q_codes.data, q_scales.data, c.stream);
    int8_fn(experts, q_codes.data, q_scales.data, tokens, work, out_bf16, facts, c.stream);
  } else {
    if (c.is_measuring()) return;
    bf16_fn(experts, in_bf16, tokens, work, out_bf16, facts, c.stream);
  }
}

}

kernels::moe::WorkspaceBytes MoE::workspace_bytes(int max_m,
                                                  int max_prefill_tokens) const noexcept {
  const gpu::Facts default_facts{};
  const gpu::Paths default_paths{};
  const gpu::Facts& f = facts ? *facts : default_facts;
  const gpu::Paths& p = paths ? *paths : default_paths;
  return kernels::moe::workspace_bytes(f, p, max_m, max_prefill_tokens, shape);
}

void MoE::route_decode(Ctx& c, Tensor<const __nv_bfloat16> x, int* idx, float* wts,
                       const kernels::dense::Workspace& router_ws) const {
  if (x.rows <= 0) return;
  if (x.rows > kernels::dense::k_max_decode_m || x.cols != shape.hidden)
    throw std::invalid_argument("MoE::route_decode: shape mismatch");

  const gpu::Facts default_facts{};
  const gpu::Paths default_paths{};
  const gpu::Facts& f = facts ? *facts : default_facts;
  const gpu::Paths& p = paths ? *paths : default_paths;

  auto tmp = c.scope();
  kernels::dense::Workspace ws = router_ws;
  if (ws.scratch == nullptr) {
    const auto wb = kernels::dense::workspace_bytes(f, p, x.rows, shape.experts);
    auto scratch = c.alloc_ws(wb.scratch_bytes);
    Workspace ctr{};
    const bool alloc_ctr = (ws.counters == nullptr && wb.counter_bytes > 0);
    if (alloc_ctr) ctr = c.alloc_ws(wb.counter_bytes);
    if (c.is_measuring()) return;
    if (alloc_ctr) CUDA_CHECK(cudaMemsetAsync(ctr.data, 0, ctr.bytes, c.stream));
    ws.scratch = scratch.data;
    ws.scratch_bytes = scratch.bytes;
    if (alloc_ctr) {
      ws.counters = static_cast<std::uint32_t*>(ctr.data);
      ws.counter_bytes = ctr.bytes;
    }
  } else if (c.is_measuring()) {
    return;
  }

  kernels::dense::Router call{};
  call.x_bf16 = x.data;
  call.m = x.rows;
  call.w_bf16 = router_w;
  call.bias = router_bias;
  call.idx = idx;
  call.wts = wts;
  call.hidden = shape.hidden;
  call.experts = shape.experts;
  call.top_k = shape.top_k;
  call.workspace = ws;
  kernels::dense::router(call, f, p, c.stream);
}

void MoE::decode(Ctx& c, Tensor<const __nv_bfloat16> x, const std::int32_t* idx, const float* wts,
                 const float* conv_w, float* conv_state, float* out_f32, float* conv_hist_f32,
                 const std::uint8_t* tree_mask, const kernels::moe::Workspace& ws) const {
  if (x.rows <= 0) return;
  if (x.rows > kernels::moe::k_max_decode_m || x.cols != shape.hidden)
    throw std::invalid_argument("MoE::decode: shape mismatch");

  const gpu::Facts default_facts{};
  const gpu::Paths default_paths{};
  const gpu::Facts& f = facts ? *facts : default_facts;
  const gpu::Paths& p = paths ? *paths : default_paths;

  auto tmp = c.scope();
  auto act = c.alloc<__nv_bfloat16>(x.rows * shape.top_k, shape.inter);
  kernels::moe::Workspace mws = ws;
  if (mws.scratch == nullptr) {
    const auto wb = kernels::moe::workspace_bytes(f, p, x.rows, 0, shape);
    auto scratch = c.alloc_ws(wb.scratch_bytes);
    Workspace ctr{};
    const bool alloc_ctr = (mws.counters == nullptr && wb.counter_bytes > 0);
    if (alloc_ctr) ctr = c.alloc_ws(wb.counter_bytes);
    if (c.is_measuring()) return;
    if (alloc_ctr) CUDA_CHECK(cudaMemsetAsync(ctr.data, 0, ctr.bytes, c.stream));
    mws.scratch = scratch.data;
    mws.scratch_bytes = scratch.bytes;
    if (alloc_ctr) {
      mws.counters = static_cast<std::uint32_t*>(ctr.data);
      mws.counter_bytes = ctr.bytes;
    }
  } else if (c.is_measuring()) {
    return;
  }

  const auto* x_u16 = reinterpret_cast<const std::uint16_t*>(x.data);
  auto* act_u16 = reinterpret_cast<std::uint16_t*>(act.data);
  kernels::moe::up(x_u16, x.rows, idx, experts, act_u16, f, p, c.stream, shape);
  if (tree_mask != nullptr) {
    kernels::moe::down_tree(act_u16, x.rows, idx, wts, experts, conv_w, conv_state, out_f32,
                            conv_hist_f32, tree_mask, mws, f, p, c.stream, shape);
  } else {
    kernels::moe::down(act_u16, x.rows, idx, wts, experts, conv_w, conv_state, out_f32,
                       conv_hist_f32, mws, f, p, c.stream, shape);
  }
}

void MoE::prefill(Ctx& c, Tensor<const __nv_bfloat16> x, const float* router_logits,
                  Tensor<__nv_bfloat16> out, const kernels::moe::Workspace& ws) const {
  if (x.cols != shape.hidden || out.rows != x.rows || out.cols != shape.hidden)
    throw std::invalid_argument("MoE::prefill: shape mismatch");
  if (x.empty()) return;
  if (router_logits == nullptr && router_w == nullptr)
    throw std::invalid_argument("MoE::prefill: requires router_logits or router_w");

  const gpu::Facts default_facts{};
  const gpu::Paths default_paths{};
  const gpu::Facts& f = facts ? *facts : default_facts;
  const gpu::Paths& p = paths ? *paths : default_paths;
  const int tokens = x.rows;

  auto tmp = c.scope();
  auto idx = c.alloc<std::int32_t>(tokens, shape.top_k);
  auto wts = c.alloc<float>(tokens, shape.top_k);
  auto act = c.alloc<__nv_bfloat16>(tokens * shape.top_k, shape.inter);
  auto down_buf = c.alloc<__nv_bfloat16>(tokens * shape.top_k, shape.hidden);

  kernels::moe::Workspace route_ws = ws;
  if (route_ws.scratch == nullptr) {
    auto rw = c.alloc_ws(kernels::moe::route_scratch_bytes(tokens, shape));
    route_ws.scratch = rw.data;
    route_ws.scratch_bytes = rw.bytes;
  }

  const float* logits = router_logits;
  Tensor<float> logits_buf{};
  if (logits == nullptr) {
    logits_buf = c.alloc<float>(tokens, shape.experts);
    auto blas_scope = c.scope();
    auto blas_ws = c.alloc_ws(blas_workspace_bytes);
    if (!c.is_measuring()) {
      kernels::blas::bf16_gemm(x.data, shape.hidden, router_w, shape.hidden, logits_buf.data,
                               shape.experts, true, tokens, shape.experts, shape.hidden,
                               blas_ws.data, blas_ws.bytes, c.stream, p.prefill_gemm, f.sms);
    }
    logits = logits_buf.data;
  }

  kernels::moe::RouteWork work{};
  if (!c.is_measuring()) {
    work = kernels::moe::bind_route_work(route_ws, tokens, shape);
    kernels::moe::topk(logits, router_bias, tokens, idx.data, wts.data, work.counts, c.stream,
                       shape);
    kernels::moe::route(idx.data, tokens, work, c.stream);
  }

  const auto* x_u16 = reinterpret_cast<const std::uint16_t*>(x.data);
  auto* act_u16 = reinterpret_cast<std::uint16_t*>(act.data);
  auto* down_u16 = reinterpret_cast<std::uint16_t*>(down_buf.data);

  run_prefill_stage(c, experts, experts.w13_format, experts.gate_up, true, x_u16, tokens,
                    shape.hidden, tokens, work, act_u16, f, kernels::moe::wgemm_gate_up_fp8,
                    kernels::moe::wgemm_gate_up_int8, kernels::moe::wgemm_gate_up);
  run_prefill_stage(c, experts, experts.w2_format, weights::GateUpLayout::interleaved, false,
                    act_u16, tokens * shape.top_k, shape.inter, tokens, work, down_u16, f,
                    kernels::moe::wgemm_down_fp8, kernels::moe::wgemm_down_int8,
                    kernels::moe::wgemm_down);

  if (!c.is_measuring()) {
    kernels::moe::combine(down_u16, wts.data, tokens, reinterpret_cast<std::uint16_t*>(out.data),
                          c.stream, shape);
  }
}

}
