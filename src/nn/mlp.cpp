#include "nn/mlp.h"

#include "kernels/norm/norm.h"

#include <algorithm>
#include <stdexcept>

namespace seppia::nn {
namespace {

enum class NormKind : std::uint8_t { none, rms_bf16, rms_f32 };
enum class OutKind : std::uint8_t { write_y, add_h };

struct MlpCall {
  NormKind norm = NormKind::none;
  const RmsNorm<__nv_bfloat16>* rms_bf16 = nullptr;
  const RmsNorm<__nv_bfloat16, float>* rms_f32 = nullptr;
  Tensor<const __nv_bfloat16> x{};
  OutKind out = OutKind::write_y;
  Tensor<__nv_bfloat16> y{};
  Tensor<__nv_bfloat16> h{};
};

void run_activation_inplace(Activation act, Tensor<__nv_bfloat16> buf, cudaStream_t stream) {
  if (act == Activation::gelu_tanh) kernels::norm::gelu_tanh(buf.data, buf.numel(), stream);
  else if (act == Activation::gelu_exact) kernels::norm::gelu_exact(buf.data, buf.numel(), stream);
  else if (act == Activation::silu) kernels::norm::silu(buf.data, buf.numel(), stream);
}

void run_mlp(const Mlp& mlp, Ctx& c, const MlpCall& call) {
  const int rows = call.x.rows;
  const int in_cols = mlp.in_features();
  const int hidden = mlp.hidden_features();
  const int out_cols = mlp.out_features();
  const bool split = mlp.is_split_gate();

  if (call.x.cols != in_cols) throw std::invalid_argument("Mlp: input cols mismatch");
  if (split) {
    if (mlp.act != Activation::swiglu)
      throw std::invalid_argument("Mlp: split gate/up requires Activation::swiglu");
    if (mlp.fc1.out_features() != hidden || mlp.up.out_features() != hidden ||
        mlp.up.in_features() != in_cols)
      throw std::invalid_argument("Mlp: split gate/up shape mismatch");
  } else {
    const int want_fc1_out = (mlp.act == Activation::swiglu) ? (2 * hidden) : hidden;
    if (mlp.fc1.out_features() != want_fc1_out)
      throw std::invalid_argument("Mlp: fc1/fc2 hidden width mismatch");
  }
  if (call.out == OutKind::write_y && (call.y.rows != rows || call.y.cols != out_cols))
    throw std::invalid_argument("Mlp::forward: output shape mismatch");
  if (call.out == OutKind::add_h && (call.h.rows != rows || call.h.cols != out_cols))
    throw std::invalid_argument("Mlp::add_to: hidden shape mismatch");
  if (rows <= 0 || in_cols <= 0 || hidden <= 0 || out_cols <= 0) return;

  const int step = (mlp.chunk_rows > 0 && mlp.chunk_rows < rows) ? mlp.chunk_rows : rows;
  const bool need_norm = call.norm != NormKind::none;

  for (int r0 = 0; r0 < rows; r0 += step) {
    auto tmp = c.scope();
    const int n = std::min(step, rows - r0);

    Tensor<const __nv_bfloat16> in = call.x.slice(r0, n);
    if (need_norm) {
      auto norm_tmp = c.alloc<__nv_bfloat16>(n, in_cols);
      if (call.norm == NormKind::rms_bf16) call.rms_bf16->forward(c, in, norm_tmp);
      else call.rms_f32->forward(c, in, norm_tmp);
      in = norm_tmp;
    }

    Tensor<__nv_bfloat16> act_in{};
    if (split) {
      auto gate_buf = c.alloc<__nv_bfloat16>(n, hidden);
      {
        auto up_scope = c.scope();
        auto up_buf = c.alloc<__nv_bfloat16>(n, hidden);
        mlp.fc1.forward(c, in, gate_buf);
        mlp.up.forward(c, in, up_buf);
        if (!c.is_measuring()) {
          kernels::norm::swiglu_split(gate_buf.data, up_buf.data, gate_buf.data, gate_buf.numel(),
                                      c.stream);
        }
      }
      act_in = gate_buf;
    } else if (mlp.act == Activation::swiglu) {
      auto act_buf = c.alloc<__nv_bfloat16>(n, hidden);
      {
        auto fc1_scope = c.scope();
        auto fc1_out = c.alloc<__nv_bfloat16>(n, mlp.fc1.out_features());
        mlp.fc1.forward(c, in, fc1_out);
        if (!c.is_measuring()) {
          kernels::norm::swiglu(fc1_out.data, act_buf.data, n, hidden, c.stream);
        }
      }
      act_in = act_buf;
    } else {
      auto fc1_out = c.alloc<__nv_bfloat16>(n, hidden);
      mlp.fc1.forward(c, in, fc1_out);
      if (!c.is_measuring()) run_activation_inplace(mlp.act, fc1_out, c.stream);
      act_in = fc1_out;
    }

    if (call.out == OutKind::write_y) mlp.fc2.forward(c, act_in, call.y.slice(r0, n));
    else mlp.fc2.add_to(c, act_in, call.h.slice(r0, n));
  }
}

}

void Mlp::forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> y) const {
  run_mlp(*this, c, {.x = x, .out = OutKind::write_y, .y = y});
}

void Mlp::forward(Ctx& c, const RmsNorm<__nv_bfloat16>& norm, Tensor<const __nv_bfloat16> x,
                  Tensor<__nv_bfloat16> y) const {
  run_mlp(*this, c,
          {.norm = NormKind::rms_bf16, .rms_bf16 = &norm, .x = x, .out = OutKind::write_y, .y = y});
}

void Mlp::forward(Ctx& c, const RmsNorm<__nv_bfloat16, float>& norm, Tensor<const __nv_bfloat16> x,
                  Tensor<__nv_bfloat16> y) const {
  run_mlp(*this, c,
          {.norm = NormKind::rms_f32, .rms_f32 = &norm, .x = x, .out = OutKind::write_y, .y = y});
}

void Mlp::add_to(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> h) const {
  run_mlp(*this, c, {.x = x, .out = OutKind::add_h, .h = h});
}

void Mlp::add_to(Ctx& c, const RmsNorm<__nv_bfloat16>& norm, Tensor<__nv_bfloat16> h) const {
  run_mlp(*this, c,
          {.norm = NormKind::rms_bf16, .rms_bf16 = &norm, .x = Tensor<const __nv_bfloat16>(h),
           .out = OutKind::add_h, .h = h});
}

void Mlp::add_to(Ctx& c, const RmsNorm<__nv_bfloat16, float>& norm, Tensor<__nv_bfloat16> h) const {
  run_mlp(*this, c,
          {.norm = NormKind::rms_f32, .rms_f32 = &norm, .x = Tensor<const __nv_bfloat16>(h),
           .out = OutKind::add_h, .h = h});
}

}
