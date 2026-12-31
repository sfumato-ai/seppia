#include "nn/mlp.h"

#include "core/math.h"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "nn/internal.h"

#include <algorithm>
#include <stdexcept>

namespace seppia::nn {
namespace {

struct SwigluPair {
    weights::Dense gate{};
    weights::Dense up{};
    bool valid = false;
};

SwigluPair resolve_swiglu_pair(const Mlp& mlp, bool allow_null_data) noexcept {
    if (mlp.act != Activation::swiglu) return {};
    if (mlp.is_split_gate()) {
        if (mlp.fc1.has_bias() || mlp.up.has_bias()) return {};
        return {mlp.fc1.w, mlp.up.w, true};
    }
    if (mlp.act_clamp != 0.0f || mlp.fc1.has_bias()) return {};
    const int hidden = mlp.hidden_features();
    if (hidden <= 0 || mlp.fc1.out_features() != 2 * hidden) return {};
    const auto g = weights::slice_rows(mlp.fc1.w, 0, hidden, allow_null_data);
    const auto u = weights::slice_rows(mlp.fc1.w, hidden, hidden, allow_null_data);
    if (!g.has_value() || !u.has_value()) return {};
    return {*g, *u, true};
}

void run_activation_inplace(Activation act, float act_clamp, Tensor<Bf16> buf,
                            cudaStream_t stream) {
    auto* ptr = detail::as_bf16(buf.data);
    switch (act) {
        case Activation::none:
            return;
        case Activation::gelu_tanh:
            kernels::norm::gelu_tanh(ptr, buf.numel(), stream);
            return;
        case Activation::gelu_exact:
            kernels::norm::gelu_exact(ptr, buf.numel(), stream);
            return;
        case Activation::silu:
            kernels::norm::silu(ptr, buf.numel(), stream);
            return;
        case Activation::squared_relu_tanh:
            kernels::norm::squared_relu_tanh(ptr, buf.numel(), act_clamp, stream);
            return;
        case Activation::swiglu:
        case Activation::swiglu7:
            throw std::invalid_argument("Mlp: gated activation cannot run inplace");
    }
    throw std::invalid_argument("Mlp: unsupported activation");
}

void run_mlp(const Mlp& mlp, Ctx& c, RmsNormRef norm, Tensor<const Bf16> x,
             detail::OutKind out_kind, Tensor<Bf16> dst_buf) {
    const int rows = x.rows;
    const int in_cols = mlp.in_features();
    const int hidden = mlp.hidden_features();
    const int out_cols = mlp.out_features();
    const bool split = mlp.is_split_gate();

    if (mlp.act == Activation::swiglu7) {
        throw std::invalid_argument("Mlp: Activation::swiglu7 is not supported");
    }
    if (x.cols != in_cols) throw std::invalid_argument("Mlp: input cols mismatch");
    if (split) {
        if (mlp.act != Activation::swiglu) {
            throw std::invalid_argument("Mlp: split gate/up requires Activation::swiglu");
        }
        if (mlp.fc1.out_features() != hidden || mlp.up.out_features() != hidden ||
            mlp.up.in_features() != in_cols) {
            throw std::invalid_argument("Mlp: split gate/up shape mismatch");
        }
    } else {
        const int want_fc1_out = (mlp.act == Activation::swiglu) ? (2 * hidden) : hidden;
        if (mlp.fc1.out_features() != want_fc1_out) {
            throw std::invalid_argument("Mlp: fc1/fc2 hidden width mismatch");
        }
    }
    if (dst_buf.rows != rows || dst_buf.cols != out_cols) {
        throw std::invalid_argument(out_kind == detail::OutKind::write_y
                                        ? "Mlp::forward: output shape mismatch"
                                        : "Mlp::add_to: hidden shape mismatch");
    }
    if (rows <= 0 || in_cols <= 0 || hidden <= 0 || out_cols <= 0) return;

    const int step = detail::effective_chunk(rows, mlp.chunk_rows);
    const SwigluPair swiglu_pair = resolve_swiglu_pair(mlp, c.is_measuring());

    for (int r0 = 0; r0 < rows; r0 += step) {
        auto tmp = c.scope();
        const int n = std::min(step, rows - r0);

        Tensor<const Bf16> in = x.slice(r0, n);
        if (norm.active()) {
            auto norm_tmp = c.alloc<Bf16>(n, in_cols);
            norm.apply(c, in, norm_tmp);
            in = norm_tmp;
        }

        Tensor<Bf16> act_in{};
        const bool in_aligned16 =
            c.is_measuring() || norm.active() ||
            (reinterpret_cast<std::uintptr_t>(in.data) & 15u) == 0u;
        const bool use_fused_mx_pair =
            swiglu_pair.valid && (n <= kernels::dense::k_max_decode_m || in_aligned16) &&
            pick_mlp_path({.fc1_w = mlp.fc1.w,
                           .up_w = mlp.up.w,
                           .act = mlp.act,
                           .has_bias = mlp.fc1.has_bias() || mlp.up.has_bias(),
                           .act_clamp = mlp.act_clamp,
                           .hidden = hidden,
                           .rows = n,
                           .facts = detail::resolve_facts(mlp.fc1.facts),
                           .paths = detail::resolve_paths(mlp.fc1.paths),
                           .allow_native_wide = mlp.fc1.allow_native_wide &&
                                                (!split || mlp.up.allow_native_wide),
                           .prefer_a16_decode = mlp.fc1.prefer_a16_decode &&
                                                (!split || mlp.up.prefer_a16_decode)}) ==
                SplitMlpPath::fused_mx_mma_pair;
        if (use_fused_mx_pair) {
            const gpu::Facts& facts = detail::resolve_facts(mlp.fc1.facts);
            const gpu::Paths& paths = detail::resolve_paths(mlp.fc1.paths);
            auto act_buf = c.alloc<Bf16>(n, hidden);
            auto mx_sc = c.scope();
            const std::size_t mx_ws_bytes =
                kernels::dense::mx_mma_scratch_bytes(hidden, in_cols, n, facts, true);
            auto mx_ws = mx_ws_bytes > 0 ? c.alloc_ws(mx_ws_bytes) : Workspace{};
            if (!c.is_measuring()) {
                const kernels::dense::MxMmaWorkspace mws{mx_ws.data, mx_ws.bytes};
                kernels::dense::mx_mma_gate_up_bf16(in.data, n, swiglu_pair.gate, swiglu_pair.up,
                                                    act_buf.data, facts, paths, c.stream, mws);
            }
            act_in = act_buf;
        } else if (split) {
            auto gate_buf = c.alloc<Bf16>(n, hidden);
            {
                auto up_scope = c.scope();
                auto up_buf = c.alloc<Bf16>(n, hidden);
                mlp.fc1.forward(c, in, gate_buf);
                mlp.up.forward(c, in, up_buf);
                if (!c.is_measuring()) {
                    kernels::norm::swiglu_split(detail::as_bf16(gate_buf.data),
                                                detail::as_bf16(up_buf.data),
                                                detail::as_bf16(gate_buf.data), gate_buf.numel(),
                                                c.stream);
                }
            }
            act_in = gate_buf;
        } else if (mlp.act == Activation::swiglu) {
            const gpu::Facts& fc2_facts = detail::resolve_facts(mlp.fc2.facts);
            const gpu::Paths& fc2_paths = detail::resolve_paths(mlp.fc2.paths);
            const weights::Dense fc2_probe =
                c.is_measuring() ? detail::probe_dense_for_measure(mlp.fc2.w) : mlp.fc2.w;
            const bool allow_nvfp4_lt =
                fc2_facts.has_block_scaled_mma && kernels::blas::supports_nvfp4_gemm();
            const bool fuse_swiglu_nvfp4 =
                !mlp.fc2.has_bias() && mlp.fc2.w.format == weights::QuantFormat::nvfp4 &&
                mlp.fc2.w.act.scale > 0.0f && (hidden % 16) == 0 && n <= mlp.fc2.chunk_rows &&
                supports_fused_quant_act(fc2_probe, n, weights::ActMode::nvfp4, fc2_facts,
                                         fc2_paths, allow_nvfp4_lt, mlp.fc2.prefer_a16_decode);
            if (fuse_swiglu_nvfp4) {
                const int m_pad = math::align_up(n, 16);
                auto x_fp4 = c.alloc<uint8_t>(m_pad, hidden / 2);
                auto x_sc_ws = c.alloc_ws(kernels::dense::nvfp4_swizzled_scale_bytes(m_pad, hidden));
                {
                    auto fc1_scope = c.scope();
                    auto fc1_out = c.alloc<Bf16>(n, mlp.fc1.out_features());
                    mlp.fc1.forward(c, in, fc1_out);
                    if (!c.is_measuring()) {
                        kernels::dense::swiglu_quantize_bf16_to_nvfp4_swz(
                            fc1_out.data, n, hidden, 1.0f / mlp.fc2.w.act.scale, x_fp4.data,
                            static_cast<uint8_t*>(x_sc_ws.data), c.stream);
                    }
                }
                const QuantAct act = QuantAct::fused(weights::ActMode::nvfp4, x_fp4.data,
                                                     x_sc_ws.data, n, hidden);
                Tensor<const Bf16> empty_in{nullptr, n, hidden};
                if (out_kind == detail::OutKind::write_y) {
                    mlp.fc2.forward(c, empty_in, dst_buf.slice(r0, n), &act);
                } else {
                    mlp.fc2.add_to(c, empty_in, dst_buf.slice(r0, n), &act);
                }
                continue;
            }
            auto act_buf = c.alloc<Bf16>(n, hidden);
            {
                auto fc1_scope = c.scope();
                auto fc1_out = c.alloc<Bf16>(n, mlp.fc1.out_features());
                mlp.fc1.forward(c, in, fc1_out);
                if (!c.is_measuring()) {
                    kernels::norm::swiglu(detail::as_bf16(fc1_out.data),
                                          detail::as_bf16(act_buf.data), n, hidden, c.stream);
                }
            }
            act_in = act_buf;
        } else {
            auto fc1_out = c.alloc<Bf16>(n, hidden);
            const bool fuse_sqrelu_q8 =
                mlp.act == Activation::squared_relu_tanh &&
                out_kind == detail::OutKind::write_y && !mlp.fc2.has_bias() &&
                n <= kernels::dense::k_max_decode_m && (hidden & 31) == 0 &&
                kernels::dense::can_prepare_q8_1(mlp.fc2.w, n);
            if (mlp.act == Activation::squared_relu_tanh && !fuse_sqrelu_q8) {
                mlp.fc1.forward_with_epilogue(
                    c, in, fc1_out,
                    kernels::dense::DenseEpilogue{
                        .kind = kernels::dense::DenseEpilogueKind::squared_relu_tanh,
                        .act_clamp = mlp.act_clamp});
                act_in = fc1_out;
            } else {
                mlp.fc1.forward(c, in, fc1_out);
                if (fuse_sqrelu_q8) {
                    auto q8_sc = c.scope();
                    const std::size_t q8_bytes = kernels::dense::q8_1_scratch_bytes(n, hidden);
                    auto q8_ws = c.alloc_ws(q8_bytes);
                    if (!c.is_measuring()) {
                        const kernels::dense::Q8Scratch q8 = kernels::dense::bind_q8_1_scratch(
                            q8_ws.data, q8_ws.bytes, n, hidden);
                        const bool needs_sum = kernels::dense::q8_1_needs_sum(mlp.fc2.w.format);
                        kernels::norm::squared_relu_tanh_to_q8_1(
                            detail::as_bf16(fc1_out.data), n, hidden, mlp.act_clamp, q8.qs, q8.ds,
                            needs_sum, c.stream);
                        const gpu::Facts& facts = detail::resolve_facts(mlp.fc2.facts);
                        const gpu::Paths& paths = detail::resolve_paths(mlp.fc2.paths);
                        kernels::dense::gemv_bf16_prepared(fc1_out.data, n, hidden, mlp.fc2.w,
                                                           dst_buf.slice(r0, n).data, q8, facts,
                                                           paths, c.stream, c.q8_ws);
                    }
                    continue;
                }
                if (!c.is_measuring()) {
                    run_activation_inplace(mlp.act, mlp.act_clamp, fc1_out, c.stream);
                }
                act_in = fc1_out;
            }
        }

        if (out_kind == detail::OutKind::write_y) mlp.fc2.forward(c, act_in, dst_buf.slice(r0, n));
        else mlp.fc2.add_to(c, act_in, dst_buf.slice(r0, n));
    }
}

}  // namespace

void Mlp::forward(Ctx& c, Tensor<const Bf16> x, Tensor<Bf16> y) const {
    run_mlp(*this, c, {}, x, detail::OutKind::write_y, y);
}

void Mlp::forward(Ctx& c, RmsNormRef norm, Tensor<const Bf16> x, Tensor<Bf16> y) const {
    run_mlp(*this, c, norm, x, detail::OutKind::write_y, y);
}

void Mlp::add_to(Ctx& c, Tensor<const Bf16> x, Tensor<Bf16> h) const {
    run_mlp(*this, c, {}, x, detail::OutKind::add_h, h);
}

void Mlp::add_to(Ctx& c, RmsNormRef norm, Tensor<Bf16> h) const {
    run_mlp(*this, c, norm, Tensor<const Bf16>(h), detail::OutKind::add_h, h);
}

}  // namespace seppia::nn
