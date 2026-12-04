#include "models/qwen4/qwen4_internal.h"

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "core/host/math.h"
#include "core/host/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/gdn/gdn.h"
#include "kernels/moe/moe.h"
#include "kernels/norm/norm.h"
#include "kernels/rope/rope.h"
#include "models/common/suffix.h"
#include "models/qwen4/qwen4_kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

std::optional<weights::DenseFormat> ple_storage_to_dense(weights::Storage s) noexcept {
    switch (s) {
        case weights::Storage::bf16:   return weights::DenseFormat::bf16;
        case weights::Storage::q4_0:   return weights::DenseFormat::q4_0;
        case weights::Storage::q5_0:   return weights::DenseFormat::q5_0;
        case weights::Storage::q8_0:   return weights::DenseFormat::q8_0;
        case weights::Storage::q4_k:   return weights::DenseFormat::q4_k;
        case weights::Storage::q5_k:   return weights::DenseFormat::q5_k;
        case weights::Storage::q6_k:   return weights::DenseFormat::q6_k;
        case weights::Storage::iq4_nl: return weights::DenseFormat::iq4_nl;
        case weights::Storage::iq4_xs: return weights::DenseFormat::iq4_xs;
        case weights::Storage::mxfp4:  return weights::DenseFormat::mxfp4;
        default:                       return std::nullopt;
    }
}

template <class Fp8Fn, class Q8Fn, class Int8Fn, class Bf16Fn>
void run_moe_prefill_stage(nn::Ctx& c, const weights::Expert& experts, weights::ExpertFormat fmt,
                           weights::GateUpLayout layout, bool is_gate_up, const uint16_t* in_bf16,
                           int q_rows, int q_cols, int tokens,
                           const kernels::moe::RouteWork& work, uint16_t* out_bf16,
                           const gpu::Facts& facts, const kernels::moe::Shape& shape, Fp8Fn fp8_fn,
                           Q8Fn q8_fn, Int8Fn int8_fn, Bf16Fn bf16_fn) {
    const bool use_fp8 =
        kernels::moe::wgemm_fp8_supported(fmt, layout, is_gate_up, facts, shape);
    const bool use_q8 =
        !use_fp8 && kernels::moe::wgemm_q8_supported(fmt, layout, is_gate_up, facts, shape);
    const bool use_int8 =
        !use_fp8 && !use_q8 && !facts.has_fp8 &&
        kernels::moe::wgemm_int8_supported(fmt, layout, is_gate_up, facts, shape);
    auto tmp = c.scope();
    if (use_fp8) {
        auto q_codes = c.alloc<uint8_t>(q_rows, q_cols);
        auto q_scales = c.alloc<float>(q_rows, 1);
        if (c.is_measuring()) return;
        kernels::moe::quantize_fp8(in_bf16, q_rows, q_cols, q_codes.data, q_scales.data, c.stream);
        fp8_fn(experts, q_codes.data, q_scales.data, tokens, work, out_bf16, facts, c.stream);
    } else if (use_q8) {
        auto q_codes = c.alloc<int8_t>(q_rows, q_cols);
        auto q_ds = c.alloc<float>(q_rows, (q_cols / 32) * 2);
        if (c.is_measuring()) return;
        kernels::moe::quantize_q8(in_bf16, q_rows, q_cols, q_codes.data, q_ds.data, c.stream);
        q8_fn(experts, q_codes.data, q_ds.data, tokens, work, out_bf16, facts, c.stream);
    } else if (use_int8) {
        auto q_codes = c.alloc<int8_t>(q_rows, q_cols);
        auto q_scales = c.alloc<float>(q_rows, 1);
        if (c.is_measuring()) return;
        kernels::moe::quantize_int8(in_bf16, q_rows, q_cols, q_codes.data, q_scales.data, c.stream);
        int8_fn(experts, q_codes.data, q_scales.data, tokens, work, out_bf16, facts, c.stream);
    } else {
        if (c.is_measuring()) return;
        bf16_fn(experts, in_bf16, tokens, work, out_bf16, facts, c.stream);
    }
}

bool prepare_shared_x(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                      std::initializer_list<const weights::Dense*> ws) {
    if (c.is_measuring() || x.rows <= 0 || x.rows > kernels::dense::k_max_decode_m) return false;
    int n_dp4a = 0;
    bool needs_sum = false;
    for (const weights::Dense* w : ws) {
        if (w == nullptr || !kernels::dense::can_prepare_q8_1(*w, x.rows)) continue;
        ++n_dp4a;
        needs_sum = needs_sum || kernels::dense::q8_1_needs_sum(w->format);
    }
    if (n_dp4a < 2) return false;
    kernels::dense::prepare_q8_1(x.data, x.rows, x.cols, needs_sum, c.stream);
    return true;
}

bool any_dp4a_weight(int tokens, std::initializer_list<const weights::Dense*> ws) noexcept {
    if (tokens <= 0 || tokens > kernels::dense::k_max_decode_m) return false;
    for (const weights::Dense* w : ws) {
        if (w != nullptr && kernels::dense::can_prepare_q8_1(*w, tokens)) return true;
    }
    return false;
}

bool can_prefill_quant_dense(const weights::Dense& w, int m) noexcept {
    if (m < 64 || w.rows < 64 || w.cols < 256 || (w.cols % 16) != 0 || (w.rows % 16) != 0) {
        return false;
    }
    switch (w.format) {
        case weights::DenseFormat::q4_0:
        case weights::DenseFormat::q5_0:
        case weights::DenseFormat::q8_0:
        case weights::DenseFormat::iq4_nl:
        case weights::DenseFormat::mxfp4:
            return (w.cols % 32) == 0;
        case weights::DenseFormat::q4_k:
        case weights::DenseFormat::q5_k:
        case weights::DenseFormat::q6_k:
        case weights::DenseFormat::iq4_xs:
            return (w.cols % 256) == 0;
        default:
            return false;
    }
}

bool hc_down_is_dp4a(const HcWeights& hc, int tokens) noexcept {
    const weights::Dense& w = hc.has_merged_down_inject() ? hc.down_inject : hc.down;
    return kernels::dense::can_prepare_q8_1(w, tokens);
}

}  // namespace

nn::Linear Qwen4Runtime::make_linear(const weights::Dense& w) const noexcept {
    nn::Linear lin{};
    lin.w = w;
    lin.facts = &cfg_.facts;
    lin.paths = &cfg_.profile.precision.paths;
    return lin;
}

nn::LmHead Qwen4Runtime::make_lm_head() const noexcept {
    nn::LmHead head{};
    head.w = weights_->lm_head;
    head.facts = &cfg_.facts;
    head.paths = &cfg_.profile.precision.paths;
    return head;
}

void Qwen4Runtime::run_linear_bf16(nn::Ctx& c, const weights::Dense& w,
                                   nn::Tensor<const __nv_bfloat16> x,
                                   nn::Tensor<__nv_bfloat16> out) const {
    if (x.rows <= 0 || w.rows <= 0 || w.cols <= 0) return;
    SEPPIA_CHECK(x.cols == w.cols && out.rows == x.rows && out.cols == w.rows,
                 "qwen4::run_linear_bf16: shape mismatch");
    if (kernels::dense::supports_gemv(w, x.rows)) {
        if (c.is_measuring()) return;
        kernels::dense::gemv_bf16(x.data, x.rows, w.cols, w, out.data, cfg_.facts,
                                  cfg_.profile.precision.paths, c.stream);
        return;
    }
    if (can_prefill_quant_dense(w, x.rows) && cfg_.facts.has_fp8) {
        auto sc = c.scope();
        const int m_pad = math::align_up(x.rows, 16);
        auto w_fp8 = c.alloc<uint8_t>(w.rows, w.cols);
        auto w_scales = c.alloc<float>(w.rows, 1);
        auto x_fp8 = c.alloc<uint8_t>(m_pad, w.cols);
        auto x_scales = c.alloc<float>(m_pad, 1);
        auto y_pad = (m_pad != x.rows) ? c.alloc<__nv_bfloat16>(m_pad, w.rows) : out;
        auto blas_ws = c.alloc_ws(kernels::blas::k_default_workspace_bytes);
        if (c.is_measuring()) return;
        kernels::dense::quantize_act_fp8(x.data, x.rows, w.cols, x_fp8.data, x_scales.data,
                                         c.stream);
        if (m_pad != x.rows) {
            CUDA_CHECK(cudaMemsetAsync(
                x_fp8.data + static_cast<std::size_t>(x.rows) * w.cols, 0,
                static_cast<std::size_t>(m_pad - x.rows) * w.cols, c.stream));
        }
        kernels::dense::dequant_fp8_rows(w, w_fp8.data, w_scales.data, c.stream);
        const bool ok = kernels::blas::fp8_gemm(
            x_fp8.data, w.cols, w_fp8.data, w.cols, y_pad.data, w.rows, false, m_pad, w.rows,
            w.cols, false, blas_ws.data, blas_ws.bytes, c.stream,
            cfg_.profile.precision.paths.prefill_gemm, cfg_.facts.sms);
        if (ok) {
            kernels::dense::scale_bf16_rows_cols(y_pad.data, w.rows, x_scales.data, w_scales.data,
                                                 x.rows, w.rows, c.stream);
            if (m_pad != x.rows) {
                CUDA_CHECK(cudaMemcpyAsync(
                    out.data, y_pad.data,
                    static_cast<std::size_t>(x.rows) * w.rows * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, c.stream));
            }
            return;
        }
        perf::state().note("fp8_gemm_fallback", "fp8_gemm unsupported; using bf16 linear");
    }
    make_linear(w).forward(c, x, out);
}

nn::Tensor<__nv_bfloat16> Qwen4Runtime::run_linear_bf16(nn::Ctx& c, const weights::Dense& w,
                                                        nn::Tensor<const __nv_bfloat16> x) const {
    auto out = c.alloc<__nv_bfloat16>(x.rows, w.rows);
    run_linear_bf16(c, w, x, out);
    return out;
}

void Qwen4Runtime::run_linear_bf16_prepared(nn::Ctx& c, const weights::Dense& w,
                                            nn::Tensor<const __nv_bfloat16> x,
                                            nn::Tensor<__nv_bfloat16> out, bool q8_ready) const {
    if (x.rows <= 0 || w.rows <= 0 || w.cols <= 0) return;
    SEPPIA_CHECK(x.cols == w.cols && out.rows == x.rows && out.cols == w.rows,
                 "qwen4::run_linear_bf16_prepared: shape mismatch");
    if (q8_ready && kernels::dense::can_prepare_q8_1(w, x.rows)) {
        if (c.is_measuring()) return;
        kernels::dense::gemv_bf16_prepared(x.data, x.rows, w.cols, w, out.data, cfg_.facts,
                                           cfg_.profile.precision.paths, c.stream);
        return;
    }
    run_linear_bf16(c, w, x, out);
}

nn::Tensor<__nv_bfloat16> Qwen4Runtime::run_linear_bf16_prepared(
    nn::Ctx& c, const weights::Dense& w, nn::Tensor<const __nv_bfloat16> x, bool q8_ready) const {
    auto out = c.alloc<__nv_bfloat16>(x.rows, w.rows);
    run_linear_bf16_prepared(c, w, x, out, q8_ready);
    return out;
}

const float* Qwen4Runtime::next_layer_norm_w(int layer_idx, int end_layer,
                                             bool fuse_head_norm) const noexcept {
    const int next = layer_idx + 1;
    if (next < end_layer) {
        const LayerWeights& nlw = weights_->layers[static_cast<std::size_t>(next)];
        return nlw.has_ple ? nullptr : nlw.hc_attn.norm;
    }
    if (next == model_.num_layers && fuse_head_norm) {
        return weights_->hc_head.norm;
    }
    return nullptr;
}

bool Qwen4Runtime::next_layer_wants_hc_q8(int layer_idx, int end_layer, bool fuse_head_norm,
                                          int tokens) const noexcept {
    const int next = layer_idx + 1;
    if (next < end_layer) {
        const LayerWeights& nlw = weights_->layers[static_cast<std::size_t>(next)];
        return !nlw.has_ple && hc_down_is_dp4a(nlw.hc_attn, tokens);
    }
    if (next == model_.num_layers && fuse_head_norm) {
        return hc_down_is_dp4a(weights_->hc_head, tokens);
    }
    return false;
}

void Qwen4Runtime::stage_ple_async(std::span<const int32_t> tokens,
                                   std::span<const int32_t> prev_tokens) {
    if (!state_->has_ple || tokens.empty()) return;
    const PleParams& pp = weights_->ple_table.params();
    const int n_tokens = static_cast<int>(tokens.size());
    SEPPIA_CHECK(n_tokens <= state_->ple_max_stage_tokens,
                 "qwen4: PLE token chunk exceeds staging capacity");
    const std::size_t n_rows = static_cast<std::size_t>(n_tokens) * pp.n_heads;
    std::vector<int32_t> row_ids(n_rows);
    hash_tokens(pp, tokens, prev_tokens, row_ids);

    const int slot = state_->ple_ring_slot;
    state_->ple_ring_slot ^= 1;
    std::byte* host_dst = state_->ple_host_ring[static_cast<std::size_t>(slot)].data();
    weights_->ple_table.gather_rows_raw(row_ids, host_dst);

    const std::size_t copy_bytes = n_rows * state_->ple_row_bytes;
    state_->ple_dev_raw.copy_from_host_async(host_dst, copy_bytes, state_->ple_copy_stream.get());
    state_->ple_ready_event.record(state_->ple_copy_stream.get());
}

void Qwen4Runtime::stage_embed_if_host(std::span<const int32_t> tokens) {
    if (!weights_->embed_on_host || tokens.empty()) return;
    const int n_tokens = static_cast<int>(tokens.size());
    SEPPIA_CHECK(n_tokens <= k_max_decode_m, "qwen4: host embed stage exceeds k_max_decode_m");
    const std::size_t rb = static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
    const auto* base = static_cast<const std::byte*>(weights_->embed.data);
    for (int i = 0; i < n_tokens; ++i) {
        const int32_t id = tokens[static_cast<std::size_t>(i)];
        SEPPIA_CHECK(id >= 0 && id < model_.vocab_size, "qwen4: token id out of range");
        CUDA_CHECK(cudaMemcpyAsync(
            state_->dev_embed_stage + static_cast<std::size_t>(i) * model_.hidden,
            base + static_cast<std::size_t>(id) * rb, rb, cudaMemcpyHostToDevice, stream_.get()));
    }
}

nn::Tensor<__nv_bfloat16> Qwen4Runtime::run_hc_mix(nn::Ctx& c, const HcWeights& hc,
                                                   nn::Tensor<const __nv_bfloat16> hc_state,
                                                   nn::Tensor<const __nv_bfloat16> pre_normed,
                                                   float* inject_out, bool xn_q8_ready,
                                                   bool emit_x_q8, uint16_t* taps, int num_taps,
                                                   int tap_slot, bool& x_q8_ready) const {
    const int tokens = hc_state.rows;
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_lowrank = model_.hc_lowrank > 0 ? model_.hc_lowrank : k_hc_lowrank;
    const int hc_dim = hc_count * hidden;
    x_q8_ready = false;

    auto mixed = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto tmp = c.scope();
    nn::Tensor<const __nv_bfloat16> xn = pre_normed;
    bool q8_xn = (pre_normed.rows > 0) && xn_q8_ready;
    if (pre_normed.rows == 0) {
        auto xn_buf = c.alloc<__nv_bfloat16>(tokens, hc_dim);
        if (!c.is_measuring()) {
            kernels_q4::grouped_rms_norm_bf16(hc_state.data, hc.norm, xn_buf.data, tokens, hc_count,
                                              hidden, model_.rms_norm_eps, c.stream);
        }
        xn = xn_buf;
    }

    auto lo = c.alloc<__nv_bfloat16>(tokens, hc_lowrank);
    bool lo_q8 = false;
    const bool want_lo_q8 = !c.is_measuring() && kernels::dense::can_prepare_q8_1(hc.up, tokens);
    const kernels::dense::Q8Scratch q8 =
        (want_lo_q8 || (emit_x_q8 && !c.is_measuring())) ? kernels::dense::q8_1_scratch()
                                                         : kernels::dense::Q8Scratch{};
    if (hc.has_merged_down_inject()) {
        auto raw = run_linear_bf16_prepared(c, hc.down_inject, xn, q8_xn);
        if (!c.is_measuring()) {
            lo_q8 = kernels_q4::hc_silu_div_and_inject(
                raw.data, nullptr, lo.data, inject_out, tokens, hc_lowrank, hc_count, true,
                c.stream, want_lo_q8 ? q8.qs : nullptr, want_lo_q8 ? q8.ds : nullptr);
        }
    } else {
        if (!q8_xn && inject_out != nullptr && hc.inject.data != nullptr) {
            q8_xn = prepare_shared_x(c, xn, {&hc.down, &hc.inject});
        }
        auto raw_lo = run_linear_bf16_prepared(c, hc.down, xn, q8_xn);
        nn::Tensor<__nv_bfloat16> raw_inj{};
        if (inject_out != nullptr && hc.inject.data != nullptr) {
            raw_inj = run_linear_bf16_prepared(c, hc.inject, xn, q8_xn);
        }
        if (!c.is_measuring()) {
            lo_q8 = kernels_q4::hc_silu_div_and_inject(
                raw_lo.data, raw_inj.data, lo.data, inject_out, tokens, hc_lowrank, hc_count, false,
                c.stream, want_lo_q8 ? q8.qs : nullptr, want_lo_q8 ? q8.ds : nullptr);
        }
    }

    auto gate = run_linear_bf16_prepared(c, hc.up, lo, lo_q8);
    if (!c.is_measuring()) {
        x_q8_ready = kernels_q4::hc_pre_mix(
            xn.data, gate.data, mixed.data, tokens, hidden, hc_count, c.stream, taps, num_taps,
            tap_slot, emit_x_q8 ? q8.qs : nullptr, emit_x_q8 ? q8.ds : nullptr);
    }
    return mixed;
}

void Qwen4Runtime::run_ple_layer(nn::Ctx& c, const LayerWeights& lw,
                                 nn::Tensor<__nv_bfloat16> hc_state, int tokens,
                                 bool record_snapshots) const {
    if (!state_->has_ple || !lw.ple.valid() || tokens <= 0) return;

    const PleParams& pp = weights_->ple_table.params();
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;

    auto tmp = c.scope();
    auto ple_emb = c.alloc<__nv_bfloat16>(tokens, pp.embed_dim);
    if (!c.is_measuring()) {
        const weights::Storage st = weights_->ple_table.storage();
        if (const auto dfmt = ple_storage_to_dense(st); dfmt.has_value()) {
            weights::Dense raw_d{state_->ple_dev_raw.data(), nullptr, nullptr, nullptr,
                                 tokens * pp.n_heads,        pp.head_dim, 0,   *dfmt};
            kernels::dense::dequant_rows(raw_d, ple_emb.data, c.stream);
        } else {
            kernels_q4::dequant_ple_scalar(state_->ple_dev_raw.data(), st,
                                           weights_->ple_table.fp8_scale(),
                                           tokens * pp.embed_dim, ple_emb.data, c.stream);
        }
    }

    const bool q8_ple = prepare_shared_x(c, ple_emb, {&lw.ple.key, &lw.ple.value});
    auto key = run_linear_bf16_prepared(c, lw.ple.key, ple_emb, q8_ple);
    auto val = run_linear_bf16_prepared(c, lw.ple.value, ple_emb, q8_ple);
    auto query = c.alloc<__nv_bfloat16>(tokens, hc_dim);
    auto gated = c.alloc<__nv_bfloat16>(tokens, hc_dim);
    auto gated_norm = c.alloc<__nv_bfloat16>(tokens, hc_dim);

    if (!c.is_measuring()) {
        kernels_q4::grouped_rms_norm_bf16(key.data, lw.ple.norm_key, key.data, tokens, hc_count,
                                          hidden, model_.rms_norm_eps, c.stream);
        kernels_q4::grouped_rms_norm_bf16(hc_state.data, lw.ple.norm_query, query.data, tokens,
                                          hc_count, hidden, model_.rms_norm_eps, c.stream);
        kernels_q4::ple_gate_value(key.data, query.data, val.data, gated.data, tokens, hc_count,
                                   hidden, c.stream);
        kernels_q4::grouped_rms_norm_bf16(gated.data, lw.ple.norm_conv, gated_norm.data, tokens,
                                          hc_count, hidden, model_.rms_norm_eps, c.stream);
        kernels_q4::ple_dilated_conv1d_silu_add(
            gated_norm.data, gated.data, lw.ple.conv_w, state_->ple_conv, state_->ple_conv,
            hc_state.data, tokens, hc_dim, pp.conv_k, pp.ngram_size, c.stream,
            record_snapshots ? state_->ple_conv_snap : nullptr, -1);
    }
}

nn::Tensor<__nv_bfloat16> Qwen4Runtime::run_gdn_layer(nn::Ctx& c, const LayerWeights& lw,
                                                      int gdn_idx,
                                                      nn::Tensor<const __nv_bfloat16> x,
                                                      bool x_q8_ready, bool is_prefill,
                                                      bool record_snapshots) const {
    const int tokens = x.rows;
    const int hidden = model_.hidden;
    const kernels::gdn::Shape shape{
        .k_heads = model_.gdn_k_heads > 0 ? model_.gdn_k_heads : k_gdn_k_heads,
        .v_heads = model_.gdn_v_heads > 0 ? model_.gdn_v_heads : k_gdn_v_heads,
        .head_dim = model_.gdn_head_dim > 0 ? model_.gdn_head_dim : k_gdn_head_dim,
        .conv_k = model_.gdn_conv_k > 0 ? model_.gdn_conv_k : k_gdn_conv_k,
        .rms_eps = model_.rms_norm_eps,
        .head_map = lw.gdn.head_map,
    };
    const int qkv_dim = shape.qkv_dim();
    const int val_dim = shape.value_dim();
    const int key_dim = shape.key_dim();

    auto out = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto tmp = c.scope();

    const bool q8_x =
        x_q8_ready ||
        prepare_shared_x(c, x,
                         {lw.gdn.qkv_z.data ? &lw.gdn.qkv_z : &lw.gdn.qkv,
                          lw.gdn.qkv_z.data ? nullptr : &lw.gdn.z,
                          lw.gdn.ba.data ? &lw.gdn.ba : &lw.gdn.b,
                          lw.gdn.ba.data ? nullptr : &lw.gdn.a});

    nn::Tensor<__nv_bfloat16> qkv{};
    nn::Tensor<__nv_bfloat16> z{};
    if (lw.gdn.qkv_z.data != nullptr) {
        auto qkvz = run_linear_bf16_prepared(c, lw.gdn.qkv_z, x, q8_x);
        if (tokens == 1 && (qkv_dim & 7) == 0) {
            qkv = {qkvz.data, 1, qkv_dim};
            z = {qkvz.data ? qkvz.data + qkv_dim : nullptr, 1, val_dim};
        } else {
            qkv = c.alloc<__nv_bfloat16>(tokens, qkv_dim);
            z = c.alloc<__nv_bfloat16>(tokens, val_dim);
            if (!c.is_measuring()) {
                kernels_q4::split_cols_bf16(qkvz.data, qkv.data, z.data, tokens, qkv_dim, val_dim,
                                            c.stream);
            }
        }
    } else {
        qkv = run_linear_bf16_prepared(c, lw.gdn.qkv, x, q8_x);
        z = run_linear_bf16_prepared(c, lw.gdn.z, x, q8_x);
    }

    nn::Tensor<__nv_bfloat16> b{};
    nn::Tensor<__nv_bfloat16> a{};
    if (lw.gdn.ba.data != nullptr) {
        auto ba = run_linear_bf16_prepared(c, lw.gdn.ba, x, q8_x);
        if (tokens == 1 && (shape.v_heads & 7) == 0) {
            b = {ba.data, 1, shape.v_heads};
            a = {ba.data ? ba.data + shape.v_heads : nullptr, 1, shape.v_heads};
        } else {
            b = c.alloc<__nv_bfloat16>(tokens, shape.v_heads);
            a = c.alloc<__nv_bfloat16>(tokens, shape.v_heads);
            if (!c.is_measuring()) {
                kernels_q4::split_cols_bf16(ba.data, b.data, a.data, tokens, shape.v_heads,
                                            shape.v_heads, c.stream);
            }
        }
    } else {
        b = run_linear_bf16_prepared(c, lw.gdn.b, x, q8_x);
        a = run_linear_bf16_prepared(c, lw.gdn.a, x, q8_x);
    }

    auto qkv_conv = c.alloc<__nv_bfloat16>(tokens, qkv_dim);
    auto core_out = c.alloc<__nv_bfloat16>(tokens, val_dim);

    float* const conv_s = state_->gdn_conv[static_cast<std::size_t>(gdn_idx)];
    float* const rec_s = state_->gdn_rec[static_cast<std::size_t>(gdn_idx)];
    float* const conv_snap =
        record_snapshots ? state_->gdn_conv_snap[static_cast<std::size_t>(gdn_idx)] : nullptr;
    float* const rec_snap =
        record_snapshots ? state_->gdn_rec_snap[static_cast<std::size_t>(gdn_idx)] : nullptr;

    if (!c.is_measuring()) {
        kernels::gdn::conv1d_silu(qkv.data, lw.gdn.conv_w, conv_s, conv_s, qkv_conv.data, tokens,
                                  qkv_dim, shape.conv_k, c.stream, conv_snap, -1);
    }

    const __nv_bfloat16* const q_ptr = qkv_conv.data;
    const __nv_bfloat16* const k_ptr = qkv_conv.data ? (qkv_conv.data + key_dim) : nullptr;
    const __nv_bfloat16* const v_ptr = qkv_conv.data ? (qkv_conv.data + 2 * key_dim) : nullptr;

    if (!is_prefill) {
        if (!c.is_measuring()) {
            kernels::gdn::recurrent_step_fused(shape, q_ptr, k_ptr, v_ptr, qkv_dim, qkv_dim,
                                               qkv_dim, a.data, b.data, lw.gdn.a_log,
                                               lw.gdn.dt_bias, lw.gdn.a_is_neg_exp, rec_s, rec_s,
                                               core_out.data, tokens, c.stream, rec_snap, -1);
        }
    } else {
        auto g_buf = c.alloc<float>(tokens, shape.v_heads);
        auto beta_buf = c.alloc<float>(tokens, shape.v_heads);
        if (!c.is_measuring()) {
            kernels::gdn::compute_gates(a.data, b.data, lw.gdn.a_log, lw.gdn.dt_bias, tokens,
                                        shape.v_heads, g_buf.data, beta_buf.data, c.stream,
                                        lw.gdn.a_is_neg_exp);
            kernels::gdn::prefill(shape, q_ptr, k_ptr, v_ptr, qkv_dim, qkv_dim, qkv_dim, g_buf.data,
                                  beta_buf.data, rec_s, rec_s, core_out.data, tokens, c.stream);
        }
    }

    bool out_q8 = false;
    if (!c.is_measuring()) {
        if (!is_prefill && kernels::dense::can_prepare_q8_1(lw.gdn.out, tokens)) {
            const kernels::dense::Q8Scratch q8 = kernels::dense::q8_1_scratch();
            out_q8 = kernels::gdn::rms_norm_gated_sigmoid_q8(
                core_out.data, z.data, lw.gdn.norm_w, tokens * shape.v_heads, shape.head_dim,
                shape.rms_eps, core_out.data, q8.qs, q8.ds, c.stream);
        } else {
            kernels::gdn::rms_norm_gated_sigmoid(core_out.data, z.data, lw.gdn.norm_w,
                                                 tokens * shape.v_heads, shape.head_dim,
                                                 shape.rms_eps, core_out.data, c.stream);
        }
    }
    run_linear_bf16_prepared(c, lw.gdn.out, core_out, out, out_q8);
    return out;
}

nn::Tensor<__nv_bfloat16> Qwen4Runtime::run_qsa_layer(nn::Ctx& c, const LayerWeights& lw,
                                                      int full_idx,
                                                      nn::Tensor<const __nv_bfloat16> x,
                                                      bool x_q8_ready, int pos0,
                                                      const int64_t* pos_dev,
                                                      const int32_t* mrope_thw, bool is_prefill,
                                                      bool sparse_qsa) const {
    const int tokens = x.rows;
    const int hidden = model_.hidden;
    const int q_heads = model_.q_heads;
    const int kv_heads = model_.kv_heads;
    const int head_dim = model_.head_dim;
    const int rotary_dim = model_.effective_rotary_dim();
    const int idx_q_heads = model_.indexer_q_heads > 0 ? model_.indexer_q_heads : k_idx_q_heads;
    const int idx_kv_heads = model_.indexer_kv_heads > 0 ? model_.indexer_kv_heads : k_idx_kv_heads;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const int idx_ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_budget = model_.indexer_budget > 0 ? model_.indexer_budget : k_idx_budget;
    const int top_blocks = idx_budget / idx_ratio;

    const kernels::attn::GqaShape shape{
        .q_heads = q_heads,
        .kv_heads = kv_heads,
        .head_dim = head_dim,
    };

    auto out = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto tmp = c.scope();

    const bool need_idx_q = is_prefill || sparse_qsa || c.is_measuring();
    const bool q8_x =
        x_q8_ready ||
        prepare_shared_x(c, x,
                         {lw.qsa.qkv.data ? &lw.qsa.qkv : &lw.qsa.q,
                          lw.qsa.qkv.data ? nullptr : &lw.qsa.k,
                          lw.qsa.qkv.data ? nullptr : &lw.qsa.v,
                          lw.qsa.idx_qk.data ? &lw.qsa.idx_qk : (need_idx_q ? &lw.qsa.idx_q : nullptr),
                          lw.qsa.idx_qk.data ? nullptr : &lw.qsa.idx_k});

    const int qg_dim = q_heads * head_dim * 2;
    const int kv_dim = kv_heads * head_dim;
    nn::Tensor<__nv_bfloat16> qg{};
    nn::Tensor<__nv_bfloat16> k{};
    nn::Tensor<__nv_bfloat16> v{};
    if (lw.qsa.qkv.data != nullptr) {
        auto qkv = run_linear_bf16_prepared(c, lw.qsa.qkv, x, q8_x);
        if (tokens == 1 && (qg_dim & 7) == 0 && (kv_dim & 7) == 0) {
            qg = {qkv.data, 1, qg_dim};
            k = {qkv.data ? qkv.data + qg_dim : nullptr, 1, kv_dim};
            v = {qkv.data ? qkv.data + qg_dim + kv_dim : nullptr, 1, kv_dim};
        } else {
            qg = c.alloc<__nv_bfloat16>(tokens, qg_dim);
            k = c.alloc<__nv_bfloat16>(tokens, kv_dim);
            v = c.alloc<__nv_bfloat16>(tokens, kv_dim);
            if (!c.is_measuring()) {
                kernels_q4::split_qkv_bf16(qkv.data, qg.data, k.data, v.data, tokens, qg_dim,
                                           kv_dim, kv_dim, c.stream);
            }
        }
    } else {
        qg = run_linear_bf16_prepared(c, lw.qsa.q, x, q8_x);
        k = run_linear_bf16_prepared(c, lw.qsa.k, x, q8_x);
        v = run_linear_bf16_prepared(c, lw.qsa.v, x, q8_x);
    }

    const int idx_q_dim = idx_q_heads * idx_hd;
    const int idx_k_dim = idx_kv_heads * idx_hd;
    nn::Tensor<__nv_bfloat16> q_idx{};
    nn::Tensor<__nv_bfloat16> k_idx{};
    if (lw.qsa.idx_qk.data != nullptr) {
        auto qk_idx = run_linear_bf16_prepared(c, lw.qsa.idx_qk, x, q8_x);
        if (tokens == 1 && (idx_q_dim & 7) == 0) {
            q_idx = {qk_idx.data, 1, idx_q_dim};
            k_idx = {qk_idx.data ? qk_idx.data + idx_q_dim : nullptr, 1, idx_k_dim};
        } else {
            q_idx = c.alloc<__nv_bfloat16>(tokens, idx_q_dim);
            k_idx = c.alloc<__nv_bfloat16>(tokens, idx_k_dim);
            if (!c.is_measuring()) {
                kernels_q4::split_cols_bf16(qk_idx.data, q_idx.data, k_idx.data, tokens, idx_q_dim,
                                            idx_k_dim, c.stream);
            }
        }
    } else {
        if (need_idx_q) {
            q_idx = run_linear_bf16_prepared(c, lw.qsa.idx_q, x, q8_x);
        }
        k_idx = run_linear_bf16_prepared(c, lw.qsa.idx_k, x, q8_x);
    }

    auto q = c.alloc<__nv_bfloat16>(tokens, q_heads * head_dim);
    if (!c.is_measuring()) {
        kernels_q4::q_extract_rmsnorm(qg.data, lw.qsa.q_norm, q.data, tokens, q_heads, head_dim,
                                      model_.rms_norm_eps, c.stream);
        kernels::norm::rms_norm(k.data, lw.qsa.k_norm, tokens * kv_heads, head_dim,
                                model_.rms_norm_eps, k.data, c.stream);

        if (mrope_thw != nullptr) {
            kernels_q4::apply_imrope_neox_bf16(q.data, k.data, mrope_thw, tokens, q_heads,
                                               kv_heads, head_dim, rotary_dim, model_.rope_theta,
                                               c.stream);
        } else {
            kernels::rope::Args ra{};
            ra.q = q.data;
            ra.k = k.data;
            ra.tokens = tokens;
            ra.q_heads = q_heads;
            ra.kv_heads = kv_heads;
            ra.pos_offset = pos_dev ? 0 : pos0;
            ra.positions = pos_dev ? (pos_dev + 1) : nullptr;
            ra.pos_stride = 0;
            ra.params.theta = model_.rope_theta;
            ra.params.head_dim = head_dim;
            ra.params.rotary_dim = rotary_dim;
            kernels::rope::apply_neox(ra, c.stream);
        }

        kernels::attn::GqaPackKv pk{};
        pk.format = state_->kv_fmt;
        pk.k = k.data;
        pk.v = v.data;
        pk.tokens = tokens;
        pk.pos0 = pos_dev ? 0 : pos0;
        pk.pos_dev = pos_dev;
        pk.k_cache = state_->kv_k[full_idx];
        pk.v_cache = state_->kv_v[full_idx];
        pk.aux_cache = state_->kv_aux[full_idx];
        pk.k_sink = state_->kv_k_sink[full_idx];
        pk.v_sink = state_->kv_v_sink[full_idx];
        pk.k_win = state_->kv_k_win[full_idx];
        pk.v_win = state_->kv_v_win[full_idx];
        pk.shape = shape;
        kernels::attn::gqa_pack_kv(pk, c.stream);

        kernels::attn::QsaIndexAppend app{};
        app.k_raw = k_idx.data;
        app.k_norm_weight = lw.qsa.idx_k_norm;
        app.norm_eps = model_.rms_norm_eps;
        app.rotary_dim = rotary_dim;
        app.rope_theta = model_.rope_theta;
        app.head_dim = idx_hd;
        app.compress_ratio = idx_ratio;
        app.tokens = tokens;
        app.pos0 = pos_dev ? 0 : pos0;
        app.pos_dev = pos_dev;
        app.k_raw_tail = state_->qsa_k_tail[full_idx];
        app.k_pool_fp8 = state_->qsa_k_pool[full_idx];
        kernels::attn::qsa_index_append(app, c.stream);
    }

    auto attn_out = c.alloc<__nv_bfloat16>(tokens, q_heads * head_dim);
    const __nv_bfloat16* const gate_ptr = qg.data ? (qg.data + head_dim) : nullptr;
    const int gate_hs = 2 * head_dim;
    const int gate_rs = q_heads * gate_hs;

    if (!is_prefill) {
        const bool run_sparse = sparse_qsa && top_blocks > 0;
        nn::Tensor<int32_t> sel_blocks{};
        nn::Tensor<int32_t> sel_counts{};
        nn::Workspace sel_ws{};
        if (run_sparse || c.is_measuring()) {
            sel_blocks = c.alloc<int32_t>(tokens, top_blocks);
            sel_counts = c.alloc<int32_t>(tokens, 1);
            sel_ws = c.alloc_ws(
                kernels::attn::qsa_index_select_scratch_bytes(tokens, state_->max_qsa_blocks));
        }
        auto dec_ws = c.alloc_ws(kernels::attn::gqa_decode_scratch_bytes(tokens, shape));

        if (!c.is_measuring()) {
            if (run_sparse) {
                kernels::norm::rms_norm(q_idx.data, lw.qsa.idx_q_norm, tokens * idx_q_heads, idx_hd,
                                        model_.rms_norm_eps, q_idx.data, c.stream);
                kernels::rope::Args ira{};
                ira.q = q_idx.data;
                ira.tokens = tokens;
                ira.q_heads = idx_q_heads;
                ira.pos_offset = pos_dev ? 0 : pos0;
                ira.positions = pos_dev;
                ira.pos_stride = 0;
                ira.params.theta = model_.rope_theta;
                ira.params.head_dim = idx_hd;
                ira.params.rotary_dim = rotary_dim;
                kernels::rope::apply_neox(ira, c.stream);

                kernels::attn::QsaIndexSelect sel{};
                sel.q_idx = q_idx.data;
                sel.k_pool_fp8 = state_->qsa_k_pool[full_idx];
                sel.m = tokens;
                sel.q_heads = idx_q_heads;
                sel.head_dim = idx_hd;
                sel.compress_ratio = idx_ratio;
                sel.budget_tokens = idx_budget;
                sel.pos0 = pos_dev ? 0 : pos0;
                sel.pos_dev = pos_dev;
                sel.max_blocks = state_->max_qsa_blocks;
                sel.scratch = sel_ws.data;
                sel.scratch_bytes = sel_ws.bytes;
                sel.selected_blocks = sel_blocks.data;
                sel.selected_counts = sel_counts.data;
                kernels::attn::qsa_index_select(sel, c.stream);
            }

            kernels::attn::GqaDecode dec{};
            dec.q = q.data;
            dec.gate = gate_ptr;
            dec.gate_head_stride = gate_hs;
            dec.gate_row_stride = gate_rs;
            dec.m = tokens;
            dec.format = state_->kv_fmt;
            dec.k_cache = state_->kv_k[full_idx];
            dec.v_cache = state_->kv_v[full_idx];
            dec.aux_cache = state_->kv_aux[full_idx];
            dec.k_sink = state_->kv_k_sink[full_idx];
            dec.v_sink = state_->kv_v_sink[full_idx];
            dec.k_win = state_->kv_k_win[full_idx];
            dec.v_win = state_->kv_v_win[full_idx];
            dec.pos0 = pos_dev ? 0 : pos0;
            dec.pos_dev = pos_dev;
            dec.max_ctx_tokens = state_->max_ctx;
            dec.selected_blocks = run_sparse ? sel_blocks.data : nullptr;
            dec.top_blocks = run_sparse ? top_blocks : 0;
            dec.compress_ratio = idx_ratio;
            dec.budget_tokens = idx_budget;
            dec.scratch = dec_ws.data;
            dec.scratch_bytes = dec_ws.bytes;
            dec.out = attn_out.data;
            dec.shape = shape;
            kernels::attn::gqa_decode(dec, c.stream);
        }
    } else {
        constexpr int k_sel_slice = 16;
        auto sel_blocks = c.alloc<int32_t>(tokens, top_blocks);
        auto sel_ws = c.alloc_ws(kernels::attn::qsa_index_select_scratch_bytes(
            std::min(tokens, k_sel_slice), state_->max_qsa_blocks));
        if (!c.is_measuring()) {
            const bool use_sparse = (pos0 + tokens) > idx_budget && top_blocks > 0;
            if (use_sparse) {
                kernels::norm::rms_norm(q_idx.data, lw.qsa.idx_q_norm, tokens * idx_q_heads, idx_hd,
                                        model_.rms_norm_eps, q_idx.data, c.stream);
                kernels::rope::Args ira{};
                ira.q = q_idx.data;
                ira.tokens = tokens;
                ira.q_heads = idx_q_heads;
                ira.pos_offset = pos0;
                ira.positions = nullptr;
                ira.pos_stride = 0;
                ira.params.theta = model_.rope_theta;
                ira.params.head_dim = idx_hd;
                ira.params.rotary_dim = rotary_dim;
                kernels::rope::apply_neox(ira, c.stream);

                const int cur_blocks = static_cast<int>((pos0 + tokens) / idx_ratio);
                for (int off = 0; off < tokens; off += k_sel_slice) {
                    const int m_sub = std::min(k_sel_slice, tokens - off);
                    kernels::attn::QsaIndexSelect sel{};
                    sel.q_idx = q_idx.data + static_cast<std::size_t>(off) * idx_q_heads * idx_hd;
                    sel.k_pool_fp8 = state_->qsa_k_pool[full_idx];
                    sel.m = m_sub;
                    sel.q_heads = idx_q_heads;
                    sel.head_dim = idx_hd;
                    sel.compress_ratio = idx_ratio;
                    sel.budget_tokens = idx_budget;
                    sel.pos0 = pos0 + off;
                    sel.pos_dev = nullptr;
                    sel.max_blocks = cur_blocks;
                    sel.scratch = sel_ws.data;
                    sel.scratch_bytes = sel_ws.bytes;
                    sel.selected_blocks =
                        sel_blocks.data + static_cast<std::size_t>(off) * top_blocks;
                    sel.selected_counts = nullptr;
                    kernels::attn::qsa_index_select(sel, c.stream);
                }
            }
            kernels::attn::GqaPrefill pre{};
            pre.q = q.data;
            pre.gate = gate_ptr;
            pre.gate_head_stride = gate_hs;
            pre.gate_row_stride = gate_rs;
            pre.format = state_->kv_fmt;
            pre.k_cache = state_->kv_k[full_idx];
            pre.v_cache = state_->kv_v[full_idx];
            pre.aux_cache = state_->kv_aux[full_idx];
            pre.k_sink = state_->kv_k_sink[full_idx];
            pre.v_sink = state_->kv_v_sink[full_idx];
            pre.k_win = state_->kv_k_win[full_idx];
            pre.v_win = state_->kv_v_win[full_idx];
            pre.tokens = tokens;
            pre.pos0 = pos0;
            pre.kv_len = pos0 + tokens;
            pre.selected_blocks = use_sparse ? sel_blocks.data : nullptr;
            pre.top_blocks = use_sparse ? top_blocks : 0;
            pre.compress_ratio = idx_ratio;
            pre.budget_tokens = idx_budget;
            pre.out = attn_out.data;
            pre.shape = shape;
            kernels::attn::gqa_prefill(pre, c.stream);
        }
    }

    run_linear_bf16(c, lw.qsa.o, attn_out, out);
    return out;
}

void Qwen4Runtime::run_moe_and_combine(nn::Ctx& c, const LayerWeights& lw,
                                       nn::Tensor<const __nv_bfloat16> x, bool x_q8_ready,
                                       nn::Tensor<__nv_bfloat16> hc_state, const float* inject_w,
                                       const float* next_norm_w,
                                       nn::Tensor<__nv_bfloat16> hc_norm_out, bool want_next_hc_q8,
                                       bool& next_hc_q8_ready, bool is_prefill) const {
    const int tokens = x.rows;
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const kernels::moe::Shape shape = kernels::moe::Shape::from(model_);
    next_hc_q8_ready = false;

    auto tmp = c.scope();

    const bool piggyback_gate =
        !is_prefill && lw.moe.shared_gate_inp.format == weights::DenseFormat::bf16 &&
        lw.moe.shared_gate_inp.rows == 1 && lw.moe.shared_gate_inp.cols == shape.hidden &&
        shape.experts == 256 && shape.top_k == 8 && shape.hidden == 2048;

    auto shared_out = c.alloc<__nv_bfloat16>(tokens, lw.moe.shared_down.rows);
    auto shared_gate = c.alloc<__nv_bfloat16>(tokens, lw.moe.shared_gate_inp.rows);
    {
        auto sh_sc = c.scope();
        const bool q8_x =
            x_q8_ready ||
            prepare_shared_x(c, x,
                             {&lw.moe.shared_gate, &lw.moe.shared_up,
                              piggyback_gate ? nullptr : &lw.moe.shared_gate_inp});
        nn::Tensor<__nv_bfloat16> gate_buf{};
        if (q8_x &&
            kernels::dense::supports_gemv_swiglu(lw.moe.shared_gate, lw.moe.shared_up, tokens)) {
            gate_buf = c.alloc<__nv_bfloat16>(tokens, lw.moe.shared_gate.rows);
            if (!c.is_measuring()) {
                kernels::dense::gemv_swiglu_bf16_prepared(
                    x.data, tokens, x.cols, lw.moe.shared_gate, lw.moe.shared_up, gate_buf.data,
                    cfg_.facts, cfg_.profile.precision.paths, c.stream);
            }
        } else {
            gate_buf = run_linear_bf16_prepared(c, lw.moe.shared_gate, x, q8_x);
            auto up_sc = c.scope();
            auto up_buf = run_linear_bf16_prepared(c, lw.moe.shared_up, x, q8_x);
            if (!c.is_measuring()) {
                kernels_q4::swiglu_split_bf16(gate_buf.data, up_buf.data, gate_buf.data,
                                              gate_buf.numel(), c.stream);
            }
        }
        if (!piggyback_gate) {
            run_linear_bf16_prepared(c, lw.moe.shared_gate_inp, x, shared_gate, q8_x);
        }
        run_linear_bf16(c, lw.moe.shared_down, gate_buf, shared_out);
    }

    if (!is_prefill) {
        auto idx = c.alloc<int32_t>(tokens, shape.top_k);
        auto wts = c.alloc<float>(tokens, shape.top_k);
        auto act = c.alloc<__nv_bfloat16>(tokens * shape.top_k, shape.inter);
        auto moe_f32 = c.alloc<float>(tokens, hidden);

        if (!c.is_measuring()) {
            kernels::dense::Router rcall{};
            rcall.x_bf16 = x.data;
            rcall.m = tokens;
            rcall.w_bf16 = lw.moe.router_w;
            rcall.idx = idx.data;
            rcall.wts = wts.data;
            rcall.hidden = shape.hidden;
            rcall.experts = shape.experts;
            rcall.top_k = shape.top_k;
            rcall.workspace = kernels::dense::Workspace{
                state_->router_scratch, state_->router_scratch_bytes, state_->router_counters,
                state_->router_counter_bytes};
            rcall.use_softmax = true;
            if (piggyback_gate) {
                rcall.extra_row_w_bf16 = lw.moe.shared_gate_inp.data;
                rcall.extra_row_out_bf16 = shared_gate.data;
            }
            kernels::dense::router(rcall, cfg_.facts, cfg_.profile.precision.paths, c.stream);

            const auto* x_u16 = reinterpret_cast<const uint16_t*>(x.data);
            auto* act_u16 = reinterpret_cast<uint16_t*>(act.data);
            kernels::moe::up(x_u16, tokens, idx.data, lw.moe.experts, act_u16, cfg_.facts,
                             cfg_.profile.precision.paths, c.stream, shape);

            kernels::moe::Workspace mws{state_->moe_scratch, state_->moe_scratch_bytes,
                                        state_->moe_counters, state_->moe_counter_bytes};
            kernels::moe::down(act_u16, tokens, idx.data, wts.data, lw.moe.experts, nullptr,
                               nullptr, moe_f32.data, nullptr, mws, cfg_.facts,
                               cfg_.profile.precision.paths, c.stream, shape);
            const bool emit_q8 = want_next_hc_q8 && next_norm_w != nullptr &&
                                 hc_norm_out.data != nullptr;
            const kernels::dense::Q8Scratch q8 =
                emit_q8 ? kernels::dense::q8_1_scratch() : kernels::dense::Q8Scratch{};
            next_hc_q8_ready = kernels_q4::hc_post_combine(
                hc_state.data, moe_f32.data, nullptr, shared_out.data, shared_gate.data, inject_w,
                next_norm_w, hc_norm_out.data, tokens, hidden, hc_count, model_.rms_norm_eps,
                c.stream, emit_q8 ? q8.qs : nullptr, emit_q8 ? q8.ds : nullptr);
        }
        return;
    }

    auto logits = c.alloc<float>(tokens, shape.experts);
    {
        auto bscope = c.scope();
        auto blas_ws = c.alloc_ws(kernels::blas::k_default_workspace_bytes);
        if (!c.is_measuring()) {
            kernels::blas::bf16_gemm(x.data, hidden, lw.moe.router_w, hidden, logits.data,
                                     shape.experts, true, tokens, shape.experts, hidden,
                                     blas_ws.data, blas_ws.bytes, c.stream,
                                     cfg_.profile.precision.paths.prefill_gemm, cfg_.facts.sms);
        }
    }

    auto idx = c.alloc<int32_t>(tokens, shape.top_k);
    auto wts = c.alloc<float>(tokens, shape.top_k);
    auto route_ws = c.alloc_ws(kernels::moe::route_scratch_bytes(tokens, shape));
    auto act = c.alloc<__nv_bfloat16>(tokens * shape.top_k, shape.inter);
    auto down_buf = c.alloc<__nv_bfloat16>(tokens * shape.top_k, hidden);
    auto moe_bf16 = c.alloc<__nv_bfloat16>(tokens, hidden);

    kernels::moe::RouteWork work{};
    if (!c.is_measuring()) {
        kernels::moe::Workspace mws{route_ws.data, route_ws.bytes, nullptr, 0};
        work = kernels::moe::bind_route_work(mws, tokens, shape);
        kernels::moe::topk(logits.data, nullptr, tokens, idx.data, wts.data, work.counts, c.stream,
                           shape, true);
        kernels::moe::route(idx.data, tokens, work, c.stream);
    }

    const auto* x_u16 = reinterpret_cast<const uint16_t*>(x.data);
    auto* act_u16 = reinterpret_cast<uint16_t*>(act.data);
    auto* down_u16 = reinterpret_cast<uint16_t*>(down_buf.data);

    run_moe_prefill_stage(c, lw.moe.experts, lw.moe.experts.w13_format, lw.moe.experts.gate_up,
                          true, x_u16, tokens, shape.hidden, tokens, work, act_u16, cfg_.facts,
                          shape, kernels::moe::wgemm_gate_up_fp8, kernels::moe::wgemm_gate_up_q8,
                          kernels::moe::wgemm_gate_up_int8, kernels::moe::wgemm_gate_up);
    run_moe_prefill_stage(c, lw.moe.experts, lw.moe.experts.w2_format,
                          weights::GateUpLayout::interleaved, false, act_u16, tokens * shape.top_k,
                          shape.inter, tokens, work, down_u16, cfg_.facts, shape,
                          kernels::moe::wgemm_down_fp8, kernels::moe::wgemm_down_q8,
                          kernels::moe::wgemm_down_int8, kernels::moe::wgemm_down);

    if (!c.is_measuring()) {
        kernels::moe::combine(down_u16, wts.data, tokens,
                              reinterpret_cast<uint16_t*>(moe_bf16.data), c.stream, shape);
        kernels_q4::hc_post_combine(hc_state.data, nullptr, moe_bf16.data, shared_out.data,
                                    shared_gate.data, inject_w, next_norm_w, hc_norm_out.data,
                                    tokens, hidden, hc_count, model_.rms_norm_eps, c.stream);
    }
}

void Qwen4Runtime::run_layer(nn::Ctx& c, int layer_idx, nn::Tensor<__nv_bfloat16> hc_state,
                             nn::Tensor<__nv_bfloat16> hc_norm, bool& hc_norm_valid,
                             bool& hc_q8_valid, const float* next_norm_w, bool want_next_hc_q8,
                             int pos0, const int64_t* pos_dev, const int32_t* mrope_thw,
                             bool is_prefill, bool sparse_qsa, bool record_snapshots,
                             uint16_t* taps_out) const {
    const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(layer_idx)];
    const int tokens = hc_state.rows;
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int full_iv = model_.full_attn_interval > 0 ? model_.full_attn_interval : k_full_interval;

    if (lw.has_ple) {
        run_ple_layer(c, lw, hc_state, tokens, record_snapshots);
        hc_norm_valid = false;
        hc_q8_valid = false;
    }

    const int prev_slot =
        (layer_idx > 0) ? tap_slot_[static_cast<std::size_t>(layer_idx - 1)] : -1;
    uint16_t* const attn_taps = (prev_slot >= 0) ? taps_out : nullptr;

    {
        auto sc = c.scope();
        auto inj = c.alloc<float>(tokens, hc_count);
        const bool want_attn_q8 =
            !is_prefill &&
            (lw.full_attn
                 ? any_dp4a_weight(tokens,
                                   {lw.qsa.qkv.data ? &lw.qsa.qkv : &lw.qsa.q,
                                    lw.qsa.qkv.data ? nullptr : &lw.qsa.k,
                                    lw.qsa.qkv.data ? nullptr : &lw.qsa.v,
                                    lw.qsa.idx_qk.data ? &lw.qsa.idx_qk : &lw.qsa.idx_k})
                 : any_dp4a_weight(tokens,
                                   {lw.gdn.qkv_z.data ? &lw.gdn.qkv_z : &lw.gdn.qkv,
                                    lw.gdn.qkv_z.data ? nullptr : &lw.gdn.z,
                                    lw.gdn.ba.data ? &lw.gdn.ba : &lw.gdn.b}));
        bool x_q8_ready = false;
        auto x = run_hc_mix(c, lw.hc_attn, hc_state,
                            hc_norm_valid ? nn::Tensor<const __nv_bfloat16>(hc_norm)
                                          : nn::Tensor<const __nv_bfloat16>{},
                            inj.data, hc_q8_valid, want_attn_q8, attn_taps, num_taps_, prev_slot,
                            x_q8_ready);
        auto attn_out =
            lw.full_attn
                ? run_qsa_layer(c, lw, full_attn_index(layer_idx, full_iv), x, x_q8_ready, pos0,
                                pos_dev, mrope_thw, is_prefill, sparse_qsa)
                : run_gdn_layer(c, lw, gdn_index(layer_idx, full_iv), x, x_q8_ready, is_prefill,
                                record_snapshots);
        hc_q8_valid = false;
        if (!c.is_measuring()) {
            const bool emit_mlp_q8 = !is_prefill && hc_down_is_dp4a(lw.hc_mlp, tokens);
            const kernels::dense::Q8Scratch q8 =
                emit_mlp_q8 ? kernels::dense::q8_1_scratch() : kernels::dense::Q8Scratch{};
            hc_q8_valid = kernels_q4::hc_post_combine(
                hc_state.data, nullptr, attn_out.data, nullptr, nullptr, inj.data, lw.hc_mlp.norm,
                hc_norm.data, tokens, hidden, hc_count, model_.rms_norm_eps, c.stream,
                emit_mlp_q8 ? q8.qs : nullptr, emit_mlp_q8 ? q8.ds : nullptr);
        }
        hc_norm_valid = true;
    }

    {
        auto sc = c.scope();
        auto inj = c.alloc<float>(tokens, hc_count);
        const bool want_mlp_q8 =
            !is_prefill && any_dp4a_weight(tokens, {&lw.moe.shared_gate, &lw.moe.shared_up});
        bool x_q8_ready = false;
        auto x = run_hc_mix(c, lw.hc_mlp, hc_state, hc_norm, inj.data, hc_q8_valid, want_mlp_q8,
                            nullptr, 0, -1, x_q8_ready);
        bool next_q8 = false;
        run_moe_and_combine(c, lw, x, x_q8_ready, hc_state, inj.data, next_norm_w,
                            next_norm_w ? hc_norm : nn::Tensor<__nv_bfloat16>{}, want_next_hc_q8,
                            next_q8, is_prefill);
        hc_norm_valid = (next_norm_w != nullptr);
        hc_q8_valid = hc_norm_valid && next_q8;
    }
}

void Qwen4Runtime::seal_step_all_layers(int m) const {
    if (!kv::is_sealed(state_->kv_fmt) || state_->num_full <= 0) return;
    kernels::attn::GqaSealStep st{};
    st.format = state_->kv_fmt;
    st.pos = state_->dev_pos;
    st.m = m;
    st.layers = state_->num_full;
    for (int f = 0; f < state_->num_full; ++f) {
        st.k_cache[f] = state_->kv_k[f];
        st.v_cache[f] = state_->kv_v[f];
        st.aux_cache[f] = state_->kv_aux[f];
        st.k_win[f] = state_->kv_k_win[f];
        st.v_win[f] = state_->kv_v_win[f];
    }
    st.shape = kernels::attn::GqaShape{
        .q_heads = model_.q_heads,
        .kv_heads = model_.kv_heads,
        .head_dim = model_.head_dim,
    };
    kernels::attn::gqa_seal_step(st, stream_.get());
}

void Qwen4Runtime::emit_decode_part0(nn::Ctx& c, int m, bool record_snapshots,
                                     bool sparse_qsa) const {
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;

    nn::Tensor<__nv_bfloat16> hc_state{state_->dev_hc_mid, m, hc_dim};
    {
        auto sc = c.scope();
        nn::Tensor<__nv_bfloat16> emb_out{};
        if (weights_->embed_on_host) {
            emb_out = nn::Tensor<__nv_bfloat16>{state_->dev_embed_stage, m, hidden};
        } else {
            nn::Embedding emb{};
            emb.table = weights_->embed;
            emb.paths = &cfg_.profile.precision.paths;
            emb_out = emb(c, state_->dev_tokens, m);
        }
        if (!c.is_measuring()) {
            kernels_q4::broadcast_hc_init(emb_out.data, hc_state.data, m, hidden, hc_count,
                                          c.stream);
        }
    }

    const int split_layer = (state_->has_ple && model_.ple_layer_idx > 0) ? model_.ple_layer_idx : 0;
    if (split_layer <= 0) return;

    auto hc_norm = c.alloc<__nv_bfloat16>(m, hc_dim);
    bool hc_norm_valid = false;
    bool hc_q8_valid = false;
    for (int il = 0; il < split_layer; ++il) {
        run_layer(c, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                  next_layer_norm_w(il, split_layer, false),
                  next_layer_wants_hc_q8(il, split_layer, false, m), 0, state_->dev_pos, nullptr,
                  false, sparse_qsa, record_snapshots, state_->dev_taps);
    }
}

void Qwen4Runtime::emit_decode_part1(nn::Ctx& c, int m, bool record_snapshots,
                                     bool sparse_qsa) const {
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;

    nn::Tensor<__nv_bfloat16> hc_state{state_->dev_hc_mid, m, hc_dim};
    auto hc_norm = c.alloc<__nv_bfloat16>(m, hc_dim);
    bool hc_norm_valid = false;
    bool hc_q8_valid = false;
    const int split_layer = (state_->has_ple && model_.ple_layer_idx > 0) ? model_.ple_layer_idx : 0;
    for (int il = split_layer; il < model_.num_layers; ++il) {
        run_layer(c, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                  next_layer_norm_w(il, model_.num_layers, true),
                  next_layer_wants_hc_q8(il, model_.num_layers, true, m), 0, state_->dev_pos,
                  nullptr, false, sparse_qsa, record_snapshots, state_->dev_taps);
    }
    if (!c.is_measuring()) {
        seal_step_all_layers(m);
    }

    const int last_slot = tap_slot_[static_cast<std::size_t>(model_.num_layers - 1)];
    uint16_t* const head_taps = (last_slot >= 0) ? state_->dev_taps : nullptr;
    bool dummy_q8 = false;
    auto final_h = run_hc_mix(c, weights_->hc_head, hc_state,
                              hc_norm_valid ? nn::Tensor<const __nv_bfloat16>(hc_norm)
                                            : nn::Tensor<const __nv_bfloat16>{},
                              nullptr, hc_q8_valid, false, head_taps, num_taps_, last_slot,
                              dummy_q8);
    make_lm_head().forward(c, final_h, {state_->dev_logits, m, model_.vocab_size});
}

const float* Qwen4Runtime::run_decode_impl(int m, bool allow_graph, bool record_snapshots) {
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "qwen4: decode width out of range");

    const std::span<const int32_t> tok_span(state_->last_set_tokens.data(),
                                            static_cast<std::size_t>(m));
    if (state_->has_ple) {
        const int n_prev = std::max(0, weights_->ple_table.params().ngram_size - 1);
        const int hist_len = static_cast<int>(state_->token_history.size());
        const int take = std::min(n_prev, hist_len);
        const std::span<const int32_t> prev_span(
            take > 0 ? (state_->token_history.data() + (hist_len - take)) : nullptr,
            static_cast<std::size_t>(take));
        stage_ple_async(tok_span, prev_span);
    }
    stage_embed_if_host(tok_span);

    const bool use_graph = allow_graph && graphs_enabled_;
    if (state_->has_ple && model_.ple_layer_idx == 0) {
        state_->ple_ready_event.wait(stream_.get());
    }
    const bool has_split = state_->has_ple && model_.ple_layer_idx > 0;
    const int idx_budget = model_.indexer_budget > 0 ? model_.indexer_budget : k_idx_budget;
    const int idx_ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const bool sparse_qsa = (state_->cur_pos + m) > idx_budget && (idx_budget / idx_ratio) > 0;

    if (use_graph) {
        const GraphKey k0{m, 0, record_snapshots, sparse_qsa};
        const auto r0 = model::capture_or_replay(graphs_, k0, stream_.get(), [&] {
            nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                      state_->decode_scratch.capacity_bytes(), stream_.get());
            emit_decode_part0(c, m, record_snapshots, sparse_qsa);
        });
        if (r0.status == model::GraphReplay::fallback) {
            nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                      state_->decode_scratch.capacity_bytes(), stream_.get());
            emit_decode_part0(c, m, record_snapshots, sparse_qsa);
        }
        if (has_split) {
            state_->ple_ready_event.wait(stream_.get());
        }
        const GraphKey k1{m, 1, record_snapshots, sparse_qsa};
        const auto r1 = model::capture_or_replay(graphs_, k1, stream_.get(), [&] {
            nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                      state_->decode_scratch.capacity_bytes(), stream_.get());
            emit_decode_part1(c, m, record_snapshots, sparse_qsa);
        });
        if (r1.status == model::GraphReplay::fallback) {
            nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                      state_->decode_scratch.capacity_bytes(), stream_.get());
            emit_decode_part1(c, m, record_snapshots, sparse_qsa);
        }
        const bool ok = (r0.status != model::GraphReplay::fallback) &&
                        (r1.status != model::GraphReplay::fallback);
        const char* err = r0.error ? r0.error : (r1.error ? r1.error : "capture_fallback");
        if (record_snapshots) {
            perf::state().spec_graph.hit(ok, err);
        } else {
            perf::state().decode_graph.hit(ok, err);
        }
    } else {
        if (!graphs_enabled_) {
            if (record_snapshots) {
                perf::state().spec_graph.hit(false, "disabled by config", false);
            } else {
                perf::state().decode_graph.hit(false, "disabled by config", false);
            }
        }
        nn::Ctx c0 = nn::Ctx::over(state_->decode_scratch.data(),
                                   state_->decode_scratch.capacity_bytes(), stream_.get());
        emit_decode_part0(c0, m, record_snapshots, sparse_qsa);
        if (has_split) {
            state_->ple_ready_event.wait(stream_.get());
        }
        nn::Ctx c1 = nn::Ctx::over(state_->decode_scratch.data(),
                                   state_->decode_scratch.capacity_bytes(), stream_.get());
        emit_decode_part1(c1, m, record_snapshots, sparse_qsa);
    }

    return state_->dev_logits;
}

PrefillResult Qwen4Runtime::prefill(const PrefillRequest& req, draft::Drafter* drafter) {
    const int total = static_cast<int>(req.tokens.size());
    SEPPIA_CHECK(total > 0, "qwen4::prefill: empty prompt");
    SEPPIA_CHECK(req.start_pos >= 0 && req.start_pos + total <= state_->max_ctx,
                 "qwen4::prefill: prompt exceeds max_ctx_tokens");

    draft::Drafter* const active_drafter = drafter != nullptr ? drafter : drafter_;
    const bool record_taps =
        req.record_taps && active_drafter != nullptr && active_drafter->has_taps() && num_taps_ > 0;

    const int chunk_cap = std::max(1, std::min(cfg_.profile.prefill_chunk_tokens, 1024));
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const int ple_layer = state_->has_ple ? model_.ple_layer_idx : -1;

    if (req.start_pos < static_cast<int>(state_->token_history.size())) {
        state_->token_history.resize(static_cast<std::size_t>(req.start_pos));
    }

    const bool has_images = !req.images.empty();
    const int full_len = req.start_pos + total;
    const int32_t img_pad_id = model_.ple_image_token_id > 0 ? model_.ple_image_token_id : 248056;
    std::vector<int32_t> mrope_thw;
    struct EncodedImage {
        int begin = 0;
        int end = 0;
        cuda::DeviceBuffer emb;
    };
    std::vector<EncodedImage> encoded_imgs;
    if (has_images) {
        mrope_thw.resize(static_cast<std::size_t>(full_len) * 3);
        int p = 0;
        std::size_t img_idx = 0;
        for (int c_pos = 0; c_pos < full_len;) {
            if (img_idx < req.images.size() && c_pos == req.images[img_idx].token_pos) {
                const PromptImage& im = req.images[img_idx++];
                const int ny = math::ceil_div(im.height_px, vk::k_tile);
                const int nx = math::ceil_div(im.width_px, vk::k_tile);
                const int n_im = ny * nx;
                for (int j = 0; j < n_im && c_pos + j < full_len; ++j) {
                    const std::size_t off = static_cast<std::size_t>(c_pos + j) * 3;
                    mrope_thw[off + 0] = p;
                    mrope_thw[off + 1] = p + j / nx;
                    mrope_thw[off + 2] = p + j % nx;
                }
                if (c_pos + n_im > req.start_pos && c_pos < full_len) {
                    SEPPIA_CHECK(vision_ != nullptr,
                                 "qwen4::prefill: prompt contains images but vision is disabled");
                    encoded_imgs.push_back(EncodedImage{
                        c_pos,
                        c_pos + n_im,
                        vision_->encode(im.rgb->data(), im.height_px, im.width_px),
                    });
                }
                c_pos += n_im;
                p += std::max(nx, ny);
            } else {
                const std::size_t off = static_cast<std::size_t>(c_pos) * 3;
                mrope_thw[off + 0] = p;
                mrope_thw[off + 1] = p;
                mrope_thw[off + 2] = p;
                ++p;
                ++c_pos;
            }
        }
        state_->rope_pos_delta = static_cast<int64_t>(p) - static_cast<int64_t>(full_len);
    } else if (req.start_pos == 0) {
        state_->rope_pos_delta = 0;
    }

    std::vector<int32_t> all_sanitized;
    if (has_images && draft::has_negative_tokens(req.tokens)) {
        draft::sanitize_tokens(req.tokens, all_sanitized, img_pad_id);
    }

    int done = 0;
    while (done < total) {
        if (req.cancel.is_requested()) {
            return PrefillResult{nullptr, done, true};
        }
        const int n = std::min(chunk_cap, total - done);
        const int pos0 = req.start_pos + done;
        const std::span<const int32_t> chunk_toks =
            req.tokens.subspan(static_cast<std::size_t>(done), static_cast<std::size_t>(n));
        const std::span<const int32_t> safe_toks =
            all_sanitized.empty()
                ? chunk_toks
                : std::span<const int32_t>(all_sanitized.data() + done, static_cast<std::size_t>(n));

        if (state_->has_ple) {
            const int n_prev = std::max(0, weights_->ple_table.params().ngram_size - 1);
            const int hist_len = static_cast<int>(state_->token_history.size());
            const int take = std::min(n_prev, hist_len);
            const std::span<const int32_t> prev_span(
                take > 0 ? (state_->token_history.data() + (hist_len - take)) : nullptr,
                static_cast<std::size_t>(take));
            stage_ple_async(chunk_toks, prev_span);
        }

        nn::Ctx c = nn::Ctx::over(state_->prefill_scratch.data(),
                                  state_->prefill_scratch.capacity_bytes(), stream_.get());
        auto hc_state = c.alloc<__nv_bfloat16>(n, hc_dim);
        auto hc_norm = c.alloc<__nv_bfloat16>(n, hc_dim);
        auto taps =
            record_taps ? c.alloc<uint16_t>(n, num_taps_ * hidden) : nn::Tensor<uint16_t>{};
        auto mrope_dev = has_images ? c.alloc<int32_t>(n, 3) : nn::Tensor<int32_t>{};
        if (has_images) {
            CUDA_CHECK(cudaMemcpyAsync(
                mrope_dev.data, mrope_thw.data() + static_cast<std::size_t>(pos0) * 3,
                static_cast<std::size_t>(n) * 3 * sizeof(int32_t), cudaMemcpyHostToDevice,
                c.stream));
        }
        {
            auto sc = c.scope();
            nn::Embedding emb{};
            emb.table = weights_->embed;
            emb.paths = &cfg_.profile.precision.paths;
            nn::Tensor<__nv_bfloat16> emb_out{};
            if (weights_->embed_on_host) {
                emb_out = emb.forward_host(c, safe_toks);
            } else {
                auto tok_dev = c.alloc<int32_t>(n, 1);
                CUDA_CHECK(cudaMemcpyAsync(tok_dev.data, safe_toks.data(),
                                           static_cast<std::size_t>(n) * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, c.stream));
                emb_out = emb(c, tok_dev.data, n);
            }
            for (const EncodedImage& ei : encoded_imgs) {
                const int ov_lo = std::max(pos0, ei.begin);
                const int ov_hi = std::min(pos0 + n, ei.end);
                if (ov_lo < ov_hi) {
                    const std::size_t row_bytes =
                        static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
                    const auto* src = static_cast<const std::byte*>(ei.emb.data()) +
                                      static_cast<std::size_t>(ov_lo - ei.begin) * row_bytes;
                    auto* dst = reinterpret_cast<std::byte*>(emb_out.data) +
                                static_cast<std::size_t>(ov_lo - pos0) * row_bytes;
                    CUDA_CHECK(cudaMemcpyAsync(dst, src,
                                               static_cast<std::size_t>(ov_hi - ov_lo) * row_bytes,
                                               cudaMemcpyDeviceToDevice, c.stream));
                }
            }
            kernels_q4::broadcast_hc_init(emb_out.data, hc_state.data, n, hidden, hc_count,
                                          c.stream);
        }

        bool hc_norm_valid = false;
        bool hc_q8_valid = false;
        for (int il = 0; il < model_.num_layers; ++il) {
            if (il == ple_layer) {
                state_->ple_ready_event.wait(stream_.get());
            }
            run_layer(c, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                      next_layer_norm_w(il, model_.num_layers, false), false, pos0, nullptr,
                      has_images ? mrope_dev.data : nullptr, true, false, false,
                      record_taps ? taps.data : nullptr);
        }

        const int last_slot = tap_slot_[static_cast<std::size_t>(model_.num_layers - 1)];
        if (record_taps && last_slot >= 0) {
            bool dummy_q8 = false;
            (void)run_hc_mix(c, weights_->hc_head, hc_state, {}, nullptr, false, false, taps.data,
                             num_taps_, last_slot, dummy_q8);
        }

        if (done + n == total) {
            auto last_hc = c.alloc<__nv_bfloat16>(1, hc_dim);
            kernels_q4::select_row_bf16(hc_state.data, n - 1, hc_dim, last_hc.data, c.stream);
            bool dummy_q8 = false;
            auto final_h = run_hc_mix(c, weights_->hc_head, last_hc, {}, nullptr, false, false,
                                      nullptr, 0, -1, dummy_q8);
            make_lm_head().forward(c, final_h, {state_->dev_logits, 1, model_.vocab_size});
        }

        if (active_drafter != nullptr) {
            const uint16_t* tap_ptr =
                record_taps
                    ? taps.data
                    : (wants_raw_hc_ ? reinterpret_cast<const uint16_t*>(hc_state.data) : nullptr);
            active_drafter->note_prompt(safe_toks, tap_ptr, pos0, c.stream);
        }

        state_->token_history.insert(state_->token_history.end(), chunk_toks.begin(),
                                     chunk_toks.end());
        done += n;
        state_->cur_pos = pos0 + n;
    }

    if (has_images) {
        cuda::sync_setup(stream_.get());
        encoded_imgs.clear();
    }

    return PrefillResult{state_->dev_logits, done, false};
}

}  // namespace seppia::models::qwen4
