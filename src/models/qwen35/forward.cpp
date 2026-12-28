#include "models/qwen35/internal.h"

#include "cuda/probe.h"
#include "core/check.h"
#include "cuda/check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/gdn/gdn.h"
#include "kernels/moe/moe.h"
#include "kernels/moe/nvfp4_decode.h"
#include "kernels/norm/norm.h"
#include "models/common/footprint.h"
#include "kernels/attn/qsa_prep.h"
#include "kernels/control/spec.h"
#include "kernels/norm/norm.h"
#include "kernels/rope/rope.h"
#include "weights/layout.h"
#include "nn/dispatch.h"
#include "nn/embedding.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "nn/moe.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <vector>

namespace seppia::models::qwen35 {
namespace {

bool any_dp4a_weight(int tokens, std::initializer_list<const weights::Dense*> ws) noexcept {
    if (tokens <= 0 || tokens > kernels::dense::k_max_batch_decode_m) return false;
    for (const weights::Dense* w : ws) {
        if (w != nullptr && w->data != nullptr && kernels::dense::can_prepare_q8_1(*w, tokens)) {
            return true;
        }
    }
    return false;
}

kernels::dense::Q8Scratch q8_scratch_if(const nn::Ctx& c, bool enabled, int slot = 0) {
    return enabled ? kernels::dense::q8_1_scratch(c.q8_ws, slot) : kernels::dense::Q8Scratch{};
}

void* offset_bytes(void* p, int slot, std::size_t stride) noexcept {
    if (p == nullptr || slot == 0 || stride == 0) return p;
    return static_cast<std::byte*>(p) + static_cast<std::size_t>(slot) * stride;
}

bool prepare_shared_q8(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                       std::initializer_list<const weights::Dense*> ws) {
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

bool layer_wants_input_q8(const LayerWeights& lw, int tokens) noexcept {
    if (lw.full_attn) {
        return any_dp4a_weight(tokens, {&lw.attn.qkv, &lw.attn.q, &lw.attn.k, &lw.attn.v});
    }
    return any_dp4a_weight(tokens,
                           {&lw.gdn.qkv_z, &lw.gdn.qkv, &lw.gdn.z, &lw.gdn.ba, &lw.gdn.b, &lw.gdn.a});
}

std::size_t dense_l2_warm_bytes(const weights::Dense& d) noexcept {
    if (d.data == nullptr || d.rows <= 0 || d.cols <= 0) return 0;
    if (d.layout == weights::DenseLayout::s8tc_16x32) {
        return kernels::dense::s8tc_matrix_bytes(d.format, d.rows, d.cols);
    }
    if (d.layout != weights::DenseLayout::row_major) return 0;
    const weights::FormatSpec spec = weights::format_spec(d.format);
    if ((d.format == weights::QuantFormat::q8_0 && d.scales != nullptr) ||
        weights::has_cap(spec.caps, weights::QuantCap::dense_tail_cols)) {
        return static_cast<std::size_t>(d.rows) * static_cast<std::size_t>(d.cols);
    }
    if (spec.qk <= 0 || spec.block_bytes == 0 || (d.cols % spec.qk) != 0) return 0;
    return static_cast<std::size_t>(d.rows) * static_cast<std::size_t>(d.cols / spec.qk) *
           spec.block_bytes;
}

std::pair<const void*, std::size_t> next_layer_dense_prefetch(const Weights& weights,
                                                              const MoeWeights& mw) noexcept {
    const std::size_t n_layers = weights.layers.size();
    for (std::size_t i = 0; i < n_layers; ++i) {
        if (&weights.layers[i].moe != &mw) continue;
        const weights::Dense* target = nullptr;
        if (i + 1 < n_layers) {
            const LayerWeights& next = weights.layers[i + 1];
            if (next.full_attn) {
                target = next.attn.has_fused_qkv() ? &next.attn.qkv : &next.attn.q;
            } else {
                target = (next.gdn.qkv_z.data != nullptr) ? &next.gdn.qkv_z : &next.gdn.qkv;
            }
        } else {
            target = &weights.lm_head;
        }
        if (target != nullptr) {
            const std::size_t bytes = dense_l2_warm_bytes(*target);
            if (bytes > 0) return {target->data, bytes};
        }
        break;
    }
    return {nullptr, 0};
}

}  // namespace

void Model::run_dense_proj(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x, const weights::Dense& w,
                           nn::Tensor<__nv_bfloat16> out, bool x_q8_ready, int q8_slot) const {
    const int m = x.rows;
    if (m <= 0) return;
    if (x_q8_ready && kernels::dense::can_prepare_q8_1(w, m)) {
        if (!c.is_measuring()) {
            kernels::dense::gemv_bf16_prepared(x.data, m, w.cols, w, out.data, cfg_.facts,
                                               cfg_.profile.precision.paths, c.stream, q8_slot,
                                               c.q8_ws);
        }
        return;
    }
    const nn::Linear lin{w, nullptr, &cfg_.facts, &cfg_.profile.precision.paths};
    lin.forward(c, x, out);
}

void Model::run_linear_layer(nn::Ctx& c, const LayerWeights& lw, int gdn_idx,
                             nn::Tensor<const __nv_bfloat16> x_norm, nn::Tensor<__nv_bfloat16> h,
                             nn::Tensor<__nv_bfloat16> post_norm_out, bool is_prefill,
                             const BatchStepSlots* bs, bool is_solo_deferred,
                             const kernels::TreeSpec* solo_tree_spec, bool x_q8_ready,
                             bool& post_q8_ready,
                             std::span<const PrefillSlotSlice> pf_slices) const {
    auto sc = c.scope();
    const int tokens = x_norm.rows;
    const int hidden = model_.hidden;
    const int k_heads = model_.gdn_k_heads > 0 ? model_.gdn_k_heads : k_gdn_k_heads;
    const int v_heads = model_.gdn_v_heads > 0 ? model_.gdn_v_heads : k_gdn_v_heads;
    const int head_dim = model_.gdn_head_dim > 0 ? model_.gdn_head_dim : k_gdn_head_dim;
    const int conv_k = model_.gdn_conv_k > 0 ? model_.gdn_conv_k : k_gdn_conv_k;
    const int qkv_dim = (2 * k_heads + v_heads) * head_dim;
    const int val_dim = v_heads * head_dim;
    const GdnWeights& gw = lw.gdn;
    const auto gi = static_cast<std::size_t>(gdn_idx);

    const bool has_qkvz = gw.qkv_z.data != nullptr;
    const bool has_ba = gw.ba.data != nullptr;

    nn::Tensor<__nv_bfloat16> qkvz_buf{};
    nn::Tensor<__nv_bfloat16> qkv_buf{};
    nn::Tensor<__nv_bfloat16> z_buf{};
    nn::Tensor<__nv_bfloat16> ba_buf{};
    nn::Tensor<__nv_bfloat16> b_buf{};
    nn::Tensor<__nv_bfloat16> a_buf{};

    const int qkvz_cols = qkv_dim + val_dim + (gw.qkv_z_has_ba ? 2 * v_heads : 0);
    if (has_qkvz) {
        qkvz_buf = c.alloc<__nv_bfloat16>(tokens, qkvz_cols);
    } else {
        qkv_buf = c.alloc<__nv_bfloat16>(tokens, qkv_dim);
        z_buf = c.alloc<__nv_bfloat16>(tokens, val_dim);
    }
    if (!gw.qkv_z_has_ba) {
        if (has_ba) {
            ba_buf = c.alloc<__nv_bfloat16>(tokens, 2 * v_heads);
        } else {
            b_buf = c.alloc<__nv_bfloat16>(tokens, v_heads);
            a_buf = c.alloc<__nv_bfloat16>(tokens, v_heads);
        }
    }

    const bool shared_q8 =
        x_q8_ready || prepare_shared_q8(c, x_norm, {&gw.qkv_z, &gw.qkv, &gw.z, &gw.ba, &gw.b, &gw.a});

    if (has_qkvz) {
        run_dense_proj(c, x_norm, gw.qkv_z, qkvz_buf, shared_q8);
    } else {
        run_dense_proj(c, x_norm, gw.qkv, qkv_buf, shared_q8);
        run_dense_proj(c, x_norm, gw.z, z_buf, shared_q8);
    }
    if (!gw.qkv_z_has_ba) {
        if (has_ba) {
            run_dense_proj(c, x_norm, gw.ba, ba_buf, shared_q8);
        } else {
            run_dense_proj(c, x_norm, gw.b, b_buf, shared_q8);
            run_dense_proj(c, x_norm, gw.a, a_buf, shared_q8);
        }
    }

    const __nv_bfloat16* qkv_ptr = has_qkvz ? qkvz_buf.data : qkv_buf.data;
    const int qkv_stride = has_qkvz ? qkvz_cols : qkv_dim;
    const __nv_bfloat16* z_ptr = has_qkvz ? (qkvz_buf.data + qkv_dim) : z_buf.data;
    const int z_stride = has_qkvz ? qkvz_cols : val_dim;
    const __nv_bfloat16* b_ptr =
        gw.qkv_z_has_ba ? (qkvz_buf.data + qkv_dim + val_dim)
                        : (has_ba ? ba_buf.data : b_buf.data);
    const __nv_bfloat16* a_ptr =
        gw.qkv_z_has_ba ? (qkvz_buf.data + qkv_dim + val_dim + v_heads)
                        : (has_ba ? (ba_buf.data + v_heads) : a_buf.data);
    const int ba_stride = gw.qkv_z_has_ba ? qkvz_cols : (has_ba ? 2 * v_heads : v_heads);

    auto gated_out = c.alloc<__nv_bfloat16>(tokens, val_dim);
    auto o_out = c.alloc<__nv_bfloat16>(tokens, hidden);
    const bool want_out_q8 = !is_prefill && kernels::dense::can_prepare_q8_1(gw.out, tokens);
    const auto out_q8 = q8_scratch_if(c, !c.is_measuring() && want_out_q8);
    bool out_q8_ready = false;

    const auto shape = make_gdn_shape(
        model_, static_cast<std::size_t>(num_gdn_), cfg_.facts.l2_bytes, gw.head_map,
        bs != nullptr ? bs->bucket_slots : 1,
        cfg_.profile.precision.paths.l2_persist_state);

    if (is_prefill) {
        auto gdn_raw_out = c.alloc<__nv_bfloat16>(tokens, val_dim);
        int max_slice_toks = tokens;
        if (!pf_slices.empty()) {
            max_slice_toks = 0;
            for (const PrefillSlotSlice& sl : pf_slices) {
                max_slice_toks = std::max(max_slice_toks, sl.tokens);
            }
        }
        auto gdn_ws = c.alloc_ws(
            kernels::gdn::prefill_conv_workspace_bytes(shape, std::max(1, max_slice_toks)));
        if (!c.is_measuring()) {
            const int bank = pending_gdn_.cur_bank() & 1;
            const auto bu = static_cast<std::size_t>(bank);
            const auto run_slice = [&](int slot_id, int tok_off, int tok_cnt) {
                float* conv_st =
                    gdn_conv_[bu][gi] +
                    static_cast<std::size_t>(slot_id) * gdn_conv_slot_stride_elems_;
                float* rec_st =
                    gdn_rec_[gi] + static_cast<std::size_t>(slot_id) * gdn_rec_slot_stride_elems_;
                const kernels::gdn::PrefillConvArgs pa{
                    .qkv = qkv_ptr + static_cast<std::size_t>(tok_off) * qkv_stride,
                    .qkv_stride = qkv_stride,
                    .conv_w = gw.conv_w,
                    .conv_state_in = conv_st,
                    .conv_state_out = conv_st,
                    .a = a_ptr + static_cast<std::size_t>(tok_off) * ba_stride,
                    .b = b_ptr + static_cast<std::size_t>(tok_off) * ba_stride,
                    .ba_stride = ba_stride,
                    .a_log = gw.a_log,
                    .dt_bias = gw.dt_bias,
                    .a_is_neg_exp = gw.a_is_neg_exp,
                    .state_in = rec_st,
                    .state_out = rec_st,
                    .out = gdn_raw_out.data + static_cast<std::size_t>(tok_off) * val_dim,
                    .tokens = tok_cnt,
                    .sms = cfg_.facts.sms,
                    .workspace = gdn_ws.data,
                    .workspace_bytes = gdn_ws.bytes,
                };
                kernels::gdn::prefill_conv(shape, pa, c.stream);
                const std::size_t conv_b = gdn_conv_elems(model_) * sizeof(float);
                float* conv_other =
                    gdn_conv_[static_cast<std::size_t>(bank ^ 1)][gi] +
                    static_cast<std::size_t>(slot_id) * gdn_conv_slot_stride_elems_;
                CUDA_CHECK(cudaMemcpyAsync(conv_other, conv_st, conv_b, cudaMemcpyDeviceToDevice,
                                           c.stream));
            };
            if (pf_slices.empty()) {
                run_slice(0, 0, tokens);
            } else {
                for (const PrefillSlotSlice& sl : pf_slices) {
                    if (sl.tokens > 0) run_slice(sl.slot_id, sl.offset, sl.tokens);
                }
            }
            kernels::gdn::rms_norm_gated_sigmoid_strided(
                gdn_raw_out.data, z_ptr, z_stride, gw.norm_w, tokens, v_heads, head_dim,
                model_.rms_norm_eps, gated_out.data, c.stream, kernels::gdn::GateAct::silu);
        }
    } else if (bs != nullptr) {
        if (!c.is_measuring()) {
            kernels::gdn::DeferredConvBufs banks{};
            for (int b = 0; b < 2; ++b) {
                const auto bu = static_cast<std::size_t>(b);
                banks.conv_state[b] = gdn_conv_[bu][gi];
                banks.qkv_conv[b] = gdn_qkv_conv_stash_[bu][gi];
                banks.conv_in[b] = gdn_conv_in_stash_[bu][gi];
                banks.a[b] = gdn_a_stash_[bu][gi];
                banks.b[b] = gdn_b_stash_[bu][gi];
            }
            banks.qkv_stride = qkv_dim;
            banks.ba_stride = v_heads;
            banks.cur_bank_dev = &dev_step_in_->cur_gdn_bank;
            banks.prev_slot_offsets = dev_step_in_->prev_slot_offsets;
            banks.prev_slot_accepted = dev_step_in_->prev_slot_accepted;
            banks.prev_slot_commits = dev_step_in_->prev_slot_commits;

            out_q8_ready = kernels::gdn::conv1d_recurrent_deferred_norm_gated_slots(
                shape, qkv_ptr, qkv_stride, gw.conv_w, gdn_conv_slot_stride_elems_, a_ptr, b_ptr,
                gw.a_log, gw.dt_bias, gw.a_is_neg_exp, gdn_rec_[gi], gdn_rec_slot_stride_elems_,
                z_ptr, z_stride, gw.norm_w, gated_out.data, out_q8.qs, out_q8.ds,
                dev_gdn_head_counters_, bs->slots_dev, bs->bucket_slots, tokens, banks, c.stream,
                ba_stride, bs->slot_trees_dev);
        }
    } else if (is_solo_deferred) {
        if (!c.is_measuring()) {
            kernels::gdn::DeferredConvBufs banks{};
            for (int b = 0; b < 2; ++b) {
                const auto bu = static_cast<std::size_t>(b);
                banks.conv_state[b] = gdn_conv_[bu][gi];
                banks.qkv_conv[b] = gdn_qkv_conv_stash_[bu][gi];
                banks.conv_in[b] = gdn_conv_in_stash_[bu][gi];
                banks.a[b] = gdn_a_stash_[bu][gi];
                banks.b[b] = gdn_b_stash_[bu][gi];
            }
            banks.qkv_stride = qkv_dim;
            banks.ba_stride = v_heads;
            banks.cur_bank_dev = &dev_step_in_->cur_gdn_bank;
            banks.prev_tree_commit = &dev_step_in_->prev_tree_commit;

            out_q8_ready = kernels::gdn::conv1d_recurrent_deferred_norm_gated_q8(
                shape, qkv_ptr, qkv_stride, gw.conv_w, a_ptr, b_ptr, gw.a_log, gw.dt_bias,
                gw.a_is_neg_exp, gdn_rec_[gi], z_ptr, z_stride, gw.norm_w, gated_out.data,
                out_q8.qs, out_q8.ds, dev_gdn_head_counters_, tokens, solo_tree_spec, banks,
                c.stream, ba_stride);
        }
    } else {
        auto qkv_conv = c.alloc<__nv_bfloat16>(tokens, qkv_dim);
        if (!c.is_measuring()) {
            const int bank = pending_gdn_.cur_bank() & 1;
            const auto bu = static_cast<std::size_t>(bank);
            float* conv_st = gdn_conv_[bu][gi];
            float* rec_st = gdn_rec_[gi];
            bool ran_fused_conv = false;
            if (tokens == 1 && !has_qkvz && !has_ba && out_q8.qs != nullptr &&
                out_q8.ds != nullptr) {
                ran_fused_conv = kernels::gdn::recurrent_step_conv_norm_gated_q8(
                    shape, qkv_ptr, gw.conv_w, conv_st, a_ptr, b_ptr, gw.a_log, gw.dt_bias,
                    gw.a_is_neg_exp, rec_st, rec_st, z_ptr, gw.norm_w, gated_out.data, out_q8.qs,
                    out_q8.ds, dev_gdn_head_counters_, c.stream);
                out_q8_ready = ran_fused_conv;
            }
            if (!ran_fused_conv) {
                kernels::gdn::conv1d_silu_strided(qkv_ptr, qkv_stride, gw.conv_w, conv_st, conv_st,
                                                  qkv_conv.data, tokens, qkv_dim, conv_k, c.stream);
                const int key_dim = k_heads * head_dim;
                out_q8_ready = kernels::gdn::recurrent_step_fused_norm_gated_q8(
                    shape, qkv_conv.data, qkv_conv.data + key_dim, qkv_conv.data + 2 * key_dim,
                    qkv_dim, qkv_dim, qkv_dim, a_ptr, b_ptr, gw.a_log, gw.dt_bias, gw.a_is_neg_exp,
                    rec_st, rec_st, z_ptr, z_stride, gw.norm_w, gated_out.data, out_q8.qs,
                    out_q8.ds, dev_gdn_head_counters_, tokens, c.stream, nullptr, -1, -1,
                    ba_stride);
            }
            const std::size_t conv_b = gdn_conv_elems(model_) * sizeof(float);
            CUDA_CHECK(cudaMemcpyAsync(gdn_conv_[static_cast<std::size_t>(bank ^ 1)][gi], conv_st,
                                       conv_b, cudaMemcpyDeviceToDevice, c.stream));
        }
    }

    run_dense_proj(c, gated_out, gw.out, o_out, out_q8_ready);

    const bool want_post_q8 =
        !is_prefill &&
        any_dp4a_weight(tokens, {&lw.moe.shared_gate, &lw.moe.shared_up, &lw.moe.shared_gate_inp});
    if (!c.is_measuring()) {
        const auto post_q8 = q8_scratch_if(c, want_post_q8);
        post_q8_ready = kernels::norm::hc_post_combine(
            h.data, nullptr, o_out.data, nullptr, nullptr, nullptr, lw.post_norm,
            post_norm_out.data, tokens, hidden, 1, model_.rms_norm_eps, c.stream, post_q8.qs,
            post_q8.ds, nullptr);
    }
}

void Model::run_full_attn_layer(nn::Ctx& c, const LayerWeights& lw, int full_idx,
                                nn::Tensor<const __nv_bfloat16> x_norm, nn::Tensor<__nv_bfloat16> h,
                                nn::Tensor<__nv_bfloat16> post_norm_out, bool is_prefill,
                                int64_t pos0, const int64_t* pos_dev, int kv_len,
                                const int32_t* block_table, const BatchStepSlots* bs,
                                const kernels::TreeSpec* solo_tree_spec,
                                const int32_t* mrope_thw_dev, bool x_q8_ready, bool& post_q8_ready,
                                std::span<const PrefillSlotSlice> pf_slices) const {
    auto sc = c.scope();
    const int tokens = x_norm.rows;
    const int hidden = model_.hidden;
    const int q_heads = model_.q_heads;
    const int kv_heads = model_.kv_heads;
    const int head_dim = model_.head_dim;
    const int rotary_dim = model_.effective_rotary_dim();
    const int q_rows = q_heads * head_dim * 2;
    const int kv_rows = kv_heads * head_dim;
    const auto fi = static_cast<std::size_t>(full_idx);
    const FullAttnWeights& aw = lw.attn;
    const kernels::attn::GqaShape gqa_shape{q_heads, kv_heads, head_dim};
    const kv::Format fmt = kv_.format;
    const bool sealed = kv::is_sealed(fmt);
    const bool use_mrope = (mrope_thw_dev != nullptr);
    const auto k_stride_b = static_cast<int64_t>(kv_.k_page_bytes);
    const auto v_stride_b = static_cast<int64_t>(kv_.v_page_bytes);
    const auto aux_stride_b = static_cast<int64_t>(kv_.aux_page_bytes);
    const auto sink_stride_b = static_cast<int64_t>(kv_.sink_slot_stride_bytes);
    const auto win_stride_b = static_cast<int64_t>(kv_.win_slot_stride_bytes);

    nn::Tensor<__nv_bfloat16> qkv_buf{};
    nn::Tensor<__nv_bfloat16> qg_buf{};
    nn::Tensor<__nv_bfloat16> k_buf{};
    nn::Tensor<__nv_bfloat16> v_buf{};

    const int qkv_cols = q_rows + 2 * kv_rows;
    if (aw.has_fused_qkv()) {
        qkv_buf = c.alloc<__nv_bfloat16>(tokens, qkv_cols);
        run_dense_proj(c, x_norm, aw.qkv, qkv_buf, x_q8_ready);
    } else {
        qg_buf = c.alloc<__nv_bfloat16>(tokens, q_rows);
        k_buf = c.alloc<__nv_bfloat16>(tokens, kv_rows);
        v_buf = c.alloc<__nv_bfloat16>(tokens, kv_rows);
        const bool shared_q8 = x_q8_ready || prepare_shared_q8(c, x_norm, {&aw.q, &aw.k, &aw.v});
        run_dense_proj(c, x_norm, aw.q, qg_buf, shared_q8);
        run_dense_proj(c, x_norm, aw.k, k_buf, shared_q8);
        run_dense_proj(c, x_norm, aw.v, v_buf, shared_q8);
    }

    const __nv_bfloat16* qg_ptr = aw.has_fused_qkv() ? qkv_buf.data : qg_buf.data;
    const int qg_stride = aw.has_fused_qkv() ? qkv_cols : q_rows;
    const __nv_bfloat16* k_src = aw.has_fused_qkv() ? (qkv_buf.data + q_rows) : k_buf.data;
    const int k_stride = aw.has_fused_qkv() ? qkv_cols : kv_rows;
    const __nv_bfloat16* v_src =
        aw.has_fused_qkv() ? (qkv_buf.data + q_rows + kv_rows) : v_buf.data;
    const int v_stride = aw.has_fused_qkv() ? qkv_cols : kv_rows;

    auto q_out = c.alloc<__nv_bfloat16>(tokens, q_heads * head_dim);
    auto k_out = c.alloc<__nv_bfloat16>(tokens, kv_rows);
    auto v_out = c.alloc<__nv_bfloat16>(tokens, kv_rows);
    auto attn_out = c.alloc<__nv_bfloat16>(tokens, q_heads * head_dim);
    auto o_out = c.alloc<__nv_bfloat16>(tokens, hidden);

    const bool direct_store = !sealed && !use_mrope && !is_prefill &&
                              (fmt == kv::Format::bf16 || fmt == kv::Format::fp8 ||
                               fmt == kv::Format::int8);

    std::size_t attn_ws_bytes = 0;
    if (is_prefill) {
        attn_ws_bytes =
            kernels::attn::gqa_prefill_scratch_bytes(fmt, std::max(1, kv_len), gqa_shape);
    } else if (bs != nullptr) {
        attn_ws_bytes = kernels::attn::gqa_decode_paged_scratch_bytes(tokens, gqa_shape);
    } else if (tokens <= kernels::attn::k_gqa_max_m) {
        attn_ws_bytes = kernels::attn::gqa_decode_scratch_bytes(tokens, gqa_shape);
    } else {
        const int est_kv_len =
            pos_dev != nullptr ? kv_.max_ctx : (static_cast<int>(pos0) + tokens);
        attn_ws_bytes =
            kernels::attn::gqa_prefill_scratch_bytes(fmt, std::max(1, est_kv_len), gqa_shape);
    }
    auto attn_ws = c.alloc_ws(attn_ws_bytes);

    const bool want_o_q8 = !is_prefill && kernels::dense::can_prepare_q8_1(aw.o, tokens);
    const auto o_q8 = q8_scratch_if(c, !c.is_measuring() && want_o_q8);
    bool o_q8_ready = false;

    if (!c.is_measuring()) {
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        if (is_prefill) {
            if (pf_slices.empty()) {
                const int64_t rope_pos0 = pos0 + rope_pos_delta_[0];
                kernels::attn::qsa_qkv_prep_bf16(
                    qg_ptr, qg_stride, k_src, k_stride, v_src, v_stride, aw.q_norm, aw.k_norm,
                    q_out.data, k_out.data, v_out.data, tokens, q_heads, kv_heads, head_dim,
                    rotary_dim, model_.rms_norm_eps, model_.rope_theta, rope_pos0, nullptr,
                    !use_mrope, c.stream);
                if (use_mrope) {
                    kernels::rope::apply_imrope_neox_bf16(q_out.data, k_out.data, mrope_thw_dev,
                                                       tokens, q_heads, kv_heads, head_dim,
                                                       rotary_dim, model_.rope_theta, c.stream);
                }
                const int32_t* bt = block_table != nullptr ? block_table : dev_block_tables_;
                kernels::attn::gqa_pack_kv_paged(
                    {.format = fmt,
                     .k = k_out.data,
                     .v = v_out.data,
                     .tokens = tokens,
                     .pos0 = pos0,
                     .block_table = bt,
                     .max_pages = slots_.max_pages_per_slot,
                     .k_cache = kv_.k_ptrs[fi],
                     .v_cache = kv_.v_ptrs[fi],
                     .aux_cache = kv_.aux_ptrs[fi],
                     .k_page_stride_bytes = k_stride_b,
                     .v_page_stride_bytes = v_stride_b,
                     .aux_page_stride_bytes = aux_stride_b,
                     .k_sink = kv_.k_sink_ptrs[fi],
                     .v_sink = kv_.v_sink_ptrs[fi],
                     .k_win = kv_.k_win_ptrs[fi],
                     .v_win = kv_.v_win_ptrs[fi],
                     .shape = gqa_shape},
                    c.stream);
                kernels::attn::gqa_prefill(
                    {.q = q_out.data,
                     .gate = qg_ptr + head_dim,
                     .gate_head_stride = 2 * head_dim,
                     .gate_row_stride = qg_stride,
                     .format = fmt,
                     .k_cache = kv_.k_ptrs[fi],
                     .v_cache = kv_.v_ptrs[fi],
                     .aux_cache = kv_.aux_ptrs[fi],
                     .k_sink = kv_.k_sink_ptrs[fi],
                     .v_sink = kv_.v_sink_ptrs[fi],
                     .k_win = kv_.k_win_ptrs[fi],
                     .v_win = kv_.v_win_ptrs[fi],
                     .tokens = tokens,
                     .pos0 = static_cast<int>(pos0),
                     .pos_dev = nullptr,
                     .kv_len = kv_len,
                     .scale = attn_scale,
                     .out = attn_out.data,
                     .shape = gqa_shape,
                     .scratch = attn_ws.data,
                     .scratch_bytes = attn_ws.bytes,
                     .block_table = bt,
                     .max_pages = slots_.max_pages_per_slot,
                     .k_page_stride_bytes = k_stride_b,
                     .v_page_stride_bytes = v_stride_b,
                     .aux_page_stride_bytes = aux_stride_b},
                    c.stream);
            } else {
                for (const PrefillSlotSlice& sl : pf_slices) {
                    if (sl.tokens <= 0) continue;
                    const __nv_bfloat16* sqg =
                        qg_ptr + static_cast<std::size_t>(sl.offset) * qg_stride;
                    const __nv_bfloat16* sk = k_src + static_cast<std::size_t>(sl.offset) * k_stride;
                    const __nv_bfloat16* sv = v_src + static_cast<std::size_t>(sl.offset) * v_stride;
                    __nv_bfloat16* dq =
                        q_out.data + static_cast<std::size_t>(sl.offset) * (q_heads * head_dim);
                    __nv_bfloat16* dk = k_out.data + static_cast<std::size_t>(sl.offset) * kv_rows;
                    __nv_bfloat16* dv = v_out.data + static_cast<std::size_t>(sl.offset) * kv_rows;
                    __nv_bfloat16* dout =
                        attn_out.data + static_cast<std::size_t>(sl.offset) * (q_heads * head_dim);
                    const int64_t slice_rope_pos0 =
                        static_cast<int64_t>(sl.start_pos) +
                        rope_pos_delta_[static_cast<std::size_t>(sl.slot_id)];
                    kernels::attn::qsa_qkv_prep_bf16(
                        sqg, qg_stride, sk, k_stride, sv, v_stride, aw.q_norm, aw.k_norm, dq, dk,
                        dv, sl.tokens, q_heads, kv_heads, head_dim, rotary_dim,
                        model_.rms_norm_eps, model_.rope_theta, slice_rope_pos0, nullptr,
                        !use_mrope, c.stream);
                    if (use_mrope) {
                        kernels::rope::apply_imrope_neox_bf16(
                            dq, dk, mrope_thw_dev + static_cast<std::size_t>(sl.offset) * 3u,
                            sl.tokens, q_heads, kv_heads, head_dim, rotary_dim, model_.rope_theta,
                            c.stream);
                    }
                    const int32_t* bt =
                        sl.block_table != nullptr
                            ? sl.block_table
                            : (dev_block_tables_ +
                               static_cast<std::size_t>(sl.slot_id) * slots_.max_pages_per_slot);
                    void* ks =
                        offset_bytes(kv_.k_sink_ptrs[fi], sl.slot_id, kv_.sink_slot_stride_bytes);
                    void* vs =
                        offset_bytes(kv_.v_sink_ptrs[fi], sl.slot_id, kv_.sink_slot_stride_bytes);
                    void* kw =
                        offset_bytes(kv_.k_win_ptrs[fi], sl.slot_id, kv_.win_slot_stride_bytes);
                    void* vw =
                        offset_bytes(kv_.v_win_ptrs[fi], sl.slot_id, kv_.win_slot_stride_bytes);
                    kernels::attn::gqa_pack_kv_paged(
                        {.format = fmt,
                         .k = dk,
                         .v = dv,
                         .tokens = sl.tokens,
                         .pos0 = sl.start_pos,
                         .block_table = bt,
                         .max_pages = slots_.max_pages_per_slot,
                         .k_cache = kv_.k_ptrs[fi],
                         .v_cache = kv_.v_ptrs[fi],
                         .aux_cache = kv_.aux_ptrs[fi],
                         .k_page_stride_bytes = k_stride_b,
                         .v_page_stride_bytes = v_stride_b,
                         .aux_page_stride_bytes = aux_stride_b,
                         .k_sink = ks,
                         .v_sink = vs,
                         .k_win = kw,
                         .v_win = vw,
                         .shape = gqa_shape},
                        c.stream);
                    kernels::attn::gqa_prefill(
                        {.q = dq,
                         .gate = sqg + head_dim,
                         .gate_head_stride = 2 * head_dim,
                         .gate_row_stride = qg_stride,
                         .format = fmt,
                         .k_cache = kv_.k_ptrs[fi],
                         .v_cache = kv_.v_ptrs[fi],
                         .aux_cache = kv_.aux_ptrs[fi],
                         .k_sink = ks,
                         .v_sink = vs,
                         .k_win = kw,
                         .v_win = vw,
                         .tokens = sl.tokens,
                         .pos0 = sl.start_pos,
                         .pos_dev = nullptr,
                         .kv_len = sl.start_pos + sl.tokens,
                         .scale = attn_scale,
                         .out = dout,
                         .shape = gqa_shape,
                         .scratch = attn_ws.data,
                         .scratch_bytes = attn_ws.bytes,
                         .block_table = bt,
                         .max_pages = slots_.max_pages_per_slot,
                         .k_page_stride_bytes = k_stride_b,
                         .v_page_stride_bytes = v_stride_b,
                         .aux_page_stride_bytes = aux_stride_b},
                        c.stream);
                }
            }
        } else if (bs != nullptr) {
            kernels::attn::QsaDirectKvStore dks{};
            if (direct_store) {
                dks = kernels::attn::QsaDirectKvStore{
                    .k_cache = kv_.k_ptrs[fi],
                    .v_cache = kv_.v_ptrs[fi],
                    .aux_cache = kv_.aux_ptrs[fi],
                    .kv_fmt = fmt,
                    .block_tables = dev_block_tables_,
                    .max_pages_per_slot = slots_.max_pages_per_slot,
                    .k_page_stride_bytes = k_stride_b,
                    .v_page_stride_bytes = v_stride_b,
                    .aux_page_stride_bytes = aux_stride_b,
                };
            }
            kernels::attn::qsa_qkv_prep_slots_bf16(
                qg_ptr, qg_stride, k_src, k_stride, v_src, v_stride, aw.q_norm, aw.k_norm,
                q_out.data, k_out.data, v_out.data, bs->slots_dev, bs->bucket_slots, tokens,
                q_heads, kv_heads, head_dim, rotary_dim, model_.rms_norm_eps, model_.rope_theta,
                true, c.stream, direct_store ? &dks : nullptr, bs->slot_trees_dev,
                bs->slot_rope_deltas_dev);
            if (!direct_store) {
                kernels::attn::gqa_pack_kv_slots(
                    {.format = fmt,
                     .k = k_out.data,
                     .v = v_out.data,
                     .slots_dev = bs->slots_dev,
                     .bucket_slots = bs->bucket_slots,
                     .max_rows = tokens,
                     .block_tables = dev_block_tables_,
                     .max_pages_per_slot = slots_.max_pages_per_slot,
                     .k_cache = kv_.k_ptrs[fi],
                     .v_cache = kv_.v_ptrs[fi],
                     .aux_cache = kv_.aux_ptrs[fi],
                     .k_page_stride_bytes = k_stride_b,
                     .v_page_stride_bytes = v_stride_b,
                     .aux_page_stride_bytes = aux_stride_b,
                     .k_sink_base = kv_.k_sink_ptrs[fi],
                     .v_sink_base = kv_.v_sink_ptrs[fi],
                     .sink_slot_stride_bytes = sink_stride_b,
                     .k_win_base = kv_.k_win_ptrs[fi],
                     .v_win_base = kv_.v_win_ptrs[fi],
                     .win_slot_stride_bytes = win_stride_b,
                     .seal_kv_stash = seal_kv_stash_[fi],
                     .shape = gqa_shape},
                    c.stream);
            }
            o_q8_ready = kernels::attn::gqa_decode_paged(
                {.q = q_out.data,
                 .gate = qg_ptr + head_dim,
                 .gate_head_stride = 2 * head_dim,
                 .gate_row_stride = qg_stride,
                 .format = fmt,
                 .k_cache = kv_.k_ptrs[fi],
                 .v_cache = kv_.v_ptrs[fi],
                 .aux_cache = kv_.aux_ptrs[fi],
                 .k_page_stride_bytes = k_stride_b,
                 .v_page_stride_bytes = v_stride_b,
                 .aux_page_stride_bytes = aux_stride_b,
                 .k_sink_base = kv_.k_sink_ptrs[fi],
                 .v_sink_base = kv_.v_sink_ptrs[fi],
                 .sink_slot_stride_bytes = sink_stride_b,
                 .k_win_base = kv_.k_win_ptrs[fi],
                 .v_win_base = kv_.v_win_ptrs[fi],
                 .win_slot_stride_bytes = win_stride_b,
                 .seal_kv_stash = seal_kv_stash_[fi],
                 .block_tables = dev_block_tables_,
                 .max_pages_per_slot = slots_.max_pages_per_slot,
                 .slots_dev = bs->slots_dev,
                 .slot_trees = bs->slot_trees_dev,
                 .bucket_slots = bs->bucket_slots,
                 .max_rows = tokens,
                 .scale = attn_scale,
                 .scratch = attn_ws.data,
                 .scratch_bytes = attn_ws.bytes,
                 .out = attn_out.data,
                 .q8_qs = o_q8.qs,
                 .q8_ds = o_q8.ds,
                 .shape = gqa_shape,
                 .sms = cfg_.facts.sms},
                c.stream);
        } else {
            const int32_t* bt = block_table != nullptr ? block_table : dev_block_tables_;
            kernels::attn::QsaDirectKvStore dks{};
            if (direct_store) {
                dks = kernels::attn::QsaDirectKvStore{
                    .k_cache = kv_.k_ptrs[fi],
                    .v_cache = kv_.v_ptrs[fi],
                    .aux_cache = kv_.aux_ptrs[fi],
                    .kv_fmt = fmt,
                    .kv_pos0 = pos0,
                    .kv_pos_dev = pos_dev,
                    .block_tables = bt,
                    .max_pages_per_slot = slots_.max_pages_per_slot,
                    .k_page_stride_bytes = k_stride_b,
                    .v_page_stride_bytes = v_stride_b,
                    .aux_page_stride_bytes = aux_stride_b,
                };
            }
            const int64_t rope_pos0 =
                pos_dev != nullptr ? int64_t{0} : (pos0 + rope_pos_delta_[0]);
            kernels::attn::qsa_qkv_prep_bf16(
                qg_ptr, qg_stride, k_src, k_stride, v_src, v_stride, aw.q_norm, aw.k_norm,
                q_out.data, k_out.data, v_out.data, tokens, q_heads, kv_heads, head_dim, rotary_dim,
                model_.rms_norm_eps, model_.rope_theta, rope_pos0,
                pos_dev != nullptr ? (pos_dev + 1) : nullptr, true, c.stream,
                solo_tree_spec != nullptr ? solo_tree_spec->depth : nullptr,
                direct_store ? &dks : nullptr);
            if (!direct_store) {
                kernels::attn::gqa_pack_kv(
                    {.format = fmt,
                     .k = k_out.data,
                     .v = v_out.data,
                     .tokens = tokens,
                     .pos0 = pos0,
                     .pos_dev = pos_dev,
                     .k_cache = kv_.k_ptrs[fi],
                     .v_cache = kv_.v_ptrs[fi],
                     .aux_cache = kv_.aux_ptrs[fi],
                     .k_sink = kv_.k_sink_ptrs[fi],
                     .v_sink = kv_.v_sink_ptrs[fi],
                     .k_win = kv_.k_win_ptrs[fi],
                     .v_win = kv_.v_win_ptrs[fi],
                     .block_table = bt,
                     .max_pages = slots_.max_pages_per_slot,
                     .shape = gqa_shape},
                    c.stream);
            }
            if (tokens <= kernels::attn::k_gqa_max_m) {
                o_q8_ready = kernels::attn::gqa_decode(
                    {.q = q_out.data,
                     .gate = qg_ptr + head_dim,
                     .gate_head_stride = 2 * head_dim,
                     .gate_row_stride = qg_stride,
                     .m = tokens,
                     .format = fmt,
                     .k_cache = kv_.k_ptrs[fi],
                     .v_cache = kv_.v_ptrs[fi],
                     .aux_cache = kv_.aux_ptrs[fi],
                     .k_sink = kv_.k_sink_ptrs[fi],
                     .v_sink = kv_.v_sink_ptrs[fi],
                     .k_win = kv_.k_win_ptrs[fi],
                     .v_win = kv_.v_win_ptrs[fi],
                     .pos0 = pos0,
                     .pos_dev = pos_dev,
                     .max_ctx_tokens = kv_.max_ctx,
                     .scale = attn_scale,
                     .scratch = attn_ws.data,
                     .scratch_bytes = attn_ws.bytes,
                     .out = attn_out.data,
                     .q8_qs = o_q8.qs,
                     .q8_ds = o_q8.ds,
                     .tree_attn_mask =
                         solo_tree_spec != nullptr ? solo_tree_spec->attn_mask : nullptr,
                     .block_table = bt,
                     .max_pages = slots_.max_pages_per_slot,
                     .shape = gqa_shape,
                     .sms = cfg_.facts.sms},
                    c.stream);
            } else {
                kernels::attn::gqa_prefill(
                    {.q = q_out.data,
                     .gate = qg_ptr + head_dim,
                     .gate_head_stride = 2 * head_dim,
                     .gate_row_stride = qg_stride,
                     .format = fmt,
                     .k_cache = kv_.k_ptrs[fi],
                     .v_cache = kv_.v_ptrs[fi],
                     .aux_cache = kv_.aux_ptrs[fi],
                     .k_sink = kv_.k_sink_ptrs[fi],
                     .v_sink = kv_.v_sink_ptrs[fi],
                     .k_win = kv_.k_win_ptrs[fi],
                     .v_win = kv_.v_win_ptrs[fi],
                     .tokens = tokens,
                     .pos0 = pos_dev != nullptr ? 0 : static_cast<int>(pos0),
                     .pos_dev = pos_dev,
                     .kv_len = pos_dev != nullptr ? 0 : (static_cast<int>(pos0) + tokens),
                     .scale = attn_scale,
                     .out = attn_out.data,
                     .shape = gqa_shape,
                     .scratch = attn_ws.data,
                     .scratch_bytes = attn_ws.bytes,
                     .block_table = bt,
                     .max_pages = slots_.max_pages_per_slot,
                     .k_page_stride_bytes = k_stride_b,
                     .v_page_stride_bytes = v_stride_b,
                     .aux_page_stride_bytes = aux_stride_b},
                    c.stream);
            }
        }
    }

    run_dense_proj(c, attn_out, aw.o, o_out, o_q8_ready);

    const bool want_post_q8 =
        !is_prefill &&
        any_dp4a_weight(tokens, {&lw.moe.shared_gate, &lw.moe.shared_up, &lw.moe.shared_gate_inp});
    if (!c.is_measuring()) {
        const auto post_q8 = q8_scratch_if(c, want_post_q8);
        post_q8_ready = kernels::norm::hc_post_combine(
            h.data, nullptr, o_out.data, nullptr, nullptr, nullptr, lw.post_norm,
            post_norm_out.data, tokens, hidden, 1, model_.rms_norm_eps, c.stream, post_q8.qs,
            post_q8.ds, nullptr);
    }
}

void Model::run_moe_block(nn::Ctx& c, const MoeWeights& mw, nn::Tensor<const __nv_bfloat16> x,
                          nn::Tensor<__nv_bfloat16> h, const float* next_norm_w,
                          nn::Tensor<__nv_bfloat16> next_norm_out, bool is_prefill,
                          const int32_t* active_rows_dev, bool want_next_q8, bool& next_q8_ready,
                          const float* cvec_dir) const {
    auto sc = c.scope();
    const int tokens = x.rows;
    const int hidden = model_.hidden;
    const int sh_inter = model_.shared_inter_size > 0 ? model_.shared_inter_size : k_shared_inter;
    const auto shape = nn::moe_shape(model_);
    const auto mpol = nn::moe_launch_config(cfg_.facts, cfg_.profile.precision.paths);
    const kernels::moe::cache::Table& cache = mw.cache;

    auto shared_gate_logit = c.alloc<__nv_bfloat16>(tokens, 1);
    auto shared_out = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto sh_g = c.alloc<__nv_bfloat16>(tokens, sh_inter);
    auto sh_u = c.alloc<__nv_bfloat16>(tokens, sh_inter);

    auto run_shared = [&](nn::Ctx& sh_c, bool skip_gate_logit) {
        if (!skip_gate_logit) {
            run_dense_proj(sh_c, x, mw.shared_gate_inp, shared_gate_logit, false);
        }
        const bool fused_mx_swiglu =
            kernels::dense::supports_mx_mma_pair(mw.shared_gate, mw.shared_up, tokens, cfg_.facts,
                                                 cfg_.profile.precision.paths);
        const bool fused_fp8_swiglu =
            !fused_mx_swiglu && kernels::dense::supports_fp8_a16(mw.shared_gate, tokens) &&
            kernels::dense::supports_fp8_a16(mw.shared_up, tokens);
        if (fused_mx_swiglu) {
            auto sw_sc = sh_c.scope();
            const std::size_t ws_b = kernels::dense::mx_mma_scratch_bytes(
                mw.shared_gate.rows, mw.shared_gate.cols, tokens, cfg_.facts, true);
            auto ws = ws_b > 0 ? sh_c.alloc_ws(ws_b) : nn::Workspace{};
            if (!sh_c.is_measuring()) {
                const kernels::dense::MxMmaWorkspace mws{ws.data, ws.bytes};
                kernels::dense::mx_mma_gate_up_bf16(x.data, tokens, mw.shared_gate, mw.shared_up,
                                                    sh_g.data, cfg_.facts,
                                                    cfg_.profile.precision.paths, sh_c.stream, mws);
            }
        } else if (fused_fp8_swiglu) {
            auto sw_sc = sh_c.scope();
            const std::size_t ws_b = kernels::dense::fp8_a16_scratch_bytes(
                mw.shared_gate.rows, mw.shared_gate.cols, tokens, cfg_.facts, true);
            auto ws = ws_b > 0 ? sh_c.alloc_ws(ws_b) : nn::Workspace{};
            if (!sh_c.is_measuring()) {
                const kernels::dense::Fp8A16Workspace fws{ws.data, ws.bytes};
                kernels::dense::fp8_a16_swiglu_bf16(x.data, tokens, mw.shared_gate, mw.shared_up,
                                                    sh_g.data, sh_inter, fws, cfg_.facts,
                                                    cfg_.profile.precision.paths, sh_c.stream);
            }
        } else {
            run_dense_proj(sh_c, x, mw.shared_gate, sh_g, false);
            run_dense_proj(sh_c, x, mw.shared_up, sh_u, false);
            if (!sh_c.is_measuring()) {
                kernels::norm::swiglu_split(sh_g.data, sh_u.data, sh_g.data,
                                            static_cast<std::size_t>(tokens) * sh_inter,
                                            sh_c.stream);
            }
        }
        run_dense_proj(sh_c, sh_g, mw.shared_down, shared_out, false);
    };

    const bool use_spill_moe = (weights_->spill_moe != nullptr && mw.spill_index >= 0);
    const bool spill_staged_prefill =
        use_spill_moe && active_spill_prefill_ != nullptr && active_spill_prefill_->is_staged();
    const bool has_expert_lora = !mw.expert_lora.empty();
    const int decode_limit = kernels::moe::decode_chunk_limit(mw.experts, shape);
    const bool can_s8tc =
        !use_spill_moe && !has_expert_lora &&
        kernels::moe::supports_fused_s8tc_decode(mw.experts, tokens, shape);
    const bool can_nvfp4 =
        !use_spill_moe && !has_expert_lora &&
        kernels::moe::supports_nvfp4_bf16tc_decode(mw.experts, tokens, shape);
    const bool allow_chunked_decode = (mw.experts.w13_format == weights::QuantFormat::nvfp4 ||
                                       mw.experts.w13_format == weights::QuantFormat::mxfp4);
    const bool use_prefill_path =
        use_spill_moe
            ? (is_prefill && (spill_staged_prefill || c.is_measuring() ||
                              tokens > k_spill_max_decode_rows))
            : use_prefill_moe_path(is_prefill, tokens, decode_limit, cache.active(),
                                   cache.min_occupied_slots, cache.fetch_scratch_slots,
                                   shape.experts, shape.top_k, allow_chunked_decode);

    if (!use_prefill_path) {
        auto top_idx = c.alloc<int32_t>(tokens, shape.top_k);
        auto top_wts = c.alloc<float>(tokens, shape.top_k);
        auto slot_idx = (cache.is_backed() || use_spill_moe)
                            ? c.alloc<int32_t>(tokens, shape.top_k)
                            : nn::Tensor<int32_t>{};
        auto moe_acc = c.alloc<float>(tokens, hidden);
        const kernels::moe::Workspace mws{moe_scratch_, moe_scratch_bytes_, moe_counters_,
                                          moe_counter_bytes_};
        nn::MoE moe{mw.experts, reinterpret_cast<const Bf16*>(mw.router_w), nullptr, &cfg_.facts,
                    &cfg_.profile.precision.paths, shape};
        moe.lora = has_expert_lora ? &mw.expert_lora : nullptr;

        const bool piggyback_gate = (mw.shared_gate_inp.format == weights::QuantFormat::bf16 &&
                                     mw.shared_gate_inp.data != nullptr);
        const bool fork_shared = static_cast<bool>(aux_stream_);
        nn::Workspace shared_ws{};
        if (fork_shared) {
            nn::Ctx sh_m = nn::Ctx::measure();
            run_shared(sh_m, piggyback_gate);
            shared_ws = c.alloc_ws(std::max<std::size_t>(sh_m.peak_bytes, 256));
        }

        if (c.is_measuring()) {
            if (!fork_shared) run_shared(c, piggyback_gate);
            if (!can_s8tc && !can_nvfp4) {
                auto dec_sc = c.scope();
                moe.decode_chunked(c, {.x = x, .ws = mws});
            }
            if (cache.is_backed() && weights_->moe_cache.floor_slots < shape.experts &&
                !fits_moe_decode_cache(true, weights_->moe_cache.floor_slots,
                                       cache.fetch_scratch_slots, shape.experts, tokens,
                                       shape.top_k)) {
                auto pf_sc = c.scope();
                auto moe_bf16 = c.alloc<__nv_bfloat16>(tokens, hidden);
                moe.prefill(c, {.x = x,
                                .out = moe_bf16,
                                .cache = &cache,
                                .score = RouterScore::softmax});
            }
            return;
        }

        Stream main_stream = c.stream;
        const bool use_pdl = mpol.pdl;
        const bool split_moe_fill =
            !use_spill_moe &&
            nn::can_split_moe_fill(tokens, cache, mw.experts,
                                   {.fused_s8tc = can_s8tc,
                                    .aux_ready = fork_shared && fork_event_ && join_event_,
                                    .pdl = use_pdl});
        auto launch_forked_shared = [&]() {
            fork_event_.record(main_stream);
            fork_event_.wait(aux_stream_.get());
            nn::Ctx aux_ctx =
                nn::Ctx::over(shared_ws.data, shared_ws.bytes, aux_stream_.get(), {}, c.q8_ws);
            run_shared(aux_ctx, piggyback_gate);
            if (!split_moe_fill) join_event_.record(aux_stream_.get());
        };
        if (fork_shared && !use_spill_moe) {
            launch_forked_shared();
        }

        constexpr int k_router_strip = kernels::dense::k_max_batch_decode_m;
        for (int off = 0; off < tokens; off += k_router_strip) {
            const int n = std::min(k_router_strip, tokens - off);
            kernels::dense::router(
                {.x_bf16 = x.data +
                           static_cast<std::size_t>(off) * static_cast<std::size_t>(shape.hidden),
                 .m = n,
                 .w_bf16 = mw.router_w,
                 .idx = top_idx.data +
                        static_cast<std::size_t>(off) * static_cast<std::size_t>(shape.top_k),
                 .wts = top_wts.data +
                        static_cast<std::size_t>(off) * static_cast<std::size_t>(shape.top_k),
                 .hidden = shape.hidden,
                 .experts = shape.experts,
                 .top_k = shape.top_k,
                 .workspace = {router_scratch_, router_scratch_bytes_, router_counters_,
                               router_counter_bytes_},
                 .score = RouterScore::softmax,
                 .extra_row_w_bf16 = piggyback_gate ? mw.shared_gate_inp.data : nullptr,
                 .extra_row_out_bf16 =
                     piggyback_gate ? (shared_gate_logit.data + static_cast<std::size_t>(off))
                                    : nullptr},
                cfg_.facts, cfg_.profile.precision.paths, c.stream);
        }
        if (active_rows_dev != nullptr && tokens > 1) {
            kernels::control::mask_inactive_router_rows(top_idx.data, top_wts.data, tokens, shape.top_k,
                                                  active_rows_dev, c.stream);
        }
        const bool spill_wave_decode = use_spill_moe && tokens > k_spill_max_decode_rows;
        cudaEvent_t down_ready = nullptr;
        if (use_spill_moe && !spill_wave_decode) {
            weights_->spill_moe->record_layer_ring(
                mw.spill_index, tokens, top_idx.data, slot_idx.data,
                reinterpret_cast<const uint16_t*>(x.data), c.stream, use_pdl);
            if (fork_shared) {
                launch_forked_shared();
            }
        } else if (cache.active()) {
            kernels::moe::cache::remap(cache, top_idx.data, tokens * shape.top_k, slot_idx.data,
                                       c.stream, use_pdl);
            if (split_moe_fill) {
                kernels::moe::cache::fill_split(cache, cfg_.facts.sms, c.stream, aux_stream_.get(),
                                                fork_event_.get(), join_event_.get());
                down_ready = join_event_.get();
            } else {
                kernels::moe::cache::fill(cache, cfg_.facts.sms, c.stream, use_pdl);
            }
        }

        const int32_t* exec_idx = (use_spill_moe || cache.active()) ? slot_idx.data : top_idx.data;
        const auto* x_u16 = reinterpret_cast<const uint16_t*>(x.data);
        const float* moe_slots_f32 = nullptr;
        bool shared_ran = false;

        if (spill_wave_decode) {
            const auto [next_ptr, next_bytes] = next_layer_dense_prefetch(*weights_, mw);
            for (int row0 = 0; row0 < tokens; row0 += k_spill_max_decode_rows) {
                const int wave = spill_decode_wave_rows(tokens, row0);
                const std::size_t x_off =
                    static_cast<std::size_t>(row0) * static_cast<std::size_t>(hidden);
                const std::size_t k_off =
                    static_cast<std::size_t>(row0) * static_cast<std::size_t>(shape.top_k);
                weights_->spill_moe->record_layer_ring(mw.spill_index, wave, top_idx.data + k_off,
                                                       slot_idx.data + k_off, x_u16 + x_off,
                                                       c.stream, use_pdl, row0 == 0);
                if (row0 == 0 && fork_shared) {
                    launch_forked_shared();
                }
                const nn::Tensor<const __nv_bfloat16> x_wave{x.data + x_off, wave, hidden};
                moe.decode_chunked(c, {.x = x_wave,
                                       .idx = slot_idx.data + k_off,
                                       .wts = top_wts.data + k_off,
                                       .out_f32 = moe_acc.data + x_off,
                                       .ws = mws,
                                       .lora_idx = top_idx.data + k_off});
                if (row0 == 0 && !fork_shared) {
                    run_shared(c, piggyback_gate);
                    shared_ran = true;
                }
                const bool is_last_wave = (row0 + wave >= tokens);
                weights_->spill_moe->record_layer_merge(
                    mw.spill_index, wave, top_idx.data + k_off, top_wts.data + k_off,
                    moe_acc.data + x_off, false, is_last_wave ? next_ptr : nullptr,
                    is_last_wave ? next_bytes : 0, c.stream, use_pdl, is_last_wave);
            }
        } else if (can_s8tc) {
            moe_slots_f32 = kernels::moe::up_down_s8tc_slots(
                x_u16, tokens, exec_idx, top_wts.data, mw.experts, mws, mpol, c.stream, shape,
                nullptr, nullptr, nullptr, nullptr, down_ready);
        } else if (can_nvfp4) {
            moe_slots_f32 = kernels::moe::up_down_nvfp4_slots(
                x_u16, tokens, exec_idx, top_wts.data, mw.experts, mws, mpol, c.stream, shape);
        } else {
            moe.decode_chunked(c, {.x = x,
                                   .idx = exec_idx,
                                   .wts = top_wts.data,
                                   .out_f32 = moe_acc.data,
                                   .ws = mws,
                                   .lora_idx = top_idx.data});
            if (use_spill_moe) {
                if (!fork_shared) {
                    run_shared(c, piggyback_gate);
                    shared_ran = true;
                }
                const auto [next_ptr, next_bytes] = next_layer_dense_prefetch(*weights_, mw);
                weights_->spill_moe->record_layer_merge(mw.spill_index, tokens, top_idx.data,
                                                        top_wts.data, moe_acc.data, false, next_ptr,
                                                        next_bytes, c.stream, use_pdl);
            }
        }

        if (!split_moe_fill) {
            if (fork_shared) {
                join_event_.wait(main_stream);
            } else if (!shared_ran) {
                run_shared(c, piggyback_gate);
            }
        }

        const auto next_q8 = q8_scratch_if(c, want_next_q8 && next_norm_w != nullptr &&
                                           next_norm_out.data != nullptr &&
                                           tokens <= kernels::dense::k_max_batch_decode_m);
        next_q8_ready =
            moe_slots_f32 != nullptr
                ? kernels::norm::hc_post_combine_moe_slots(
                      h.data, moe_slots_f32, exec_idx, shape.top_k, shape.experts, shared_out.data,
                      shared_gate_logit.data, nullptr, next_norm_w, next_norm_out.data, tokens,
                      hidden, 1, model_.rms_norm_eps, c.stream, next_q8.qs, next_q8.ds, cvec_dir)
                : kernels::norm::hc_post_combine(
                      h.data, moe_acc.data, nullptr, shared_out.data, shared_gate_logit.data,
                      nullptr, next_norm_w, next_norm_out.data, tokens, hidden, 1,
                      model_.rms_norm_eps, c.stream, next_q8.qs, next_q8.ds, cvec_dir);
        return;
    }

    run_shared(c, false);
    auto moe_bf16 = c.alloc<__nv_bfloat16>(tokens, hidden);
    nn::MoE moe{mw.experts, reinterpret_cast<const Bf16*>(mw.router_w), nullptr, &cfg_.facts,
                &cfg_.profile.precision.paths, shape};
    moe.lora = has_expert_lora ? &mw.expert_lora : nullptr;
    const kernels::moe::cache::Table* cache_ptr =
        (!use_spill_moe && cache.is_backed()) ? &cache : nullptr;
    weights::PrefillMissStage spill_stage{};
    const weights::PrefillMissStage* spill_stage_ptr = nullptr;
    nn::Tensor<int32_t> spill_top_idx{};
    if (use_spill_moe) {
        if (!c.is_measuring() && spill_staged_prefill) {
            spill_stage = active_spill_prefill_->stage_layer(mw.spill_index, c.stream);
        }
        spill_stage_ptr = &spill_stage;
        spill_top_idx = c.alloc<int32_t>(tokens, shape.top_k);
    }
    moe.prefill(c, {.x = x,
                    .out = moe_bf16,
                    .cache = cache_ptr,
                    .score = RouterScore::softmax,
                    .prefill_miss_stage = spill_stage_ptr,
                    .top_idx_out = use_spill_moe ? spill_top_idx.data : nullptr});
    if (!c.is_measuring() && spill_staged_prefill) {
        active_spill_prefill_->record_pe128(mw.spill_index, tokens, spill_top_idx.data, c.stream);
    }
    if (!c.is_measuring()) {
        next_q8_ready = kernels::norm::hc_post_combine(
            h.data, nullptr, moe_bf16.data, shared_out.data, shared_gate_logit.data, nullptr,
            next_norm_w, next_norm_out.data, tokens, hidden, 1, model_.rms_norm_eps, c.stream,
            nullptr, nullptr, cvec_dir);
    }
}

void Model::forward_step(nn::Ctx& c, const models::StepKey& key, const BatchStepSlots* bs) {
    auto sc = c.scope();
    const int tokens = static_cast<int>(key.bucket_rows);
    const int hidden = model_.hidden;
    const int full_iv = effective_full_interval(model_);
    const auto mode = static_cast<models::StepKind>(key.step_kind);
    const auto head_kind = static_cast<models::StepHeadKind>(key.head_kind);
    const bool prefill_last = has_step_flag(key, k_step_flag_prefill_last);
    const bool is_solo_deferred =
        (mode == models::StepKind::solo_verify_only || mode == models::StepKind::solo_drafter_mega);
    const bool is_solo_mega = (mode == models::StepKind::solo_drafter_mega);
    const bool use_solo_tree =
        (is_solo_mega || (is_solo_deferred && has_step_flag(key, k_step_flag_solo_tree))) &&
        tokens <= k_qwen35_max_tree_nodes;
    const kernels::TreeSpec* const solo_tree_spec = use_solo_tree ? dev_tree_spec_ : nullptr;

    if (!c.is_measuring()) {
        step_io_.emit_mapped_in(dev_step_in_, c.stream);
    }

    auto h = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto x_norm = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto post_norm_buf = c.alloc<__nv_bfloat16>(tokens, hidden);

    if (!c.is_measuring()) {
        if (bs != nullptr && !weights_->embed_on_host) {
            const bool tree_mode =
                has_step_flag(key, k_step_flag_batch_tree) && bs->slot_trees_dev != nullptr;
            spec::BatchStepPlan patch_plan{};
            patch_plan.exec_rows = tokens;
            patch_plan.capture_slots = bs->bucket_slots;
            patch_plan.use_batch_tree = tree_mode;
            patch_plan.use_device_trees = tree_mode;
            patch_plan.use_device_drafts = !tree_mode;
            const spec::BatchStepStage patch_stage{
                .sampler = &sampler_,
                .stream = c.stream,
                .dev_tokens = dev_step_in_->tokens,
                .dev_trees = dev_batch_trees_,
                .dev_src_tokens_ptr = &dev_step_in_->dev_draft_tokens,
                .dev_src_stride = &dev_step_in_->dev_draft_stride,
                .dev_src_trees_ptr = &dev_step_in_->dev_draft_slot_trees,
                .dev_src_slot_idx = dev_step_in_->draft_src_idx,
            };
            spec::emit_batch_step_patch(patch_plan, patch_stage);
        }
        if (weights_->embed_on_host) {
            CUDA_CHECK(cudaMemcpyAsync(
                h.data, dev_embed_stage_,
                static_cast<std::size_t>(tokens) * hidden * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, c.stream));
        } else {
            const int32_t* const tok_dev =
                (solo_tree_spec != nullptr) ? solo_tree_spec->tokens : dev_step_in_->tokens;
            const nn::Embedding emb{weights_->embed, nullptr, &cfg_.profile.precision.paths};
            emb.forward(c, tok_dev, tokens, h);
        }
        if (bs != nullptr) {
            kernels::norm::zero_inactive_rows_bf16(h.data, bs->slots_dev, bs->bucket_slots, tokens,
                                                hidden, c.stream);
        }
    }

    bool x_q8_ready = false;
    if (!c.is_measuring()) {
        const auto q8 = q8_scratch_if(c, layer_wants_input_q8(weights_->layers[0], tokens));
        x_q8_ready = kernels::norm::grouped_rms_norm_bf16(
            h.data, weights_->layers[0].input_norm, x_norm.data, tokens, 1, hidden,
            model_.rms_norm_eps, c.stream, q8.qs, q8.ds);
    }

    const int32_t* active_rows_dev =
        (mode == models::StepKind::batch_verify && bs != nullptr && dev_step_in_ != nullptr)
            ? &dev_step_in_->active_rows
            : nullptr;
    const int bg_proj_after_layer =
        (!c.is_measuring() && has_step_flag(key, k_step_flag_draft_ctx_proj) && num_taps_ > 0 &&
         dev_taps_ != nullptr && can_overlap_draft_ctx_proj(tokens))
            ? (drafter_->last_tap_layer() + 1)
            : -1;
    bool bg_proj_launched = false;

    const int64_t* const step_pos_dev = dev_step_in_ != nullptr ? dev_step_in_->pos : nullptr;
    for (int il = 0; il < model_.num_layers; ++il) {
        const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(il)];

        bool post_q8_ready = false;
        if (lw.full_attn) {
            run_full_attn_layer(c, lw, full_layer_slot(il, full_iv), x_norm, h, post_norm_buf,
                                false, 0, step_pos_dev, 0, dev_block_tables_, bs, solo_tree_spec,
                                nullptr, x_q8_ready, post_q8_ready);
        } else {
            run_linear_layer(c, lw, gdn_layer_slot(il, full_iv), x_norm, h, post_norm_buf, false,
                             bs, is_solo_deferred, solo_tree_spec, x_q8_ready, post_q8_ready);
        }

        const bool has_next = (il + 1 < model_.num_layers);
        const float* next_norm_w =
            has_next ? weights_->layers[static_cast<std::size_t>(il + 1)].input_norm
                     : weights_->final_norm;
        const bool want_next_q8 =
            has_next &&
            layer_wants_input_q8(weights_->layers[static_cast<std::size_t>(il + 1)], tokens);
        const weights::edit::Visit mlp_edit =
            has_step_flag(key, k_step_flag_cvec_steer) ? edit_plan_.mlp_at(il) : weights::edit::Visit{};
        const float* const cvec_dir = mlp_edit.has_steer() ? mlp_edit.steer_vec : nullptr;
        run_moe_block(c, lw.moe, post_norm_buf, h, next_norm_w, x_norm, false, active_rows_dev,
                      want_next_q8, x_q8_ready, cvec_dir);

        if (!c.is_measuring() && num_taps_ > 0 && dev_taps_ != nullptr &&
            tap_slot_[static_cast<std::size_t>(il)] >= 0) {
            const int slot = tap_slot_[static_cast<std::size_t>(il)];
            const std::size_t row_bytes = static_cast<std::size_t>(hidden) * sizeof(uint16_t);
            const std::size_t dst_stride = static_cast<std::size_t>(num_taps_) * row_bytes;
            CUDA_CHECK(cudaMemcpy2DAsync(
                reinterpret_cast<std::byte*>(dev_taps_) +
                    static_cast<std::size_t>(slot) * row_bytes,
                dst_stride, h.data, row_bytes, row_bytes, static_cast<std::size_t>(tokens),
                cudaMemcpyDeviceToDevice, c.stream));
        }
        if (il == bg_proj_after_layer) {
            draft_fork_event_.record(c.stream);
            draft_fork_event_.wait(draft_bg_stream_.get());
            drafter_->emit_graph_context_proj(dev_taps_, tokens, draft_bg_stream_.get());
            draft_join_event_.record(draft_bg_stream_.get());
            bg_proj_launched = true;
        }
    }

    if (!c.is_measuring() && bs == nullptr) {
        spec::commit_gqa_solo(gqa_commit_target(), 0, dev_step_in_ ? dev_step_in_->pos : nullptr,
                              tokens, false, true, nullptr, dev_block_tables_,
                              slots_.max_pages_per_slot, c.stream);
    }

    if (!c.is_measuring() && dev_final_h_ != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(
            dev_final_h_, h.data, static_cast<std::size_t>(tokens) * hidden * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, c.stream));
    }

    const int want_k = (head_kind == models::StepHeadKind::pruned_topk) ? k_graph_top_k : 1;
    nn::HeadSamplePath head_path = nn::HeadSamplePath::dense_logits;
    if (!prefill_last && (head_kind == models::StepHeadKind::pruned_argmax ||
                          head_kind == models::StepHeadKind::pruned_topk)) {
        head_path = nn::pick_head_path(nn::HeadSampleQuery{
            .m = tokens,
            .top_k = want_k,
            .pruned_max_m = std::max(tokens, kernels::head::pruned::k_max_batch_rows),
            .pruned_max_k = k_graph_top_k,
            .has_pruned = pruned_head_.ready ||
                          (c.is_measuring() && pruned_unembed_reserve_bytes() > 0),
            .has_s8tc_q6k =
                kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, tokens, want_k),
        });
    }

    const bool is_batch_verify = (mode == models::StepKind::batch_verify && !prefill_last);
    BatchRequest eff_req{};
    if (is_batch_verify) {
        eff_req.bucket_slots = static_cast<int>(key.bucket_slots);
        eff_req.verify_bucket_rows = tokens;
        eff_req.active_slots = static_cast<int>(key.bucket_slots);
        eff_req.total_rows = tokens;
    }

    const models::LmHeadEmitArgs head_args{
        .path = head_path,
        .prefill_last = prefill_last,
        .top_k = want_k,
        .active_rows_dev = dev_step_in_ != nullptr ? &dev_step_in_->active_rows : nullptr,
        .slots_dev = bs != nullptr ? bs->slots_dev : nullptr,
        .capture_slots = bs != nullptr ? bs->bucket_slots : 0,
        .pruned = pruned_head_.ready ? &pruned_head_ : nullptr,
        .active_k_dev = (solo_tree_spec != nullptr && want_k > 1 && dev_step_in_ != nullptr)
                            ? &dev_step_in_->solo_args.top_k
                            : nullptr,
        .round_bf16_out = false,
        .logits_dev = dev_batch_logits_,
        .solo_ids_out =
            (want_k == 1) ? (dev_step_out_ != nullptr ? dev_step_out_->argmax_tokens : nullptr)
                          : dev_topk_ids_,
        .solo_vals_out = dev_topk_vals_,
        .sampler = is_batch_verify ? &sampler_ : nullptr,
        .batch_req = is_batch_verify ? &eff_req : nullptr,
        .batch_slot_trees_dev = (is_batch_verify && bs != nullptr) ? bs->slot_trees_dev : nullptr,
        .apply_logit_modifiers = true,
    };
    models::emit_lm_head(c, lm_head_, x_norm, head_args);

    if (!c.is_measuring() && is_batch_verify && bs != nullptr && num_full_ > 0) {
        const kernels::SlotTreeCommit* const commits_dev =
            (bs->slot_trees_dev != nullptr) ? sampler_.slot_tree_commits_dev() : nullptr;
        static_assert(k_max_spec_verify_rows <=
                      kv::k_seal_eff_tail_tokens - kv::k_seal_block_tokens + 1);
        spec::commit_gqa_batch(gqa_commit_target(), bs->slots_dev,
                               sampler_.slot_accepted_tokens_dev(), commits_dev, bs->bucket_slots,
                               commits_dev != nullptr, dev_block_tables_,
                               slots_.max_pages_per_slot, c.stream);
    }

    if (!c.is_measuring() && is_solo_mega && solo_tree_spec != nullptr) {
        auto* out_dev = dev_step_out_;
        if (head_kind == models::StepHeadKind::pruned_argmax) {
            kernels::head::verify_accept_tree_greedy(
                out_dev->argmax_tokens, solo_tree_spec, &out_dev->solo_out.accept,
                &out_dev->tree_commit, out_dev->solo_out.emitted, c.stream);
        } else {
            kernels::control::verify_accept_tree_topk_dev(
                dev_topk_ids_, dev_topk_vals_, k_graph_top_k, solo_tree_spec,
                &dev_step_in_->solo_args, &out_dev->solo_out.accept, &out_dev->tree_commit,
                out_dev->solo_out.emitted, c.stream);
        }
        if (bg_proj_launched) {
            draft_join_event_.wait(c.stream);
            bg_proj_launched = false;
        }
        if (num_taps_ > 0 && dev_taps_ != nullptr) {
            kernels::control::compact_rows_u16(dev_taps_, num_taps_ * hidden, &out_dev->tree_commit,
                                         c.stream);
        }
        if (num_full_ > 0 && !kv::is_sealed(kv_.format)) {
            spec::commit_gqa_solo(gqa_commit_target(), 0, &dev_step_in_->solo_args.commit_pos0, 0,
                                  true, false, &out_dev->tree_commit, dev_block_tables_,
                                  slots_.max_pages_per_slot, c.stream);
        }
    }

    if (bg_proj_launched) {
        draft_join_event_.wait(c.stream);
    }

    if (!c.is_measuring()) {
        step_io_.emit_mapped_out(dev_step_out_, c.stream);
    }
}

void Model::run_prefill_chunk(std::span<const int32_t> tokens,
                              std::span<const PrefillSlotSlice> slices,
                              const uint16_t* vision_embeds_dev,
                              std::span<const int32_t> vision_dst_rows,
                              const int32_t* mrope_thw_dev, bool wants_logits, bool record_taps,
                              draft::Drafter* active_drafter) {
    const int n_tok = static_cast<int>(tokens.size());
    if (n_tok <= 0) return;

    int max_kv_len = n_tok;
    for (const PrefillSlotSlice& sl : slices) {
        max_kv_len = std::max(max_kv_len, sl.start_pos + sl.tokens);
    }
    ensure_prefill_scratch(n_tok, max_kv_len);

    Stream stream = stream_.get();
    const int hidden = model_.hidden;
    const int full_iv = effective_full_interval(model_);

    nn::Ctx c = nn::Ctx::over(prefill_scratch_.data(), prefill_scratch_.capacity_bytes(), stream,
                              {}, {q8_workspace_.data(), q8_workspace_.bytes()});
    auto tok_dev = c.alloc<int32_t>(1, n_tok);
    auto h = c.alloc<__nv_bfloat16>(n_tok, hidden);
    auto x_norm = c.alloc<__nv_bfloat16>(n_tok, hidden);
    auto post_norm_buf = c.alloc<__nv_bfloat16>(n_tok, hidden);
    auto prefill_taps = (record_taps && num_taps_ > 0) ? c.alloc<uint16_t>(n_tok, num_taps_ * hidden)
                                                       : nn::Tensor<uint16_t>{};

    if (weights_->embed_on_host) {
        const auto* base = static_cast<const std::byte*>(weights_->embed.data);
        const std::size_t row_b = static_cast<std::size_t>(hidden) * sizeof(uint16_t);
        constexpr std::size_t k_embed_stage_max_bytes = std::size_t{2} << 20;
        const std::size_t total_b = static_cast<std::size_t>(n_tok) * row_b;
        const std::size_t want_b = std::min(total_b, std::max(row_b, k_embed_stage_max_bytes));
        if (want_b > prefill_embed_cap_bytes_) {
            if (prefill_embed_in_flight_ && ev_prefill_embed_done_) {
                cuda::sync_stage(ev_prefill_embed_done_);
                prefill_embed_in_flight_ = false;
            }
            if (auto p = cuda::try_pin(want_b); p && p->is_pinned()) {
                prefill_embed_pinned_ = std::move(*p);
                prefill_embed_cap_bytes_ = prefill_embed_pinned_.bytes();
            } else {
                perf::state().note("pageable_h2d",
                                   "qwen35: prefill host-embed staging fell back to pageable");
                prefill_embed_pinned_ = cuda::PinnedHost::unpinned(want_b);
                prefill_embed_cap_bytes_ = want_b;
            }
            if (!ev_prefill_embed_done_) {
                ev_prefill_embed_done_ = cuda::Event::create(cudaEventDisableTiming);
            }
        }
        std::byte* stage = prefill_embed_pinned_.data();
        const int rows_per_chunk =
            std::max(1, static_cast<int>(prefill_embed_cap_bytes_ / row_b));
        auto* dst_base = reinterpret_cast<std::byte*>(h.data);
        for (int t0 = 0; t0 < n_tok; t0 += rows_per_chunk) {
            const int chunk = std::min(rows_per_chunk, n_tok - t0);
            if (prefill_embed_in_flight_ && ev_prefill_embed_done_) {
                cuda::sync_stage(ev_prefill_embed_done_);
                prefill_embed_in_flight_ = false;
            }
            for (int i = 0; i < chunk; ++i) {
                const int32_t tid = std::clamp(tokens[static_cast<std::size_t>(t0 + i)], 0,
                                               model_.vocab_size - 1);
                std::memcpy(stage + static_cast<std::size_t>(i) * row_b,
                            base + static_cast<std::size_t>(tid) * row_b, row_b);
            }
            CUDA_CHECK(cudaMemcpyAsync(dst_base + static_cast<std::size_t>(t0) * row_b, stage,
                                       static_cast<std::size_t>(chunk) * row_b,
                                       cudaMemcpyHostToDevice, stream));
            if (ev_prefill_embed_done_) {
                ev_prefill_embed_done_.record(stream);
                prefill_embed_in_flight_ = true;
            } else {
                cuda::sync_setup(stream);
            }
        }
    } else {
        const bool has_ring = prefill_tok_cap_ > 0 && host_prefill_tokens_[0] != nullptr &&
                              host_prefill_tokens_[1] != nullptr;
        if (has_ring) {
            for (int off = 0; off < n_tok; off += prefill_tok_cap_) {
                const int chunk = std::min(prefill_tok_cap_, n_tok - off);
                const auto ring_idx = static_cast<std::size_t>(prefill_tok_ring_slot_ & 1);
                prefill_tok_ring_slot_ ^= 1;
                if (prefill_tok_in_flight_[ring_idx] && ev_prefill_tok_done_[ring_idx]) {
                    cuda::sync_stage(ev_prefill_tok_done_[ring_idx]);
                    prefill_tok_in_flight_[ring_idx] = false;
                }
                int32_t* const host_toks = host_prefill_tokens_[ring_idx];
                std::memcpy(host_toks, tokens.data() + off,
                            static_cast<std::size_t>(chunk) * sizeof(int32_t));
                CUDA_CHECK(cudaMemcpyAsync(tok_dev.data + off, host_toks,
                                           static_cast<std::size_t>(chunk) * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream));
                if (ev_prefill_tok_done_[ring_idx]) {
                    ev_prefill_tok_done_[ring_idx].record(stream);
                    prefill_tok_in_flight_[ring_idx] = true;
                }
            }
        } else {
            perf::state().note("pageable_h2d",
                               "qwen35::prefill: token upload fell back to pageable H2D");
            CUDA_CHECK(cudaMemcpyAsync(tok_dev.data, tokens.data(),
                                       static_cast<std::size_t>(n_tok) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
            cuda::sync_setup(stream);
        }
        const nn::Embedding emb{weights_->embed, nullptr, &cfg_.profile.precision.paths};
        emb.forward(c, tok_dev.data, n_tok, h);
    }

    if (vision_embeds_dev != nullptr && !vision_dst_rows.empty()) {
        const std::size_t row_b = static_cast<std::size_t>(hidden) * sizeof(uint16_t);
        std::size_t i = 0;
        while (i < vision_dst_rows.size()) {
            const int32_t dst_start = vision_dst_rows[i];
            std::size_t run = 1;
            while (i + run < vision_dst_rows.size() &&
                   vision_dst_rows[i + run] == dst_start + static_cast<int32_t>(run)) {
                ++run;
            }
            CUDA_CHECK(cudaMemcpyAsync(
                h.data + static_cast<std::size_t>(dst_start) * hidden,
                vision_embeds_dev + i * static_cast<std::size_t>(hidden), run * row_b,
                cudaMemcpyDeviceToDevice, stream));
            i += run;
        }
    }

    kernels::norm::grouped_rms_norm_bf16(h.data, weights_->layers[0].input_norm, x_norm.data, n_tok, 1,
                                      hidden, model_.rms_norm_eps, stream);

    for (int il = 0; il < model_.num_layers; ++il) {
        const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(il)];
        bool post_q8_ready = false;
        if (lw.full_attn) {
            const int64_t p0 = slices.empty() ? 0 : slices[0].start_pos;
            const int32_t* bt = slices.empty() ? dev_block_tables_ : slices[0].block_table;
            run_full_attn_layer(c, lw, full_layer_slot(il, full_iv), x_norm, h, post_norm_buf, true,
                                p0, nullptr, max_kv_len, bt, nullptr, nullptr, mrope_thw_dev, false,
                                post_q8_ready, slices);
        } else {
            run_linear_layer(c, lw, gdn_layer_slot(il, full_iv), x_norm, h, post_norm_buf, true,
                             nullptr, false, nullptr, false, post_q8_ready, slices);
        }
        const float* next_norm_w =
            (il + 1 < model_.num_layers)
                ? weights_->layers[static_cast<std::size_t>(il + 1)].input_norm
                : weights_->final_norm;
        const weights::edit::Visit mlp_edit = edit_plan_.mlp_at(il);
        const float* const cvec_dir = mlp_edit.has_steer() ? mlp_edit.steer_vec : nullptr;
        bool next_q8 = false;
        run_moe_block(c, lw.moe, post_norm_buf, h, next_norm_w, x_norm, true, nullptr, false,
                      next_q8, cvec_dir);
        if (prefill_taps.data != nullptr && tap_slot_[static_cast<std::size_t>(il)] >= 0) {
            const int slot = tap_slot_[static_cast<std::size_t>(il)];
            const std::size_t row_b = static_cast<std::size_t>(hidden) * sizeof(uint16_t);
            CUDA_CHECK(cudaMemcpy2DAsync(
                reinterpret_cast<std::byte*>(prefill_taps.data) +
                    static_cast<std::size_t>(slot) * row_b,
                static_cast<std::size_t>(num_taps_) * row_b, h.data, row_b, row_b,
                static_cast<std::size_t>(n_tok), cudaMemcpyDeviceToDevice, stream));
        }
    }

    if (wants_final_h_ && dev_final_h_ != nullptr) {
        const int save_rows = std::min(n_tok, batch_logits_rows_);
        const int start_row = n_tok - save_rows;
        CUDA_CHECK(cudaMemcpyAsync(
            dev_final_h_, h.data + static_cast<std::size_t>(start_row) * hidden,
            static_cast<std::size_t>(save_rows) * hidden * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream));
    }

    if (active_drafter != nullptr) {
        const uint16_t* const all_taps =
            (prefill_taps.data != nullptr)
                ? prefill_taps.data
                : ((record_taps && wants_final_h_) ? reinterpret_cast<const uint16_t*>(h.data)
                                                   : nullptr);
        const int row_elems = (record_taps && num_taps_ > 0) ? (num_taps_ * hidden) : hidden;
        if (slices.empty()) {
            active_drafter->note_prompt(tokens, all_taps, 0, stream);
        } else if (slices.size() == 1 && slices[0].slot_id == 0) {
            active_drafter->note_prompt(tokens, all_taps, slices[0].start_pos, stream);
        } else {
            for (const PrefillSlotSlice& sl : slices) {
                if (sl.tokens <= 0) continue;
                const uint16_t* sl_taps =
                    all_taps != nullptr
                        ? (all_taps + static_cast<std::size_t>(sl.offset) * row_elems)
                        : nullptr;
                active_drafter->observe_slot(
                    sl.slot_id, sl.start_pos,
                    tokens.subspan(static_cast<std::size_t>(sl.offset),
                                   static_cast<std::size_t>(sl.tokens)),
                    sl_taps, stream);
            }
        }
    }

    if (wants_logits) {
        if (slices.size() <= 1) {
            auto last_x = c.alloc<__nv_bfloat16>(1, hidden);
            kernels::norm::select_row_bf16(x_norm.data, n_tok - 1, hidden, last_x.data, stream);
            const int slot_id = slices.empty() ? 0 : slices[0].slot_id;
            float* dst = dev_batch_logits_ + static_cast<std::size_t>(slot_id) * model_.vocab_size;
            lm_head_.forward(c, last_x, nn::Tensor<float>{dst, 1, model_.vocab_size});
        } else {
            const int n_sl = static_cast<int>(slices.size());
            auto last_rows = c.alloc<__nv_bfloat16>(n_sl, hidden);
            auto tmp_logits = c.alloc<float>(n_sl, model_.vocab_size);
            for (int i = 0; i < n_sl; ++i) {
                const auto& sl = slices[static_cast<std::size_t>(i)];
                const int last_idx = sl.offset + std::max(0, sl.tokens - 1);
                kernels::norm::select_row_bf16(x_norm.data, last_idx, hidden,
                                            last_rows.data + static_cast<std::size_t>(i) * hidden,
                                            stream);
            }
            lm_head_.forward(c, last_rows, tmp_logits);
            for (int i = 0; i < n_sl; ++i) {
                const int slot_id = slices[static_cast<std::size_t>(i)].slot_id;
                CUDA_CHECK(cudaMemcpyAsync(
                    dev_batch_logits_ + static_cast<std::size_t>(slot_id) * model_.vocab_size,
                    tmp_logits.data + static_cast<std::size_t>(i) * model_.vocab_size,
                    static_cast<std::size_t>(model_.vocab_size) * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream));
            }
        }
    }
}

std::size_t Model::measure_decode_scratch_bytes(int max_rows) {
    std::size_t peak = 4096;
    const int cap_rows = std::clamp(std::max(k_max_decode_m, max_rows), 1, k_max_step_rows);
    const int eff_slots = std::max(1, slots_.max_slots);
    const int64_t* const rope_deltas =
        dev_step_in_ != nullptr ? dev_step_in_->slot_rope_deltas : nullptr;
    const auto probe = [&](int rows, models::StepHeadKind hk, models::StepKind mode,
                           uint8_t extra_flags = 0) {
        if (rows <= 0 || rows > cap_rows) return;
        nn::Ctx m = nn::Ctx::measure();
        const bool is_batch = (mode == models::StepKind::batch_verify);
        const uint16_t b_slots = static_cast<uint16_t>(is_batch ? std::min(eff_slots, rows) : 1);
        const models::StepKey key = make_step_key(static_cast<uint16_t>(rows), b_slots, hk, mode,
                                                  static_cast<uint8_t>(current_step_flags(true) |
                                                                       extra_flags));
        const BatchStepSlots dummy_bs{dev_batch_slots_, static_cast<int>(b_slots), nullptr,
                                      rope_deltas};
        forward_step(m, key, is_batch ? &dummy_bs : nullptr);
        peak = std::max(peak, m.total_bytes());
    };
    const bool has_fast_head =
        pruned_head_.ready || pruned_unembed_reserve_bytes() > 0 ||
        kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, 1, 1);
    const auto probe_row = [&](int rows) {
        if (rows <= 0 || rows > cap_rows) return;
        if (rows <= k_max_decode_m) {
            probe(rows, models::StepHeadKind::dense_logits, models::StepKind::linear_decode);
            probe(rows, models::StepHeadKind::dense_logits, models::StepKind::linear_decode,
                  k_step_flag_prefill_last);
            if (has_fast_head) {
                probe(rows, models::StepHeadKind::pruned_topk, models::StepKind::linear_decode);
                probe(rows, models::StepHeadKind::pruned_topk, models::StepKind::solo_drafter_mega);
            }
        }
        probe(rows, models::StepHeadKind::dense_logits, models::StepKind::batch_verify);
        probe(rows, models::StepHeadKind::dense_logits, models::StepKind::solo_verify_only);
        if (has_fast_head && rows <= kernels::head::pruned::k_max_batch_rows) {
            probe(rows, models::StepHeadKind::pruned_topk, models::StepKind::batch_verify);
            probe(rows, models::StepHeadKind::pruned_topk, models::StepKind::solo_verify_only);
        }
    };
    for (uint8_t b : k_step_row_buckets) probe_row(static_cast<int>(b));
    probe_row(k_max_decode_m);
    probe_row(cap_rows);
    return math::align_up(peak, weights::k_align_bytes);
}

void Model::ensure_decode_scratch() {
    const int max_rows = std::max(k_max_decode_m, batch_logits_rows_);
    const std::size_t need = measure_decode_scratch_bytes(max_rows);
    if (decode_scratch_.capacity_bytes() < need) {
        decode_scratch_.resize(need, stream_.get());
    }
}

std::size_t Model::measure_prefill_scratch_bytes(int chunk_tokens, int max_kv_len) const {
    nn::Ctx m = nn::Ctx::measure();
    const int hidden = model_.hidden;
    const int full_iv = effective_full_interval(model_);
    (void)m.alloc<int32_t>(1, chunk_tokens);
    auto h = m.alloc<__nv_bfloat16>(chunk_tokens, hidden);
    auto x_norm = m.alloc<__nv_bfloat16>(chunk_tokens, hidden);
    auto post_norm_buf = m.alloc<__nv_bfloat16>(chunk_tokens, hidden);
    if (num_taps_ > 0) (void)m.alloc<uint16_t>(chunk_tokens, num_taps_ * hidden);
    for (int il = 0; il < model_.num_layers; ++il) {
        const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(il)];
        bool q8 = false;
        if (lw.full_attn) {
            run_full_attn_layer(m, lw, full_layer_slot(il, full_iv), x_norm, h, post_norm_buf, true,
                                0, nullptr, max_kv_len, nullptr, nullptr, nullptr, nullptr, false,
                                q8);
        } else {
            run_linear_layer(m, lw, gdn_layer_slot(il, full_iv), x_norm, h, post_norm_buf, true,
                             nullptr, false, nullptr, false, q8);
        }
        run_moe_block(m, lw.moe, post_norm_buf, h, nullptr, x_norm, true, nullptr, false, q8);
    }
    const int max_sl = std::max(1, slots_.max_slots);
    auto last_x = m.alloc<__nv_bfloat16>(max_sl, hidden);
    auto tmp_logits = m.alloc<float>(max_sl, model_.vocab_size);
    lm_head_.forward(m, last_x, tmp_logits);
    return math::align_up(m.total_bytes(), weights::k_align_bytes);
}

void Model::allocate_scratch() {
    ensure_decode_scratch();

    int cap = std::max(64, cfg_.profile.prefill_chunk_tokens);
    if (kv_.max_ctx > 0) cap = std::min(cap, kv_.max_ctx);
    const int init_kv_len = kv_.max_ctx > 0 ? std::min(kv_.max_ctx, 4096) : 4096;
    auto measure_peak = [&](int cap_m) -> std::size_t {
        std::size_t peak = 4096;
        for (int g : nn::prefill_measure_grid(cap_m)) {
            peak = std::max(peak, measure_prefill_scratch_bytes(g, init_kv_len));
        }
        return peak;
    };
    std::size_t peak_prefill = measure_peak(cap);
    if (cap > k_min_vram_clamped_chunk) {
        const std::size_t free_bytes =
            cuda::try_available_vram_above_floor(-1, cfg_.vram_floor_bytes).value_or(0);
        const std::size_t avail_bytes = free_bytes + prefill_scratch_.capacity_bytes();
        const std::size_t reserve_bytes = pruned_unembed_reserve_bytes();
        const std::size_t budget_bytes =
            avail_bytes > reserve_bytes ? (avail_bytes - reserve_bytes) : std::size_t{0};
        const int req_cap = cap;
        while (cap > k_min_vram_clamped_chunk && peak_prefill > budget_bytes) {
            cap = step_down_prefill_chunk(cap, k_min_vram_clamped_chunk);
            peak_prefill = measure_peak(cap);
        }
        if (cap < req_cap) {
            char msg[160];
            std::snprintf(msg, sizeof(msg),
                          "qwen35: clamped prefill_chunk %d -> %d to fit VRAM (scratch %.0f MiB)",
                          req_cap, cap, static_cast<double>(peak_prefill) / (1024.0 * 1024.0));
            log::info(msg);
        }
    }
    prefill_chunk_cap_ = cap;
    if (prefill_scratch_.capacity_bytes() < peak_prefill) {
        prefill_scratch_.resize(peak_prefill, stream_.get());
        prefill_scratch_cap_bytes_ = peak_prefill;
    }
    prefill_scratch_hwm_ = cap;
    prefill_measured_kv_len_ = init_kv_len;
}

void Model::ensure_prefill_scratch(int chunk_tokens, int max_kv_len) {
    const int cap = std::max(1, chunk_tokens);
    if (cap <= prefill_scratch_hwm_ && max_kv_len <= prefill_measured_kv_len_ &&
        prefill_scratch_.capacity_bytes() > 0) {
        return;
    }
    const int eff_cap = std::max(cap, prefill_scratch_hwm_);
    const int eff_kv = std::max(max_kv_len, prefill_measured_kv_len_);
    std::size_t need = 4096;
    for (int g : nn::prefill_measure_grid(eff_cap)) {
        need = std::max(need, measure_prefill_scratch_bytes(g, eff_kv));
    }
    if (prefill_scratch_.capacity_bytes() < need) {
        prefill_scratch_.resize(need, stream_.get());
        prefill_scratch_cap_bytes_ = need;
    }
    prefill_scratch_hwm_ = eff_cap;
    prefill_measured_kv_len_ = eff_kv;
}

}  // namespace seppia::models::qwen35
