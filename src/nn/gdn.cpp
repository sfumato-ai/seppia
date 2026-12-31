#include "nn/gdn.h"

#include "cuda/check.h"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "nn/internal.h"
#include "nn/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>

namespace seppia::nn {

void run_gdn_layer(Ctx& c, const GdnLayerWeights& gw, const GdnLayerArgs& args) {
    auto sc = c.scope();
    const gpu::Facts& f = detail::resolve_facts(args.facts);
    const gpu::Paths& p = detail::resolve_paths(args.paths);
    const int tokens = args.x_norm.rows;
    const int hidden = args.h.cols;
    const int k_heads = args.shape.k_heads;
    const int v_heads = args.shape.v_heads;
    const int head_dim = args.shape.head_dim;
    const int conv_k = args.shape.conv_k;
    const int qkv_dim = (2 * k_heads + v_heads) * head_dim;
    const int val_dim = v_heads * head_dim;

    const bool has_qkvz = gw.qkv_z.data != nullptr;
    const bool has_ba = gw.ba.data != nullptr;

    Tensor<Bf16> qkvz_buf{};
    Tensor<Bf16> qkv_buf{};
    Tensor<Bf16> z_buf{};
    Tensor<Bf16> ba_buf{};
    Tensor<Bf16> b_buf{};
    Tensor<Bf16> a_buf{};

    const int qkvz_cols = qkv_dim + val_dim + (gw.qkv_z_has_ba ? 2 * v_heads : 0);
    if (has_qkvz) {
        qkvz_buf = c.alloc<Bf16>(tokens, qkvz_cols);
    } else {
        qkv_buf = c.alloc<Bf16>(tokens, qkv_dim);
        z_buf = c.alloc<Bf16>(tokens, val_dim);
    }
    if (!gw.qkv_z_has_ba) {
        if (has_ba) {
            ba_buf = c.alloc<Bf16>(tokens, 2 * v_heads);
        } else {
            b_buf = c.alloc<Bf16>(tokens, v_heads);
            a_buf = c.alloc<Bf16>(tokens, v_heads);
        }
    }

    const bool is_prefill = (args.mode == GdnMode::prefill);
    const bool prefer_a16_decode = !is_prefill;
    const bool shared_q8 =
        args.q8_in != Q8Input::none &&
        (args.q8_in == Q8Input::ready ||
         prepare_shared_q8(c, args.x_norm, {&gw.qkv_z, &gw.qkv, &gw.z, &gw.ba, &gw.b, &gw.a}));

    if (has_qkvz) {
        run_dense_proj(c, args.x_norm, gw.qkv_z, qkvz_buf, f, p, shared_q8, 0, prefer_a16_decode);
    } else {
        run_dense_proj(c, args.x_norm, gw.qkv, qkv_buf, f, p, shared_q8, 0, prefer_a16_decode);
        run_dense_proj(c, args.x_norm, gw.z, z_buf, f, p, shared_q8, 0, prefer_a16_decode);
    }
    if (!gw.qkv_z_has_ba) {
        if (has_ba) {
            run_dense_proj(c, args.x_norm, gw.ba, ba_buf, f, p, shared_q8, 0, prefer_a16_decode);
        } else {
            run_dense_proj(c, args.x_norm, gw.b, b_buf, f, p, shared_q8, 0, prefer_a16_decode);
            run_dense_proj(c, args.x_norm, gw.a, a_buf, f, p, shared_q8, 0, prefer_a16_decode);
        }
    }

    const __nv_bfloat16* qkv_ptr = detail::as_bf16(has_qkvz ? qkvz_buf.data : qkv_buf.data);
    const int qkv_stride = has_qkvz ? qkvz_cols : qkv_dim;
    const __nv_bfloat16* z_ptr =
        detail::as_bf16(has_qkvz ? (qkvz_buf.data + qkv_dim) : z_buf.data);
    const int z_stride = has_qkvz ? qkvz_cols : val_dim;
    const __nv_bfloat16* b_ptr = detail::as_bf16(
        gw.qkv_z_has_ba ? (qkvz_buf.data + qkv_dim + val_dim)
                        : (has_ba ? ba_buf.data : b_buf.data));
    const __nv_bfloat16* a_ptr = detail::as_bf16(
        gw.qkv_z_has_ba ? (qkvz_buf.data + qkv_dim + val_dim + v_heads)
                        : (has_ba ? (ba_buf.data + v_heads) : a_buf.data));
    const int ba_stride = gw.qkv_z_has_ba ? qkvz_cols : (has_ba ? 2 * v_heads : v_heads);

    auto gated_out = c.alloc<Bf16>(tokens, val_dim);
    auto o_out = c.alloc<Bf16>(tokens, hidden);
    const bool want_out_q8 = !is_prefill && kernels::dense::can_prepare_q8_1(gw.out, tokens);
    const auto out_q8 = q8_scratch_if(c, !c.is_measuring() && want_out_q8);
    bool out_q8_ready = false;

    const auto fill_banks = [&]() {
        kernels::gdn::DeferredConvBufs banks{};
        for (int b = 0; b < 2; ++b) {
            const auto bu = static_cast<std::size_t>(b);
            banks.conv_state[b] = args.conv_state[bu];
            banks.qkv_conv[b] = detail::as_bf16(args.qkv_conv_stash[bu]);
            banks.conv_in[b] = detail::as_bf16(args.conv_in_stash[bu]);
            banks.a[b] = detail::as_bf16(args.a_stash[bu]);
            banks.b[b] = detail::as_bf16(args.b_stash[bu]);
        }
        banks.qkv_stride = qkv_dim;
        banks.ba_stride = v_heads;
        banks.cur_bank_dev = args.cur_bank_dev;
        return banks;
    };

    if (is_prefill) {
        auto gdn_raw_out = c.alloc<Bf16>(tokens, val_dim);
        int max_slice_toks = tokens;
        if (!args.pf_slices.empty()) {
            max_slice_toks = 0;
            for (const PrefillSlotSlice& sl : args.pf_slices) {
                max_slice_toks = std::max(max_slice_toks, sl.tokens);
            }
        }
        auto gdn_ws = c.alloc_ws(
            kernels::gdn::prefill_conv_workspace_bytes(args.shape, std::max(1, max_slice_toks)));
        if (!c.is_measuring()) {
            const int bank = args.cur_bank_host & 1;
            const auto bu = static_cast<std::size_t>(bank);
            const auto run_slice = [&](int slot_id, int tok_off, int tok_cnt) {
                float* conv_st = args.conv_state[bu] +
                                 static_cast<std::size_t>(slot_id) * args.conv_slot_stride_elems;
                float* rec_st = args.rec_state +
                                static_cast<std::size_t>(slot_id) * args.rec_slot_stride_elems;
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
                    .out = detail::as_bf16(gdn_raw_out.data) +
                           static_cast<std::size_t>(tok_off) * val_dim,
                    .tokens = tok_cnt,
                    .sms = f.sms,
                    .workspace = gdn_ws.data,
                    .workspace_bytes = gdn_ws.bytes,
                };
                kernels::gdn::prefill_conv(args.shape, pa, c.stream);
                const std::size_t conv_b = args.conv_elems * sizeof(float);
                float* conv_other =
                    args.conv_state[static_cast<std::size_t>(bank ^ 1)] +
                    static_cast<std::size_t>(slot_id) * args.conv_slot_stride_elems;
                CUDA_CHECK(cudaMemcpyAsync(conv_other, conv_st, conv_b, cudaMemcpyDeviceToDevice,
                                           c.stream));
            };
            if (args.pf_slices.empty()) {
                run_slice(0, 0, tokens);
            } else {
                for (const PrefillSlotSlice& sl : args.pf_slices) {
                    if (sl.tokens > 0) run_slice(sl.slot_id, sl.offset, sl.tokens);
                }
            }
            kernels::gdn::rms_norm_gated_sigmoid_strided(
                detail::as_bf16(gdn_raw_out.data), z_ptr, z_stride, gw.norm_w, tokens, v_heads,
                head_dim, args.rms_norm_eps, detail::as_bf16(gated_out.data), c.stream,
                kernels::gdn::GateAct::silu);
        }
    } else if (args.slots_dev != nullptr) {
        if (!c.is_measuring()) {
            kernels::gdn::DeferredConvBufs banks = fill_banks();
            banks.prev_slot_offsets = args.prev_slot_offsets;
            banks.prev_slot_accepted = args.prev_slot_accepted;
            banks.prev_slot_commits = args.prev_slot_commits;
            out_q8_ready = kernels::gdn::conv1d_recurrent_deferred_norm_gated_slots(
                args.shape, qkv_ptr, qkv_stride, gw.conv_w, args.conv_slot_stride_elems, a_ptr,
                b_ptr, gw.a_log, gw.dt_bias, gw.a_is_neg_exp, args.rec_state,
                args.rec_slot_stride_elems, z_ptr, z_stride, gw.norm_w,
                detail::as_bf16(gated_out.data), out_q8.qs, out_q8.ds, args.head_counters_dev,
                args.slots_dev, args.bucket_slots, tokens, banks, c.stream, ba_stride,
                args.slot_trees_dev);
        }
    } else if (args.mode == GdnMode::solo_deferred) {
        if (!c.is_measuring()) {
            kernels::gdn::DeferredConvBufs banks = fill_banks();
            banks.prev_tree_commit = args.prev_tree_commit;
            out_q8_ready = kernels::gdn::conv1d_recurrent_deferred_norm_gated_q8(
                args.shape, qkv_ptr, qkv_stride, gw.conv_w, a_ptr, b_ptr, gw.a_log, gw.dt_bias,
                gw.a_is_neg_exp, args.rec_state, z_ptr, z_stride, gw.norm_w,
                detail::as_bf16(gated_out.data), out_q8.qs, out_q8.ds, args.head_counters_dev,
                tokens, args.solo_tree_spec, banks, c.stream, ba_stride);
        }
    } else {
        auto qkv_conv = c.alloc<Bf16>(tokens, qkv_dim);
        if (!c.is_measuring()) {
            const int bank = args.cur_bank_host & 1;
            const auto bu = static_cast<std::size_t>(bank);
            float* conv_st = args.conv_state[bu];
            float* rec_st = args.rec_state;
            bool ran_fused_conv = false;
            if (tokens == 1 && !has_qkvz && !has_ba && out_q8.qs != nullptr &&
                out_q8.ds != nullptr) {
                ran_fused_conv = kernels::gdn::recurrent_step_conv_norm_gated_q8(
                    args.shape, qkv_ptr, gw.conv_w, conv_st, a_ptr, b_ptr, gw.a_log, gw.dt_bias,
                    gw.a_is_neg_exp, rec_st, rec_st, z_ptr, gw.norm_w,
                    detail::as_bf16(gated_out.data), out_q8.qs, out_q8.ds, args.head_counters_dev,
                    c.stream);
                out_q8_ready = ran_fused_conv;
            }
            if (!ran_fused_conv) {
                kernels::gdn::conv1d_silu_strided(qkv_ptr, qkv_stride, gw.conv_w, conv_st, conv_st,
                                                  detail::as_bf16(qkv_conv.data), tokens, qkv_dim,
                                                  conv_k, c.stream);
                const int key_dim = k_heads * head_dim;
                out_q8_ready = kernels::gdn::recurrent_step_fused_norm_gated_q8(
                    args.shape, detail::as_bf16(qkv_conv.data),
                    detail::as_bf16(qkv_conv.data) + key_dim,
                    detail::as_bf16(qkv_conv.data) + 2 * key_dim, qkv_dim, qkv_dim, qkv_dim, a_ptr,
                    b_ptr, gw.a_log, gw.dt_bias, gw.a_is_neg_exp, rec_st, rec_st, z_ptr, z_stride,
                    gw.norm_w, detail::as_bf16(gated_out.data), out_q8.qs, out_q8.ds,
                    args.head_counters_dev, tokens, c.stream, nullptr, -1, -1, ba_stride);
            }
            const std::size_t conv_b = args.conv_elems * sizeof(float);
            CUDA_CHECK(cudaMemcpyAsync(args.conv_state[static_cast<std::size_t>(bank ^ 1)], conv_st,
                                       conv_b, cudaMemcpyDeviceToDevice, c.stream));
        }
    }

    run_dense_proj(c, gated_out, gw.out, o_out, f, p, out_q8_ready, 0, prefer_a16_decode);

    if (args.post_norm_w != nullptr && args.post_norm_out.has_data()) {
        if (!c.is_measuring()) {
            const auto post_q8 = q8_scratch_if(c, args.want_post_q8);
            const bool ready = kernels::norm::hc_post_combine(
                detail::as_bf16(args.h.data), nullptr, detail::as_bf16(o_out.data), nullptr,
                nullptr, nullptr, args.post_norm_w, detail::as_bf16(args.post_norm_out.data),
                tokens, hidden, 1, args.rms_norm_eps, c.stream, post_q8.qs, post_q8.ds, nullptr);
            if (args.post_q8_ready_out != nullptr) *args.post_q8_ready_out = ready;
        }
    }
}

}  // namespace seppia::nn
