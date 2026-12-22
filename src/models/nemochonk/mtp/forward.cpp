#include "models/nemochonk/mtp.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "kernels/head/topk_lm_head.h"
#include "models/common/hybrid.h"
#include "models/common/weight_layout.h"
#include "models/nemochonk/kernels.h"
#include "seppia/vram.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace seppia::models::nemochonk {

MtpDrafter::HostStepSlot& MtpDrafter::next_host_stage() noexcept {
    HostStepSlot& slot = host_stage_[host_stage_idx_ & (k_host_stage_slots - 1u)];
    ++host_stage_idx_;
    return slot;
}

void MtpDrafter::upload_step_tokens(std::span<const int32_t> tokens, Stream stream) {
    SEPPIA_CHECK(tokens.size() <= static_cast<std::size_t>(k_max_decode_m),
                 "nemochonk::mtp: step token count exceeds k_max_decode_m");
    HostStepSlot& slot = next_host_stage();
    std::copy(tokens.begin(), tokens.end(), slot.tok);
    CUDA_CHECK(cudaMemcpyAsync(dev_step_tok_, slot.tok, tokens.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
}

void MtpDrafter::upload_step_pos_pair(int64_t pos, Stream stream) {
    HostStepSlot& slot = next_host_stage();
    slot.pos[0] = pos;
    slot.pos[1] = pos;
    CUDA_CHECK(cudaMemcpyAsync(dev_step_pos_, slot.pos, 2u * sizeof(int64_t),
                               cudaMemcpyHostToDevice, stream));
}

void MtpDrafter::upload_prop_count(int count, Stream stream) {
    HostStepSlot& slot = next_host_stage();
    slot.prop_count = count;
    CUDA_CHECK(cudaMemcpyAsync(dev_prop_count_, &slot.prop_count, sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
}

void MtpDrafter::set_active_steps(int steps) noexcept {
    active_steps_ = std::clamp(steps, 0, max_steps_);
}

void MtpDrafter::sync_last_hidden(const uint16_t* h_dev, int token_pos, int32_t token_id,
                                  Stream stream) {
    last_propose_kv_pos_ = -1;
    if (token_pos >= 0) {
        if (static_cast<int>(ctx_tokens_.size()) <= token_pos) {
            ctx_tokens_.resize(static_cast<std::size_t>(token_pos + 1), 0);
        }
        ctx_tokens_[static_cast<std::size_t>(token_pos)] = token_id;
        kv_pos_ = token_pos;
    }
    if (h_dev == nullptr) {
        has_last_h_ = false;
        if (slot_pool_.initialized()) slot_pool_.slot(0).pending_h_pos = -1;
        return;
    }
    const std::size_t row_bytes = static_cast<std::size_t>(rt_.config().hidden) * sizeof(uint16_t);
    CUDA_CHECK(cudaMemcpyAsync(dev_last_h_, h_dev, row_bytes, cudaMemcpyDeviceToDevice, stream));
    has_last_h_ = true;
    if (slot_pool_.initialized()) {
        slot_pool_.slot(0).pending_h_pos = token_pos >= 0 ? token_pos : kv_pos_;
    }
}


draft::Proposal MtpDrafter::proposal_buffers() const noexcept {
    draft::Proposal p{};
    p.tokens_dev = dev_prop_tokens_;
    p.count_dev = dev_prop_count_;
    p.max_tokens = active_steps_;
    p.host_count = active_steps_;
    return p;
}


void MtpDrafter::emit_single_step(nn::Ctx& c, const int32_t* tok_dev,
                                  const __nv_bfloat16* h_in_dev, int rows, int pos0,
                                  const int64_t* pos_dev, bool is_prefill, bool sparse_dsa,
                                  __nv_bfloat16* h_out_dev, float* logits_out, int32_t* argmax_out,
                                  bool use_pruned_argmax, const weights::Dense* lm_head_override,
                                  int dsa_horizon_blocks, float* max_prob_out, int32_t slot_id,
                                  int pruned_vocab_limit) {
    auto sc = c.scope();
    const ModelConfig& m = rt_.config();
    const ArchConfig& arch = rt_.arch();
    const int dim = m.hidden;
    const MtpSlotView& sv = slot_pool_.slot(slot_id);
    const int slot_max_ctx = sv.window.max_ctx > 0 ? sv.window.max_ctx : max_ctx_;
    void* const s_kv_k = sv.kv_k;
    void* const s_kv_v = sv.kv_v;
    void* const s_kv_aux = sv.kv_aux;
    auto* const s_idx_pool = static_cast<uint8_t*>(sv.extra_plane);

    const bool keys_only = (weights_->cfg.n_layers == 1 && h_out_dev == nullptr &&
                            logits_out == nullptr && argmax_out == nullptr);

    auto emb = c.alloc<__nv_bfloat16>(rows, dim);
    if (rt_.weights().embed_on_host) {
        if (!c.is_measuring()) {
            const std::size_t bytes =
                static_cast<std::size_t>(rows) * static_cast<std::size_t>(dim) * sizeof(uint16_t);
            CUDA_CHECK(cudaMemcpyAsync(emb.data, rt_.state().dev_embed_stage, bytes,
                                       cudaMemcpyDeviceToDevice, c.stream));
        }
    } else {
        nn::Embedding{rt_.weights().embed, nullptr, &rt_.paths(), m.rms_norm_eps}.forward(
            c, tok_dev, rows, emb);
    }

    const __nv_bfloat16* e_cat = emb.data;
    nn::Tensor<__nv_bfloat16> e_norm{};
    if (weights_->cfg.norm_strategy == MtpNormStrategy::megatron && weights_->enorm != nullptr) {
        e_norm = c.alloc<__nv_bfloat16>(rows, dim);
        nn::RmsNorm<__nv_bfloat16, float>{weights_->enorm, m.rms_norm_eps}.forward(c, emb, e_norm);
        e_cat = e_norm.data;
    }

    const __nv_bfloat16* h_cat = h_in_dev;
    nn::Tensor<__nv_bfloat16> h_norm{};
    if (weights_->cfg.norm_strategy == MtpNormStrategy::megatron && weights_->hnorm != nullptr) {
        h_norm = c.alloc<__nv_bfloat16>(rows, dim);
        nn::RmsNorm<__nv_bfloat16, float>{weights_->hnorm, m.rms_norm_eps}.forward(
            c, nn::Tensor<const __nv_bfloat16>{h_in_dev, rows, dim}, h_norm);
        h_cat = h_norm.data;
    }

    auto eh_cat = c.alloc<__nv_bfloat16>(rows, 2 * dim);
    if (!c.is_measuring()) {
        kernels_nc::concat_bf16_rows(e_cat, h_cat, eh_cat.data, rows, dim, c.stream);
    }

    auto x = c.alloc<__nv_bfloat16>(rows, dim);
    nn::Linear{weights_->eh_proj, nullptr, &rt_.facts(), &rt_.paths()}.forward(c, eh_cat, x);

    nn::Tensor<__nv_bfloat16> x_moe_pre{};
    const bool pre_moe_shortcut = !keys_only && weights_->cfg.is_moe && weights_->cfg.shortcut_moe &&
                                  weights_->ffn_pre_exp_norm != nullptr;
    nn::Tensor<int32_t> mtp_idx_raw{};
    nn::Tensor<int32_t> mtp_idx_remap{};
    nn::Tensor<float> mtp_wts{};
    nn::Tensor<__nv_bfloat16> mtp_x_lat{};
    nn::Tensor<float> mtp_lat_out_f32{};
    std::optional<PrefetchJoinGuard> mtp_moe_guard;
    const bool mtp_use_spill =
        (rt_.weights().spill_moe != nullptr && weights_->moe.spill_index >= 0);
    const bool fork_mtp_moe =
        !is_prefill && pre_moe_shortcut && rt_.state().shared_stream_.get() != nullptr &&
        rows <= k_spill_max_decode_rows;
    if (pre_moe_shortcut) {
        x_moe_pre = c.alloc<__nv_bfloat16>(rows, dim);
        nn::RmsNorm<__nv_bfloat16, float>{weights_->ffn_pre_exp_norm, m.rms_norm_eps}.forward(
            c, x, x_moe_pre);
        if (fork_mtp_moe) {
            const State& st = rt_.state();
            const bool enable_pdl = (rt_.paths().pdl == gpu::PdlMode::on);
            mtp_idx_raw = c.alloc<int32_t>(rows, m.top_k);
            mtp_wts = c.alloc<float>(rows, m.top_k);
            mtp_x_lat = c.alloc<__nv_bfloat16>(rows, arch.moe_latent_dim);
            mtp_lat_out_f32 = c.alloc<float>(rows, arch.moe_latent_dim);
            if (mtp_use_spill) mtp_idx_remap = c.alloc<int32_t>(rows, m.top_k);
            nn::Linear{weights_->moe.latent_down, nullptr, &rt_.facts(), &rt_.paths()}.forward(
                c, x_moe_pre, mtp_x_lat);
            if (!c.is_measuring()) {
                const kernels::dense::Workspace rws{st.router_scratch, st.router_scratch_bytes,
                                                    st.router_counters, st.router_counter_bytes};
                kernels::dense::Router rargs{
                    .x_bf16 = x_moe_pre.data,
                    .m = rows,
                    .w_bf16 = weights_->moe.router_w,
                    .bias = weights_->moe.router_bias,
                    .idx = mtp_idx_raw.data,
                    .wts = mtp_wts.data,
                    .hidden = dim,
                    .experts = m.experts,
                    .top_k = m.top_k,
                    .workspace = rws,
                    .score = m.router_score,
                    .routed_scaling_factor = m.routed_scaling_factor,
                };
                kernels::dense::router(rargs, rt_.facts(), rt_.paths(), c.stream);
                if (mtp_use_spill) {
                    rt_.weights().spill_moe->record_layer_ring(
                        weights_->moe.spill_index, rows, mtp_idx_raw.data, mtp_idx_remap.data,
                        reinterpret_cast<const uint16_t*>(mtp_x_lat.data), c.stream, enable_pdl);
                }
            }
            const kernels::moe::Shape mshape{
                .hidden = arch.moe_latent_dim,
                .inter = arch.moe_inter_size,
                .experts = m.experts,
                .top_k = m.top_k,
                .act = kernels::moe::MoeAct::squared_relu_tanh,
                .act_clamp = arch.act_clamp,
            };
            const kernels::moe::Workspace mws{st.moe_scratch, st.moe_scratch_bytes,
                                              st.moe_counters, st.moe_counter_bytes};
            nn::MoE moe{
                .experts = weights_->moe.experts,
                .router_w = nullptr,
                .router_bias = weights_->moe.router_bias,
                .facts = &rt_.facts(),
                .paths = &rt_.paths(),
                .shape = mshape,
                .blas_workspace_bytes = kernels::blas::k_default_workspace_bytes,
                .lora = nullptr,
                .router_score = m.router_score,
                .routed_scaling_factor = m.routed_scaling_factor,
                .router_bias_alt = nullptr,
            };
            const int32_t* const idx_side =
                mtp_use_spill ? mtp_idx_remap.data : mtp_idx_raw.data;
            nn::Ctx side_m = nn::Ctx::measure();
            moe.decode_chunked(side_m, mtp_x_lat, idx_side, mtp_wts.data, mtp_lat_out_f32.data,
                               mws);
            auto side_ws = c.alloc_ws(side_m.peak_bytes);
            if (!c.is_measuring()) {
                CUDA_CHECK(cudaEventRecord(st.ev_shared_start_.get(),
                                           static_cast<cudaStream_t>(c.stream)));
                CUDA_CHECK(cudaStreamWaitEvent(static_cast<cudaStream_t>(st.shared_stream_.get()),
                                               st.ev_shared_start_.get(), 0));
                nn::Ctx c_side = nn::Ctx::over(
                    side_ws.data, side_ws.bytes,
                    static_cast<cudaStream_t>(st.shared_stream_.get()));
                moe.decode_chunked(c_side, mtp_x_lat, idx_side, mtp_wts.data,
                                   mtp_lat_out_f32.data, mws);
                CUDA_CHECK(cudaEventRecord(st.ev_shared_done_.get(),
                                           static_cast<cudaStream_t>(st.shared_stream_.get())));
                mtp_moe_guard.emplace(c.stream, st.ev_shared_done_.get());
            }
        }
    }

    auto x_attn = c.alloc<__nv_bfloat16>(rows, dim);
    nn::RmsNorm<__nv_bfloat16, float>{weights_->attn_norm, m.rms_norm_eps}.forward(c, x, x_attn);

    const std::size_t n_slices = weights_->dsa.in_proj.slices.size();
    std::vector<__nv_bfloat16*> sl(n_slices, nullptr);
    weights_->dsa.in_proj.forward(c, x_attn, rt_.facts(), rt_.paths(), sl, 0);
    const __nv_bfloat16* const q = sl[0];
    const __nv_bfloat16* const k = sl[1];
    const __nv_bfloat16* const v = sl[2];

    const kernels::attn::GqaShape gshape{m.q_heads, m.kv_heads, m.head_dim};
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(m.head_dim));
    const int idx_h = weights_->cfg.dsa_heads > 0 ? weights_->cfg.dsa_heads : m.indexer_q_heads;
    const int idx_d = weights_->cfg.dsa_head_dim > 0 ? weights_->cfg.dsa_head_dim : m.indexer_head_dim;
    const int idx_budget = weights_->cfg.dsa_topk > 0 ? weights_->cfg.dsa_topk : m.indexer_budget;

    if (!c.is_measuring()) {
        kernels::attn::GqaPackKv pk{
            .format = kv_fmt_,
            .k = k,
            .v = v,
            .tokens = rows,
            .pos0 = pos0,
            .pos_dev = pos_dev,
            .k_cache = s_kv_k,
            .v_cache = s_kv_v,
            .aux_cache = s_kv_aux,
            .shape = gshape,
        };
        if (weights_->has_indexer && n_slices >= 5) {
            kernels::attn::QsaIndexAppend ap{
                .k_raw = sl[3],
                .k_norm_weight = weights_->dsa.idx_k_norm_w,
                .norm_eps = weights_->cfg.dsa_norm_eps,
                .rotary_dim = 0,
                .rope_theta = m.rope_theta,
                .head_dim = idx_d,
                .compress_ratio = 1,
                .tokens = rows,
                .pos0 = pos0,
                .pos_dev = pos_dev,
                .k_raw_tail = nullptr,
                .k_pool_fp8 = s_idx_pool,
                .save_tail = false,
                .k_norm_bias = weights_->dsa.idx_k_norm_b,
            };
            kernels::attn::gqa_pack_and_index_append(pk, ap, c.stream);
        } else {
            kernels::attn::gqa_pack_kv(pk, c.stream);
        }
    }

    if (keys_only) return;

    int32_t* selected_blocks_ptr = nullptr;
    int top_blocks = 0;
    if (weights_->has_indexer && sparse_dsa && n_slices >= 5) {
        top_blocks = idx_budget;
        const float idx_score_scale =
            1.0f / std::sqrt(static_cast<float>(idx_d) * static_cast<float>(idx_h));
        auto q_norm = c.alloc<__nv_bfloat16>(rows, dim);
        nn::LayerNorm<__nv_bfloat16, float>{weights_->dsa.idx_q_norm_w, weights_->dsa.idx_q_norm_b,
                                            weights_->cfg.dsa_norm_eps}
            .forward(c, x_attn, q_norm);
        auto q_idx = c.alloc<__nv_bfloat16>(rows, idx_h * idx_d);
        nn::Linear{weights_->dsa.idx_wq_b, nullptr, &rt_.facts(), &rt_.paths()}.forward(
            c, q_norm, q_idx);
        auto sel_blocks = c.alloc<int32_t>(rows, top_blocks);
        auto sel_counts = c.alloc<int32_t>(rows, 1);
        selected_blocks_ptr = sel_blocks.data;

        const int eff_horizon =
            (dsa_horizon_blocks > 0 && !c.is_measuring())
                ? std::min(dsa_horizon_blocks, slot_max_ctx)
                : slot_max_ctx;
        if (is_prefill) {
            const int sub = std::min(rows, k_dsa_select_subchunk);
            const std::size_t sbytes = kernels::attn::qsa_index_select_scratch_bytes(sub, eff_horizon);
            auto sel_ws = c.alloc_ws(sbytes);
            if (!c.is_measuring()) {
                const int q_idx_stride = idx_h * idx_d;
                for (int off = 0; off < rows; off += sub) {
                    const int cur = std::min(sub, rows - off);
                    kernels::attn::QsaIndexSelect sa{
                        .q_idx = q_idx.data + static_cast<std::size_t>(off) * q_idx_stride,
                        .k_pool_fp8 = s_idx_pool,
                        .m = cur,
                        .q_heads = idx_h,
                        .head_dim = idx_d,
                        .compress_ratio = 1,
                        .budget_tokens = idx_budget,
                        .pos0 = static_cast<int64_t>(pos0 + off),
                        .pos_dev = nullptr,
                        .max_blocks = eff_horizon,
                        .scratch = sel_ws.data,
                        .scratch_bytes = sel_ws.bytes,
                        .selected_blocks =
                            sel_blocks.data + static_cast<std::size_t>(off) * top_blocks,
                        .selected_counts = sel_counts.data + off,
                        .tree_mode = false,
                        .sort_output = false,
                        .q_weights_bf16 =
                            reinterpret_cast<const uint16_t*>(sl[4] + static_cast<std::size_t>(off) * idx_h),
                        .score_scale = idx_score_scale,
                    };
                    kernels::attn::qsa_index_select(sa, c.stream);
                }
            }
        } else {
            const std::size_t sbytes =
                kernels::attn::qsa_index_select_scratch_bytes(rows, eff_horizon);
            auto sel_ws = c.alloc_ws(sbytes);
            if (!c.is_measuring()) {
                kernels::attn::QsaIndexSelect sa{
                    .q_idx = q_idx.data,
                    .k_pool_fp8 = s_idx_pool,
                    .m = rows,
                    .q_heads = idx_h,
                    .head_dim = idx_d,
                    .compress_ratio = 1,
                    .budget_tokens = idx_budget,
                    .pos0 = pos0,
                    .pos_dev = pos_dev,
                    .max_blocks = eff_horizon,
                    .scratch = sel_ws.data,
                    .scratch_bytes = sel_ws.bytes,
                    .selected_blocks = sel_blocks.data,
                    .selected_counts = sel_counts.data,
                    .tree_mode = false,
                    .sort_output = false,
                    .q_weights_bf16 = reinterpret_cast<const uint16_t*>(sl[4]),
                    .score_scale = idx_score_scale,
                };
                kernels::attn::qsa_index_select(sa, c.stream);
            }
        }
    }

    auto attn_out = c.alloc<__nv_bfloat16>(rows, m.q_heads * m.head_dim);
    if (is_prefill) {
        const int kv_len = pos0 + rows;
        const std::size_t ws_b = kernels::attn::gqa_prefill_scratch_bytes(kv_fmt_, kv_len, gshape);
        auto pf_ws = c.alloc_ws(ws_b);
        if (!c.is_measuring()) {
            kernels::attn::GqaPrefill pf{
                .q = q,
                .format = kv_fmt_,
                .k_cache = s_kv_k,
                .v_cache = s_kv_v,
                .aux_cache = s_kv_aux,
                .tokens = rows,
                .pos0 = pos0,
                .kv_len = kv_len,
                .selected_blocks = selected_blocks_ptr,
                .top_blocks = top_blocks,
                .compress_ratio = 1,
                .budget_tokens = idx_budget,
                .scale = attn_scale,
                .out = attn_out.data,
                .shape = gshape,
                .scratch = pf_ws.data,
                .scratch_bytes = pf_ws.bytes,
            };
            kernels::attn::gqa_prefill(pf, c.stream);
        }
    } else {
        const std::size_t ws_b = kernels::attn::gqa_decode_scratch_bytes(rows, gshape);
        auto dec_ws = c.alloc_ws(ws_b);
        if (!c.is_measuring()) {
            kernels::attn::GqaDecode dec{
                .q = q,
                .m = rows,
                .format = kv_fmt_,
                .k_cache = s_kv_k,
                .v_cache = s_kv_v,
                .aux_cache = s_kv_aux,
                .pos0 = pos0,
                .pos_dev = pos_dev,
                .max_ctx_tokens = slot_max_ctx,
                .selected_blocks = selected_blocks_ptr,
                .top_blocks = top_blocks,
                .compress_ratio = 1,
                .budget_tokens = idx_budget,
                .scale = attn_scale,
                .scratch = dec_ws.data,
                .scratch_bytes = dec_ws.bytes,
                .out = attn_out.data,
                .shape = gshape,
                .sms = rt_.facts().sms,
            };
            (void)kernels::attn::gqa_decode(dec, c.stream);
        }
    }

    auto o_proj = c.alloc<__nv_bfloat16>(rows, dim);
    nn::Linear{weights_->dsa.wo, nullptr, &rt_.facts(), &rt_.paths()}.forward(c, attn_out, o_proj);
    nn::add_inplace(c, x, o_proj);

    auto x_ffn = c.alloc<__nv_bfloat16>(rows, dim);
    nn::RmsNorm<__nv_bfloat16, float>{weights_->ffn_norm, m.rms_norm_eps}.forward(c, x, x_ffn);

    if (weights_->cfg.is_moe) {
        auto shared_out = c.alloc<__nv_bfloat16>(rows, dim);
        auto routed_out = c.alloc<__nv_bfloat16>(rows, dim);
        nn::Tensor<const __nv_bfloat16> x_routed = pre_moe_shortcut ? x_moe_pre : x_ffn;
        rt_.run_latent_moe_exec(
            c, weights_->moe, x_ffn, x_routed, shared_out, routed_out, rows, is_prefill,
            fork_mtp_moe ? (mtp_use_spill ? mtp_idx_remap.data : mtp_idx_raw.data) : nullptr,
            fork_mtp_moe ? mtp_wts.data : nullptr, nullptr, nullptr,
            fork_mtp_moe ? mtp_idx_raw.data : nullptr,
            fork_mtp_moe ? mtp_x_lat.data : nullptr, nullptr, 0,
            fork_mtp_moe ? mtp_lat_out_f32.data : nullptr,
            mtp_moe_guard.has_value() ? &(*mtp_moe_guard) : nullptr);
        nn::add_inplace(c, x, shared_out);
        nn::add_inplace(c, x, routed_out);
    } else {
        auto ffn_out = c.alloc<__nv_bfloat16>(rows, dim);
        nn::Mlp dense_mlp{
            .fc1 = nn::Linear{weights_->dense_ffn.w1, nullptr, &rt_.facts(), &rt_.paths()},
            .up = {},
            .fc2 = nn::Linear{weights_->dense_ffn.w2, nullptr, &rt_.facts(), &rt_.paths()},
            .act = nn::Activation::squared_relu_tanh,
            .chunk_rows = 4096,
            .act_clamp = arch.act_clamp,
        };
        dense_mlp.forward(c, x_ffn, ffn_out);
        nn::add_inplace(c, x, ffn_out);
    }

    nn::Tensor<__nv_bfloat16> h_final =
        h_out_dev != nullptr ? nn::Tensor<__nv_bfloat16>{h_out_dev, rows, dim}
                             : c.alloc<__nv_bfloat16>(rows, dim);
    nn::RmsNorm<__nv_bfloat16, float>{weights_->out_norm, m.rms_norm_eps}.forward(c, x, h_final);

    if (use_pruned_argmax && argmax_out != nullptr && rt_.state().pruned_unembed.ready &&
        lm_head_override == nullptr) {
        if (!c.is_measuring()) {
            const auto h = rt_.state().pruned_unembed.handle();
            kernels::head::pruned::argmax(h_final.data, rows, h.weights, h.index, argmax_out, h.ws,
                                          c.stream, nullptr, arch.softmax_tanh_gating, max_prob_out,
                                          pruned_vocab_limit);
        }
        return;
    }

    if (logits_out != nullptr) {
        const weights::Dense& head_w =
            lm_head_override != nullptr ? *lm_head_override : rt_.weights().lm_head;
        const int head_vocab = head_w.rows;
        nn::Tensor<float> lout{logits_out, rows, head_vocab};
        nn::LmHead{head_w, &rt_.facts(), &rt_.paths()}.forward(c, h_final, lout);
        if (!c.is_measuring() && arch.softmax_tanh_gating > 0.0f) {
            kernels::head::apply_logit_softcap(lout.data, lout.numel(), 1.0f,
                                               arch.softmax_tanh_gating, c.stream);
        }
        if (argmax_out != nullptr && !c.is_measuring()) {
            if (max_prob_out != nullptr && rows == 1) {
                kernels_nc::argmax_and_max_prob_f32(lout.data, head_vocab, argmax_out, max_prob_out,
                                                    c.stream);
            } else {
                const State& st = rt_.state();
                const kernels::head::Workspace hws{st.head_scratch, st.head_scratch_bytes,
                                                   st.head_counters, st.head_counter_bytes};
                nn::Sampler{}.argmax(c, lout, argmax_out, head_vocab, hws);
            }
        }
    }
}

void MtpDrafter::observe_shortlist_tokens(std::span<const int32_t> tokens) noexcept {
    for (int32_t tok : tokens) {
        const uint64_t bit = uint64_t{1} << (shortlist_win_pos_ & 63);
        if (tok >= k_mtp_narrow_vocab) {
            shortlist_high_mask_ |= bit;
        } else {
            shortlist_high_mask_ &= ~bit;
        }
        shortlist_win_pos_ = (shortlist_win_pos_ + 1) & 63;
        if (shortlist_obs_ < 64) ++shortlist_obs_;
    }
    if (shortlist_obs_ >= 32) {
        const int high_cnt = std::popcount(shortlist_high_mask_);
        if (!shortlist_escalated_128k_ && high_cnt * 10 > shortlist_obs_) {
            shortlist_escalated_128k_ = true;
        } else if (shortlist_escalated_128k_ && high_cnt * 20 <= shortlist_obs_) {
            shortlist_escalated_128k_ = false;
        }
    }
}

draft::Proposal MtpDrafter::override_proposal(std::span<const int32_t> tokens, Stream stream) {
    last_step_prob_count_ = 0;
    last_draft_step_ms_ = 0.0;
    const int count = std::min<int>(static_cast<int>(tokens.size()), k_max_decode_m - 1);
    if (count > 0) {
        HostStepSlot& slot = next_host_stage();
        std::copy_n(tokens.data(), count, slot.tok);
        CUDA_CHECK(cudaMemcpyAsync(dev_prop_tokens_, slot.tok,
                                   static_cast<std::size_t>(count) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
    }
    upload_prop_count(count, stream);
    draft::Proposal p{};
    p.tokens_dev = dev_prop_tokens_;
    p.count_dev = dev_prop_count_;
    p.max_tokens = count;
    p.host_count = count;
    return p;
}

void MtpDrafter::emit_batch_head(nn::Ctx& c, int exec_slots, int step_idx,
                                 nn::Tensor<const __nv_bfloat16> h_final, bool stochastic,
                                 bool use_pruned_argmax, const weights::Dense* lm_head_override,
                                 int pruned_vocab_limit) const {
    const ModelConfig& m = rt_.config();
    const ArchConfig& arch = rt_.arch();
    const weights::Dense& head_w =
        lm_head_override != nullptr ? *lm_head_override : rt_.weights().lm_head;
    const int head_vocab = head_w.rows;
    const int top_k =
        stochastic ? std::min(kernels::head::k_max_sparse_topk, head_vocab) : 1;

    auto hsc = c.scope();
    auto cand_ids = c.alloc<int32_t>(exec_slots, top_k);
    auto cand_vals = stochastic ? c.alloc<float>(exec_slots, top_k) : nn::Tensor<float>{};

    auto emit_commit = [&] {
        if (c.is_measuring()) return;
        MtpBatchParams* bp = batch_staging_.device_params();
        if (stochastic) {
            hybrid_ops::mtp_sample_batch_step_tokens(
                cand_ids.data, cand_vals.data, exec_slots, top_k, bp->in.temperature, bp->in.top_k,
                bp->in.top_p, bp->in.seed, step_idx, MtpBatchStaging::k_max_steps,
                bp->out.draft_tokens, c.stream);
        } else {
            hybrid_ops::mtp_scatter_draft_step_tokens(
                cand_ids.data, exec_slots, MtpBatchStaging::k_max_steps, step_idx,
                bp->out.draft_tokens, c.stream);
        }
    };

    if (!stochastic && use_pruned_argmax && rt_.state().pruned_unembed.ready &&
        lm_head_override == nullptr && exec_slots <= kernels::head::pruned::k_max_batch_rows) {
        if (!c.is_measuring()) {
            const auto h = rt_.state().pruned_unembed.handle();
            kernels::head::pruned::argmax(h_final.data, exec_slots, h.weights, h.index,
                                          cand_ids.data, h.ws, c.stream, nullptr,
                                          arch.softmax_tanh_gating, nullptr, pruned_vocab_limit);
            emit_commit();
        }
        return;
    }

    if (kernels::dense::supports_gemv_topk(head_w, exec_slots, top_k)) {
        const int n_blocks = kernels::dense::gemv_topk_blocks(head_vocab);
        auto stage_vals = c.alloc<float>(exec_slots, n_blocks * top_k);
        auto stage_ids = c.alloc<int32_t>(exec_slots, n_blocks * top_k);
        auto out_val = (cand_vals.data == nullptr) ? c.alloc<float>(exec_slots, 1)
                                                   : nn::Tensor<float>{};
        if (!c.is_measuring()) {
            kernels::dense::gemv_topk(h_final.data, exec_slots, m.hidden, head_w, head_vocab, top_k,
                                      stage_vals.data, stage_ids.data, rt_.facts(), rt_.paths(),
                                      c.stream);
            kernels::head::topk_merge(stage_vals.data, stage_ids.data, exec_slots, n_blocks, top_k,
                                      1.0f, arch.softmax_tanh_gating, cand_ids.data,
                                      cand_vals.data ? cand_vals.data : out_val.data, c.stream,
                                      head_w.row_map);
            emit_commit();
        }
        return;
    }

    if (kernels::head::supports_q6k_lm_head_topk(head_w, exec_slots, top_k)) {
        const int n_blocks = kernels::head::q6k_topk_blocks(head_vocab);
        const int n_q8_blocks = m.hidden >> 5;
        auto q8_qs = c.alloc<int32_t>(exec_slots, n_q8_blocks * 8);
        auto q8_d = c.alloc<float>(exec_slots, n_q8_blocks);
        auto stage_vals = c.alloc<float>(exec_slots, n_blocks * top_k);
        auto stage_ids = c.alloc<int32_t>(exec_slots, n_blocks * top_k);
        auto out_val = (cand_vals.data == nullptr) ? c.alloc<float>(exec_slots, 1)
                                                   : nn::Tensor<float>{};
        if (!c.is_measuring()) {
            kernels::head::q6k_lm_head_topk(h_final.data, exec_slots, m.hidden, head_w, head_vocab,
                                            top_k, q8_qs.data, q8_d.data, stage_vals.data,
                                            stage_ids.data, c.stream);
            kernels::head::topk_merge(stage_vals.data, stage_ids.data, exec_slots, n_blocks, top_k,
                                      1.0f, arch.softmax_tanh_gating, cand_ids.data,
                                      cand_vals.data ? cand_vals.data : out_val.data, c.stream,
                                      head_w.row_map);
            emit_commit();
        }
        return;
    }

    const int stride = static_cast<int>(math::align_up(static_cast<std::size_t>(head_vocab), 4u));
    auto step_logits = c.alloc<float>(exec_slots, stride);
    nn::Tensor<float> lout{step_logits.data, exec_slots, head_vocab};
    nn::LmHead{head_w, &rt_.facts(), &rt_.paths()}.forward(c, h_final, lout);
    auto stage_vals = c.alloc<float>(exec_slots, kernels::head::k_topk_chunks * top_k);
    auto stage_ids = c.alloc<int32_t>(exec_slots, kernels::head::k_topk_chunks * top_k);
    auto out_val = (cand_vals.data == nullptr) ? c.alloc<float>(exec_slots, 1)
                                               : nn::Tensor<float>{};
    if (!c.is_measuring()) {
        kernels::head::topk_candidates(step_logits.data, exec_slots, head_vocab, stride, top_k,
                                       1.0f, arch.softmax_tanh_gating, stage_vals.data,
                                       stage_ids.data, cand_ids.data,
                                       cand_vals.data ? cand_vals.data : out_val.data, c.stream,
                                       head_w.row_map);
        emit_commit();
    }
}

void MtpDrafter::emit_batch_step(nn::Ctx& c, int rows, int bucket_slots, int step_idx,
                                 const int32_t* tok_dev, const __nv_bfloat16* host_emb_dev,
                                 const __nv_bfloat16* h_in_dev,
                                 const kernels::SlotInput* slots_dev, bool keys_only,
                                 bool sparse_dsa, int dsa_horizon_blocks,
                                 __nv_bfloat16* h_out_dev, bool stochastic, bool use_pruned_argmax,
                                 const weights::Dense* lm_head_override) const {
    auto sc = c.scope();
    const ModelConfig& m = rt_.config();
    const ArchConfig& arch = rt_.arch();
    const int dim = m.hidden;

    auto emb = c.alloc<__nv_bfloat16>(rows, dim);
    if (host_emb_dev != nullptr) {
        if (!c.is_measuring()) {
            const std::size_t bytes =
                static_cast<std::size_t>(rows) * static_cast<std::size_t>(dim) * sizeof(uint16_t);
            CUDA_CHECK(cudaMemcpyAsync(emb.data, host_emb_dev, bytes, cudaMemcpyDeviceToDevice,
                                       c.stream));
        }
    } else if (!rt_.weights().embed_on_host) {
        nn::Embedding{rt_.weights().embed, nullptr, &rt_.paths(), m.rms_norm_eps}.forward(
            c, tok_dev, rows, emb);
    }

    const __nv_bfloat16* e_cat = emb.data;
    nn::Tensor<__nv_bfloat16> e_norm{};
    if (weights_->cfg.norm_strategy == MtpNormStrategy::megatron && weights_->enorm != nullptr) {
        e_norm = c.alloc<__nv_bfloat16>(rows, dim);
        nn::RmsNorm<__nv_bfloat16, float>{weights_->enorm, m.rms_norm_eps}.forward(c, emb, e_norm);
        e_cat = e_norm.data;
    }

    const __nv_bfloat16* h_cat = h_in_dev;
    nn::Tensor<__nv_bfloat16> h_norm{};
    if (weights_->cfg.norm_strategy == MtpNormStrategy::megatron && weights_->hnorm != nullptr) {
        h_norm = c.alloc<__nv_bfloat16>(rows, dim);
        nn::RmsNorm<__nv_bfloat16, float>{weights_->hnorm, m.rms_norm_eps}.forward(
            c, nn::Tensor<const __nv_bfloat16>{h_in_dev, rows, dim}, h_norm);
        h_cat = h_norm.data;
    }

    auto eh_cat = c.alloc<__nv_bfloat16>(rows, 2 * dim);
    if (!c.is_measuring()) {
        kernels_nc::concat_bf16_rows(e_cat, h_cat, eh_cat.data, rows, dim, c.stream);
    }

    auto x = c.alloc<__nv_bfloat16>(rows, dim);
    nn::Linear{weights_->eh_proj, nullptr, &rt_.facts(), &rt_.paths()}.forward(c, eh_cat, x);

    nn::Tensor<__nv_bfloat16> x_moe_pre{};
    const bool pre_moe_shortcut = !keys_only && weights_->cfg.is_moe && weights_->cfg.shortcut_moe &&
                                  weights_->ffn_pre_exp_norm != nullptr;
    nn::Tensor<int32_t> mtp_idx_raw{};
    nn::Tensor<int32_t> mtp_idx_remap{};
    nn::Tensor<float> mtp_wts{};
    nn::Tensor<__nv_bfloat16> mtp_x_lat{};
    nn::Tensor<float> mtp_lat_out_f32{};
    std::optional<PrefetchJoinGuard> mtp_moe_guard;
    const bool mtp_use_spill =
        (rt_.weights().spill_moe != nullptr && weights_->moe.spill_index >= 0);
    const bool fork_mtp_moe =
        !is_prefill && pre_moe_shortcut && rt_.state().shared_stream_.get() != nullptr &&
        rows <= k_spill_max_decode_rows;
    if (pre_moe_shortcut) {
        x_moe_pre = c.alloc<__nv_bfloat16>(rows, dim);
        nn::RmsNorm<__nv_bfloat16, float>{weights_->ffn_pre_exp_norm, m.rms_norm_eps}.forward(
            c, x, x_moe_pre);
        if (fork_mtp_moe) {
            const State& st = rt_.state();
            const bool enable_pdl = (rt_.paths().pdl == gpu::PdlMode::on);
            mtp_idx_raw = c.alloc<int32_t>(rows, m.top_k);
            mtp_wts = c.alloc<float>(rows, m.top_k);
            mtp_x_lat = c.alloc<__nv_bfloat16>(rows, arch.moe_latent_dim);
            mtp_lat_out_f32 = c.alloc<float>(rows, arch.moe_latent_dim);
            if (mtp_use_spill) mtp_idx_remap = c.alloc<int32_t>(rows, m.top_k);
            nn::Linear{weights_->moe.latent_down, nullptr, &rt_.facts(), &rt_.paths()}.forward(
                c, x_moe_pre, mtp_x_lat);
            if (!c.is_measuring()) {
                const kernels::dense::Workspace rws{st.router_scratch, st.router_scratch_bytes,
                                                    st.router_counters, st.router_counter_bytes};
                kernels::dense::Router rargs{
                    .x_bf16 = x_moe_pre.data,
                    .m = rows,
                    .w_bf16 = weights_->moe.router_w,
                    .bias = weights_->moe.router_bias,
                    .idx = mtp_idx_raw.data,
                    .wts = mtp_wts.data,
                    .hidden = dim,
                    .experts = m.experts,
                    .top_k = m.top_k,
                    .workspace = rws,
                    .score = m.router_score,
                    .routed_scaling_factor = m.routed_scaling_factor,
                };
                kernels::dense::router(rargs, rt_.facts(), rt_.paths(), c.stream);
                if (mtp_use_spill) {
                    rt_.weights().spill_moe->record_layer_ring(
                        weights_->moe.spill_index, rows, mtp_idx_raw.data, mtp_idx_remap.data,
                        reinterpret_cast<const uint16_t*>(mtp_x_lat.data), c.stream, enable_pdl);
                }
            }
            const kernels::moe::Shape mshape{
                .hidden = arch.moe_latent_dim,
                .inter = arch.moe_inter_size,
                .experts = m.experts,
                .top_k = m.top_k,
                .act = kernels::moe::MoeAct::squared_relu_tanh,
                .act_clamp = arch.act_clamp,
            };
            const kernels::moe::Workspace mws{st.moe_scratch, st.moe_scratch_bytes,
                                              st.moe_counters, st.moe_counter_bytes};
            nn::MoE moe{
                .experts = weights_->moe.experts,
                .router_w = nullptr,
                .router_bias = weights_->moe.router_bias,
                .facts = &rt_.facts(),
                .paths = &rt_.paths(),
                .shape = mshape,
                .blas_workspace_bytes = kernels::blas::k_default_workspace_bytes,
                .lora = nullptr,
                .router_score = m.router_score,
                .routed_scaling_factor = m.routed_scaling_factor,
                .router_bias_alt = nullptr,
            };
            const int32_t* const idx_side =
                mtp_use_spill ? mtp_idx_remap.data : mtp_idx_raw.data;
            nn::Ctx side_m = nn::Ctx::measure();
            moe.decode_chunked(side_m, mtp_x_lat, idx_side, mtp_wts.data, mtp_lat_out_f32.data,
                               mws);
            auto side_ws = c.alloc_ws(side_m.peak_bytes);
            if (!c.is_measuring()) {
                CUDA_CHECK(cudaEventRecord(st.ev_shared_start_.get(),
                                           static_cast<cudaStream_t>(c.stream)));
                CUDA_CHECK(cudaStreamWaitEvent(static_cast<cudaStream_t>(st.shared_stream_.get()),
                                               st.ev_shared_start_.get(), 0));
                nn::Ctx c_side = nn::Ctx::over(
                    side_ws.data, side_ws.bytes,
                    static_cast<cudaStream_t>(st.shared_stream_.get()));
                moe.decode_chunked(c_side, mtp_x_lat, idx_side, mtp_wts.data,
                                   mtp_lat_out_f32.data, mws);
                CUDA_CHECK(cudaEventRecord(st.ev_shared_done_.get(),
                                           static_cast<cudaStream_t>(st.shared_stream_.get())));
                mtp_moe_guard.emplace(c.stream, st.ev_shared_done_.get());
            }
        }
    }

    auto x_attn = c.alloc<__nv_bfloat16>(rows, dim);
    nn::RmsNorm<__nv_bfloat16, float>{weights_->attn_norm, m.rms_norm_eps}.forward(c, x, x_attn);

    const std::size_t n_slices = weights_->dsa.in_proj.slices.size();
    std::vector<__nv_bfloat16*> sl(n_slices, nullptr);
    weights_->dsa.in_proj.forward(c, x_attn, rt_.facts(), rt_.paths(), sl, 0);
    const __nv_bfloat16* const q = sl[0];
    const __nv_bfloat16* const k = sl[1];
    const __nv_bfloat16* const v = sl[2];

    const kernels::attn::GqaShape gshape{m.q_heads, m.kv_heads, m.head_dim};
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(m.head_dim));
    const int idx_h = weights_->cfg.dsa_heads > 0 ? weights_->cfg.dsa_heads : m.indexer_q_heads;
    const int idx_d = weights_->cfg.dsa_head_dim > 0 ? weights_->cfg.dsa_head_dim : m.indexer_head_dim;
    const int idx_budget = weights_->cfg.dsa_topk > 0 ? weights_->cfg.dsa_topk : m.indexer_budget;

    if (!c.is_measuring()) {
        kernels::attn::GqaPackKvSlots pk{
            .format = kv_fmt_,
            .k = k,
            .v = v,
            .slots_dev = slots_dev,
            .bucket_slots = bucket_slots,
            .max_rows = rows,
            .block_tables = slot_pool_.block_tables_dev(),
            .max_pages_per_slot = slot_pool_.max_pages_per_slot(),
            .k_cache = slot_pool_.kv_k_slab(),
            .v_cache = slot_pool_.kv_v_slab(),
            .aux_cache = slot_pool_.kv_aux_slab(),
            .k_page_stride_bytes = slot_pool_.k_page_stride_bytes(),
            .v_page_stride_bytes = slot_pool_.v_page_stride_bytes(),
            .aux_page_stride_bytes = slot_pool_.aux_page_stride_bytes(),
            .shape = gshape,
        };
        kernels::attn::gqa_pack_kv_slots(pk, c.stream);

        if (weights_->has_indexer && n_slices >= 5 && idx_d == kernels::attn::k_qsa_head_dim) {
            kernels::attn::QsaIndexAppendSlots ap{};
            ap.layers = 1;
            ap.k_raw[0] = sl[3];
            ap.k_norm_weight[0] = weights_->dsa.idx_k_norm_w;
            ap.k_norm_bias[0] = weights_->dsa.idx_k_norm_b;
            ap.k_raw_tail_base[0] = nullptr;
            ap.k_pool_fp8[0] = static_cast<uint8_t*>(slot_pool_.extra_plane_slab());
            ap.block_tables = slot_pool_.block_tables_dev();
            ap.max_pages_per_slot = slot_pool_.max_pages_per_slot();
            ap.slots_dev = slots_dev;
            ap.slot_accepted_dev = nullptr;
            ap.slot_commits_dev = nullptr;
            ap.bucket_slots = bucket_slots;
            ap.norm_eps = weights_->cfg.dsa_norm_eps;
            ap.rotary_dim = 0;
            ap.rope_theta = m.rope_theta;
            ap.head_dim = idx_d;
            ap.compress_ratio = 1;
            kernels::attn::qsa_index_append_slots(ap, c.stream);
        }
    }

    if (keys_only) return;

    int32_t* selected_blocks_ptr = nullptr;
    int top_blocks = 0;
    if (weights_->has_indexer && sparse_dsa && n_slices >= 5 &&
        idx_d == kernels::attn::k_qsa_head_dim) {
        top_blocks = idx_budget;
        const float idx_score_scale =
            1.0f / std::sqrt(static_cast<float>(idx_d) * static_cast<float>(idx_h));
        auto q_norm = c.alloc<__nv_bfloat16>(rows, dim);
        nn::LayerNorm<__nv_bfloat16, float>{weights_->dsa.idx_q_norm_w, weights_->dsa.idx_q_norm_b,
                                            weights_->cfg.dsa_norm_eps}
            .forward(c, x_attn, q_norm);
        auto q_idx = c.alloc<__nv_bfloat16>(rows, idx_h * idx_d);
        nn::Linear{weights_->dsa.idx_wq_b, nullptr, &rt_.facts(), &rt_.paths()}.forward(
            c, q_norm, q_idx);
        auto sel_blocks = c.alloc<int32_t>(rows, top_blocks);
        auto sel_counts = c.alloc<int32_t>(rows, 1);
        selected_blocks_ptr = sel_blocks.data;

        const int eff_horizon =
            (dsa_horizon_blocks > 0 && !c.is_measuring())
                ? std::min(dsa_horizon_blocks, max_ctx_)
                : max_ctx_;
        const std::size_t sbytes =
            kernels::attn::qsa_index_select_slots_scratch_bytes(rows, eff_horizon);
        auto sel_ws = c.alloc_ws(sbytes);
        if (!c.is_measuring()) {
            kernels::attn::QsaIndexSelectSlots sa{
                .q_idx = q_idx.data,
                .k_pool_fp8 = static_cast<const uint8_t*>(slot_pool_.extra_plane_slab()),
                .block_tables = slot_pool_.block_tables_dev(),
                .max_pages_per_slot = slot_pool_.max_pages_per_slot(),
                .slots_dev = slots_dev,
                .bucket_slots = bucket_slots,
                .max_rows = rows,
                .q_heads = idx_h,
                .head_dim = idx_d,
                .compress_ratio = 1,
                .budget_tokens = idx_budget,
                .max_blocks = eff_horizon,
                .read_only_verify = false,
                .scratch = sel_ws.data,
                .scratch_bytes = sel_ws.bytes,
                .selected_blocks = sel_blocks.data,
                .selected_counts = sel_counts.data,
                .sort_output = false,
                .q_weights_bf16 = reinterpret_cast<const uint16_t*>(sl[4]),
                .score_scale = idx_score_scale,
            };
            kernels::attn::qsa_index_select_slots(sa, c.stream);
        }
    }

    auto attn_out = c.alloc<__nv_bfloat16>(rows, m.q_heads * m.head_dim);
    const std::size_t ws_b = kernels::attn::gqa_decode_paged_scratch_bytes(rows, gshape);
    auto dec_ws = c.alloc_ws(ws_b);
    if (!c.is_measuring()) {
        kernels::attn::GqaDecodePaged dec{
            .q = q,
            .format = kv_fmt_,
            .k_cache = slot_pool_.kv_k_slab(),
            .v_cache = slot_pool_.kv_v_slab(),
            .aux_cache = slot_pool_.kv_aux_slab(),
            .k_page_stride_bytes = slot_pool_.k_page_stride_bytes(),
            .v_page_stride_bytes = slot_pool_.v_page_stride_bytes(),
            .aux_page_stride_bytes = slot_pool_.aux_page_stride_bytes(),
            .block_tables = slot_pool_.block_tables_dev(),
            .max_pages_per_slot = slot_pool_.max_pages_per_slot(),
            .slots_dev = slots_dev,
            .bucket_slots = bucket_slots,
            .max_rows = rows,
            .selected_blocks = selected_blocks_ptr,
            .top_blocks = top_blocks,
            .compress_ratio = 1,
            .budget_tokens = idx_budget,
            .read_only_verify = false,
            .scale = attn_scale,
            .scratch = dec_ws.data,
            .scratch_bytes = dec_ws.bytes,
            .out = attn_out.data,
            .shape = gshape,
            .sms = rt_.facts().sms,
        };
        (void)kernels::attn::gqa_decode_paged(dec, c.stream);
    }

    auto o_proj = c.alloc<__nv_bfloat16>(rows, dim);
    nn::Linear{weights_->dsa.wo, nullptr, &rt_.facts(), &rt_.paths()}.forward(c, attn_out, o_proj);
    nn::add_inplace(c, x, o_proj);

    auto x_ffn = c.alloc<__nv_bfloat16>(rows, dim);
    nn::RmsNorm<__nv_bfloat16, float>{weights_->ffn_norm, m.rms_norm_eps}.forward(c, x, x_ffn);

    if (weights_->cfg.is_moe) {
        auto shared_out = c.alloc<__nv_bfloat16>(rows, dim);
        auto routed_out = c.alloc<__nv_bfloat16>(rows, dim);
        nn::Tensor<const __nv_bfloat16> x_routed = pre_moe_shortcut ? x_moe_pre : x_ffn;
        rt_.run_latent_moe_exec(c, weights_->moe, x_ffn, x_routed, shared_out, routed_out, rows,
                                false);
        nn::add_inplace(c, x, shared_out);
        nn::add_inplace(c, x, routed_out);
    } else {
        auto ffn_out = c.alloc<__nv_bfloat16>(rows, dim);
        nn::Mlp dense_mlp{
            .fc1 = nn::Linear{weights_->dense_ffn.w1, nullptr, &rt_.facts(), &rt_.paths()},
            .up = {},
            .fc2 = nn::Linear{weights_->dense_ffn.w2, nullptr, &rt_.facts(), &rt_.paths()},
            .act = nn::Activation::squared_relu_tanh,
            .chunk_rows = 4096,
            .act_clamp = arch.act_clamp,
        };
        dense_mlp.forward(c, x_ffn, ffn_out);
        nn::add_inplace(c, x, ffn_out);
    }

    nn::Tensor<__nv_bfloat16> h_final =
        h_out_dev != nullptr ? nn::Tensor<__nv_bfloat16>{h_out_dev, rows, dim}
                             : c.alloc<__nv_bfloat16>(rows, dim);
    nn::RmsNorm<__nv_bfloat16, float>{weights_->out_norm, m.rms_norm_eps}.forward(c, x, h_final);
    const int batch_vocab_limit =
        (use_pruned_argmax && !stochastic && lm_head_override == nullptr)
            ? ((step_idx == 0)
                   ? std::min(196608, m.vocab_size)
                   : std::min(shortlist_escalated_128k_ ? k_mtp_wide_vocab : k_mtp_narrow_vocab,
                              m.vocab_size))
            : 0;
    emit_batch_head(c, rows, step_idx, h_final, stochastic, use_pruned_argmax, lm_head_override,
                    batch_vocab_limit);
}

void MtpDrafter::emit_batch_propose(nn::Ctx& c, int exec_slots, int steps, bool sparse_dsa,
                                    int dsa_horizon_blocks, bool stochastic, bool use_pruned_d0,
                                    bool use_pruned_d1, const weights::Dense* head_d0,
                                    const weights::Dense* head_d1) const {
    const int dim = rt_.config().hidden;
    auto sc = c.scope();
    auto first_h = c.alloc<__nv_bfloat16>(exec_slots, dim);
    MtpBatchParams* bp = batch_staging_.device_params();
    if (!c.is_measuring()) {
        batch_staging_.gather_slot_hidden(slot_pool_, exec_slots, dim, first_h.data, c.stream);
    }
    for (int d = 0; d < steps; ++d) {
        const int32_t* tok_ptr =
            c.is_measuring() ? nullptr : batch_staging_.prepare_step_tokens(exec_slots, d, c.stream);
        const __nv_bfloat16* h_in = (d == 0) ? first_h.data : dev_step_h_[d & 1];
        __nv_bfloat16* h_out = dev_step_h_[(d + 1) & 1];
        const bool step_pruned = (d == 0) ? use_pruned_d0 : use_pruned_d1;
        const weights::Dense* step_head = (d == 0) ? head_d0 : head_d1;
        emit_batch_step(c, exec_slots, exec_slots, d, tok_ptr, nullptr, h_in, bp->in.step_slots[d],
                        false, sparse_dsa, dsa_horizon_blocks, h_out, stochastic, step_pruned,
                        step_head);
    }
}

void MtpDrafter::feed_pairs_slot(int32_t slot_id, const int32_t* tok_dev,
                                 const __nv_bfloat16* h_dev, int count, int start_kv_pos,
                                 bool is_prefill, Stream stream) {
    if (count <= 0 || !slot_pool_.initialized() || slot_id < 0 ||
        slot_id >= slot_pool_.slot_count()) {
        return;
    }
    const int slot_max_ctx = slot_pool_.slot(slot_id).window.max_ctx;
    if (start_kv_pos < 0 || start_kv_pos + count > slot_max_ctx) return;
    if (slot_id == 0) {
        const bool use_graph = !is_prefill && count <= k_max_decode_m && rt_.graphs_enabled() &&
                               !rt_.weights().embed_on_host && tok_dev == dev_step_tok_ &&
                               (h_dev == dev_last_h_ || h_dev == rt_.state().dev_y_final);
        if (use_graph) {
            upload_step_pos_pair(static_cast<int64_t>(start_kv_pos), stream);
            StepGraphKey key{};
            key.bucket_rows = static_cast<uint8_t>(count);
            key.bucket_slots = 1;
            key.head_kind = StepHeadKind::none;
            key.step_kind = StepKind::mtp_propose;
            key.mtp_steps = (h_dev == dev_last_h_) ? uint8_t{1} : uint8_t{0};
            rt_.run_or_replay_step(key, [&](nn::Ctx& c) {
                emit_single_step(c, tok_dev, h_dev, count, start_kv_pos, dev_step_pos_, false,
                                 false, nullptr, nullptr, nullptr, false, nullptr, 0, nullptr, 0);
            });
            kv_pos_ = start_kv_pos + count;
            return;
        }
    }
    State& st = rt_.state_mut();
    void* scratch = is_prefill && st.prefill_scratch.data() != nullptr ? st.prefill_scratch.data()
                                                                       : st.decode_scratch.data();
    const std::size_t cap = is_prefill && st.prefill_scratch.data() != nullptr
                                ? st.prefill_scratch.capacity_bytes()
                                : st.decode_scratch.capacity_bytes();
    nn::Ctx c = nn::Ctx::over(scratch, cap, stream);
    const bool sparse =
        weights_->has_indexer && (start_kv_pos + count > rt_.config().indexer_budget);
    emit_single_step(c, tok_dev, h_dev, count, start_kv_pos, nullptr, is_prefill, sparse, nullptr,
                     nullptr, nullptr, false, nullptr, 0, nullptr, slot_id);
    if (slot_id == 0) kv_pos_ = start_kv_pos + count;
}

void MtpDrafter::feed_pairs(const int32_t* tok_dev, const __nv_bfloat16* h_dev, int count,
                            int start_kv_pos, bool is_prefill, Stream stream) {
    feed_pairs_slot(0, tok_dev, h_dev, count, start_kv_pos, is_prefill, stream);
}

void MtpDrafter::note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                             int start_token_pos, Stream stream) {
    last_propose_kv_pos_ = -1;
    const int n = static_cast<int>(tokens.size());
    if (n <= 0) return;
    observe_shortlist_tokens(tokens);

    if (static_cast<int>(ctx_tokens_.size()) < start_token_pos + n) {
        ctx_tokens_.resize(static_cast<std::size_t>(start_token_pos + n), 0);
    }
    std::copy(tokens.begin(), tokens.end(),
              ctx_tokens_.begin() + static_cast<std::ptrdiff_t>(start_token_pos));

    if (taps_bf16_dev == nullptr) return;

    const ModelConfig& m = rt_.config();
    const auto* h_ptr = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev);
    const std::size_t row_bytes = static_cast<std::size_t>(m.hidden) * sizeof(uint16_t);

    if (start_token_pos > 0 && has_last_h_) {
        const int32_t t0 = tokens[0];
        upload_step_tokens(std::span<const int32_t>(&t0, 1), stream);
        if (rt_.weights().embed_on_host) {
            nn::Ctx ec = nn::Ctx::over(rt_.state().decode_scratch.data(),
                                       rt_.state().decode_scratch.capacity_bytes(), stream);
            nn::Embedding{rt_.weights().embed, nullptr, &rt_.paths(), m.rms_norm_eps}.forward_host(
                ec, std::span<const int32_t>(&t0, 1),
                nn::Tensor<__nv_bfloat16>{rt_.state().dev_embed_stage, 1, m.hidden});
        }
        feed_pairs(dev_step_tok_, dev_last_h_, 1, start_token_pos - 1, false, stream);
    }

    if (n > 1) {
        const int pairs = n - 1;
        ensure_prompt_tok_cap(pairs);
        CUDA_CHECK(cudaMemcpyAsync(dev_prompt_toks_, tokens.data() + 1,
                                   static_cast<std::size_t>(pairs) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        if (rt_.weights().embed_on_host) {
            const int chunk_cap = std::min(pairs, k_max_step_rows);
            for (int off = 0; off < pairs; off += chunk_cap) {
                const int cur = std::min(chunk_cap, pairs - off);
                nn::Ctx ec = nn::Ctx::over(rt_.state().decode_scratch.data(),
                                           rt_.state().decode_scratch.capacity_bytes(), stream);
                nn::Embedding{rt_.weights().embed, nullptr, &rt_.paths(), m.rms_norm_eps}
                    .forward_host(
                        ec,
                        tokens.subspan(static_cast<std::size_t>(1 + off),
                                       static_cast<std::size_t>(cur)),
                        nn::Tensor<__nv_bfloat16>{rt_.state().dev_embed_stage, cur, m.hidden});
                feed_pairs(dev_prompt_toks_ + off,
                           h_ptr + static_cast<std::size_t>(off) * static_cast<std::size_t>(m.hidden),
                           cur, start_token_pos + off, cur > k_max_decode_m, stream);
            }
        } else {
            feed_pairs(dev_prompt_toks_, h_ptr, pairs, start_token_pos,
                       pairs > k_max_decode_m, stream);
        }
    }

    CUDA_CHECK(cudaMemcpyAsync(
        dev_last_h_,
        h_ptr + static_cast<std::size_t>(n - 1) * static_cast<std::size_t>(m.hidden), row_bytes,
        cudaMemcpyDeviceToDevice, stream));
    has_last_h_ = true;
    if (slot_pool_.initialized()) {
        slot_pool_.slot(0).pending_h_pos = start_token_pos + n - 1;
    }
}

int MtpDrafter::run_propose_chain(int32_t anchor_token, int base_kv_pos, int steps,
                                  float temperature, uint64_t seed, Stream stream) {
    last_step_prob_count_ = 0;
    last_draft_step_ms_ = 0.0;
    if (steps <= 0 || base_kv_pos < 0 || !has_last_h_ || base_kv_pos + steps > max_ctx_) {
        last_propose_kv_pos_ = -1;
        upload_prop_count(0, stream);
        return 0;
    }

    const ModelConfig& m = rt_.config();
    upload_step_tokens(std::span<const int32_t>(&anchor_token, 1), stream);

    const bool sparse = weights_->has_indexer && (base_kv_pos + steps > m.indexer_budget);
    const uint8_t h_bucket = sparse ? pick_dsa_horizon_bucket(base_kv_pos + steps, max_ctx_) : 0;
    const int dsa_horizon = sparse ? dsa_horizon_from_bucket(h_bucket, max_ctx_) : 0;
    const bool greedy = (temperature <= 0.0f);
    const bool has_pruned = rt_.state().pruned_unembed.ready;
    const bool explicit_min_conf =
        (steps > 1 && min_confidence_explicit_ && min_confidence_ > 0.0f && greedy);
    const bool calibrated_chain =
        (steps > 1 && policy_ != nullptr && greedy && has_pruned && !explicit_min_conf);

    if (explicit_min_conf || calibrated_chain) {
        const weights::Dense* head_d0_fallback = nullptr;
        const weights::Dense* head_d1_fallback = nullptr;
        if (!has_pruned) {
            head_d0_fallback = &ensure_draft_lm_head(stream);
            head_d1_fallback = (draft_lm_head_64k_.data != nullptr && !shortlist_escalated_128k_)
                                   ? &draft_lm_head_64k_
                                   : head_d0_fallback;
        }
        int actual_steps = 0;
        int timed_steps = 0;
        double spent_draft_ms = 0.0;
        double exp_tokens = 1.0;
        double run_prob = 1.0;
        float cum_p = 1.0f;
        int32_t cur_tok = anchor_token;
        const bool use_step_graph = rt_.graphs_enabled() && !rt_.weights().embed_on_host;
        for (int d = 0; d < steps; ++d) {
            const weights::Dense* step_head =
                has_pruned ? nullptr : ((d == 0) ? head_d0_fallback : head_d1_fallback);
            const bool is_q4_head =
                (step_head != nullptr && step_head->format == weights::DenseFormat::q4_0);
            const int step_vocab_limit =
                has_pruned
                    ? ((d == 0) ? std::min(196608, m.vocab_size)
                                : std::min(shortlist_escalated_128k_ ? k_mtp_wide_vocab
                                                                     : k_mtp_narrow_vocab,
                                           m.vocab_size))
                    : 0;
            uint16_t shortlist_flag = 0;
            if (has_pruned && d > 0) {
                shortlist_flag = shortlist_escalated_128k_
                                     ? static_cast<uint16_t>(k_step_mtp_shortlist_128k)
                                     : static_cast<uint16_t>(k_step_mtp_shortlist_narrow);
            } else if (step_head != nullptr && step_head->rows < m.vocab_size) {
                shortlist_flag = (step_head->rows <= k_mtp_narrow_vocab)
                                     ? static_cast<uint16_t>(k_step_mtp_shortlist_narrow)
                                     : static_cast<uint16_t>(k_step_mtp_shortlist_128k);
            }
            if (rt_.weights().embed_on_host) {
                nn::Ctx ec = nn::Ctx::over(rt_.state().decode_scratch.data(),
                                           rt_.state().decode_scratch.capacity_bytes(), stream);
                nn::Embedding{rt_.weights().embed, nullptr, &rt_.paths(), m.rms_norm_eps}
                    .forward_host(ec, std::span<const int32_t>(&cur_tok, 1),
                                  nn::Tensor<__nv_bfloat16>{rt_.state().dev_embed_stage, 1,
                                                            m.hidden});
            }
            if (d > 0) {
                upload_step_tokens(std::span<const int32_t>(&cur_tok, 1), stream);
            }
            upload_step_pos_pair(static_cast<int64_t>(base_kv_pos + d), stream);

            const uint64_t cap_before = rt_.step_graph_captures();
            const auto step_t0 = std::chrono::steady_clock::now();
            const __nv_bfloat16* h_in = (d == 0) ? dev_last_h_ : dev_step_h_[d & 1];
            __nv_bfloat16* h_out = dev_step_h_[(d + 1) & 1];
            auto emit_step = [&](nn::Ctx& c) {
                emit_single_step(c, dev_step_tok_, h_in, 1, base_kv_pos + d, dev_step_pos_, false,
                                 sparse, h_out, has_pruned ? nullptr : dev_logits_,
                                 dev_step_tok_out_, has_pruned, step_head, dsa_horizon,
                                 dev_step_prob_, 0, step_vocab_limit);
            };
            if (use_step_graph) {
                StepGraphKey key{};
                key.bucket_rows = 1;
                key.bucket_slots = 1;
                key.head_kind =
                    has_pruned ? StepHeadKind::pruned_argmax : StepHeadKind::dense_logits;
                key.step_kind = StepKind::mtp_propose;
                key.flags = (sparse ? static_cast<uint16_t>(k_step_mtp_sparse) : uint16_t{0}) |
                            (is_q4_head ? static_cast<uint16_t>(k_step_mtp_q4_head) : uint16_t{0}) |
                            static_cast<uint16_t>(k_step_mtp_early_stop) | shortlist_flag;
                key.mtp_steps = (d == 0) ? uint8_t{0} : static_cast<uint8_t>(1 + (d & 1));
                key.dsa_horizon_bucket = h_bucket;
                rt_.run_or_replay_step(key, emit_step);
            } else {
                nn::Ctx c = nn::Ctx::over(rt_.state().decode_scratch.data(),
                                          rt_.state().decode_scratch.capacity_bytes(), stream);
                emit_step(c);
            }
            CUDA_CHECK(cudaMemcpyAsync(host_step_out_, dev_step_out_, sizeof(StepOutHost),
                                       cudaMemcpyDeviceToHost, stream));
            cuda::sync_download(stream);
            const auto step_t1 = std::chrono::steady_clock::now();
            const double step_ms =
                std::chrono::duration<double, std::milli>(step_t1 - step_t0).count();
            if (rt_.step_graph_captures() == cap_before && step_ms > 0.0) {
                spent_draft_ms += step_ms;
                ++timed_steps;
            }
            cur_tok = host_step_out_->tok;
            const float p_j = host_step_out_->prob;
            host_prop_tokens_[static_cast<std::size_t>(actual_steps)] = cur_tok;
            last_step_probs_[static_cast<std::size_t>(actual_steps)] = p_j;
            ++actual_steps;
            if (explicit_min_conf) {
                cum_p *= p_j;
                if (p_j < min_confidence_ || cum_p < min_confidence_) break;
            } else {
                const double q_j = policy_->chain_chance_rate(d, p_j);
                run_prob *= q_j;
                exp_tokens += run_prob;
                if (!policy_->should_continue_chain(actual_steps, steps, actual_steps + 1,
                                                    actual_steps + 2, exp_tokens, run_prob,
                                                    spent_draft_ms, deterministic_policy_)) {
                    break;
                }
            }
        }
        last_step_prob_count_ = actual_steps;
        last_draft_step_ms_ =
            (timed_steps > 0) ? (spent_draft_ms / static_cast<double>(timed_steps)) : 0.0;
        if (actual_steps > 0) {
            HostStepSlot& out_slot = next_host_stage();
            std::copy_n(host_prop_tokens_.data(), actual_steps, out_slot.tok);
            CUDA_CHECK(cudaMemcpyAsync(dev_prop_tokens_, out_slot.tok,
                                       static_cast<std::size_t>(actual_steps) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
        }
        last_propose_kv_pos_ = base_kv_pos;
        last_propose_anchor_ = anchor_token;
        upload_prop_count(actual_steps, stream);
        return actual_steps;
    }

    const bool use_pruned_d0 = greedy && has_pruned;
    const weights::Dense* head_d0 = nullptr;
    const weights::Dense* head_d1 = nullptr;
    bool use_pruned_d1 = use_pruned_d0;
    bool is_q4_head = false;
    uint16_t shortlist_flags = 0;

    if (use_pruned_d0) {
        if (steps > 1) {
            shortlist_flags |= shortlist_escalated_128k_
                                   ? static_cast<uint16_t>(k_step_mtp_shortlist_128k)
                                   : static_cast<uint16_t>(k_step_mtp_shortlist_narrow);
        }
    } else {
        const weights::Dense& draft_head = ensure_draft_lm_head(stream);
        head_d0 = &draft_head;
        if (draft_head.format == weights::DenseFormat::q4_0) is_q4_head = true;
        if (draft_head.rows < m.vocab_size) {
            shortlist_flags |= static_cast<uint16_t>(k_step_mtp_shortlist_128k);
        }
        if (steps > 1) {
            if (draft_lm_head_64k_.data != nullptr) {
                head_d1 = shortlist_escalated_128k_ ? &draft_lm_head_128k_ : &draft_lm_head_64k_;
                use_pruned_d1 = false;
                if (head_d1->format == weights::DenseFormat::q4_0) is_q4_head = true;
                shortlist_flags |=
                    shortlist_escalated_128k_
                        ? static_cast<uint16_t>(k_step_mtp_shortlist_128k)
                        : static_cast<uint16_t>(k_step_mtp_shortlist_narrow);
            } else {
                head_d1 = &draft_head;
                if (draft_head.format == weights::DenseFormat::q4_0) is_q4_head = true;
            }
        }
    }

    const int vocab_d0 = use_pruned_d0 ? std::min(196608, m.vocab_size) : 0;
    const int vocab_d1 =
        use_pruned_d1
            ? std::min(shortlist_escalated_128k_ ? k_mtp_wide_vocab : k_mtp_narrow_vocab,
                       m.vocab_size)
            : 0;

    const bool use_graph = rt_.graphs_enabled() && !rt_.weights().embed_on_host && greedy;
    if (use_graph) {
        HostStepSlot& pos_slot = next_host_stage();
        for (int d = 0; d < steps; ++d) {
            pos_slot.pos[2 * d] = static_cast<int64_t>(base_kv_pos + d);
            pos_slot.pos[2 * d + 1] = static_cast<int64_t>(base_kv_pos + d);
        }
        CUDA_CHECK(cudaMemcpyAsync(dev_step_pos_, pos_slot.pos,
                                   static_cast<std::size_t>(steps) * 2u * sizeof(int64_t),
                                   cudaMemcpyHostToDevice, stream));
        StepGraphKey key{};
        key.bucket_rows = 1;
        key.bucket_slots = 1;
        key.head_kind = use_pruned_d0 ? StepHeadKind::pruned_argmax : StepHeadKind::dense_logits;
        key.step_kind = StepKind::mtp_propose;
        key.flags = (sparse ? static_cast<uint16_t>(k_step_mtp_sparse) : uint16_t{0}) |
                    (is_q4_head ? static_cast<uint16_t>(k_step_mtp_q4_head) : uint16_t{0}) |
                    shortlist_flags;
        key.mtp_steps = static_cast<uint8_t>(steps);
        key.dsa_horizon_bucket = h_bucket;

        rt_.run_or_replay_step(key, [&](nn::Ctx& c) {
            for (int d = 0; d < steps; ++d) {
                const bool step_pruned = (d == 0) ? use_pruned_d0 : use_pruned_d1;
                const weights::Dense* step_head = (d == 0) ? head_d0 : head_d1;
                const int step_vlim = (d == 0) ? vocab_d0 : vocab_d1;
                const int32_t* tok_in = (d == 0) ? dev_step_tok_ : (dev_prop_tokens_ + d - 1);
                const __nv_bfloat16* h_in = (d == 0) ? dev_last_h_ : dev_step_h_[d & 1];
                __nv_bfloat16* h_out = dev_step_h_[(d + 1) & 1];
                emit_single_step(c, tok_in, h_in, 1, base_kv_pos + d, dev_step_pos_ + 2 * d, false,
                                 sparse, h_out, step_pruned ? nullptr : dev_logits_,
                                 dev_prop_tokens_ + d, step_pruned, step_head, dsa_horizon, nullptr,
                                 0, step_vlim);
            }
        });
    } else {
        int32_t cur_tok = anchor_token;
        kernels::head::SamplerRng rng{seed, static_cast<uint64_t>(base_kv_pos)};
        for (int d = 0; d < steps; ++d) {
            const bool step_pruned = (d == 0) ? use_pruned_d0 : use_pruned_d1;
            const weights::Dense* step_head = (d == 0) ? head_d0 : head_d1;
            const int step_vlim = (d == 0) ? vocab_d0 : vocab_d1;
            const int step_vocab =
                (step_head != nullptr) ? step_head->rows : rt_.weights().lm_head.rows;
            const int32_t* tok_in = dev_step_tok_;
            if (rt_.weights().embed_on_host) {
                nn::Ctx ec = nn::Ctx::over(rt_.state().decode_scratch.data(),
                                           rt_.state().decode_scratch.capacity_bytes(), stream);
                nn::Embedding{rt_.weights().embed, nullptr, &rt_.paths(), m.rms_norm_eps}
                    .forward_host(ec, std::span<const int32_t>(&cur_tok, 1),
                                  nn::Tensor<__nv_bfloat16>{rt_.state().dev_embed_stage, 1,
                                                            m.hidden});
                if (d > 0) {
                    upload_step_tokens(std::span<const int32_t>(&cur_tok, 1), stream);
                }
            } else {
                tok_in = (d == 0) ? dev_step_tok_ : (dev_prop_tokens_ + d - 1);
            }
            const __nv_bfloat16* h_in = (d == 0) ? dev_last_h_ : dev_step_h_[d & 1];
            nn::Ctx c = nn::Ctx::over(rt_.state().decode_scratch.data(),
                                      rt_.state().decode_scratch.capacity_bytes(), stream);
            emit_single_step(c, tok_in, h_in, 1, base_kv_pos + d, nullptr, false, sparse,
                             dev_step_h_[(d + 1) & 1], step_pruned ? nullptr : dev_logits_,
                             greedy ? (dev_prop_tokens_ + d) : nullptr, step_pruned, step_head,
                             dsa_horizon, nullptr, 0, step_vlim);
            if (!greedy) {
                const State& st = rt_.state();
                const kernels::head::Workspace hws{st.head_scratch, st.head_scratch_bytes,
                                                   st.head_counters, st.head_counter_bytes};
                nn::Sampler samp{kernels::head::SamplingParams{
                    .temperature = temperature,
                    .top_k = 0,
                    .top_p = 1.0f,
                    .softcap = 0.0f,
                    .min_p = 0.0f,
                }};
                samp.sample(c, {dev_logits_, 1, step_vocab}, rng, dev_prop_tokens_ + d, step_vocab,
                            hws);
            }
            if (rt_.weights().embed_on_host && d + 1 < steps) {
                CUDA_CHECK(cudaMemcpyAsync(rt_.state().host_out_token_pinned, dev_prop_tokens_ + d,
                                           sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                cuda::sync_download(stream);
                cur_tok = *rt_.state().host_out_token_pinned;
            }
        }
    }

    last_propose_kv_pos_ = base_kv_pos;
    last_propose_anchor_ = anchor_token;
    upload_prop_count(steps, stream);
    return steps;
}

draft::Proposal MtpDrafter::propose(int32_t anchor_token, int token_pos, float temperature,
                                    uint64_t seed, Stream stream) {
    const int steps = std::max(0, std::min(active_steps_, max_ctx_ - token_pos));
    const int proposed =
        run_propose_chain(anchor_token, token_pos - 1, steps, temperature, seed, stream);
    draft::Proposal p{};
    p.tokens_dev = dev_prop_tokens_;
    p.count_dev = dev_prop_count_;
    p.max_tokens = steps;
    p.host_count = proposed;
    return p;
}

draft::Proposal MtpDrafter::advance(std::span<const int32_t> verified_tokens,
                                    const int32_t* verified_tokens_dev,
                                    const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                                    float temperature, uint64_t seed, Stream stream) {
    const int n = static_cast<int>(verified_tokens.size());
    if (n <= 0) {
        draft::Proposal p{};
        p.tokens_dev = dev_prop_tokens_;
        p.count_dev = dev_prop_count_;
        p.max_tokens = 0;
        p.host_count = 0;
        return p;
    }

    finish_round(verified_tokens, verified_tokens_dev, verified_taps_bf16_dev, first_verified_pos,
                 stream);
    const int32_t anchor = verified_tokens.back();
    const int next_pos = first_verified_pos + n;
    return propose(anchor, next_pos, temperature, seed, stream);
}

void MtpDrafter::finish_round(std::span<const int32_t> accepted_tokens,
                              const int32_t* accepted_tokens_dev,
                              const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                              Stream stream) {
    const int n = static_cast<int>(accepted_tokens.size());
    if (n <= 0) return;
    observe_shortlist_tokens(accepted_tokens);

    if (static_cast<int>(ctx_tokens_.size()) < first_accepted_pos + n) {
        ctx_tokens_.resize(static_cast<std::size_t>(first_accepted_pos + n), 0);
    }
    std::copy(accepted_tokens.begin(), accepted_tokens.end(),
              ctx_tokens_.begin() + static_cast<std::ptrdiff_t>(first_accepted_pos));

    const bool anchor_kv_cached =
        (first_accepted_pos > 0 && has_last_h_ &&
         last_propose_kv_pos_ == first_accepted_pos - 1 &&
         last_propose_anchor_ == accepted_tokens[0]);
    last_propose_kv_pos_ = -1;

    if (verified_taps_bf16_dev == nullptr) return;

    const ModelConfig& m = rt_.config();
    const auto* h_ptr = reinterpret_cast<const __nv_bfloat16*>(verified_taps_bf16_dev);
    const std::size_t row_bytes = static_cast<std::size_t>(m.hidden) * sizeof(uint16_t);

    if (first_accepted_pos > 0 && has_last_h_) {
        if (anchor_kv_cached) {
            kv_pos_ = first_accepted_pos;
        } else {
            const int32_t t0 = accepted_tokens[0];
            upload_step_tokens(std::span<const int32_t>(&t0, 1), stream);
            if (rt_.weights().embed_on_host) {
                nn::Ctx ec = nn::Ctx::over(rt_.state().decode_scratch.data(),
                                           rt_.state().decode_scratch.capacity_bytes(), stream);
                nn::Embedding{rt_.weights().embed, nullptr, &rt_.paths(), m.rms_norm_eps}
                    .forward_host(ec, std::span<const int32_t>(&t0, 1),
                                  nn::Tensor<__nv_bfloat16>{rt_.state().dev_embed_stage, 1,
                                                            m.hidden});
            }
            feed_pairs(dev_step_tok_, dev_last_h_, 1, first_accepted_pos - 1, false, stream);
        }
    }

    if (n > 1) {
        const int pairs = n - 1;
        const int32_t* tok_src =
            accepted_tokens_dev != nullptr ? (accepted_tokens_dev + 1) : nullptr;
        if (tok_src == nullptr) {
            upload_step_tokens(accepted_tokens.subspan(1, static_cast<std::size_t>(pairs)), stream);
            tok_src = dev_step_tok_;
        }
        if (rt_.weights().embed_on_host) {
            nn::Ctx ec = nn::Ctx::over(rt_.state().decode_scratch.data(),
                                       rt_.state().decode_scratch.capacity_bytes(), stream);
            nn::Embedding{rt_.weights().embed, nullptr, &rt_.paths(), m.rms_norm_eps}.forward_host(
                ec, accepted_tokens.subspan(1, static_cast<std::size_t>(pairs)),
                nn::Tensor<__nv_bfloat16>{rt_.state().dev_embed_stage, pairs, m.hidden});
        }
        feed_pairs(tok_src, h_ptr, pairs, first_accepted_pos, false, stream);
    }

    CUDA_CHECK(cudaMemcpyAsync(
        dev_last_h_,
        h_ptr + static_cast<std::size_t>(n - 1) * static_cast<std::size_t>(m.hidden), row_bytes,
        cudaMemcpyDeviceToDevice, stream));
    has_last_h_ = true;
    if (slot_pool_.initialized()) {
        slot_pool_.slot(0).pending_h_pos = first_accepted_pos + n - 1;
    }
}


}  // namespace seppia::models::nemochonk
