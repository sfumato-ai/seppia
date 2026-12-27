#include "models/deepseek/dspark.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/graph.h"
#include "core/perf.h"
#include "kernels/attn/mla.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/moe.h"
#include "kernels/norm/mhc.h"
#include "kernels/norm/norm.h"
#include "models/common/spec/suffix_hybrid.h"
#include "models/deepseek/engram.h"
#include "nn/ctx.h"
#include "nn/embedding.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "nn/mla.h"
#include "nn/moe.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace seppia::models::deepseek {
namespace {

kernels::attn::mla::RopeSpec dspark_rope_spec() noexcept {
    return kernels::attn::mla::RopeSpec{
        .theta = k_rope_theta_local,
        .rotary_dim = k_rope_dim,
        .scale = 1.0f,
        .yarn_attn_scale = 1.0f,
        .yarn_beta_fast = k_yarn_beta_fast,
        .yarn_beta_slow = k_yarn_beta_slow,
        .orig_max_pos = 0,
    };
}


}  // namespace

void DeepSeekDSpark::upload_step_meta(const DSparkStepMeta& meta, Stream stream) {
    if (mapped_meta_) {
        if (meta_inflight_) {
            cuda::sync_setup(stream);
            meta_inflight_ = false;
        }
        std::memcpy(mapped_meta_.data(), &meta, sizeof(meta));
        std::atomic_thread_fence(std::memory_order_seq_cst);
        meta_inflight_ = true;
        return;
    }
    if (meta_inflight_ && meta_h2d_ev_) {
        cuda::sync_stage(meta_h2d_ev_);
        meta_inflight_ = false;
    }
    if (pinned_meta_) {
        std::memcpy(pinned_meta_.data(), &meta, sizeof(meta));
        CUDA_CHECK(cudaMemcpyAsync(meta_dev_.data(), pinned_meta_.data(), sizeof(meta),
                                   cudaMemcpyHostToDevice, stream));
    } else {
        pageable_meta_ = meta;
        CUDA_CHECK(cudaMemcpyAsync(meta_dev_.data(), &pageable_meta_, sizeof(meta),
                                   cudaMemcpyHostToDevice, stream));
    }
    if (meta_h2d_ev_) {
        try {
            meta_h2d_ev_.record(stream);
            meta_inflight_ = true;
        } catch (...) {
            cuda::drain_teardown(stream);
            meta_inflight_ = false;
            throw;
        }
    }
}

draft::Proposal DeepSeekDSpark::proposal_buffers() const noexcept {
    return draft::Proposal{
        .mode = draft::Mode::distribution,
        .tokens_dev = static_cast<const int32_t*>(prop_tokens_dev_.data()),
        .logits_dev = static_cast<const float*>(logits_dev_.data()),
        .confidences_dev = static_cast<const float*>(prop_conf_dev_.data()),
        .count_dev = static_cast<const int32_t*>(prop_count_dev_.data()),
        .logits_stride_elems = weights_->vocab,
        .max_tokens = max_draft_tokens_,
        .host_count = max_draft_tokens_,
        .sparse_ids_dev = static_cast<const int32_t*>(sparse_ids_dev_.data()),
        .sparse_probs_dev = static_cast<const float*>(sparse_probs_dev_.data()),
        .sparse_stride_elems = k_dspark_sparse_k,
        .sparse_k_elems = k_dspark_sparse_k,
        .tree_spec_dev = nullptr,
    };
}

void DeepSeekDSpark::reset(Stream stream) {
    ctx_tokens_.clear();
    staged_base_pos_ = 0;
    staged_rows_ = 0;
    committed_pos_ = 0;
    commit_ev_recorded_ = false;
    if (meta_inflight_) {
        if (!mapped_meta_ && meta_h2d_ev_) {
            cuda::sync_stage(meta_h2d_ev_);
        } else {
            cuda::sync_setup(stream);
        }
        meta_inflight_ = false;
    }
    for (auto& r : window_rings_) {
        CUDA_CHECK(cudaMemsetAsync(r.data(), 0, r.bytes(), stream));
    }
    CUDA_CHECK(cudaMemsetAsync(tap_ring_dev_.data(), 0, tap_ring_dev_.bytes(), stream));
    CUDA_CHECK(cudaMemsetAsync(tap_committed_dev_.data(), 0, tap_committed_dev_.bytes(), stream));
}

void DeepSeekDSpark::clear_caches() {
    if (commit_ev_recorded_ && commit_done_ev_) {
        cuda::sync_stage(commit_done_ev_);
        commit_ev_recorded_ = false;
    }
    if (side_stream_.get() != nullptr) cuda::sync_setup(side_stream_.get());
    if (main_stream_ != nullptr) cuda::sync_setup(main_stream_);
    cuda::trim_device_mem_pools(main_stream_);
}

void DeepSeekDSpark::stage_taps(const __nv_bfloat16* taps_bf16_dev, int n_rows, int base_pos,
                                Stream stream) {
    if (n_rows <= 0 || taps_bf16_dev == nullptr) return;
    Stream st = side_stream_.get() != nullptr ? side_stream_.get() : stream;
    if (st != stream) {
        if (commit_ev_recorded_) {
            CUDA_CHECK(cudaStreamWaitEvent(st, commit_done_ev_.get(), 0));
        }
        fork_ev_.record(stream);
        CUDA_CHECK(cudaStreamWaitEvent(st, fork_ev_.get(), 0));
    }
    const int row_elems = weights_->hidden * 3;
    const int start_slot = base_pos % k_dspark_tap_ring_rows;
    dk::copy_tap_rows_to_ring(taps_bf16_dev, static_cast<__nv_bfloat16*>(tap_ring_dev_.data()),
                              start_slot, n_rows, row_elems, k_dspark_tap_ring_rows, st);
    if (st != stream) {
        join_ev_.record(st);
        CUDA_CHECK(cudaStreamWaitEvent(stream, join_ev_.get(), 0));
    }
    staged_base_pos_ = base_pos;
    staged_rows_ = n_rows;
}

void DeepSeekDSpark::commit_taps(int pos0, int n_acc, Stream stream) {
    if (n_acc <= 0) return;
    const int last_pos = pos0 + n_acc - 1;
    const int slot = last_pos % k_dspark_tap_ring_rows;
    const int row_elems = weights_->hidden * 3;
    dk::copy_ring_to_linear(static_cast<const __nv_bfloat16*>(tap_ring_dev_.data()),
                            static_cast<__nv_bfloat16*>(tap_committed_dev_.data()), slot, 1,
                            row_elems, k_dspark_tap_ring_rows, stream);
    commit_done_ev_.record(stream);
    commit_ev_recorded_ = true;
    committed_pos_ = pos0 + n_acc;
}

void DeepSeekDSpark::forget_from(int pos) noexcept {
    if (pos < 0) pos = 0;
    if (pos < committed_pos_) committed_pos_ = pos;
    if (pos < staged_base_pos_ + staged_rows_) {
        staged_rows_ = std::max(0, pos - staged_base_pos_);
    }
    if (static_cast<std::size_t>(pos) < ctx_tokens_.size()) {
        ctx_tokens_.resize(static_cast<std::size_t>(pos));
    }
}

void DeepSeekDSpark::note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                                 int start_token_pos, Stream stream) {
    if (start_token_pos == 0) ctx_tokens_.clear();
    ctx_tokens_.insert(ctx_tokens_.end(), tokens.begin(), tokens.end());
    if (taps_bf16_dev != nullptr && !tokens.empty()) {
        const int n = static_cast<int>(tokens.size());
        const int keep = std::min(n, k_dspark_tap_ring_rows);
        const int row_elems = weights_->hidden * 3;
        const auto* tail_taps = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev) +
                                static_cast<std::size_t>(n - keep) * row_elems;
        stage_taps(tail_taps, keep, start_token_pos + n - keep, stream);
        commit_taps(start_token_pos + n - keep, keep, stream);
    }
}

void DeepSeekDSpark::run_block_body(int pos_base, int n_out, const __nv_bfloat16* anchor_tap_bf16,
                                    Stream stream) {
    kernels::dense::Q8WorkspaceScope q8_scope(shared_.q8_workspace_dev,
                                              shared_.q8_workspace_bytes);
    nn::Ctx c = nn::Ctx::over(scratch_.data(), scratch_.capacity_bytes(), stream);
    auto frame = c.scope();

    const int blk = std::min(k_dspark_block_size, n_out + 1);
    const int hidden = weights_->hidden;
    const int hc_count = weights_->hc_count;
    const auto* meta_ptr = static_cast<const DSparkStepMeta*>(
        mapped_meta_ ? mapped_meta_.device_ptr() : meta_dev_.data());

    auto block_toks = c.alloc<int32_t>(blk, 1);
    dk::fill_block_tokens(&meta_ptr->anchor_token, weights_->noise_token_id, blk, block_toks.data,
                          stream);

    auto emb = c.alloc<__nv_bfloat16>(blk, hidden);
    if (shared_.embed.data != nullptr) {
        nn::Embedding emb_op{.table = shared_.embed};
        emb_op.forward(c, block_toks.data, blk, emb);
    } else {
        CUDA_CHECK(cudaMemsetAsync(emb.data, 0,
                                   static_cast<std::size_t>(blk) * hidden * sizeof(__nv_bfloat16),
                                   stream));
    }

    if (weights_->main_proj.data != nullptr && anchor_tap_bf16 != nullptr) {
        auto mp_scope = c.scope();
        auto main_h = c.alloc<__nv_bfloat16>(1, hidden);
        nn::Linear mp{.w = weights_->main_proj, .facts = &facts_, .paths = &paths_};
        nn::Tensor<const __nv_bfloat16> tap_in{anchor_tap_bf16, 1, hidden * 3};
        mp.forward(c, tap_in, main_h);
        if (weights_->main_norm != nullptr) {
            kernels::norm::rms_norm(main_h.data, weights_->main_norm, 1, hidden, weights_->rms_eps,
                                    main_h.data, stream);
        }
        dk::add_main_hidden_bf16(emb.data, main_h.data, hidden, stream);
    }

    auto x_a = c.alloc<__nv_bfloat16>(blk * hc_count, hidden);
    auto x_b = c.alloc<__nv_bfloat16>(blk * hc_count, hidden);
    auto pre_a = c.alloc<float>(blk, hc_count);
    auto pre_b = c.alloc<float>(blk, hc_count);
    auto post_mix = c.alloc<float>(blk, hc_count);
    auto comb_mix = c.alloc<float>(blk, hc_count * hc_count);
    auto sub_in = c.alloc<__nv_bfloat16>(blk, hidden);
    auto norm_in = c.alloc<__nv_bfloat16>(blk, hidden);
    auto sub_out = c.alloc<__nv_bfloat16>(blk, hidden);

    ek::repeat_streams_bf16(emb.data, x_a.data, blk, hidden, hc_count, stream);
    ek::init_pre_mix_f32(pre_a.data, blk, hc_count, stream);

    const kernels::norm::mhc::Params mhc_params{
        .hidden = hidden,
        .hc_count = hc_count,
        .sinkhorn_iters = k_hc_sinkhorn_iters,
        .rms_eps = k_mhc_rms_eps,
        .sinkhorn_eps = k_hc_eps,
    };

    for (int l = 0; l < weights_->num_layers; ++l) {
        const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(l)];
        const bool is_last = (l + 1 == weights_->num_layers);
        const int live_rows = is_last ? std::min(blk, n_out) : blk;
        const int row_off = is_last && blk > n_out ? 1 : 0;

        kernels::norm::mhc::compute_mixes(x_a.data, blk, lw.hc_attn_fn.data, lw.hc_attn_scale,
                                          lw.hc_attn_bias, pre_b.data, post_mix.data, comb_mix.data,
                                          mhc_params, stream);
        kernels::norm::mhc::pre_collapse(x_a.data, pre_a.data, blk, hidden, hc_count, sub_in.data,
                                         stream);
        kernels::norm::rms_norm(sub_in.data, lw.input_norm, blk, hidden, weights_->rms_eps,
                                norm_in.data, stream);

        nn::DualLatentAttention attn{};
        attn.wq_a = lw.wq_a;
        attn.wq_b = lw.wq_b;
        attn.wkv_a = lw.wkv_a;
        attn.wo_a = lw.wo_a;
        attn.wo_b = lw.wo_b;
        attn.q_norm_w = lw.q_norm;
        attn.kv_norm_w = lw.kv_norm;
        attn.attn_sink = lw.attn_sink;
        attn.facts = &facts_;
        attn.paths = &paths_;
        attn.rope = dspark_rope_spec();
        attn.hidden = hidden;
        attn.q_heads = weights_->q_heads;
        attn.head_dim = weights_->head_dim;
        attn.rope_dim = k_rope_dim;
        attn.q_lora_rank = weights_->q_lora_rank;
        attn.o_lora_rank = weights_->o_lora_rank;
        attn.o_groups = weights_->o_groups;
        attn.window_size = k_window_tokens;
        attn.rms_eps = weights_->rms_eps;
        attn.is_kv_source = false;
        attn.is_index_source = false;
        attn.is_bidirectional_block = true;

        nn::DualLatentCacheView cache_view{};
        cache_view.window_ring = window_rings_[static_cast<std::size_t>(l)].data();
        cache_view.ring_slots = ring_slots_;
        cache_view.kv_format = kernels::attn::mla::LatentKvFormat::fp8_fp4;

        attn.forward(c, norm_in, pos_base, nullptr, cache_view, sub_out, nullptr,
                     nullptr, true);

        kernels::norm::mhc::post_expand(sub_out.data, x_a.data, post_mix.data, comb_mix.data, blk,
                                        hidden, hc_count, x_b.data, stream);

        kernels::norm::mhc::compute_mixes(x_b.data, blk, lw.hc_ffn_fn.data, lw.hc_ffn_scale,
                                          lw.hc_ffn_bias, pre_a.data, post_mix.data, comb_mix.data,
                                          mhc_params, stream);
        kernels::norm::mhc::pre_collapse(x_b.data, pre_b.data, blk, hidden, hc_count, sub_in.data,
                                         stream);

        nn::Tensor<__nv_bfloat16> live_norm{norm_in.data + static_cast<std::size_t>(row_off) * hidden,
                                            live_rows, hidden};
        nn::Tensor<__nv_bfloat16> live_sub{sub_out.data + static_cast<std::size_t>(row_off) * hidden,
                                           live_rows, hidden};
        kernels::norm::rms_norm(sub_in.data + static_cast<std::size_t>(row_off) * hidden,
                                lw.post_attn_norm, live_rows, hidden, weights_->rms_eps,
                                live_norm.data, stream);

        if (lw.experts.w13 != nullptr && lw.router_w != nullptr) {
            auto moe_scope = c.scope();
            nn::MoE moe{};
            moe.experts = lw.experts;
            moe.router_w = static_cast<const __nv_bfloat16*>(lw.router_w);
            moe.router_bias = lw.router_bias;
            moe.facts = &facts_;
            moe.paths = &paths_;
            moe.shape = kernels::moe::Shape{
                .hidden = hidden,
                .inter = weights_->moe_inter,
                .experts = weights_->active_experts,
                .top_k = weights_->top_k,
                .softcap_act = false,
                .swiglu_limit = weights_->swiglu_limit,
            };
            moe.router_score = RouterScore::softplus_sqrt;
            moe.routed_scaling_factor = weights_->routed_scaling_factor;

            auto r_logits = c.alloc<float>(live_rows, weights_->active_experts);
            auto r_idx = c.alloc<int32_t>(live_rows, weights_->top_k);
            auto r_wts = c.alloc<float>(live_rows, weights_->top_k);
            auto r_out_f32 = c.alloc<float>(live_rows, hidden);
            {
                auto blas_scope = c.scope();
                auto blas_ws = c.alloc_ws(kernels::blas::k_default_workspace_bytes);
                kernels::blas::bf16_gemm(live_norm.data, hidden, lw.router_w, hidden,
                                         r_logits.data, weights_->active_experts, true, live_rows,
                                         weights_->active_experts, hidden, blas_ws.data,
                                         blas_ws.bytes, stream, paths_.prefill_gemm, facts_.sms);
            }
            kernels::moe::topk(r_logits.data, lw.router_bias, live_rows, r_idx.data, r_wts.data,
                               nullptr, stream, moe.shape, RouterScore::softplus_sqrt,
                               weights_->routed_scaling_factor);
            moe.decode(c, live_norm, r_idx.data, r_wts.data, nullptr, nullptr,
                       r_out_f32.data);
            kernels::norm::f32_to_bf16(r_out_f32.data, live_sub.data,
                                       static_cast<std::size_t>(live_rows) * hidden, stream);
        } else {
            CUDA_CHECK(cudaMemsetAsync(
                live_sub.data, 0,
                static_cast<std::size_t>(live_rows) * hidden * sizeof(__nv_bfloat16), stream));
        }

        if (is_last && row_off > 0) {
            CUDA_CHECK(cudaMemsetAsync(
                sub_out.data, 0, static_cast<std::size_t>(row_off) * hidden * sizeof(__nv_bfloat16),
                stream));
        }
        kernels::norm::mhc::post_expand(sub_out.data, x_b.data, post_mix.data, comb_mix.data, blk,
                                        hidden, hc_count, x_a.data, stream);
    }

    const int out_off = (blk > n_out) ? 1 : 0;
    kernels::norm::mhc::pre_collapse(
        x_a.data + static_cast<std::size_t>(out_off) * hc_count * hidden,
        pre_a.data + static_cast<std::size_t>(out_off) * hc_count, n_out, hidden, hc_count,
        hcout_pre_norm_dev_.data(), stream);

    kernels::norm::rms_norm(static_cast<const __nv_bfloat16*>(hcout_pre_norm_dev_.data()),
                            weights_->final_norm, n_out, hidden, weights_->rms_eps,
                            static_cast<__nv_bfloat16*>(hcout_post_norm_dev_.data()), stream);
}

void DeepSeekDSpark::run_block_head(int pos_base, int n_out, float temperature, uint64_t seed,
                                    Stream stream) {
    kernels::dense::Q8WorkspaceScope q8_scope(shared_.q8_workspace_dev,
                                              shared_.q8_workspace_bytes);
    nn::Ctx c = nn::Ctx::over(scratch_.data(), scratch_.capacity_bytes(), stream);
    auto frame = c.scope();

    const int vocab = weights_->vocab;
    const int hidden = weights_->hidden;
    const auto* meta_ptr = static_cast<const DSparkStepMeta*>(
        mapped_meta_ ? mapped_meta_.device_ptr() : meta_dev_.data());

    if (shared_.unembed.data != nullptr) {
        nn::LmHead head{.w = shared_.unembed, .facts = &facts_, .paths = &paths_};
        nn::Tensor<const __nv_bfloat16> h_in{
            static_cast<const __nv_bfloat16*>(hcout_post_norm_dev_.data()), n_out, hidden};
        nn::Tensor<float> l_out{static_cast<float*>(logits_dev_.data()), n_out, vocab};
        head.forward(c, h_in, l_out);
    } else {
        CUDA_CHECK(cudaMemsetAsync(
            logits_dev_.data(), 0, static_cast<std::size_t>(n_out) * vocab * sizeof(float),
            stream));
    }

    auto* prop_toks = static_cast<int32_t*>(prop_tokens_dev_.data());
    auto* mfeat_base = static_cast<__nv_bfloat16*>(markov_feat_dev_.data());
    CUDA_CHECK(cudaMemsetAsync(mfeat_base, 0, markov_feat_dev_.bytes(), stream));

    for (int r = 0; r < n_out; ++r) {
        const int32_t* prev_tok = (r == 0) ? &meta_ptr->anchor_token : (prop_toks + (r - 1));
        float* row_logits = static_cast<float*>(logits_dev_.data()) +
                            static_cast<std::size_t>(r) * vocab;
        __nv_bfloat16* row_feat = mfeat_base + static_cast<std::size_t>(r) * weights_->markov_rank;
        if (weights_->markov_w1.data != nullptr && weights_->markov_w2.data != nullptr) {
            dk::markov_adjust_logits(row_logits, prev_tok,
                                     static_cast<const __nv_bfloat16*>(weights_->markov_w1.data),
                                     static_cast<const __nv_bfloat16*>(weights_->markov_w2.data),
                                     vocab, weights_->markov_rank, row_feat, stream);
        }
        dk::sample_sparse_gumbel(row_logits, vocab, r, k_dspark_sparse_k, temperature, seed,
                                 pos_base, prop_toks,
                                 static_cast<int32_t*>(sparse_ids_dev_.data()),
                                 static_cast<float*>(sparse_probs_dev_.data()), stream);
    }

    if (weights_->conf_proj != nullptr) {
        Stream conf_st = side_stream_.get() != nullptr ? side_stream_.get() : stream;
        if (conf_st != stream) {
            fork_ev_.record(stream);
            CUDA_CHECK(cudaStreamWaitEvent(conf_st, fork_ev_.get(), 0));
        }
        dk::eval_conf_pre_norm(static_cast<const __nv_bfloat16*>(hcout_pre_norm_dev_.data()),
                               mfeat_base, weights_->conf_proj, hidden, weights_->markov_rank,
                               n_out, static_cast<float*>(prop_conf_dev_.data()), conf_st);
        if (conf_st != stream) {
            join_ev_.record(conf_st);
            CUDA_CHECK(cudaStreamWaitEvent(stream, join_ev_.get(), 0));
        }
    }

    CUDA_CHECK(cudaMemcpyAsync(
        prop_count_dev_.data(),
        mapped_meta_ ? &static_cast<const DSparkStepMeta*>(mapped_meta_.data())->n_out
                     : &meta_ptr->n_out,
        sizeof(int32_t), mapped_meta_ ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice,
        stream));
}

draft::Proposal DeepSeekDSpark::propose(int32_t anchor_token, int token_pos, float temperature,
                                        uint64_t seed, Stream stream) {
    const DSparkStepMeta meta{
        .anchor_token = anchor_token,
        .pos = token_pos,
        .n_out = max_draft_tokens_,
        .ring_slots = ring_slots_,
        .temperature = temperature,
        .seed = seed,
    };
    upload_step_meta(meta, stream);
    run_block_body(token_pos, max_draft_tokens_,
                   static_cast<const __nv_bfloat16*>(tap_committed_dev_.data()), stream);
    run_block_head(token_pos, max_draft_tokens_, temperature, seed, stream);
    return proposal_buffers();
}

draft::Proposal DeepSeekDSpark::advance(std::span<const int32_t> verified_tokens,
                                        const int32_t* /*verified_tokens_dev*/,
                                        const uint16_t* verified_taps_bf16_dev,
                                        int first_verified_pos, float temperature, uint64_t seed,
                                        Stream stream) {
    SEPPIA_CHECK(!verified_tokens.empty(), "deepseek::DeepSeekDSpark::advance: empty verified");
    SEPPIA_CHECK(first_verified_pos >= 1,
                 "deepseek::DeepSeekDSpark::advance: first_verified_pos must be >= 1");
    const int commit_rows = static_cast<int>(verified_tokens.size());
    const int commit_start = first_verified_pos - 1;
    const int next_pos = commit_start + commit_rows;
    if (verified_taps_bf16_dev != nullptr) {
        stage_taps(reinterpret_cast<const __nv_bfloat16*>(verified_taps_bf16_dev), commit_rows,
                   commit_start, stream);
        commit_taps(commit_start, commit_rows, stream);
    }
    ctx_tokens_.insert(ctx_tokens_.end(), verified_tokens.begin(), verified_tokens.end());
    return propose(verified_tokens.back(), next_pos, temperature, seed, stream);
}

void DeepSeekDSpark::finish_round(std::span<const int32_t> accepted_tokens,
                                  const int32_t* /*accepted_tokens_dev*/,
                                  const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                                  Stream stream) {
    if (first_accepted_pos < 1) return;
    const int commit_start = first_accepted_pos - 1;
    const int commit_rows = static_cast<int>(accepted_tokens.size()) + 1;
    if (verified_taps_bf16_dev != nullptr) {
        stage_taps(reinterpret_cast<const __nv_bfloat16*>(verified_taps_bf16_dev), commit_rows,
                   commit_start, stream);
        commit_taps(commit_start, commit_rows, stream);
    }
    if (!accepted_tokens.empty()) {
        ctx_tokens_.insert(ctx_tokens_.end(), accepted_tokens.begin(), accepted_tokens.end());
    }
}

void DeepSeekDSpark::save_checkpoint(Stream stream) {
    ckpt_committed_pos_ = committed_pos_;
    ckpt_ctx_tokens_ = ctx_tokens_;
    ckpt_rings_.resize(window_rings_.size());
    for (std::size_t i = 0; i < window_rings_.size(); ++i) {
        ckpt_rings_[i].resize(window_rings_[i].bytes());
        CUDA_CHECK(cudaMemcpyAsync(ckpt_rings_[i].data(), window_rings_[i].data(),
                                   window_rings_[i].bytes(), cudaMemcpyDeviceToHost, stream));
    }
    ckpt_tap_committed_.resize(tap_committed_dev_.bytes());
    if (tap_committed_dev_.bytes() > 0) {
        CUDA_CHECK(cudaMemcpyAsync(ckpt_tap_committed_.data(), tap_committed_dev_.data(),
                                   tap_committed_dev_.bytes(), cudaMemcpyDeviceToHost, stream));
    }
    cuda::sync_download(stream);
}

void DeepSeekDSpark::restore_checkpoint(Stream stream) {
    committed_pos_ = ckpt_committed_pos_;
    ctx_tokens_ = ckpt_ctx_tokens_;
    for (std::size_t i = 0; i < window_rings_.size() && i < ckpt_rings_.size(); ++i) {
        CUDA_CHECK(cudaMemcpyAsync(window_rings_[i].data(), ckpt_rings_[i].data(),
                                   ckpt_rings_[i].size(), cudaMemcpyHostToDevice, stream));
    }
    if (!ckpt_tap_committed_.empty() &&
        ckpt_tap_committed_.size() == tap_committed_dev_.bytes()) {
        CUDA_CHECK(cudaMemcpyAsync(tap_committed_dev_.data(), ckpt_tap_committed_.data(),
                                   ckpt_tap_committed_.size(), cudaMemcpyHostToDevice, stream));
    }
}

std::vector<ConstDeviceSpan> DeepSeekDSpark::checkpoint_read_spans() const {
    std::vector<ConstDeviceSpan> spans;
    spans.reserve(window_rings_.size() + 1);
    for (const auto& r : window_rings_) spans.push_back({r.data(), r.bytes()});
    spans.push_back({tap_committed_dev_.data(), tap_committed_dev_.bytes()});
    return spans;
}

std::vector<DeviceSpan> DeepSeekDSpark::checkpoint_write_spans() {
    std::vector<DeviceSpan> spans;
    spans.reserve(window_rings_.size() + 1);
    for (auto& r : window_rings_) spans.push_back({r.data(), r.bytes()});
    spans.push_back({tap_committed_dev_.data(), tap_committed_dev_.bytes()});
    return spans;
}

bool DeepSeekDSpark::adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream /*stream*/) {
    ctx_tokens_.assign(ctx_tokens.begin(), ctx_tokens.end());
    committed_pos_ = static_cast<int>(ctx_tokens.size());
    return true;
}

draft::Proposal DeepSeekDSpark::override_proposal(std::span<const int32_t> tokens, Stream stream) {
    const int count = std::clamp(static_cast<int>(tokens.size()), 0, max_draft_tokens_);
    DSparkStepMeta meta{};
    meta.n_out = count;
    meta.ring_slots = ring_slots_;
    for (int i = 0; i < count; ++i) {
        meta.override_tokens[static_cast<std::size_t>(i)] = tokens[static_cast<std::size_t>(i)];
    }
    upload_step_meta(meta, stream);
    const auto* meta_dev_ptr = static_cast<const DSparkStepMeta*>(
        mapped_meta_ ? mapped_meta_.device_ptr() : meta_dev_.data());
    if (count > 0) {
        CUDA_CHECK(cudaMemcpyAsync(prop_tokens_dev_.data(), meta_dev_ptr->override_tokens.data(),
                                   static_cast<std::size_t>(count) * sizeof(int32_t),
                                   cudaMemcpyDeviceToDevice, stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(prop_count_dev_.data(), &meta_dev_ptr->n_out, sizeof(int32_t),
                               cudaMemcpyDeviceToDevice, stream));
    return draft::Proposal{
        .mode = draft::Mode::greedy_only,
        .tokens_dev = static_cast<const int32_t*>(prop_tokens_dev_.data()),
        .logits_dev = nullptr,
        .confidences_dev = nullptr,
        .count_dev = static_cast<const int32_t*>(prop_count_dev_.data()),
        .logits_stride_elems = 0,
        .max_tokens = max_draft_tokens_,
        .host_count = count,
    };
}

namespace {

class HybridDSpark final : public models::SuffixHybridMixin<DeepSeekDSpark> {
  public:
    HybridDSpark(std::unique_ptr<DSparkWeights> weights, const draft::SharedWeights& shared,
                 const draft::Settings& settings, const gpu::Facts& facts,
                 const gpu::Paths& paths, int max_ctx_tokens, Stream stream)
        : SuffixHybridMixin("seppia.deepseek.hybrid_dspark.v1", settings, max_ctx_tokens,
                            k_image_token_id, std::move(weights), shared, settings, facts, paths,
                            stream) {}

    std::string_view display_name() const noexcept override { return "deepseek-dspark-hybrid"; }

    draft::Proposal propose(int32_t anchor_token, int token_pos, float temperature, uint64_t seed,
                            Stream stream) override {
        if (token_pos > 0) {
            solo_suffix().append(token_pos - 1, std::span<const int32_t>(&anchor_token, 1));
        }
        if (const auto sm = strong_suffix_match(temperature); sm.has_value() && sm->count > 0) {
            return inner_.override_proposal(
                std::span<const int32_t>(sm->tokens, static_cast<std::size_t>(sm->count)), stream);
        }
        return inner_.propose(anchor_token, token_pos, temperature, seed, stream);
    }

    draft::Proposal advance(std::span<const int32_t> verified_tokens,
                            const int32_t* verified_tokens_dev,
                            const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                            float temperature, uint64_t seed, Stream stream) override {
        if (!verified_tokens.empty()) {
            solo_suffix().append(first_verified_pos, verified_tokens);
        }
        return inner_.advance(verified_tokens, verified_tokens_dev, verified_taps_bf16_dev,
                              first_verified_pos, temperature, seed, stream);
    }
};

}  // namespace

std::unique_ptr<draft::Drafter> make_hybrid_dspark(std::unique_ptr<DSparkWeights> weights,
                                                   const draft::SharedWeights& shared,
                                                   const draft::Settings& settings,
                                                   const gpu::Facts& facts,
                                                   const gpu::Paths& paths, int max_ctx_tokens,
                                                   Stream stream) {
    return std::make_unique<HybridDSpark>(std::move(weights), shared, settings, facts, paths,
                                          max_ctx_tokens, stream);
}

}  // namespace seppia::models::deepseek
