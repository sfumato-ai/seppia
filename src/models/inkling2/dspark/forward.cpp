#include "models/common/spec/suffix_hybrid.h"
#include "models/common/spec/suffix_drafter.h"
#include "models/inkling2/dspark.h"

#include "mem/admission.h"
#include "core/check.h"
#include "cuda/check.h"
#include "cuda/graph.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "models/common/spec/suffix.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace seppia::draft {
namespace {

namespace kd = kernels::draft;
namespace kdense = kernels::dense;

template <class EmitFn>
void launch_or_recapture_dspark(cuda::Graph& g, bool use_graphs, Stream stream,
                                const char* reason, EmitFn&& emit) {
    if (!use_graphs) {
        emit();
        return;
    }
    if (!g.is_ready()) {
        try {
            g.capture(stream, emit);
            g.instantiate(stream);
        } catch (const admission::Exhausted&) {
            g.reset();
            cuda::trim_device_mem_pools(stream);
            perf::state().note("dspark_graph_recapture_eager", reason);
            emit();
            return;
        }
    }
    try {
        g.launch(stream);
    } catch (const admission::Exhausted&) {
        const bool already_launched = g.has_replayed();
        g.reset();
        cuda::trim_device_mem_pools(stream);
        perf::state().note("dspark_graph_recapture_eager", reason);
        if (!already_launched) emit();
    }
}

constexpr float k_default_min_confidence = 0.8f;

}  // namespace

void Dspark::reset(Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    for (const Layer& L : layers_) {
        if (L.ctx_pos != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(L.ctx_pos, 0xff,
                                       static_cast<std::size_t>(window_) * sizeof(int32_t), stream));
        }
    }
    length_ = 0;
    has_seed_ = false;
    set_context_rows(0, stream);
}

void Dspark::ensure_seed(uint64_t seed, Stream stream) {
    if (!has_seed_ || active_seed_ != seed) {
        kd::set_seed(params_, seed, stream);
        active_seed_ = seed;
        has_seed_ = true;
    }
}

void Dspark::fold_shortlist_rows(int dst_row, int count, Stream stream) {
    for (int r = 0; r < count; r += k_commit_piece) {
        const int n = std::min(k_commit_piece, count - r);
        weights::Dense slice = shared_.unembed;
        slice.rows = n;
        slice.row_map = short_map_ + dst_row + r;
        kdense::dequant_rows(slice, ctx_c_, stream);
        if (!arch_.is_prod()) {
            CUDA_CHECK(cudaMemcpyAsync(
                short_w_bf16_ + static_cast<std::size_t>(dst_row + r) * hidden_, ctx_c_,
                static_cast<std::size_t>(n) * static_cast<std::size_t>(hidden_) * sizeof(uint16_t),
                cudaMemcpyDeviceToDevice, stream));
            kd::dyn::fold_head(ctx_c_, n, hw_, hb_,
                               static_cast<uint16_t*>(fold_w_) +
                                   static_cast<std::size_t>(dst_row + r) * rank_,
                               fold_b_ + dst_row + r, hidden_, rank_, stream);
            continue;
        }
        if (use_int4_ && short_i4_.nibbles != nullptr) {
            kd::quantize_int4_g64_at(ctx_c_, dst_row + r, n, k_hidden, short_i4_, stream);
        }
        if (fold_s_ != nullptr) {
            kd::fold_head(ctx_c_, nullptr, n, hw_, hb_, ctx_kv_, fold_b_ + dst_row + r, stream);
            kdense::quantize_int8_rows(
                ctx_kv_, n, kd::k_rank,
                static_cast<uint8_t*>(fold_w_) + std::size_t(dst_row + r) * kd::k_rank,
                fold_s_ + dst_row + r, stream);
        } else {
            kd::fold_head(ctx_c_, nullptr, n, hw_, hb_,
                          static_cast<uint16_t*>(fold_w_) + std::size_t(dst_row + r) * kd::k_rank,
                          fold_b_ + dst_row + r, stream);
        }
    }
}

std::byte* Dspark::acquire_note_stage() {
    if (note_inflight_) {
        cuda::sync_stage(note_done_);
        note_inflight_ = false;
    }
    return note_stage_pinned_.has_value() ? note_stage_pinned_->data() : note_stage_fallback_.data();
}

void Dspark::upload_w1_and_map(std::span<const int32_t> ids, int row, int new_total_rows,
                               Stream stream) {
    if (ids.empty()) return;
    const auto* w1_all = static_cast<const uint16_t*>(w1_host_.data());
    const auto r_sz = static_cast<std::size_t>(rank_);

    std::size_t off = 0;
    while (off < ids.size()) {
        std::byte* stage_base = acquire_note_stage();
        auto* stage_ids = reinterpret_cast<int32_t*>(stage_base + k_note_ids_off);
        auto* stage_seg = reinterpret_cast<int32_t*>(stage_base + k_note_seg_off);
        auto* stage_w1 = reinterpret_cast<uint16_t*>(stage_base + k_note_w1_off);
        const std::size_t take = std::min<std::size_t>(k_note_stage_tokens, ids.size() - off);
        for (std::size_t i = 0; i < take; ++i) {
            const int32_t tok = ids[off + i];
            stage_ids[i] = tok;
            std::memcpy(stage_w1 + i * r_sz, w1_all + std::size_t(tok) * r_sz,
                        r_sz * sizeof(uint16_t));
        }
        const std::size_t dst_row = std::size_t(row) + off;
        CUDA_CHECK(cudaMemcpyAsync(short_map_ + dst_row, stage_ids, take * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(w1_rows_ + dst_row * r_sz, stage_w1,
                                   take * r_sz * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
        if (off + take == ids.size()) {
            stage_seg[0] = 0;
            stage_seg[1] = new_total_rows;
            stage_seg[2] = 0;
            CUDA_CHECK(cudaMemcpyAsync(seg_short_, stage_seg, 3 * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
        }
        note_done_.record(stream);
        note_inflight_ = true;
        kd::scatter_tok_rows(short_map_ + dst_row, static_cast<int>(dst_row),
                             static_cast<int>(take), tok_to_row_, stream);
        fold_shortlist_rows(static_cast<int>(dst_row), static_cast<int>(take), stream);
        off += take;
    }
}

void Dspark::set_context_rows(int rows, Stream stream) {
    if (rows >= short_extra_count_) return;
    const int prev = short_extra_count_;
    kd::clear_tok_rows(short_map_ + short_k_ + rows, prev - rows, tok_to_row_, stream);
    for (std::size_t i = static_cast<std::size_t>(rows); i < short_extra_.size(); ++i) {
        short_in_[static_cast<std::size_t>(short_extra_[i])] = 0;
    }
    short_extra_.resize(static_cast<std::size_t>(rows));
    short_extra_count_ = rows;

    auto* stage_seg = reinterpret_cast<int32_t*>(acquire_note_stage() + k_note_seg_off);
    stage_seg[0] = 0;
    stage_seg[1] = short_k_ + rows;
    stage_seg[2] = 0;
    CUDA_CHECK(cudaMemcpyAsync(seg_short_, stage_seg, 3 * sizeof(int32_t), cudaMemcpyHostToDevice,
                               stream));
    note_done_.record(stream);
    note_inflight_ = true;

    for (int i = 0; i < k_gamma; ++i) {
        kd::fill_f32(base_ + std::size_t(i) * short_head_.rows + short_k_ + rows,
                     static_cast<std::size_t>(context_rows_ - rows),
                     -std::numeric_limits<float>::infinity(), stream);
    }
}

void Dspark::note_tokens(std::span<const int32_t> tokens, Stream stream) {
    add_scratch_.clear();
    for (int32_t raw : tokens) {
        const int32_t tok = sanitize_token_id(raw, image_placeholder_id_);
        if (tok >= 0 && tok < vocab_ && !short_in_[static_cast<std::size_t>(tok)] &&
            short_extra_count_ + static_cast<int>(add_scratch_.size()) < context_rows_) {
            short_in_[static_cast<std::size_t>(tok)] = 1;
            add_scratch_.push_back(tok);
        }
    }
    if (add_scratch_.empty()) return;
    const int row = short_k_ + short_extra_count_;
    short_extra_.insert(short_extra_.end(), add_scratch_.begin(), add_scratch_.end());
    short_extra_count_ += static_cast<int>(add_scratch_.size());
    upload_w1_and_map(add_scratch_, row, short_k_ + short_extra_count_, stream);
}

void Dspark::mark_global_written(int begin_pos, int end_pos) noexcept {
    if (!has_checkpoint_ || checkpoint_clobbered_ || end_pos <= begin_pos) return;
    const int live = std::min(checkpoint_length_, ctx_);
    checkpoint_clobbered_ = end_pos - begin_pos >= ctx_ || (begin_pos % ctx_) < live ||
                            (begin_pos / ctx_) != ((end_pos - 1) / ctx_);
}

int Dspark::bucket_index_for(int pos) const noexcept {
    for (std::size_t i = 0; i < bucket_graphs_.size(); ++i) {
        if (bucket_graphs_[i].bucket >= pos + k_block) return static_cast<int>(i);
    }
    return -1;
}

std::size_t Dspark::checkpoint_total_bytes() const noexcept {
    return checkpoint_head_bytes() + 2 * std::size_t(ctx_) * global_slot_bytes();
}

void Dspark::project_wkv_all(Stream stream) {
    if (!arch_.is_prod()) {
        const int kv2 = 2 * kv_dim_;
        const int row_stride = kd::k_layers * kv2;
        const auto* wbase = static_cast<const uint16_t*>(wkv_all_.data);
        for (int l = 0; l < kd::k_layers; ++l) {
            kernels::blas::bf16_gemm(
                commit_xin_ + static_cast<std::size_t>(l) * k_block * hidden_, hidden_,
                wbase + static_cast<std::size_t>(l) * kv2 * hidden_, hidden_,
                commit_kv_ + static_cast<std::size_t>(l) * kv2, row_stride, true, k_block, kv2,
                hidden_, blas_ws_, k_blas_ws_bytes, stream, paths_.prefill_gemm, facts_.sms);
        }
        return;
    }
    if (use_int4_) {
        kd::gemv_int4_g64(commit_xin_, wkv_all_i4_, commit_kv_, 3, stream, enable_pdl_);
    } else {
        const weights::Q8WorkspaceView q8_ws{shared_.q8_workspace_dev, shared_.q8_workspace_bytes};
        kdense::proj(commit_xin_, k_block, wkv_all_, seg_kv_, 3, commit_kv_, facts_, paths_, stream,
                     q8_ws);
    }
}

void Dspark::run_small_commit(Stream stream) {
    if (!arch_.is_prod()) {
        kd::dyn::commit_mix(params_, alpha_, ctx_layers_, f_norm_, hidden_, commit_xin_, f_rnn_,
                            stream);
        project_wkv_all(stream);
        kd::dyn::commit_store(commit_kv_, params_, ctx_layers_, kv_heads_, head_dim_, stream);
        return;
    }
    kd::commit_mix(params_, alpha_, ctx_layers_, f_norm_, commit_xin_, f_rnn_, stream, enable_pdl_);
    project_wkv_all(stream);
    kd::commit_store(commit_kv_, params_, ctx_layers_, stream, enable_pdl_);
}

void Dspark::commit_taps(const uint16_t* taps_bf16_dev, int rows, int start_pos, Stream stream) {
    if (rows <= 0) return;
    SEPPIA_CHECK(taps_bf16_dev != nullptr && start_pos >= 0,
                 "draft::dspark: invalid taps pointer or start_pos");
    if (rows <= k_block) {
        kd::set_commit(params_, taps_bf16_dev, rows, start_pos, stream);
        launch_or_recapture_dspark(commit_graph_, use_cuda_graphs_, stream,
                                   "vram pressure during dspark commit",
                                   [&] { run_small_commit(stream); });
    } else {
        kd::set_commit_start(params_, start_pos, stream);
        for (int l = 0; l < kd::k_layers; ++l) {
            const Layer& L = layers_[static_cast<std::size_t>(l)];
            const uint16_t* wkv = L.wkv_ctx;
            if (wkv == nullptr) {
                const int w0 = l * 2 * kv_dim_;
                if (!arch_.is_prod()) {
                    wkv = static_cast<const uint16_t*>(wkv_all_.data) +
                          static_cast<std::size_t>(w0) * hidden_;
                } else if (use_int4_) {
                    kd::dequant_int4_g64_rows(wkv_all_i4_, w0, 2 * kv_dim_, wkv_tmp_, stream);
                    wkv = wkv_tmp_;
                } else {
                    weights::Dense slice = wkv_all_;
                    slice.data =
                        static_cast<const uint8_t*>(wkv_all_.data) + std::size_t(w0) * hidden_;
                    slice.scales = static_cast<const float*>(wkv_all_.scales) + w0;
                    slice.rows = 2 * kv_dim_;
                    kdense::dequant_rows(slice, wkv_tmp_, stream);
                    wkv = wkv_tmp_;
                }
            }
            const int ring_slots = is_local_layer(l) ? window_ : ctx_;
            const int first_keep = is_local_layer(l) ? std::max(0, rows - ring_slots) : 0;
            for (int r0 = first_keep; r0 < rows; r0 += k_commit_piece) {
                const int take = std::min(k_commit_piece, rows - r0);
                if (!arch_.is_prod()) {
                    kd::dyn::mix_rmsnorm(taps_bf16_dev + std::size_t(r0) * 4 * hidden_, take,
                                         alpha_ + 4 * l, L.ctx_norm, hidden_, ctx_c_, stream);
                    kd::bf16_gemm(ctx_c_, take, wkv, 2 * kv_dim_, hidden_, ctx_kv_, blas_ws_,
                                  k_blas_ws_bytes, stream);
                    kd::dyn::ctx_kv_store(ctx_kv_, take, params_, r0,
                                          take - std::min(take, ring_slots), L.k_norm_ctx, L.k_ctx,
                                          L.v_ctx, !is_local_layer(l) && k_global_fp8, ring_slots,
                                          L.ctx_pos, kv_heads_, head_dim_, stream);
                } else {
                    kd::mix_rmsnorm(taps_bf16_dev + std::size_t(r0) * 4 * k_hidden, take,
                                    alpha_ + 4 * l, L.ctx_norm, ctx_c_, stream, enable_pdl_);
                    kd::bf16_gemm(ctx_c_, take, wkv, 2 * kd::k_kv_dim, k_hidden, ctx_kv_, blas_ws_,
                                  k_blas_ws_bytes, stream);
                    kd::ctx_kv_store(ctx_kv_, take, params_, r0, take - std::min(take, ring_slots),
                                     L.k_norm_ctx, L.k_ctx, L.v_ctx,
                                     !is_local_layer(l) && k_global_fp8, ring_slots, L.ctx_pos,
                                     stream, enable_pdl_);
                }
            }
        }
        if (!arch_.is_prod()) {
            kd::dyn::mix_rmsnorm(taps_bf16_dev + std::size_t(rows - 1) * 4 * hidden_, 1,
                                 alpha_ + 12, f_norm_, hidden_, f_rnn_, stream);
        } else {
            kd::mix_rmsnorm(taps_bf16_dev + std::size_t(rows - 1) * 4 * k_hidden, 1, alpha_ + 12,
                            f_norm_, f_rnn_, stream, enable_pdl_);
        }
    }
    mark_global_written(start_pos, start_pos + rows);
    length_ = start_pos + rows;
}

void Dspark::run_draft(int bucket, bool tree_mode, Stream stream) {
    if (!arch_.is_prod()) {
        kd::dyn::embed_block(static_cast<const uint16_t*>(shared_.embed.data),
                             shared_.embed_norm_dev, mask_embed_, layers_[0].in_norm, params_,
                             hidden_, res_, xn_, picks_, stream);
        run_layers(bucket, tree_mode, stream);
        return;
    }
    kd::embed_block(static_cast<const uint16_t*>(shared_.embed.data), shared_.embed_norm_dev,
                    mask_embed_, layers_[0].in_norm, params_, res_, xn_, picks_, stream,
                    enable_pdl_);
    run_layers(bucket, tree_mode, stream);
}

void Dspark::clear_caches() {
    if (note_inflight_) {
        cuda::sync_stage(note_done_);
        note_inflight_ = false;
    }
    if (activity_armed_ && activity_done_) {
        cuda::sync_setup(activity_done_);
        activity_armed_ = false;
    }
    cuda::release_graphs_and_trim(nullptr, [&] {
        commit_graph_.destroy_handles();
        for (auto& bg : bucket_graphs_) {
            bg.draft.destroy_handles();
            bg.draft_tree.destroy_handles();
            bg.advance.destroy_handles();
        }
    });
}

void Dspark::launch_draft(int pos, float temperature, Stream stream) {
    mark_global_written(pos, pos + k_block);
    const bool tree_mode = (temperature <= 0.0f) && native_tree_enabled_at(pos);
    const int idx = bucket_index_for(pos);
    if (idx >= 0) {
        auto& bg = bucket_graphs_[static_cast<std::size_t>(idx)];
        auto& g = tree_mode ? bg.draft_tree : bg.draft;
        const int b = bg.bucket;
        launch_or_recapture_dspark(g, use_cuda_graphs_, stream,
                                   "vram pressure during dspark draft",
                                   [&] { run_draft(b, tree_mode, stream); });
    } else {
        run_draft(ctx_, tree_mode, stream);
    }
}

void Dspark::run_advance(int bucket, Stream stream) {
    if (!arch_.is_prod()) {
        kd::dyn::round_begin(params_, round_, alpha_, ctx_layers_, f_norm_,
                             static_cast<const uint16_t*>(shared_.embed.data),
                             shared_.embed_norm_dev, mask_embed_, layers_[0].in_norm, hidden_,
                             commit_xin_, f_rnn_, res_, xn_, picks_, stream);
        project_wkv_all(stream);
        kd::dyn::commit_store(commit_kv_, params_, ctx_layers_, kv_heads_, head_dim_, stream);
        run_layers(bucket, tree_opt_in_ || bucket > k_tree_min_pos, stream);
        return;
    }
    kd::round_begin(params_, round_, alpha_, ctx_layers_, f_norm_,
                    static_cast<const uint16_t*>(shared_.embed.data), shared_.embed_norm_dev,
                    mask_embed_, layers_[0].in_norm, commit_xin_, f_rnn_, res_, xn_, picks_, stream,
                    enable_pdl_);
    project_wkv_all(stream);
    kd::commit_store(commit_kv_, params_, ctx_layers_, stream, enable_pdl_);
    run_layers(bucket, tree_opt_in_ || bucket > k_tree_min_pos, stream);
}

bool Dspark::has_round_binding(const RoundBinding& in) const noexcept {
    if (!round_bound_ || round_.num_widths != in.num_widths || round_.width_dev != in.width_dev ||
        round_.accepted_dev != in.accepted_dev || round_.next_greedy_dev != in.next_greedy_dev ||
        round_.next_sampled_dev != in.next_sampled_dev) {
        return false;
    }
    for (int i = 0; i < in.num_widths; ++i) {
        if (round_.widths[i] != in.widths[i] || round_.taps_bf16[i] != in.taps_bf16[i]) {
            return false;
        }
    }
    return true;
}

void Dspark::bind_round(const RoundBinding& in, Stream stream) {
    static_assert(k_max_round_widths == kd::k_max_round_widths);
    SEPPIA_CHECK(in.num_widths >= 1 && in.num_widths <= kd::k_max_round_widths,
                 "draft::dspark::bind_round: invalid width count");
    for (auto& bg : bucket_graphs_) bg.advance.reset();
    round_ = kd::RoundInputs{};
    round_.num_widths = in.num_widths;
    for (int i = 0; i < in.num_widths; ++i) {
        round_.widths[i] = in.widths[i];
        round_.taps_bf16[i] = in.taps_bf16[i];
    }
    round_.width_dev = in.width_dev;
    round_.accepted_dev = in.accepted_dev;
    round_.next_greedy_dev = in.next_greedy_dev;
    round_.next_sampled_dev = in.next_sampled_dev;
    round_bound_ = true;
    if (!use_cuda_graphs_) return;
    for (auto& bg : bucket_graphs_) {
        const int b = bg.bucket;
        bg.advance.capture(stream, [&] { run_advance(b, stream); });
        bg.advance.instantiate(stream);
    }
    cuda::sync_setup(stream);
}

Proposal Dspark::advance_device(int round_start_pos, Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    SEPPIA_CHECK(round_bound_, "draft::dspark::advance_device: round not bound");
    mark_global_written(round_start_pos, round_start_pos + 2 * k_block);
    const int idx = bucket_index_for(round_start_pos + k_block);
    if (idx >= 0) {
        auto& bg = bucket_graphs_[static_cast<std::size_t>(idx)];
        const int b = bg.bucket;
        launch_or_recapture_dspark(bg.advance, use_cuda_graphs_, stream,
                                   "vram pressure during dspark advance",
                                   [&] { run_advance(b, stream); });
    } else {
        run_advance(ctx_, stream);
    }
    return make_proposal();
}

void Dspark::finish_overlapped(std::span<const int32_t> tokens, int committed_rows, Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    length_ += committed_rows;
    if (!tokens.empty()) note_tokens(tokens, stream);
}

void Dspark::run_layers(int bucket, bool tree_mode, Stream stream) {
    if (!arch_.is_prod()) {
        for (int l = 0; l < kd::k_layers; ++l) {
            const Layer& L = layers_[static_cast<std::size_t>(l)];
            const bool local = is_local_layer(l);
            kernels::blas::bf16_gemm(xn_, hidden_, L.qkv.data, hidden_, qkv_out_, qkv_rows_, true,
                                     k_block, qkv_rows_, hidden_, blas_ws_, k_blas_ws_bytes, stream,
                                     paths_.prefill_gemm, facts_.sms);
            kd::dyn::qkv_rope(qkv_out_, L.q_norm, L.k_norm, params_, q_, L.k_ctx, L.v_ctx,
                              !local && k_global_fp8, local, ctx_, q_heads_, kv_heads_, head_dim_,
                              window_, stream);
            kd::dyn::block_attention(q_, L.k_ctx, L.v_ctx, local ? local_slots_ : bucket,
                                     L.ctx_pos, !local && k_global_fp8, params_, attn_o_, q_heads_,
                                     kv_heads_, head_dim_, window_, stream);
            kernels::blas::bf16_gemm(attn_o_, q_dim_, L.wo.data, q_dim_, delta_, hidden_, true,
                                     k_block, hidden_, q_dim_, blas_ws_, k_blas_ws_bytes, stream,
                                     paths_.prefill_gemm, facts_.sms);
            kd::dyn::add_rmsnorm(res_, delta_, L.post_norm, xn_, k_block, hidden_, stream);
            kernels::blas::bf16_gemm(xn_, hidden_, L.gate_up.data, hidden_, gu_out_, 2 * inter_,
                                     true, k_block, 2 * inter_, hidden_, blas_ws_, k_blas_ws_bytes,
                                     stream, paths_.prefill_gemm, facts_.sms);
            kd::silu_mul(gu_out_, k_block, inter_, act_, stream, false);
            kernels::blas::bf16_gemm(act_, inter_, L.w_down.data, inter_, delta_, hidden_, true,
                                     k_block, hidden_, inter_, blas_ws_, k_blas_ws_bytes, stream,
                                     paths_.prefill_gemm, facts_.sms);
            kd::dyn::add_rmsnorm(
                res_, delta_, l < 2 ? layers_[static_cast<std::size_t>(l + 1)].in_norm : final_norm_,
                xn_, k_block, hidden_, stream);
        }
        const uint16_t* h = xn_ + hidden_;
        kernels::blas::bf16_gemm(h, hidden_, short_w_bf16_, hidden_, base_, short_head_.rows, true,
                                 k_gamma, short_head_.rows, hidden_, blas_ws_,
                                 k_blas_ws_bytes, stream, paths_.prefill_gemm, facts_.sms);
        kd::topk_candidates(base_, k_gamma, short_head_.rows, short_map_, cand_val_, cand_idx_,
                            cand_row_, topk_ws_, stream, false, seg_short_ + 1);
        kd::dyn::markov_pre(rnn_w_, h, f_rnn_, part_, hidden_, rank_, stream);
        const auto* w1_anchor = static_cast<const uint16_t*>(w1_host_.device_ptr());
        kd::dyn::markov_decode(rnn_w_, rnn_b_, w1_rows_, w1_anchor, tok_to_row_, part_,
                               static_cast<const uint16_t*>(fold_w_), fold_b_, cand_val_, cand_idx_,
                               cand_row_, state_, cand_logits_, picks_, prev_cand_, draft_logits_,
                               logits_stride_, tokens_, conf_, params_,
                               (tree_mode || emit_linear_tree_) ? tree_prop_ : nullptr, hidden_,
                               rank_, stream);
        return;
    }
    const weights::Q8WorkspaceView q8_ws{shared_.q8_workspace_dev, shared_.q8_workspace_bytes};
    for (int l = 0; l < kd::k_layers; ++l) {
        const Layer& L = layers_[static_cast<std::size_t>(l)];
        const bool local = is_local_layer(l);
        if (use_int4_) {
            kd::gemv_int4_g64(xn_, L.qkv_i4, qkv_out_, 1, stream, enable_pdl_);
        } else {
            kdense::proj(xn_, k_block, L.qkv, seg_qkv_, 1, qkv_out_, facts_, paths_, stream, q8_ws);
        }
        kd::qkv_rope(qkv_out_, L.q_norm, L.k_norm, params_, q_, L.k_ctx, L.v_ctx,
                     !local && k_global_fp8, local, ctx_, stream, enable_pdl_);
        kd::block_attention(q_, L.k_ctx, L.v_ctx, local ? k_local_slots : bucket, L.ctx_pos,
                            !local && k_global_fp8, params_, attn_ws_, attn_o_, stream,
                            enable_pdl_);
        if (use_int4_) {
            kd::gemv_int4_g64(attn_o_, L.wo_i4, delta_, 1, stream, enable_pdl_);
        } else {
            kdense::gemv(attn_o_, k_block, kd::k_q_dim, L.wo, delta_, facts_, paths_, stream,
                         q8_ws);
        }
        kd::add_rmsnorm(res_, delta_, L.post_norm, xn_, k_block, stream, enable_pdl_);
        if (use_int4_) {
            kd::gemv_int4_g64_silu(xn_, L.gate_up_i4, act_, stream, enable_pdl_);
            kd::gemv_int4_g64(act_, L.w_down_i4, delta_, 1, stream, enable_pdl_);
        } else {
            kdense::proj(xn_, k_block, L.gate_up, seg_gate_up_, 1, gu_out_, facts_, paths_, stream,
                         q8_ws);
            kd::silu_mul(gu_out_, k_block, inter_, act_, stream, enable_pdl_);
            kdense::gemv(act_, k_block, inter_, L.w_down, delta_, facts_, paths_, stream, q8_ws);
        }
        kd::add_rmsnorm(res_, delta_, l < 2 ? layers_[static_cast<std::size_t>(l + 1)].in_norm : final_norm_,
                        xn_, k_block, stream, enable_pdl_);
    }
    const uint16_t* h = xn_ + k_hidden;
    if (use_int4_ && short_i4_.nibbles != nullptr) {
        kd::gemv_int4_g64_m7(h, short_i4_, seg_short_ + 1, short_head_.rows, base_, stream,
                             enable_pdl_);
    } else {
        kdense::proj(h, k_gamma, short_head_, seg_short_, 1, base_, facts_, paths_, stream, q8_ws);
    }
    kd::topk_candidates(base_, k_gamma, short_head_.rows, short_map_, cand_val_, cand_idx_,
                        cand_row_, topk_ws_, stream, enable_pdl_, seg_short_ + 1);
    kd::markov_pre(rnn_w_, h, f_rnn_, part_, stream, enable_pdl_);
    const auto* w1_anchor = static_cast<const uint16_t*>(w1_host_.device_ptr());
    kd::markov_decode(rnn_w_, rnn_b_, w1_rows_, w1_anchor, tok_to_row_, part_, fold_w_, fold_s_,
                      fold_b_, cand_val_, cand_idx_, cand_row_, state_, latent_, cand_logits_,
                      picks_, prev_cand_, draft_logits_, k_logits_stride_elems, tokens_, conf_,
                      qstats_, params_, markov_bar_, markov_grid_ctas_, stream, enable_pdl_,
                      effective_min_confidence(),
                      (tree_mode || emit_linear_tree_) ? tree_prop_ : nullptr,
                      tree_mode ? tree_ws_ : nullptr);
}

void Dspark::note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                         int start_token_pos, Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    if (tokens.empty()) return;
    note_tokens(tokens, stream);
    commit_taps(taps_bf16_dev, static_cast<int>(tokens.size()), start_token_pos, stream);
}

Proposal Dspark::propose(int32_t anchor_token, int token_pos, float temperature, uint64_t seed,
                         Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    const int32_t safe_anchor = sanitize_token_id(anchor_token, image_placeholder_id_);
    SEPPIA_CHECK(safe_anchor >= 0 && safe_anchor < vocab_,
                 "draft::dspark::propose: anchor out of range");
    SEPPIA_CHECK(token_pos >= 0, "draft::dspark::propose: negative token_pos");
    ensure_seed(seed, stream);
    kd::set_inputs(params_, safe_anchor, token_pos, temperature, stream);
    launch_draft(token_pos, temperature, stream);
    return make_proposal();
}

Proposal Dspark::advance(std::span<const int32_t> verified_tokens,
                         const int32_t* verified_tokens_dev,
                         const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                         float temperature, uint64_t seed, Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    SEPPIA_CHECK(!verified_tokens.empty(), "draft::dspark::advance: verified_tokens is empty");
    SEPPIA_CHECK(first_verified_pos >= 1, "draft::dspark::advance: first_verified_pos must be >= 1");
    SEPPIA_CHECK(verified_taps_bf16_dev != nullptr, "draft::dspark::advance: null verified taps");

    const int commit_rows = static_cast<int>(verified_tokens.size());
    const int commit_start = first_verified_pos - 1;
    const int next_pos = commit_start + commit_rows;

    note_tokens(verified_tokens, stream);
    ensure_seed(seed, stream);
    commit_taps(verified_taps_bf16_dev, commit_rows, commit_start, stream);

    if (verified_tokens_dev != nullptr) {
        kd::set_inputs(params_, 0, next_pos, temperature, stream);
        CUDA_CHECK(cudaMemcpyAsync(&params_->anchor, verified_tokens_dev + (commit_rows - 1),
                                   sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
    } else {
        const int32_t safe_anchor = sanitize_token_id(verified_tokens.back(), image_placeholder_id_);
        SEPPIA_CHECK(safe_anchor >= 0 && safe_anchor < vocab_,
                     "draft::dspark::advance: anchor out of range");
        kd::set_inputs(params_, safe_anchor, next_pos, temperature, stream);
    }

    launch_draft(next_pos, temperature, stream);
    return make_proposal();
}

void Dspark::finish_round(std::span<const int32_t> accepted_tokens,
                          const int32_t* accepted_tokens_dev,
                          const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                          Stream stream) {
    (void)accepted_tokens_dev;
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    SEPPIA_CHECK(first_accepted_pos >= 1,
                 "draft::dspark::finish_round: first_accepted_pos must be >= 1");
    SEPPIA_CHECK(verified_taps_bf16_dev != nullptr,
                 "draft::dspark::finish_round: null verified taps");
    if (!accepted_tokens.empty()) note_tokens(accepted_tokens, stream);
    const int commit_rows = static_cast<int>(accepted_tokens.size()) + 1;
    const int commit_start = first_accepted_pos - 1;
    commit_taps(verified_taps_bf16_dev, commit_rows, commit_start, stream);
}

void Dspark::transfer_checkpoint(bool save, bool transfer_global, int token_len, Stream stream) {
    std::size_t off = 0;
    auto copy_ckpt = [&](void* dev, std::size_t bytes) {
        if (bytes > 0) {
            void* dst = save ? static_cast<void*>(checkpoint_buf_ + off) : dev;
            const void* src = save ? dev : static_cast<const void*>(checkpoint_buf_ + off);
            CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, stream));
        }
        off += bytes;
    };
    for (int l : {0, 2}) {
        copy_ckpt(layers_[static_cast<std::size_t>(l)].k_ctx, local_ring_bytes());
        copy_ckpt(layers_[static_cast<std::size_t>(l)].v_ctx, local_ring_bytes());
    }
    for (int l : {0, 2}) {
        copy_ckpt(layers_[static_cast<std::size_t>(l)].ctx_pos,
                  static_cast<std::size_t>(window_) * sizeof(int32_t));
    }
    copy_ckpt(f_rnn_, static_cast<std::size_t>(hidden_) * sizeof(uint16_t));
    if (transfer_global) {
        const std::size_t live = std::size_t(std::min(token_len, ctx_)) * global_slot_bytes();
        if (live > 0) {
            void* k_buf = checkpoint_buf_ + off;
            void* v_buf = checkpoint_buf_ + off + std::size_t(ctx_) * global_slot_bytes();
            CUDA_CHECK(cudaMemcpyAsync(save ? k_buf : layers_[1].k_ctx,
                                       save ? layers_[1].k_ctx : k_buf, live, cudaMemcpyDefault,
                                       stream));
            CUDA_CHECK(cudaMemcpyAsync(save ? v_buf : layers_[1].v_ctx,
                                       save ? layers_[1].v_ctx : v_buf, live, cudaMemcpyDefault,
                                       stream));
        }
    }
}

void Dspark::save_checkpoint(Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    transfer_checkpoint(true, true, length_, stream);
    has_checkpoint_ = true;
    checkpoint_length_ = length_;
    checkpoint_clobbered_ = false;
    checkpoint_extra_ = short_extra_;
}

void Dspark::restore_checkpoint(Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    SEPPIA_CHECK(has_checkpoint_, "draft::dspark::restore_checkpoint: no saved checkpoint");
    transfer_checkpoint(false, checkpoint_clobbered_, checkpoint_length_, stream);
    length_ = checkpoint_length_;
    checkpoint_clobbered_ = false;
    has_seed_ = false;

    const bool is_prefix =
        short_extra_.size() >= checkpoint_extra_.size() &&
        std::equal(checkpoint_extra_.begin(), checkpoint_extra_.end(), short_extra_.begin());
    set_context_rows(is_prefix ? static_cast<int>(checkpoint_extra_.size()) : 0, stream);
    if (!is_prefix && !checkpoint_extra_.empty()) {
        note_tokens(checkpoint_extra_, stream);
    }
}

std::vector<ConstDeviceSpan> Dspark::checkpoint_read_spans() const {
    return {ConstDeviceSpan{checkpoint_buf_, checkpoint_total_bytes(), 0, 1}};
}

std::vector<DeviceSpan> Dspark::checkpoint_write_spans() {
    return {DeviceSpan{checkpoint_buf_, checkpoint_total_bytes(), 0, 1}};
}

std::span<const int32_t> Dspark::context_tokens() const noexcept { return checkpoint_extra_; }

bool Dspark::adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) {
    const cuda::ActivityFence activity(activity_done_, activity_armed_, stream);
    has_checkpoint_ = true;
    checkpoint_length_ = ctx_;
    checkpoint_clobbered_ = true;
    checkpoint_extra_.assign(ctx_tokens.begin(), ctx_tokens.end());
    return true;
}

float Dspark::effective_min_confidence() const noexcept {
    return (min_confidence_explicit_ || std::fabs(min_confidence_ - k_default_min_confidence) > 1e-6f)
               ? min_confidence_
               : -1.0f;
}

}  // namespace seppia::draft


namespace seppia::draft {
namespace {

class HybridDrafter final : public models::SuffixHybridMixin<Dspark, DeviceDrafter> {
  public:
    HybridDrafter(const Settings& settings, const gpu::Facts& facts, bool use_cuda_graphs,
                  const std::filesystem::path& model_path, const SharedWeights& shared_weights,
                  int max_ctx_tokens, Stream stream, std::size_t vram_floor_bytes = 0,
                  const models::inkling2::ArchParams& arch =
                      models::inkling2::ArchParams::production())
        : SuffixHybridMixin("seppia.draft.hybrid.v1", settings, max_ctx_tokens,
                            arch.image_placeholder_token_id, settings, facts, use_cuda_graphs,
                            model_path, shared_weights, max_ctx_tokens, stream, false,
                            vram_floor_bytes, arch) {}

    void reset(Stream stream) override {
        SuffixHybridMixin::reset(stream);
        last_grafted_ = false;
    }

    Proposal propose(int32_t anchor_token, int token_pos, float temperature, uint64_t seed,
                     Stream stream) override {
        last_temperature_ = temperature;
        const int32_t safe = sanitize_token_id(anchor_token, placeholder_id_);
        solo_suffix().append(token_pos, std::span<const int32_t>(&safe, 1));
        Proposal prop = inner_.propose(anchor_token, token_pos, temperature, seed, stream);
        maybe_graft(stream);
        return prop;
    }

    Proposal advance(std::span<const int32_t> verified_tokens, const int32_t* verified_tokens_dev,
                     const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                     float temperature, uint64_t seed, Stream stream) override {
        last_temperature_ = temperature;
        solo_suffix().append(first_verified_pos, verified_tokens);
        Proposal prop = inner_.advance(verified_tokens, verified_tokens_dev,
                                       verified_taps_bf16_dev, first_verified_pos, temperature,
                                       seed, stream);
        maybe_graft(stream);
        return prop;
    }

    void finish_round(std::span<const int32_t> accepted_tokens, const int32_t* accepted_tokens_dev,
                      const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                      Stream stream) override {
        last_grafted_ = false;
        SuffixHybridMixin::finish_round(accepted_tokens, accepted_tokens_dev,
                                        verified_taps_bf16_dev, first_accepted_pos, stream);
    }

    void restore_checkpoint(Stream stream) override {
        SuffixHybridMixin::restore_checkpoint(stream);
        last_grafted_ = false;
    }

    bool adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) override {
        if (!SuffixHybridMixin::adopt_checkpoint(ctx_tokens, stream)) return false;
        last_grafted_ = false;
        return true;
    }

    const kd::TreeProposal* tree_proposal_dev() const noexcept override {
        return inner_.tree_proposal_dev();
    }
    bool native_tree_enabled_at(int pos) const noexcept override {
        return last_grafted_ || inner_.native_tree_enabled_at(pos);
    }
    bool has_round_binding(const RoundBinding& in) const noexcept override {
        return inner_.has_round_binding(in);
    }
    void bind_round(const RoundBinding& in, Stream stream) override {
        inner_.bind_round(in, stream);
    }
    Proposal advance_device(int round_start_pos, Stream stream) override {
        return inner_.advance_device(round_start_pos, stream);
    }
    void finish_overlapped(std::span<const int32_t> tokens, int committed_rows,
                           Stream stream) override {
        const int first_pos = inner_.length() + 1;
        inner_.finish_overlapped(tokens, committed_rows, stream);
        last_grafted_ = false;
        if (!tokens.empty()) {
            solo_suffix().append(first_pos, tokens);
            if (static_cast<int>(tokens.size()) == committed_rows) maybe_graft(stream);
        }
    }

  private:
    void maybe_graft(Stream stream) {
        last_grafted_ = false;
        if (inner_.max_tokens() < kd::k_gamma) return;
        const auto m = strong_suffix_match(last_temperature_);
        if (!m.has_value()) return;
        kd::SuffixGraft sg{};
        sg.count = std::min(m->count, kd::k_gamma);
        sg.match_len = m->match_len;
        sg.strong_upgrade = 1;
        for (int i = 0; i < sg.count; ++i) sg.tokens[i] = m->tokens[i];
        last_grafted_ = true;
        kd::tree_graft_suffix(inner_.mutable_tree_proposal_dev(), sg, stream,
                              inner_.pdl_enabled());
    }

    float last_temperature_ = 0.0f;
    bool last_grafted_ = false;
};

static_assert(!std::is_same_v<decltype(&HybridDrafter::clear_caches), void (Drafter::*)()>);

}  // namespace

std::unique_ptr<Drafter> make_inkling2_drafter(Kind kind, const Settings& settings,
                                               const gpu::Facts& facts, bool use_cuda_graphs,
                                               const std::filesystem::path& model_path,
                                               const SharedWeights& shared_weights,
                                               int max_ctx_tokens, Stream stream,
                                               std::size_t vram_floor_bytes,
                                               const models::inkling2::ArchParams& arch) {
    if (kind == Kind::dspark) {
        return std::make_unique<Dspark>(settings, facts, use_cuda_graphs, model_path,
                                        shared_weights, max_ctx_tokens, stream, false,
                                        vram_floor_bytes, arch);
    }
    if (kind == Kind::hybrid) {
        return std::make_unique<HybridDrafter>(settings, facts, use_cuda_graphs, model_path,
                                               shared_weights, max_ctx_tokens, stream,
                                               vram_floor_bytes, arch);
    }
    return nullptr;
}

}  // namespace seppia::draft
