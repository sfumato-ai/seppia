#include "nn/mla.h"

#include "core/check.h"
#include "cuda/check.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "kernels/rope/rope.h"
#include "nn/linear.h"
#include "nn/internal.h"
#include "nn/norm.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>

namespace seppia::nn {
namespace {

bool supports_fused_grouped_proj(weights::QuantFormat fmt) noexcept {
    return weights::has_cap(fmt, weights::QuantCap::grouped_proj);
}

kernels::rope::Params to_rope_params(const kernels::attn::mla::RopeSpec& r, int head_dim) noexcept {
    return kernels::rope::Params{
        .theta = r.theta,
        .head_dim = head_dim,
        .rotary_dim = r.rotary_dim,
        .scale = r.scale,
        .yarn_attn_scale = r.yarn_attn_scale,
        .yarn_beta_fast = r.yarn_beta_fast,
        .yarn_beta_slow = r.yarn_beta_slow,
        .orig_max_pos = r.orig_max_pos,
    };
}

}  // namespace

void DualLatentAttention::forward(Ctx& c, Tensor<const Bf16> x, DualLatentCacheView& cache,
                                  Tensor<Bf16> out, const MlaForwardArgs& args) const {
    const int pos_base = args.pos_base;
    const std::int32_t* const pos_dev = args.pos_dev;
    const std::int32_t* const external_selected_indices = args.external_selected_indices;
    std::int32_t* const out_selected_indices = args.out_selected_indices;
    const bool update_cache = args.update_cache;
    const std::uint8_t* const candidate_block_mask = args.candidate_block_mask;
    std::uint8_t* const out_candidate_block_mask = args.out_candidate_block_mask;
    const int candidate_mask_stride = args.candidate_mask_stride;
    const std::int64_t* const pos_i64_dev = args.pos_i64_dev;
    if (x.rows <= 0) return;
    if (x.cols != hidden || out.rows != x.rows || out.cols != hidden) {
        throw std::invalid_argument("DualLatentAttention::forward: shape mismatch");
    }

    const int tokens = x.rows;
    auto tmp = c.scope();
    const gpu::Facts& f = detail::resolve_facts(facts);
    const gpu::Paths& p = detail::resolve_paths(paths);

    auto q_low = c.alloc<Bf16>(tokens, q_lora_rank);
    auto q_buf = c.alloc<Bf16>(tokens, q_heads * head_dim);
    auto o_attn = c.alloc<Bf16>(tokens, q_heads * head_dim);
    auto o_grouped = c.alloc<Bf16>(tokens, o_groups * o_lora_rank);

    Tensor<Bf16> kv_lat{};
    Tensor<Bf16> comp_lat{};
    Tensor<Bf16> comp_kv_in{};
    Tensor<Bf16> comp_sc_in{};
    Tensor<Bf16> idx_k_unrot{};
    Tensor<std::int32_t> slot_dst_rows{};
    Tensor<std::int64_t> slot_comp_pos{};
    const bool use_mat_comp = is_kv_source && compress_kv_w.data != nullptr;
    const bool is_multi_slot = (cache.batch_slot_ids != nullptr);
    if (update_cache) {
        kv_lat = c.alloc<Bf16>(tokens, head_dim);
        if (is_kv_source) {
            comp_lat = c.alloc<Bf16>(tokens, head_dim);
            idx_k_unrot = c.alloc<Bf16>(tokens, indexer_head_dim);
            if (use_mat_comp) {
                comp_kv_in = c.alloc<Bf16>(tokens, head_dim);
                if (compress_gate_w_mat.data != nullptr) {
                    comp_sc_in = c.alloc<Bf16>(tokens, head_dim);
                }
            }
            if (c.is_measuring() || is_multi_slot) {
                slot_dst_rows = c.alloc<std::int32_t>(tokens, 1);
                slot_comp_pos = c.alloc<std::int64_t>(tokens, 1);
            }
        }
    }

    const int ratio = std::max(1, cache.compress_ratio);
    const int new_comp_est =
        (update_cache && is_kv_source &&
         (c.is_measuring() || cache.compressed_kv != nullptr || cache.resident_write.active() ||
          cache.resident_hooks != nullptr))
            ? ((pos_base + tokens) / ratio - pos_base / ratio)
            : 0;
    const int post_compress_len = cache.compress_len + std::max(0, new_comp_est);

    const bool run_indexer =
        is_index_source && external_selected_indices == nullptr &&
        (c.is_measuring() ||
         (cache.indexer_k != nullptr &&
          (post_compress_len > 0 || cache.compress_len_dev != nullptr)));
    Tensor<std::int32_t> local_sel{};
    std::int32_t* sel_dst = out_selected_indices;
    Tensor<Bf16> iq_buf{};
    Tensor<float> iw_buf{};
    Tensor<float> score_scratch{};
    int score_tile_tokens = tokens;
    constexpr std::size_t k_max_score_scratch_bytes = std::size_t{64} << 20;
    if (run_indexer) {
        if (sel_dst == nullptr) {
            local_sel = c.alloc<std::int32_t>(tokens, indexer_topk);
            sel_dst = local_sel.data;
        }
        iq_buf = c.alloc<Bf16>(tokens, indexer_heads * indexer_head_dim);
        iw_buf = c.alloc<float>(tokens, indexer_heads);
        if (c.is_measuring() || post_compress_len > indexer_topk ||
            cache.compress_len_dev != nullptr) {
            const int bound_len =
                (cache.compress_len_dev != nullptr && cache.max_compress_len > 0)
                    ? std::max(post_compress_len, cache.max_compress_len)
                    : post_compress_len;
            const int cap_len = std::max(bound_len, indexer_topk);
            const std::size_t row_bytes = static_cast<std::size_t>(cap_len) * sizeof(float);
            const int max_tile_tokens = std::max(
                1, static_cast<int>(k_max_score_scratch_bytes /
                                    std::max<std::size_t>(row_bytes, std::size_t{1})));
            score_tile_tokens = std::min(tokens, max_tile_tokens);
            score_scratch = c.alloc<float>(score_tile_tokens, cap_len);
        }
    }

    const auto make_linear = [&](const weights::Dense& w) -> Linear {
        return Linear{
            .w = w,
            .facts = &f,
            .paths = &p,
            .blas_workspace_bytes = blas_workspace_bytes,
            .prefer_a16_decode = args.prefer_a16_decode,
        };
    };

    const Linear lin_qa = make_linear(wq_a);
    const Linear lin_qb = make_linear(wq_b);
    const Linear lin_ob = make_linear(wo_b);
    lin_qa.forward(c, x, q_low);
    if (!c.is_measuring() && q_norm_w != nullptr) {
        RmsNorm<Bf16, float>{q_norm_w, rms_eps}.forward(c, q_low, q_low);
    }
    lin_qb.forward(c, q_low, q_buf);

    if (update_cache && wkv_a.data != nullptr) {
        make_linear(wkv_a).forward(c, x, kv_lat);
        if (!c.is_measuring() && kv_norm_w != nullptr) {
            RmsNorm<Bf16, float>{kv_norm_w, rms_eps}.forward(c, kv_lat, kv_lat);
        }
    }

    const bool has_comp_target = cache.compressed_kv != nullptr || cache.resident_write.active() ||
                                 cache.resident_hooks != nullptr;
    if (update_cache && is_kv_source && !kv_lat.empty() &&
        (c.is_measuring() || has_comp_target)) {
        const int prev_comp = cache.compress_len;
        const int new_comp = (pos_base + tokens) / ratio - pos_base / ratio;
        if (use_mat_comp) {
            make_linear(compress_kv_w).forward(c, x, comp_kv_in);
            if (ratio == 2 && compress_gate_w_mat.data != nullptr) {
                make_linear(compress_gate_w_mat).forward(c, x, comp_sc_in);
            }
        }
        if (!c.is_measuring()) {
            const kernels::attn::mla::KvResidentWrite* res_write_ptr =
                cache.resident_write.active() ? &cache.resident_write : nullptr;
            if (is_multi_slot) {
                kernels::attn::mla::CompressSlotsArgs csa{};
                csa.kv_bf16 = use_mat_comp ? comp_kv_in.data : kv_lat.data;
                csa.scores_bf16 = (use_mat_comp && ratio == 2) ? comp_sc_in.data : nullptr;
                csa.gate_w_f32 = compress_gate_w;
                csa.norm_w_f32 = compress_norm_w;
                csa.rms_eps = rms_eps;
                csa.count = tokens;
                csa.ratio = ratio;
                csa.batch_slot_ids = cache.batch_slot_ids;
                csa.compress_len_dev = cache.compress_len_dev;
                csa.post_compress_len_dev = cache.post_compress_len_mut_dev;
                csa.state_kv_base = cache.compress_state.state_kv;
                csa.state_score_base = cache.compress_state.state_score;
                csa.state_valid_base = cache.compress_state.state_valid;
                csa.state_kv_slot_stride_elems = cache.state_kv_slot_stride_elems;
                csa.state_score_slot_stride_elems = cache.state_score_slot_stride_elems;
                csa.out_bf16 = comp_lat.data;
                csa.out_dst_row_ids = slot_dst_rows.data;
                csa.out_comp_pos_i64 = slot_comp_pos.data;
                csa.scored = use_mat_comp;
                kernels::attn::mla::compress_pool_slots(csa, c.stream);

                if (indexer_wk.data != nullptr && cache.indexer_k != nullptr) {
                    make_linear(indexer_wk).forward(c, comp_lat, idx_k_unrot);
                    if (indexer_k_norm_w != nullptr) {
                        if (indexer_k_norm_b != nullptr) {
                            kernels::norm::layer_norm(detail::as_bf16(idx_k_unrot.data),
                                                      indexer_k_norm_w, indexer_k_norm_b, tokens,
                                                      indexer_head_dim, rms_eps,
                                                      detail::as_bf16(idx_k_unrot.data), c.stream);
                        } else {
                            kernels::norm::rms_norm(detail::as_bf16(idx_k_unrot.data),
                                                    indexer_k_norm_w, tokens, indexer_head_dim,
                                                    rms_eps, detail::as_bf16(idx_k_unrot.data),
                                                    c.stream);
                        }
                    }
                    kernels::attn::sparse_indexer::PackKArgs pargs{};
                    pargs.k_unrot_bf16 = idx_k_unrot.data;
                    pargs.count = tokens;
                    pargs.dst_row_ids = slot_dst_rows.data;
                    pargs.compress_ratio = ratio;
                    pargs.cache_out = cache.indexer_k;
                    pargs.block_table = cache.block_table;
                    pargs.page_tokens = cache.page_tokens;
                    pargs.batch_slot_ids = cache.batch_slot_ids;
                    pargs.block_table_stride = cache.block_table_stride;
                    pargs.rope = rope;
                    pargs.kv_format = cache.kv_format;
                    kernels::attn::sparse_indexer::pack_k_mxfp4(pargs, c.stream);
                }

                kernels::rope::Args comp_r{};
                comp_r.q = detail::as_bf16(comp_lat.data);
                comp_r.tokens = tokens;
                comp_r.q_heads = 1;
                comp_r.q_row_stride = head_dim;
                comp_r.pos_offset = 0;
                comp_r.positions = slot_comp_pos.data;
                comp_r.pos_stride = 1;
                comp_r.rope_offset = head_dim - rope_dim;
                comp_r.inverse = false;
                comp_r.params = to_rope_params(rope, head_dim);
                kernels::rope::apply_interleaved(comp_r, c.stream);

                if (cache.kv_format == kernels::attn::mla::LatentKvFormat::fp16) {
                    kernels::attn::mla::pack_compressed_fp16(
                        comp_lat.data, tokens, 0, cache.compressed_kv, cache.block_table,
                        cache.page_tokens, c.stream, nullptr, res_write_ptr, cache.batch_slot_ids,
                        cache.block_table_stride, slot_dst_rows.data);
                } else {
                    kernels::attn::mla::pack_compressed_fp4(
                        comp_lat.data, tokens, 0, cache.compressed_kv, cache.block_table,
                        cache.page_tokens, c.stream, nullptr, res_write_ptr, cache.batch_slot_ids,
                        cache.block_table_stride, slot_dst_rows.data);
                }
            } else {
                if (use_mat_comp) {
                    kernels::attn::mla::compress_pool_scored(
                        comp_kv_in.data, (ratio == 2) ? comp_sc_in.data : nullptr, tokens, ratio,
                        compress_norm_w, rms_eps, cache.compress_state, comp_lat.data, nullptr,
                        c.stream);
                } else {
                    kernels::attn::mla::compress_pool(kv_lat.data, tokens, ratio, compress_gate_w,
                                                      compress_norm_w, rms_eps,
                                                      cache.compress_state, comp_lat.data, nullptr,
                                                      c.stream);
                }
                if (new_comp > 0) {
                    if (indexer_wk.data != nullptr && cache.indexer_k != nullptr) {
                        make_linear(indexer_wk)
                            .forward(c, comp_lat.slice(0, new_comp),
                                     idx_k_unrot.slice(0, new_comp));
                        if (indexer_k_norm_w != nullptr) {
                            if (indexer_k_norm_b != nullptr) {
                                kernels::norm::layer_norm(detail::as_bf16(idx_k_unrot.data),
                                                          indexer_k_norm_w, indexer_k_norm_b,
                                                          new_comp, indexer_head_dim, rms_eps,
                                                          detail::as_bf16(idx_k_unrot.data),
                                                          c.stream);
                            } else {
                                kernels::norm::rms_norm(detail::as_bf16(idx_k_unrot.data),
                                                        indexer_k_norm_w, new_comp,
                                                        indexer_head_dim, rms_eps,
                                                        detail::as_bf16(idx_k_unrot.data),
                                                        c.stream);
                            }
                        }
                        kernels::attn::sparse_indexer::PackKArgs pargs{};
                        pargs.k_unrot_bf16 = idx_k_unrot.data;
                        pargs.count = new_comp;
                        pargs.dst_offset = prev_comp;
                        pargs.dst_offset_dev =
                            (pos_dev != nullptr) ? cache.compress_len_dev : nullptr;
                        pargs.compress_ratio = ratio;
                        pargs.cache_out = cache.indexer_k;
                        pargs.block_table = cache.block_table;
                        pargs.page_tokens = cache.page_tokens;
                        pargs.rope = rope;
                        pargs.kv_format = cache.kv_format;
                        kernels::attn::sparse_indexer::pack_k_mxfp4(pargs, c.stream);
                    }

                    kernels::rope::Args comp_r{};
                    comp_r.q = detail::as_bf16(comp_lat.data);
                    comp_r.tokens = new_comp;
                    comp_r.q_heads = 1;
                    comp_r.q_row_stride = head_dim;
                    if (pos_dev != nullptr && cache.comp_pos_i64_dev != nullptr) {
                        comp_r.pos_offset = 0;
                        comp_r.positions = cache.comp_pos_i64_dev;
                        comp_r.pos_stride = 1;
                    } else {
                        comp_r.pos_offset = static_cast<std::int64_t>(prev_comp) * ratio;
                        comp_r.pos_stride = ratio;
                    }
                    comp_r.rope_offset = head_dim - rope_dim;
                    comp_r.inverse = false;
                    comp_r.params = to_rope_params(rope, head_dim);
                    kernels::rope::apply_interleaved(comp_r, c.stream);

                    if (!(cache.resident_hooks != nullptr &&
                          cache.resident_hooks->on_compressed_ready(comp_lat.data, new_comp,
                                                                    prev_comp, c.stream))) {
                        const std::int32_t* comp_dst_dev =
                            (pos_dev != nullptr) ? cache.compress_len_dev : nullptr;
                        if (cache.kv_format == kernels::attn::mla::LatentKvFormat::fp16) {
                            kernels::attn::mla::pack_compressed_fp16(
                                comp_lat.data, new_comp, prev_comp, cache.compressed_kv,
                                cache.block_table, cache.page_tokens, c.stream, comp_dst_dev,
                                res_write_ptr);
                        } else {
                            kernels::attn::mla::pack_compressed_fp4(
                                comp_lat.data, new_comp, prev_comp, cache.compressed_kv,
                                cache.block_table, cache.page_tokens, c.stream, comp_dst_dev,
                                res_write_ptr);
                        }
                    }
                    cache.compress_len = prev_comp + new_comp;
                }
            }
        } else if (indexer_wk.data != nullptr) {
            make_linear(indexer_wk).forward(c, comp_lat, idx_k_unrot);
        }
    }

    if (run_indexer && indexer_wq.data != nullptr && indexer_w_proj.data != nullptr) {
        make_linear(indexer_wq).forward(c, q_low, iq_buf);
        if (indexer_w_proj.format == weights::QuantFormat::bf16) {
            if (tokens >= 1 && kernels::dense::supports_gemv(indexer_w_proj, tokens)) {
                if (!c.is_measuring()) {
                    kernels::dense::gemv(x.data, tokens, hidden, indexer_w_proj, iw_buf.data, f, p,
                                         c.stream, c.q8_ws,
                                         kernels::dense::DenseEpilogue{.preserve_f32 = true});
                }
            } else {
                auto iw_scope = c.scope();
                auto iw_ws = c.alloc_ws(blas_workspace_bytes);
                if (!c.is_measuring()) {
                    kernels::blas::bf16_gemm(x.data, hidden, indexer_w_proj.data, hidden,
                                             iw_buf.data, indexer_heads, true, tokens,
                                             indexer_heads, hidden, iw_ws.data, iw_ws.bytes,
                                             c.stream, p.prefill_gemm, f.sms);
                }
            }
        } else {
            auto iw_scope = c.scope();
            auto iw_bf16 = c.alloc<Bf16>(tokens, indexer_heads);
            make_linear(indexer_w_proj).forward(c, x, iw_bf16);
            if (!c.is_measuring()) {
                kernels::norm::bf16_to_f32(detail::as_bf16(iw_bf16.data), iw_buf.data,
                                           iw_buf.numel(), c.stream);
            }
        }
    }

    {
        auto attn_sc = c.scope();
        const bool has_resident_prefill =
            (cache.resident_hooks != nullptr) ||
            (c.is_measuring() && cache.kv_resident_prefill_stage_bytes > 0);
        const int split_batch =
            (tokens < 4 || is_multi_slot) ? tokens : (has_resident_prefill ? 3 : 0);
        auto split_ws = (split_batch > 0)
                            ? c.alloc_ws(kernels::attn::mla::dual_branch_decode_scratch_bytes(
                                  split_batch, q_heads))
                            : Workspace{};

        if (c.is_measuring()) {
            if (cache.kv_resident_prefill_stage_bytes > 0 && tokens > 1 && !is_multi_slot) {
                auto stg_sc = c.scope();
                (void)c.alloc_ws(cache.kv_resident_prefill_stage_bytes);
            }
        } else {
            const kernels::rope::Params rp = to_rope_params(rope, head_dim);
            kernels::rope::Args rargs{};
            rargs.q = detail::as_bf16(q_buf.data);
            rargs.k = (update_cache && kv_lat.data != nullptr) ? detail::as_bf16(kv_lat.data) : nullptr;
            rargs.tokens = tokens;
            rargs.q_heads = q_heads;
            rargs.kv_heads = (rargs.k != nullptr) ? 1 : 0;
            rargs.q_row_stride = q_heads * head_dim;
            rargs.k_row_stride = head_dim;
            if (pos_i64_dev != nullptr) {
                rargs.pos_offset = 0;
                rargs.positions = pos_i64_dev;
                rargs.pos_stride = 1;
            } else {
                rargs.pos_offset = pos_base;
            }
            rargs.rope_offset = head_dim - rope_dim;
            rargs.inverse = false;
            rargs.params = rp;
            kernels::rope::apply_interleaved(rargs, c.stream);

            if (update_cache && kv_lat.data != nullptr && cache.window_ring != nullptr) {
                if (cache.kv_format == kernels::attn::mla::LatentKvFormat::fp16) {
                    kernels::attn::mla::pack_window_fp16(kv_lat.data, tokens, pos_base,
                                                         cache.ring_slots, cache.window_ring, c.stream,
                                                         pos_dev, cache.batch_slot_ids,
                                                         cache.window_slot_stride_bytes);
                } else {
                    kernels::attn::mla::pack_window_fp8(kv_lat.data, tokens, pos_base,
                                                        cache.ring_slots, cache.window_ring, c.stream,
                                                        pos_dev, cache.batch_slot_ids,
                                                        cache.window_slot_stride_bytes);
                }
            }

            const std::int32_t* active_sel = external_selected_indices;
            if (run_indexer) {
                kernels::rope::Args iargs{};
                iargs.q = detail::as_bf16(iq_buf.data);
                iargs.tokens = tokens;
                iargs.q_heads = indexer_heads;
                iargs.q_row_stride = indexer_heads * indexer_head_dim;
                if (pos_i64_dev != nullptr) {
                    iargs.pos_offset = 0;
                    iargs.positions = pos_i64_dev;
                    iargs.pos_stride = 1;
                } else {
                    iargs.pos_offset = pos_base;
                }
                iargs.rope_offset = indexer_head_dim - rope_dim;
                iargs.inverse = false;
                iargs.params = to_rope_params(rope, indexer_head_dim);
                kernels::rope::apply_interleaved(iargs, c.stream);

                const std::int32_t* active_clen_dev =
                    (pos_dev != nullptr)
                        ? (cache.post_compress_len_dev != nullptr ? cache.post_compress_len_dev
                                                                  : cache.compress_len_dev)
                        : nullptr;
                const int l2_thresh = candidate_topk_blocks * candidate_block_size;
                const auto sel_mode = (cache.compress_len > l2_thresh)
                                          ? kernels::attn::sparse_indexer::IndexMode::level2
                                          : ((cache.compress_len > indexer_topk)
                                                 ? kernels::attn::sparse_indexer::IndexMode::level1
                                                 : kernels::attn::sparse_indexer::IndexMode::full);
                const int tile_step = std::max(1, score_tile_tokens);
                for (int t0 = 0; t0 < tokens; t0 += tile_step) {
                    const int tn = std::min(tile_step, tokens - t0);
                    kernels::attn::sparse_indexer::SelectArgs sargs{};
                    sargs.iq_bf16 = iq_buf.data +
                                    static_cast<std::size_t>(t0) * indexer_heads * indexer_head_dim;
                    sargs.iw_f32 = iw_buf.data + static_cast<std::size_t>(t0) * indexer_heads;
                    sargs.ik_cache = cache.indexer_k;
                    sargs.block_table = cache.block_table;
                    sargs.batch_slot_ids =
                        cache.batch_slot_ids != nullptr ? (cache.batch_slot_ids + t0) : nullptr;
                    sargs.block_table_stride = cache.block_table_stride;
                    sargs.scratch_scores = score_scratch.data;
                    sargs.out_indices = sel_dst + static_cast<std::size_t>(t0) * indexer_topk;
                    sargs.candidate_block_mask =
                        (candidate_block_mask != nullptr && !is_multi_slot)
                            ? (candidate_block_mask +
                               static_cast<std::size_t>(t0) * candidate_mask_stride)
                            : candidate_block_mask;
                    sargs.out_candidate_block_mask =
                        (out_candidate_block_mask != nullptr && !is_multi_slot)
                            ? (out_candidate_block_mask +
                               static_cast<std::size_t>(t0) * candidate_mask_stride)
                            : out_candidate_block_mask;
                    sargs.candidate_mask_stride = candidate_mask_stride;
                    sargs.tokens = tn;
                    sargs.heads = indexer_heads;
                    sargs.head_dim = indexer_head_dim;
                    sargs.compress_len = cache.compress_len;
                    sargs.compress_len_dev = active_clen_dev;
                    sargs.max_compress_len =
                        (active_clen_dev != nullptr && cache.max_compress_len > 0)
                            ? cache.max_compress_len
                            : score_scratch.cols;
                    sargs.pos_base = pos_base + t0;
                    sargs.pos_dev = pos_dev != nullptr ? (pos_dev + t0) : nullptr;
                    sargs.compress_ratio = cache.compress_ratio;
                    sargs.top_k = indexer_topk;
                    sargs.page_tokens = cache.page_tokens;
                    sargs.candidate_block_size = candidate_block_size;
                    sargs.candidate_topk_blocks = candidate_topk_blocks;
                    sargs.scratch_stride = score_scratch.cols;
                    sargs.kv_format = cache.kv_format;
                    sargs.mode = sel_mode;
                    kernels::attn::sparse_indexer::score_and_select(sargs, c.stream);
                }
                active_sel = sel_dst;
            }

            if (cache.resident_hooks != nullptr) {
                cache.resident_hooks->on_before_attn(active_sel, tokens, indexer_topk, cache,
                                                     c.stream);
            }

            kernels::attn::mla::DualBranchArgs dargs{};
            dargs.q_bf16 = q_buf.data;
            dargs.window_cache = cache.window_ring;
            dargs.compressed_cache = cache.compressed_kv;
            dargs.selected_indices = active_sel;
            dargs.block_table = cache.block_table;
            dargs.res_table = cache.res_table;
            dargs.res_table_pages = cache.res_table_pages;
            dargs.attn_sink = attn_sink;
            dargs.out_bf16 = o_attn.data;
            dargs.batch = tokens;
            dargs.q_heads = q_heads;
            dargs.head_dim = head_dim;
            dargs.rope_dim = rope_dim;
            dargs.window_size = window_size;
            dargs.ring_slots = cache.ring_slots;
            dargs.max_selected = indexer_topk;
            dargs.page_tokens = cache.page_tokens;
            dargs.compress_ratio = cache.compress_ratio;
            dargs.pos_base = pos_base;
            dargs.pos_dev = pos_dev;
            dargs.compress_len = cache.compress_len;
            dargs.compress_len_dev =
                (pos_dev != nullptr)
                    ? (cache.post_compress_len_dev != nullptr ? cache.post_compress_len_dev
                                                              : cache.compress_len_dev)
                    : nullptr;
            dargs.batch_slot_ids = cache.batch_slot_ids;
            dargs.window_slot_stride_bytes = cache.window_slot_stride_bytes;
            dargs.block_table_stride = cache.block_table_stride;
            dargs.is_bidirectional_block = is_bidirectional_block;
            dargs.apply_inverse_rope = true;
            dargs.rope = rope;
            dargs.kv_format = cache.kv_format;
            dargs.split_scratch = split_ws.data;
            dargs.split_scratch_bytes = split_ws.bytes;
            dargs.sms = f.sms;
            if (cache.resident_hooks != nullptr && tokens > 1 && !is_multi_slot &&
                cache.resident_hooks->on_run_prefill(dargs, c)) {
            } else if (tokens == 1 || is_multi_slot) {
                kernels::attn::mla::dual_branch_decode(dargs, c.stream);
            } else {
                kernels::attn::mla::dual_branch_prefill(dargs, c.stream);
            }
        }
    }

    const int group_in = (q_heads * head_dim) / o_groups;
    if (supports_fused_grouped_proj(wo_a.format)) {
        if (!c.is_measuring()) {
            kernels::dense::GroupedProjArgs gargs{};
            gargs.x_bf16 = o_attn.data;
            gargs.out_bf16 = o_grouped.data;
            gargs.weight = wo_a.data;
            gargs.scales = wo_a.scales;
            gargs.tokens = tokens;
            gargs.groups = o_groups;
            gargs.group_out = o_lora_rank;
            gargs.group_in = group_in;
            gargs.format = wo_a.format;
            gargs.global_scale = wo_a.global_scale;
            kernels::dense::grouped_proj(gargs, c.stream);
        }
    } else {
        auto gp_scope = c.scope();
        Tensor<Bf16> grp_in{};
        Tensor<Bf16> grp_out{};
        if (tokens > 1) {
            grp_in = c.alloc<Bf16>(tokens, group_in);
            grp_out = c.alloc<Bf16>(tokens, o_lora_rank);
        }
        const std::size_t row_in_bytes = static_cast<std::size_t>(group_in) * sizeof(Bf16);
        const std::size_t src_pitch = static_cast<std::size_t>(o_groups) * row_in_bytes;
        const std::size_t row_out_bytes = static_cast<std::size_t>(o_lora_rank) * sizeof(Bf16);
        const std::size_t dst_pitch = static_cast<std::size_t>(o_groups) * row_out_bytes;
        for (int g = 0; g < o_groups; ++g) {
            weights::Dense wg = wo_a;
            if (!c.is_measuring()) {
                const auto sliced = weights::slice_rows(wo_a, g * o_lora_rank, o_lora_rank);
                SEPPIA_CHECK(sliced.has_value(),
                             "DualLatentAttention::forward: unable to slice wo_a group");
                wg = *sliced;
            } else {
                wg.rows = o_lora_rank;
            }
            const Linear lin_g = make_linear(wg);
            if (tokens == 1) {
                Tensor<const Bf16> xg{o_attn.data + static_cast<std::size_t>(g) * group_in, 1,
                                      group_in};
                Tensor<Bf16> yg{o_grouped.data + static_cast<std::size_t>(g) * o_lora_rank, 1,
                                o_lora_rank};
                lin_g.forward(c, xg, yg);
            } else {
                if (!c.is_measuring()) {
                    CUDA_CHECK(cudaMemcpy2DAsync(
                        grp_in.data, row_in_bytes,
                        o_attn.data + static_cast<std::size_t>(g) * group_in, src_pitch,
                        row_in_bytes, static_cast<std::size_t>(tokens), cudaMemcpyDeviceToDevice,
                        c.stream));
                }
                lin_g.forward(c, grp_in, grp_out);
                if (!c.is_measuring()) {
                    CUDA_CHECK(cudaMemcpy2DAsync(
                        o_grouped.data + static_cast<std::size_t>(g) * o_lora_rank, dst_pitch,
                        grp_out.data, row_out_bytes, row_out_bytes,
                        static_cast<std::size_t>(tokens), cudaMemcpyDeviceToDevice, c.stream));
                }
            }
        }
    }

    lin_ob.forward(c, o_grouped, out);
}

}  // namespace seppia::nn
