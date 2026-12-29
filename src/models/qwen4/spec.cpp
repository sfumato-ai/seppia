#include "models/qwen4/internal.h"

#include "core/check.h"
#include "core/perf.h"
#include "core/scope.h"
#include "cuda/check.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/common/tree_spec.h"
#include "models/qwen4/kernels.h"
#include "nn/dispatch.h"
#include "spec/round.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <utility>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

BitmaskBuf bitmask_buf(const State& st) noexcept {
    return {st.host_bitmask_pinned, st.dev_bitmask, st.bitmask_words, st.bitmask_stride_words};
}

bool has_live_offloaded_experts(const Weights& weights) noexcept {
    if (weights.spill_moe != nullptr) {
        const SpillStats st = weights.spill_moe->stats();
        return weights.spill_moe->lent_bytes() > 0 || st.off_gpu_expert_bytes > 0;
    }
    if (weights.moe_cache.is_degraded()) return true;
    for (const seppia::kernels::moe::cache::Table* table : weights.moe_cache.tables) {
        if (table != nullptr && table->experts > 0 && table->live_slots < table->experts) {
            return true;
        }
    }
    return weights.moe_host_layers > static_cast<int>(weights.moe_cache.tables.size());
}

std::pair<const int32_t*, const float*> slice_topk_rows(nn::Ctx& c, const State& st, int rows,
                                                        int req_k, Stream s) {
    if (req_k <= 0 || req_k >= k_graph_top_k) {
        return {st.dev_topk_ids, st.dev_topk_vals};
    }
    auto p_ids = c.alloc<int32_t>(rows, req_k);
    auto p_vals = c.alloc<float>(rows, req_k);
    CUDA_CHECK(cudaMemcpy2DAsync(p_ids.data, static_cast<std::size_t>(req_k) * sizeof(int32_t),
                                 st.dev_topk_ids,
                                 static_cast<std::size_t>(k_graph_top_k) * sizeof(int32_t),
                                 static_cast<std::size_t>(req_k) * sizeof(int32_t), rows,
                                 cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpy2DAsync(p_vals.data, static_cast<std::size_t>(req_k) * sizeof(float),
                                 st.dev_topk_vals,
                                 static_cast<std::size_t>(k_graph_top_k) * sizeof(float),
                                 static_cast<std::size_t>(req_k) * sizeof(float), rows,
                                 cudaMemcpyDeviceToDevice, s));
    return {p_ids.data, p_vals.data};
}

int stage_ple_tree_async(State& st, const Weights& w, const void* src_spec,
                         const seppia::kernels::TreeSpec* dev_tree_spec,
                         seppia::kernels::TreeSpec* fallback_host_buf,
                         std::span<const int32_t> prev_tokens, int tree_m, Stream compute_stream) {
    perf::Range nvtx_range("stage_ple_tree_async");
    if (!st.has_ple || tree_m <= 0) return 0;
    SEPPIA_CHECK(tree_m <= k_qwen4_max_tree_nodes && tree_m <= st.ple_max_stage_tokens,
                 "qwen4: tree_m exceeds PLE staging capacity");
    const int slot = st.ple_ring.next_slot();
    const auto idx = static_cast<std::size_t>(slot);
    st.ple_prefetch.wait_slot(slot);
    const Stream copy_stream = st.ple_copy_stream.get();

    seppia::kernels::TreeSpec* const ring_buf = st.host_tree_spec_ring[idx];
    seppia::kernels::TreeSpec* const host_tree_buf = ring_buf != nullptr ? ring_buf : fallback_host_buf;
    if (ring_buf != nullptr && st.ple_ring.has_tree_spec_d2h_pending(slot) &&
        st.tree_spec_shadow_src[idx] == src_spec) {
        if (!st.tree_spec_d2h_ev[idx].is_ready()) cuda::sync_stage(st.tree_spec_d2h_ev[idx]);
        st.ple_ring.set_tree_spec_d2h_pending(slot, false);
        st.tree_spec_shadow_src[idx] = nullptr;
    } else {
        if (st.ple_ring.has_tree_spec_d2h_pending(slot)) {
            if (!st.tree_spec_d2h_ev[idx].is_ready()) cuda::sync_stage(st.tree_spec_d2h_ev[idx]);
            st.ple_ring.set_tree_spec_d2h_pending(slot, false);
            st.tree_spec_shadow_src[idx] = nullptr;
        }
        st.tree_spec_ready_ev[idx].record(compute_stream);
        st.tree_spec_ready_ev[idx].wait(copy_stream);
        CUDA_CHECK(cudaMemcpyAsync(host_tree_buf, dev_tree_spec, sizeof(seppia::kernels::TreeSpec),
                                   cudaMemcpyDeviceToHost, copy_stream));
        st.tree_spec_d2h_ev[idx].record(copy_stream);
        if (!st.tree_spec_d2h_ev[idx].is_ready()) cuda::sync_stage(st.tree_spec_d2h_ev[idx]);
    }

    if (st.ple_ring.is_host_in_flight(slot)) {
        if (!st.ple_host_done[idx].is_ready()) cuda::sync_stage(st.ple_host_done[idx]);
        st.ple_ring.set_host_in_flight(slot, false);
    }

    const PleParams& pp = w.ple_table.params;
    const std::size_t n_rows =
        static_cast<std::size_t>(tree_m) * static_cast<std::size_t>(pp.n_heads);
    constexpr std::size_t k_max_tree_rows =
        static_cast<std::size_t>(k_qwen4_max_tree_nodes) * static_cast<std::size_t>(k_max_ple_heads);
    std::array<int32_t, k_max_tree_rows> row_ids{};
    const std::span<int32_t> ids(row_ids.data(), n_rows);
    hash_tokens(
        pp, std::span<const int32_t>(host_tree_buf->tokens, static_cast<std::size_t>(tree_m)),
        prev_tokens, ids,
        std::span<const int8_t>(host_tree_buf->parent, static_cast<std::size_t>(tree_m)));

    std::byte* const host_dst = st.ple_host_ring[idx].data();
    const bool use_dedup = can_map_ple(w.ple_table.storage, pp.head_dim) &&
                           static_cast<bool>(st.ple_inv_host[idx]) &&
                           static_cast<bool>(st.ple_inv_dev[idx]);
    std::size_t unique_count = n_rows;
    if (use_dedup) {
        std::array<uint64_t, k_max_tree_rows> in_u64{};
        std::array<uint64_t, k_max_tree_rows> uniq_u64{};
        for (std::size_t i = 0; i < n_rows; ++i) {
            in_u64[i] = static_cast<uint64_t>(std::max<int32_t>(0, ids[i]));
        }
        auto* const inv_host = reinterpret_cast<uint16_t*>(st.ple_inv_host[idx].data());
        unique_count = weights::dedup_row_ids_u64(
            std::span<const uint64_t>(in_u64.data(), n_rows),
            std::span<uint64_t>(uniq_u64.data(), n_rows),
            std::span<uint16_t>(inv_host, n_rows));
        w.ple_table.host.gather_rows_u64(
            std::span<const uint64_t>(uniq_u64.data(), unique_count), host_dst);
        if (st.ple_ring.is_dev_in_use(slot)) {
            st.ple_consumed_event[idx].wait(copy_stream);
            st.ple_ring.set_dev_in_use(slot, false);
        }
        st.ple_dev_raw[idx].copy_from_host_async(
            host_dst, unique_count * st.ple_row_bytes, copy_stream);
        st.ple_inv_dev[idx].copy_from_host_async(
            inv_host, n_rows * sizeof(uint16_t), copy_stream);
    } else {
        w.ple_table.host.gather_rows_raw(ids, host_dst);
        if (st.ple_ring.is_dev_in_use(slot)) {
            st.ple_consumed_event[idx].wait(copy_stream);
            st.ple_ring.set_dev_in_use(slot, false);
        }
        st.ple_dev_raw[idx].copy_from_host_async(host_dst, n_rows * st.ple_row_bytes, copy_stream);
    }
    st.ple_ready_event[idx].record(copy_stream);
    st.ple_host_done[idx].record(copy_stream);
    st.ple_ring.set_host_in_flight(slot, true);
    st.ple_ring.activate_slot(slot, tree_m, static_cast<int>(unique_count), use_dedup);
    st.ple_ready_event[idx].wait(compute_stream);
    return slot;
}

void commit_solo_seal_wide_slots(State& st, const ModelConfig& model, int keep_tokens,
                                 Stream stream) {
    static_assert(k_max_step_rows <= kv::k_seal_eff_tail_tokens - kv::k_seal_block_tokens + 1);
    if (st.flush_gdn_h2d_in_flight && st.ev_flush_gdn_h2d_done) {
        cuda::sync_stage(st.ev_flush_gdn_h2d_done);
        st.flush_gdn_h2d_in_flight = false;
    }
    *st.host_flush_gdn_accepted_pinned = keep_tokens;
    CUDA_CHECK(cudaMemcpyAsync(st.dev_flush_gdn_accepted, st.host_flush_gdn_accepted_pinned,
                               sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    if (st.ev_flush_gdn_h2d_done) {
        st.ev_flush_gdn_h2d_done.record(stream);
        st.flush_gdn_h2d_in_flight = true;
    }
    spec::commit_gqa_batch(make_gqa_commit_target(st, model), st.dev_flush_gdn_slots,
                           st.dev_flush_gdn_accepted, nullptr, 1, false, st.slots.dev_block_tables,
                           st.slots.max_pages_per_slot, stream);
}

}  // namespace

class Qwen4Verify final : public spec::VerifyModel {
  public:
    Qwen4Verify(Model& rt, draft::Drafter& drafter) noexcept : rt_(rt), drafter_(drafter) {}

    const uint16_t* taps_ptr() const noexcept {
        return rt_.wants_raw_hc_ ? reinterpret_cast<const uint16_t*>(rt_.state_->dev_hc_mid)
                                 : (drafter_.has_taps() ? rt_.state_->dev_taps : nullptr);
    }

    StepInDev& stage_deferred_in(int round_pos, int next_bank, int active_rows) {
        rt_.wait_step_in_consumed();
        StepInDev& in = *rt_.state_->step_io.in_host();
        in = {};
        in.pos[0] = static_cast<int64_t>(round_pos);
        in.pos[1] = static_cast<int64_t>(round_pos) + rt_.state_->rope_pos_delta[0];
        in.cur_gdn_bank = next_bank;
        in.active_rows = active_rows;
        in.active_slots = 1;
        fill_ple_prev_slot0(*rt_.state_, *rt_.weights_, in.ple_prev);
        if (rt_.state_->pending_gdn.solo_active()) {
            in.prev_tree_commit = rt_.state_->pending_gdn.solo_commit();
        }
        return in;
    }

    spec::VerifyMode mode(const Sampling& sampling, bool has_modifiers, const draft::Drafter& d,
                          int pos, int) override {
        const State& st = *rt_.state_;
        const Weights& w = *rt_.weights_;
        const seppia::kernels::head::SamplingParams sp = spec::to_sampling_params(sampling);
        const bool ple_uva = st.has_ple && w.ple_uva.active();
        const bool greedy = (sp.temperature <= 0.0f);
        const bool exl3_greedy = seppia::kernels::dense::exl3_supports_gemv_topk(w.lm_head, 1, 1);
        const bool fast_greedy =
            !has_modifiers && greedy &&
            (seppia::kernels::dense::supports_s8tc_q6k_topk(w.lm_head, k_max_decode_m, 1) ||
             exl3_greedy || st.pruned_head.ready);
        const bool fast_topk =
            !has_modifiers && !greedy && sp.top_k >= 1 && sp.top_k <= k_graph_top_k &&
            (seppia::kernels::dense::supports_s8tc_q6k_topk(w.lm_head, k_max_decode_m,
                                                            k_graph_top_k) ||
             st.pruned_head.ready);
        const bool dense_tree =
            !has_modifiers && st.dev_logits != nullptr && st.head_scratch != nullptr;
        const int tree_top_k = greedy ? 1 : sp.top_k;
        const nn::HeadSampleQuery hq{
            .m = k_max_decode_m,
            .top_k = tree_top_k,
            .pruned_max_m = seppia::kernels::head::pruned::k_max_batch_rows,
            .pruned_max_k = k_graph_top_k,
            .has_pruned = st.pruned_head.ready,
            .has_s8tc_q6k =
                seppia::kernels::dense::supports_s8tc_q6k_topk(w.lm_head, k_max_decode_m,
                                                               tree_top_k),
            .has_exl3_topk = (tree_top_k == 1) && exl3_greedy,
        };
        const bool tree_kv_ok = is_supported_kv_format(st.kv.format);
        const bool tree_ple_ok =
            !st.has_ple || ple_uva ||
            (static_cast<bool>(st.ple_copy_stream) && st.has_ple_staging_ring());
        const bool supports_tree = d.supports_tree_mode() && !w.embed_on_host && tree_ple_ok &&
                                   tree_kv_ok && !has_modifiers &&
                                   nn::supports_graphed_tree_verify(hq, dense_tree);
        if (d.supports_tree_mode() && !supports_tree && !tree_disabled_noted_) {
            tree_disabled_noted_ = true;
            const char* reason = w.embed_on_host ? "embed_on_host (UVA unavailable)"
                               : !tree_ple_ok    ? "PLE copy stream unavailable"
                               : !tree_kv_ok     ? "unsupported KV format"
                               : has_modifiers   ? "active logit modifiers"
                                                 : "dense logits workspace unavailable";
            perf::state().note("tree_verify_disabled", reason);
        }

        spec::VerifyCaps caps = spec::VerifyCaps::none;
        if (supports_tree) {
            if (fast_greedy) caps = caps | spec::VerifyCaps::tree_greedy;
            if (fast_topk) caps = caps | spec::VerifyCaps::tree_topk;
            if (dense_tree) caps = caps | spec::VerifyCaps::tree_dense;
            if (fast_greedy || fast_topk) caps = caps | spec::VerifyCaps::solo_mega_graph;
        }
        if (fast_greedy || fast_topk) {
            caps = caps | spec::VerifyCaps::wide_linear_verify | spec::VerifyCaps::cascade_two_pass;
            if (fast_topk) caps = caps | spec::VerifyCaps::wide_sampled;
            if (!kv::is_sealed(st.kv.format) || st.kv.num_layers == 0 ||
                (rt_.slot0_block_table() != nullptr && st.has_solo_stash(st.gdn_stash_max_rows))) {
                caps = caps | spec::VerifyCaps::sealed_kv_wide;
            }
        }

        bool allow_branch = supports_tree;
        if (allow_branch) {
            const int ratio = rt_.model_.indexer_compress_ratio > 0
                                  ? rt_.model_.indexer_compress_ratio
                                  : k_idx_compress;
            if (ratio > 1 && rt_.wants_sparse_qsa(pos + k_max_decode_m)) {
                const int rem = ratio - (pos % ratio);
                if (rem <= k_max_decode_m) allow_branch = false;
            }
        }
        return spec::VerifyMode{.caps = caps, .allow_branching_tree = allow_branch};
    }

    spec::VerifyStepOutcome verify_step(const spec::VerifyStepRequest& req,
                                        draft::Drafter& d) override {
        Model& rt = rt_;
        State& st = *rt.state_;
        const Weights& w = *rt.weights_;
        const Stream stream = rt.stream_.get();
        const bool ple_uva = st.has_ple && w.ple_uva.active();
        const bool paged_slot0 = (rt.slot0_block_table() != nullptr);
        const bool need_taps = req.record_taps && rt.num_taps_ > 0;

        last_tree_ctx_preproj_ = false;
        last_solo_seal_wide_ = false;
        last_snap_mega_rollback_ = req.snap_mega_rollback;
        last_was_linear_decode_ = false;
        last_tree_m_ = req.m;

        spec::VerifyStepOutcome outcome{};
        outcome.taps_dev = taps_ptr();
        outcome.rng_counter_after = req.rng.counter;

        const bool is_tree = spec::is_tree_path(req.path);
        const bool is_mega = (req.path == spec::VerifyPath::mega);
        if (!is_tree && req.m == 1) {
            rt.flush_pending_gdn_if_needed(stream);
            const int32_t anchor = req.tokens.empty() ? 0 : req.tokens[0];
            const std::array<int32_t, 1> tok_arr{anchor};
            const bool greedy = (req.sampling.temperature <= 0.0f);
            const bool use_fast_greedy =
                !req.constrain_round && !req.has_modifiers && greedy &&
                (seppia::kernels::dense::supports_s8tc_q6k_topk(w.lm_head, k_max_decode_m, 1) ||
                 seppia::kernels::dense::exl3_supports_gemv_topk(w.lm_head, 1, 1) ||
                 st.pruned_head.ready);
            const bool use_fast_topk =
                !req.constrain_round && !req.has_modifiers && !greedy && req.sampling.top_k >= 1 &&
                req.sampling.top_k <= k_graph_top_k &&
                (seppia::kernels::dense::supports_s8tc_q6k_topk(w.lm_head, k_max_decode_m,
                                                                k_graph_top_k) ||
                 st.pruned_head.ready);
            const models::StepHeadKind head_kind =
                use_fast_greedy ? models::StepHeadKind::pruned_argmax
                                : (use_fast_topk ? models::StepHeadKind::pruned_topk
                                                 : models::StepHeadKind::dense_logits);
            rt.set_inputs(tok_arr, req.pos);
            rt.ensure_kv_capacity(req.pos + 1);
            rt.stage_embed_if_host(tok_arr);
            rt.stage_ple_slot0_for_step(tok_arr);
            const models::StepKey key = rt.make_step_key(
                1, static_cast<uint8_t>(head_kind), models::StepKind::linear_decode,
                rt.current_step_flags(paged_slot0, rt.wants_sparse_qsa(req.pos + 1), false), 1);
            const models::GraphCaptureResult replay =
                rt.run_step_graph(key, rt.allow_staged_ple_graph());
            if (st.has_ple && !ple_uva) {
                st.ple_consumed_event[0].record(stream);
                st.ple_ring.set_dev_in_use(0, true);
            }

            int32_t single_tok = 0;
            if (use_fast_greedy) {
                cuda::sync_download(stream);
                st.step_io.in_flight = false;
                single_tok = st.step_io.out_host()->argmax_tokens[0];
            } else if (use_fast_topk) {
                seppia::kernels::head::SamplerRng rng = req.rng;
                nn::Ctx sc = nn::Ctx::over(st.decode_scratch.data(),
                                           st.decode_scratch.capacity_bytes(), stream);
                const auto [tk_ids, tk_vals] =
                    slice_topk_rows(sc, st, 1, req.sampling.top_k, stream);
                seppia::kernels::head::sample_topk(tk_ids, tk_vals, 1, req.sampling.top_k,
                                                   req.sampling, rng, st.dev_argmax, stream);
                CUDA_CHECK(cudaMemcpyAsync(st.host_out_token_pinned, st.dev_argmax, sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream));
                cuda::sync_download(stream);
                st.step_io.in_flight = false;
                single_tok = *st.host_out_token_pinned;
                outcome.rng_counter_after = rng.counter;
            } else {
                if (req.constrain_round) {
                    (void)apply_single_bitmask(bitmask_buf(st), st.dev_logits, st.dev_logits,
                                               rt.model_.vocab_size, rt.model_.vocab_size,
                                               req.constraint, stream);
                }
                const SlotInput sl_in{
                    .slot_id = 0,
                    .token_id = anchor,
                    .seq_tokens = req.pos,
                    .new_page_id = -1,
                    .new_logical_page = -1,
                    .draft_tokens = 0,
                    .offset_rows = 0,
                };
                const SlotSampling sl_samp{
                    .params = req.sampling,
                    .rng_seed = req.rng.seed,
                    .rng_counter = req.rng.counter,
                    .forced_token_id = -1,
                    .has_modifiers = req.has_modifiers,
                };
                BatchRequest breq{};
                breq.slots = std::span<const SlotInput>(&sl_in, 1);
                breq.sampling = std::span<const SlotSampling>(&sl_samp, 1);
                breq.active_slots = 1;
                breq.bucket_slots = 1;
                breq.total_rows = 1;
                rt.sampler_.stage_request(breq, stream);
                rt.sampler_.emit_apply_and_sample(st.dev_logits, rt.model_.vocab_size, breq, stream,
                                                  req.has_modifiers);
                CUDA_CHECK(cudaMemcpyAsync(st.host_out_token_pinned,
                                           rt.sampler_.sampled_tokens_dev(), sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream));
                cuda::sync_download(stream);
                st.step_io.in_flight = false;
                single_tok = *st.host_out_token_pinned;
                if (req.sampling.temperature > 0.0f) outcome.rng_counter_after = req.rng.counter + 1;
            }
            last_was_linear_decode_ = true;
            outcome.accepted = 0;
            outcome.verified_rows = 1;
            outcome.next_token = single_tok;
            outcome.was_graph_capture = (replay.status == models::GraphReplay::captured);
            return outcome;
        }

        if (is_tree) {
            const int tree_m = req.m;
            rt.ensure_kv_capacity(req.pos + tree_m);
            last_next_gdn_bank_ = st.pending_gdn.next_bank();
            StepInDev& in = stage_deferred_in(req.pos, last_next_gdn_bank_, tree_m);
            in.solo_args.verify_pos[0] = in.pos[0];
            in.solo_args.verify_pos[1] = in.pos[1];
            in.solo_args.commit_pos0 = static_cast<int64_t>(req.pos);
            in.solo_args.rng_seed = req.rng.seed;
            in.solo_args.rng_counter = req.rng.counter;
            in.solo_args.temperature = req.sampling.temperature;
            in.solo_args.top_p = req.sampling.top_p;
            in.solo_args.min_p = req.sampling.min_p;
            in.solo_args.softcap = req.sampling.softcap;
            in.solo_args.top_k = req.sampling.top_k;

            CUDA_CHECK(cudaMemcpyAsync(st.dev_tree_spec, req.tree_spec_dev,
                                       sizeof(seppia::kernels::TreeSpec), cudaMemcpyDeviceToDevice,
                                       stream));
            int tree_ple_slot = 0;
            if (st.has_ple && !ple_uva) {
                seppia::kernels::TreeSpec* const host_tree_buf =
                    st.host_batch_slot_trees_pinned != nullptr ? st.host_batch_slot_trees_pinned
                                                               : &in.tree_spec;
                tree_ple_slot = stage_ple_tree_async(
                    st, w, req.tree_spec_dev, st.dev_tree_spec, host_tree_buf,
                    std::span<const int32_t>(in.ple_prev,
                                             static_cast<std::size_t>(ple_prev_count(w))),
                    tree_m, stream);
            }
            st.cur_pos = req.pos;

            last_tree_ctx_preproj_ = need_taps && rt.can_overlap_draft_ctx_proj(tree_m);
            const uint8_t tree_flags = rt.current_step_flags(
                paged_slot0, rt.wants_sparse_qsa(req.pos + tree_m), last_tree_ctx_preproj_);
            const models::StepHeadKind tree_head =
                (req.head_path == nn::HeadSamplePath::pruned_argmax)
                    ? models::StepHeadKind::pruned_argmax
                    : ((req.head_path == nn::HeadSamplePath::pruned_topk)
                           ? models::StepHeadKind::pruned_topk
                           : models::StepHeadKind::dense_logits);
            const models::StepKey key = rt.make_step_key(
                tree_m, static_cast<uint8_t>(tree_head),
                is_mega ? models::StepKind::solo_drafter_mega
                        : models::StepKind::solo_verify_only,
                tree_flags, 1, static_cast<uint8_t>(tree_ple_slot));
            if (req.snap_mega_rollback) {
                rt.snapshot_mega_rollback_state(req.pos, tree_m, stream);
            }
            const models::GraphCaptureResult replay =
                rt.run_step_graph(key, rt.allow_staged_ple_graph());
            if (st.has_ple && !ple_uva) {
                const auto slot_idx = static_cast<std::size_t>(tree_ple_slot);
                st.ple_consumed_event[slot_idx].record(stream);
                st.ple_ring.set_dev_in_use(tree_ple_slot, true);
            }
            if (!is_mega) {
                if (tree_head == models::StepHeadKind::pruned_argmax) {
                    seppia::kernels::head::verify_accept_tree_greedy(
                        st.step_out_dev->argmax_tokens, st.dev_tree_spec,
                        &st.step_out_dev->solo_out.accept, &st.step_out_dev->tree_commit,
                        st.step_out_dev->solo_out.emitted, stream);
                } else if (tree_head == models::StepHeadKind::pruned_topk) {
                    nn::Ctx sc = nn::Ctx::over(st.decode_scratch.data(),
                                               st.decode_scratch.capacity_bytes(), stream);
                    const auto [tk_ids, tk_vals] =
                        slice_topk_rows(sc, st, tree_m, req.sampling.top_k, stream);
                    seppia::kernels::head::verify_accept_tree_topk(
                        tk_ids, tk_vals, req.sampling.top_k, st.dev_tree_spec, req.sampling,
                        req.rng.seed, req.rng.counter, &st.step_out_dev->solo_out.accept,
                        &st.step_out_dev->tree_commit, st.step_out_dev->solo_out.emitted, stream);
                } else {
                    const seppia::kernels::head::Workspace hws{st.head_scratch,
                                                               st.head_scratch_bytes,
                                                               st.head_counters,
                                                               st.head_counter_bytes};
                    seppia::kernels::head::SamplerRng rng = req.rng;
                    seppia::kernels::head::sample(st.dev_logits, tree_m, rt.model_.vocab_size,
                                                  rt.model_.vocab_size, req.sampling, rng,
                                                  st.step_out_dev->argmax_tokens, hws, stream);
                    seppia::kernels::head::verify_accept_tree_greedy(
                        st.step_out_dev->argmax_tokens, st.dev_tree_spec,
                        &st.step_out_dev->solo_out.accept, &st.step_out_dev->tree_commit,
                        st.step_out_dev->solo_out.emitted, stream);
                }
                CUDA_CHECK(cudaMemcpyAsync(st.step_io.out_host(), st.step_out_dev,
                                           sizeof(StepOutDev), cudaMemcpyDeviceToHost, stream));
            }
            cuda::sync_download(stream);
            st.step_io.in_flight = false;
            const StepOutDev& out = *st.step_io.out_host();
            const int accepted = std::clamp(out.solo_out.accept.accepted, 0, tree_m - 1);
            outcome.accepted = accepted;
            outcome.verified_rows = tree_m;
            outcome.next_token = out.solo_out.accept.next;
            outcome.emitted_filled = true;
            for (int i = 0; i < accepted; ++i) {
                outcome.emitted[static_cast<std::size_t>(i)] = out.solo_out.emitted[i];
            }
            outcome.emitted[static_cast<std::size_t>(accepted)] = outcome.next_token;
            outcome.commit = out.tree_commit;
            outcome.was_graph_capture = (replay.status == models::GraphReplay::captured);
            outcome.is_tree_actual = true;
            if (tree_head == models::StepHeadKind::pruned_topk) {
                outcome.rng_counter_after = req.rng.counter + static_cast<uint64_t>(accepted + 1);
            }
            return outcome;
        }

        const int m = req.m;
        const int k_draft = std::max(0, m - 1);
        const int rem_ctx = st.kv.max_ctx - req.pos;
        const int tree_linear_bucket = (m <= k_evict_tree_m) ? k_evict_tree_m : k_max_decode_m;
        const uint8_t bucket_rows =
            (d.supports_tree_mode() && req.path != spec::VerifyPath::wide &&
             req.path != spec::VerifyPath::cascade && m <= k_max_decode_m &&
             tree_linear_bucket <= rem_ctx)
                ? static_cast<uint8_t>(tree_linear_bucket)
                : pick_solo_verify_rows(m);
        const int exec_rows = static_cast<int>(bucket_rows);
        rt.ensure_kv_capacity(req.pos + exec_rows);

        std::array<int32_t, k_max_step_rows> step_tokens{};
        for (int i = 0; i < m && i < static_cast<int>(req.tokens.size()); ++i) {
            step_tokens[static_cast<std::size_t>(i)] = req.tokens[static_cast<std::size_t>(i)];
        }
        last_next_gdn_bank_ = st.pending_gdn.next_bank();
        StepInDev& in = stage_deferred_in(req.pos, last_next_gdn_bank_, m);
        std::copy_n(step_tokens.data(), exec_rows, in.tokens);
        if (exec_rows <= k_qwen4_max_tree_nodes) {
            in.tree_spec = seppia::kernels::make_linear_tree_spec(exec_rows);
            for (int i = 0; i < exec_rows; ++i) {
                in.tree_spec.tokens[i] = step_tokens[static_cast<std::size_t>(i)];
            }
            CUDA_CHECK(cudaMemcpyAsync(st.dev_tree_spec, &in.tree_spec,
                                       sizeof(seppia::kernels::TreeSpec), cudaMemcpyHostToDevice,
                                       stream));
        }
        const std::span<const int32_t> tok_span(step_tokens.data(),
                                                static_cast<std::size_t>(exec_rows));
        rt.stage_embed_if_host(tok_span);
        rt.stage_ple_slot0_for_step(tok_span);
        if (m <= k_max_decode_m && k_draft > 0) {
            std::copy_n(step_tokens.data() + 1, k_draft, st.host_draft_tokens_pinned);
            CUDA_CHECK(cudaMemcpyAsync(st.dev_prop_tokens, st.host_draft_tokens_pinned,
                                       static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
        }

        const bool greedy = (req.sampling.temperature <= 0.0f);
        const bool use_fast_greedy =
            !req.constrain_round && !req.has_modifiers && greedy &&
            (seppia::kernels::dense::supports_s8tc_q6k_topk(w.lm_head, k_max_decode_m, 1) ||
             seppia::kernels::dense::exl3_supports_gemv_topk(w.lm_head, 1, 1) ||
             st.pruned_head.ready);
        const bool use_fast_topk =
            !req.constrain_round && !req.has_modifiers && !greedy && req.sampling.top_k >= 1 &&
            req.sampling.top_k <= k_graph_top_k &&
            (seppia::kernels::dense::supports_s8tc_q6k_topk(w.lm_head, k_max_decode_m,
                                                            k_graph_top_k) ||
             st.pruned_head.ready);
        const models::StepHeadKind head_kind =
            use_fast_greedy ? models::StepHeadKind::pruned_argmax
                            : (use_fast_topk ? models::StepHeadKind::pruned_topk
                                             : models::StepHeadKind::dense_logits);
        const bool overlap_ctx_proj = need_taps && rt.can_overlap_draft_ctx_proj(exec_rows);
        const uint8_t step_flags = rt.current_step_flags(
            paged_slot0, rt.wants_sparse_qsa(req.pos + exec_rows), overlap_ctx_proj);
        const models::StepKey verify_key = rt.make_step_key(
            bucket_rows, static_cast<uint8_t>(head_kind), models::StepKind::solo_verify_only,
            step_flags, 1);
        last_solo_seal_wide_ =
            step_key_uses_solo_stash(verify_key, st.kv.format, st.kv.num_layers);
        if (last_solo_seal_wide_) {
            SEPPIA_CHECK(st.has_solo_stash(exec_rows), "qwen4: missing verification stash");
            if (st.flush_gdn_h2d_in_flight && st.ev_flush_gdn_h2d_done) {
                cuda::sync_stage(st.ev_flush_gdn_h2d_done);
                st.flush_gdn_h2d_in_flight = false;
            }
            st.host_flush_gdn_slots_pinned[0] = seppia::kernels::SlotInput{
                .slot_id = 0,
                .token_id = step_tokens[0],
                .seq_tokens = req.pos,
                .new_page_id = -1,
                .new_logical_page = -1,
                .draft_tokens = exec_rows - 1,
                .offset_rows = 0,
            };
            CUDA_CHECK(cudaMemcpyAsync(st.dev_flush_gdn_slots, st.host_flush_gdn_slots_pinned,
                                       sizeof(seppia::kernels::SlotInput), cudaMemcpyHostToDevice,
                                       stream));
        }

        const models::GraphCaptureResult replay =
            rt.run_step_graph(verify_key, rt.allow_staged_ple_graph());
        if (overlap_ctx_proj && rt.drafter_ != nullptr && st.dev_taps != nullptr) {
            rt.drafter_->note_context_preprojected(st.dev_taps, exec_rows);
        }
        if (st.has_ple && !ple_uva) {
            st.ple_consumed_event[0].record(stream);
            st.ple_ring.set_dev_in_use(0, true);
        }

        int accepted = 0;
        int32_t next_tok = 0;
        seppia::kernels::head::SamplerRng rng = req.rng;
        if (m > k_max_decode_m) {
            if (!use_fast_greedy) {
                nn::Ctx sc = nn::Ctx::over(st.decode_scratch.data(),
                                           st.decode_scratch.capacity_bytes(), stream);
                const auto [tk_ids, tk_vals] =
                    slice_topk_rows(sc, st, m, req.sampling.top_k, stream);
                seppia::kernels::head::sample_topk(tk_ids, tk_vals, m, req.sampling.top_k,
                                                   req.sampling, rng, st.step_out_dev->argmax_tokens,
                                                   stream);
                CUDA_CHECK(cudaMemcpyAsync(st.step_io.out_host()->argmax_tokens,
                                           st.step_out_dev->argmax_tokens,
                                           static_cast<std::size_t>(m) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream));
            }
            cuda::sync_download(stream);
            st.step_io.in_flight = false;
            const StepOutDev& out = *st.step_io.out_host();
            next_tok = out.argmax_tokens[0];
            (void)spec::match_wide_slice(
                std::span<const int32_t>(out.argmax_tokens, static_cast<std::size_t>(m)),
                std::span<const int32_t>(step_tokens.data(), static_cast<std::size_t>(m)), 0,
                accepted, next_tok);
            if (!use_fast_greedy) {
                outcome.rng_counter_after = req.rng.counter + static_cast<uint64_t>(accepted + 1);
            }
        } else if (use_fast_greedy || use_fast_topk) {
            const draft::Proposal clipped =
                spec::bind_verify_proposal(*req.proposal, st.dev_prop_tokens, k_draft, false);
            if (use_fast_greedy) {
                seppia::kernels::head::verify_accept_greedy(st.step_out_dev->argmax_tokens, m,
                                                            clipped, st.dev_accept, stream);
            } else {
                nn::Ctx sc = nn::Ctx::over(st.decode_scratch.data(),
                                           st.decode_scratch.capacity_bytes(), stream);
                const auto [tk_ids, tk_vals] =
                    slice_topk_rows(sc, st, m, req.sampling.top_k, stream);
                seppia::kernels::head::verify_accept_topk(tk_ids, tk_vals, m, req.sampling.top_k,
                                                          clipped, req.sampling, rng, st.dev_accept,
                                                          stream);
            }
            CUDA_CHECK(cudaMemcpyAsync(st.host_accept_pinned, st.dev_accept,
                                       sizeof(seppia::kernels::head::AcceptResult),
                                       cudaMemcpyDeviceToHost, stream));
            cuda::sync_download(stream);
            st.step_io.in_flight = false;
            accepted = std::clamp(st.host_accept_pinned->accepted, 0, k_draft);
            next_tok = st.host_accept_pinned->next;
            outcome.rng_counter_after = rng.counter;
        } else {
            if (req.constrain_round) {
                apply_batch_bitmask(bitmask_buf(st), st.dev_logits, rt.model_.vocab_size,
                                    rt.model_.vocab_size,
                                    std::span<const int32_t>(step_tokens.data() + 1,
                                                             static_cast<std::size_t>(k_draft)),
                                    req.constraint, stream);
            }
            const SlotInput sl_in{
                .slot_id = 0,
                .token_id = step_tokens[0],
                .seq_tokens = req.pos,
                .new_page_id = -1,
                .new_logical_page = -1,
                .draft_tokens = k_draft,
                .offset_rows = 0,
            };
            const SlotSampling sl_samp{
                .params = req.sampling,
                .rng_seed = req.rng.seed,
                .rng_counter = req.rng.counter,
                .forced_token_id = -1,
                .has_modifiers = req.has_modifiers,
            };
            BatchRequest breq{};
            breq.slots = std::span<const SlotInput>(&sl_in, 1);
            breq.sampling = std::span<const SlotSampling>(&sl_samp, 1);
            breq.draft_token_ids =
                std::span<const int32_t>(step_tokens.data() + 1, static_cast<std::size_t>(k_draft));
            breq.active_slots = 1;
            breq.bucket_slots = 1;
            breq.total_rows = m;
            breq.verify_bucket_rows = m;
            rt.sampler_.stage_request(breq, stream);
            rt.sampler_.emit_apply_and_sample(st.dev_logits, rt.model_.vocab_size, breq, stream,
                                              req.has_modifiers);
            CUDA_CHECK(cudaMemcpyAsync(st.host_out_token_pinned,
                                       rt.sampler_.slot_accepted_tokens_dev(), sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(st.host_draft_tokens_pinned,
                                       rt.sampler_.sampled_tokens_dev(),
                                       static_cast<std::size_t>(m) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
            cuda::sync_download(stream);
            st.step_io.in_flight = false;
            const int acc_total = std::clamp(*st.host_out_token_pinned, 1, m);
            accepted = acc_total - 1;
            next_tok = st.host_draft_tokens_pinned[accepted];
            outcome.rng_counter_after = req.rng.counter + static_cast<uint64_t>(acc_total);
        }

        outcome.accepted = accepted;
        outcome.verified_rows = m;
        outcome.next_token = next_tok;
        outcome.was_graph_capture = (replay.status == models::GraphReplay::captured);
        return outcome;
    }

    void commit_or_rollback(const spec::StateCommit& sc) override {
        Model& rt = rt_;
        State& st = *rt.state_;
        const Stream stream = rt.stream_.get();

        SEPPIA_CHECK(valid_solo_commit(sc.verified_rows, sc.keep_rows),
                     "qwen4: verification commit exceeds live rows");
        if (last_was_linear_decode_) {
            rt.shift_slot_ple_prev(0, sc.batch_tokens);
            return;
        }
        if (st.num_gdn > 0) {
            st.pending_gdn.arm_solo(last_next_gdn_bank_, sc.tree_commit, sc.round_pos);
        } else {
            st.pending_gdn.reset();
        }

        const bool is_tree = spec::is_tree_path(sc.path);
        const bool is_mega = (sc.path == spec::VerifyPath::mega);
        if (!is_mega) {
            if (is_tree) {
                if (st.flush_gdn_h2d_in_flight && st.ev_flush_gdn_h2d_done) {
                    cuda::sync_stage(st.ev_flush_gdn_h2d_done);
                    st.flush_gdn_h2d_in_flight = false;
                }
                *st.host_flush_tree_commit_pinned = sc.tree_commit;
                CUDA_CHECK(cudaMemcpyAsync(st.dev_flush_tree_commit,
                                           st.host_flush_tree_commit_pinned,
                                           sizeof(seppia::kernels::TreeCommit),
                                           cudaMemcpyHostToDevice, stream));
                if (st.ev_flush_gdn_h2d_done) {
                    st.ev_flush_gdn_h2d_done.record(stream);
                    st.flush_gdn_h2d_in_flight = true;
                }
            }
            rt.commit_solo_non_gdn_deferred(sc.keep_rows, sc.round_pos, is_tree,
                                            sc.record_taps && rt.num_taps_ > 0, stream);
            if (last_solo_seal_wide_) {
                commit_solo_seal_wide_slots(st, rt.model_, sc.keep_rows, stream);
            }
        } else if (last_snap_mega_rollback_ && sc.truncated) {
            rt.rollback_mega_truncated_state(sc.tree_commit, sc.keep_rows, sc.raw_accepted_rows,
                                             sc.round_pos, stream);
        }

        rt.shift_slot_ple_prev(0, sc.batch_tokens);
        if (last_tree_ctx_preproj_) {
            const uint16_t* const taps = taps_ptr();
            if (taps != nullptr) {
                drafter_.note_context_preprojected(
                    taps, last_tree_m_,
                    std::span<const int16_t>(sc.tree_commit.path,
                                             static_cast<std::size_t>(sc.keep_rows)));
            }
        }
        if (sc.is_terminal) {
            rt.flush_pending_gdn_if_needed(stream);
        }
    }

  private:
    Model& rt_;
    draft::Drafter& drafter_;
    bool tree_disabled_noted_ = false;
    int last_next_gdn_bank_ = 0;
    int last_tree_m_ = 0;
    bool last_tree_ctx_preproj_ = false;
    bool last_solo_seal_wide_ = false;
    bool last_snap_mega_rollback_ = false;
    bool last_was_linear_decode_ = false;
};

void Model::set_inputs(std::span<const int32_t> tokens, int position) {
    const int m = static_cast<int>(tokens.size());
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "qwen4::set_inputs: invalid width");
    SEPPIA_CHECK(position >= 0 && position + m <= state_->kv.max_ctx,
                 "qwen4::set_inputs: position exceeds max_ctx_tokens");

    wait_step_in_consumed();
    StepInDev& in = *state_->step_io.in_host();
    in = {};
    for (int i = 0; i < m; ++i) {
        const int32_t tok = tokens[static_cast<std::size_t>(i)];
        state_->last_set_tokens[static_cast<std::size_t>(i)] = tok;
        in.tokens[i] = tok;
    }
    in.pos[0] = static_cast<int64_t>(position);
    in.pos[1] = static_cast<int64_t>(position) + state_->rope_pos_delta[0];
    in.active_rows = m;
    in.active_slots = 1;
    fill_ple_prev_slot0(*state_, *weights_, in.ple_prev);
    state_->cur_pos = position;
}

bool Model::allow_staged_ple_graph() const noexcept {
    return !state_->has_ple || weights_->ple_uva.active() || state_->has_ple_staging_ring();
}

void Model::stage_ple_slot0_for_step(std::span<const int32_t> tokens) {
    if (!state_->has_ple || weights_->ple_uva.active()) return;
    state_->ple_prefetch.drain();
    stage_ple_from_slot(0, 0, tokens);
    state_->ple_ready_event[0].wait(stream_.get());
}

const float* Model::run_step(int m) {
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "qwen4::run_step: decode width out of range");
    sync_pending_draft_prompt();
    flush_pending_gdn_if_needed(stream_.get());
    ensure_kv_capacity(state_->cur_pos + m);

    const std::span<const int32_t> tok_span(state_->last_set_tokens.data(),
                                            static_cast<std::size_t>(m));
    stage_embed_if_host(tok_span);
    const bool ple_uva = state_->has_ple && weights_->ple_uva.active();
    stage_ple_slot0_for_step(tok_span);
    set_l2_window_suspended(false);
    const models::StepKey key = make_step_key(
        m, static_cast<uint8_t>(models::StepHeadKind::dense_logits), models::StepKind::linear_decode,
        current_step_flags(slot0_block_table() != nullptr, wants_sparse_qsa(state_->cur_pos + m)),
        1);
    (void)run_step_graph(key, allow_staged_ple_graph());
    if (state_->has_ple && !ple_uva) {
        state_->ple_consumed_event[0].record(stream_.get());
        state_->ple_ring.set_dev_in_use(0, true);
    }
    return state_->dev_logits;
}

const float* Model::run_step_eager(int m) {
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "qwen4::run_step_eager: decode width out of range");
    core::ScopedRestore<bool> restore(graphs_enabled_, false);
    return run_step(m);
}

void Model::run_greedy_step1() {
    sync_pending_draft_prompt();
    flush_pending_gdn_if_needed(stream_.get());
    ensure_kv_capacity(state_->cur_pos + 1);
    const std::span<const int32_t> tok_span(state_->last_set_tokens.data(), 1);
    stage_embed_if_host(tok_span);
    const bool ple_uva = state_->has_ple && weights_->ple_uva.active();
    stage_ple_slot0_for_step(tok_span);
    set_l2_window_suspended(false);
    const bool fast_greedy = seppia::kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, 1, 1) ||
                             seppia::kernels::dense::exl3_supports_gemv_topk(weights_->lm_head, 1, 1) ||
                             state_->pruned_head.ready;
    const models::StepKey key = make_step_key(
        1,
        static_cast<uint8_t>(fast_greedy ? models::StepHeadKind::pruned_argmax
                                         : models::StepHeadKind::dense_logits),
        models::StepKind::linear_decode,
        current_step_flags(slot0_block_table() != nullptr, wants_sparse_qsa(state_->cur_pos + 1)),
        1);
    (void)run_step_graph(key, allow_staged_ple_graph());
    if (!fast_greedy) {
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), stream_.get());
        nn::Sampler sampler{};
        const seppia::kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                           state_->head_counters, state_->head_counter_bytes};
        sampler.argmax(c, {state_->dev_logits, 1, model_.vocab_size}, state_->dev_argmax,
                       model_.vocab_size, hws);
    }
    if (state_->has_ple && !ple_uva) {
        state_->ple_consumed_event[0].record(stream_.get());
        state_->ple_ring.set_dev_in_use(0, true);
    }
}

const float* Model::decode_logits(int32_t token, int position) {
    sync_pending_draft_prompt();
    flush_pending_gdn_if_needed(stream_.get());
    const std::array<int32_t, 1> tok{token};
    set_inputs(tok, position);
    const float* logits = run_step(1);
    shift_slot_ple_prev(0, tok);
    state_->cur_pos = position + 1;
    if (!state_->slots.host_slot_pos.empty()) state_->slots.host_slot_pos[0] = state_->cur_pos;
    return logits;
}

SpecStats Model::run_spec_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids, draft::Drafter& drafter,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t> prompt_ids, SpecRoundSink* sink) {
    SEPPIA_CHECK(sampling.forced.empty() && state_->gdn_stash_max_rows >= k_max_decode_m,
                 "qwen4::run_spec_decode: requires unforced sampling and initialized stash");

    const bool seal_wide_ready =
        !kv::is_sealed(state_->kv.format) || state_->kv.num_layers == 0 ||
        (slot0_block_table() != nullptr && state_->has_solo_stash(state_->gdn_stash_max_rows));
    int max_wide_rows = k_max_decode_m;
    if (seal_wide_ready) {
        const int raw_wide_cap = std::min(state_->gdn_stash_max_rows, k_max_step_rows);
        for (uint8_t br : k_step_row_buckets) {
            if (static_cast<int>(br) <= raw_wide_cap) max_wide_rows = static_cast<int>(br);
        }
    }

    struct SessionScope {
        Model& rt;
        SessionScope(Model& m, int pos) : rt(m) {
            rt.sync_pending_draft_prompt();
            rt.flush_pending_gdn_if_needed(rt.stream_.get());
            rt.set_l2_window_suspended(false);
            const bool has_offloaded = has_live_offloaded_experts(*rt.weights_);
            if (!rt.solo_draft_cost_.is_configured() ||
                rt.solo_draft_cost_.has_offloaded_experts() != has_offloaded) {
                rt.solo_draft_cost_.configure(has_offloaded);
            }
            const int need_rows = std::max(k_max_decode_m, rt.state_->gdn_stash_max_rows);
            (void)rt.sampler_.ensure_spec_rows(
                rt.model_.vocab_size, std::max(1, rt.state_->slots.max_slots), need_rows,
                rt.stream_.get(), 0.0f, k_graph_top_k, [&] { rt.clear_all_graphs(); });
            rt.state_->cur_pos = pos;
            if (!rt.state_->slots.host_slot_pos.empty()) rt.state_->slots.host_slot_pos[0] = pos;
        }
        ~SessionScope() noexcept {
            try {
                rt.sync_pending_draft_prompt();
                rt.flush_pending_gdn_if_needed(rt.stream_.get());
                rt.drain_ple_staging();
            } catch (...) {
                if (rt.state_) rt.state_->pending_gdn.reset();
            }
        }
    } scope(*this, start_pos);

    Qwen4Verify vm(*this, drafter);
    spec::VerifyConfig cfg{};
    cfg.model = this;
    cfg.sampler = &sampler_;
    cfg.solo_draft_cost = &solo_draft_cost_;
    cfg.spill_moe = weights_->spill_moe.get();
    cfg.pending_spill_settle_rows = &state_->pending_spill_settle_rows;
    cfg.cur_pos = &state_->cur_pos;
    cfg.slot0_pos =
        !state_->slots.host_slot_pos.empty() ? &state_->slots.host_slot_pos[0] : nullptr;
    cfg.taps_dev = vm.taps_ptr();
    if (slot0_block_table() != nullptr && !state_->slots.host_slot_pages.empty()) {
        cfg.slot0_pages = &state_->slots.host_slot_pages[0];
    }
    cfg.stream = stream_.get();
    cfg.vocab_size = model_.vocab_size;
    cfg.max_ctx_tokens = state_->kv.max_ctx;
    cfg.logits_stride_elems = model_.vocab_size;
    cfg.max_decode_m = k_max_decode_m;
    cfg.max_wide_rows = max_wide_rows;
    cfg.max_tree_nodes = k_qwen4_max_tree_nodes;
    cfg.evict_tree_nodes = k_evict_tree_m;
    cfg.has_taps = drafter.has_taps() && num_taps_ > 0;
    cfg.seal_wide_ready = seal_wide_ready;
    cfg.has_offloaded_experts = has_live_offloaded_experts(*weights_);

    return spec::run_verify(vm, cfg, first_logits_dev, start_pos, max_new_tokens, sampling,
                            stop_ids, drafter, on_tokens, cancel, prompt_ids, sink,
                            &draft_host_io_);
}

}  // namespace seppia::models::qwen4
