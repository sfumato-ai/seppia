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

nn::BitmaskBuf bitmask_buf(const State& st) noexcept {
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

nn::StepHeadKind pick_solo_head_kind(const Weights& w, const State& st,
                                     const seppia::kernels::head::SamplingParams& sp,
                                     bool has_modifiers, bool constrained) noexcept {
    if (constrained || has_modifiers) return nn::StepHeadKind::dense_logits;
    if (sp.temperature <= 0.0f) {
        const bool fast =
            seppia::kernels::dense::supports_s8tc_q6k_topk(w.lm_head, k_max_decode_m, 1) ||
            seppia::kernels::dense::exl3_supports_gemv_topk(w.lm_head, 1, 1) ||
            st.pruned_head.ready;
        return fast ? nn::StepHeadKind::pruned_argmax : nn::StepHeadKind::dense_logits;
    }
    if (sp.top_k >= 1 && sp.top_k <= k_graph_top_k) {
        const bool fast = seppia::kernels::dense::supports_s8tc_q6k_topk(
                              w.lm_head, k_max_decode_m, k_graph_top_k) ||
                          st.pruned_head.ready;
        if (fast) return nn::StepHeadKind::pruned_topk;
    }
    return nn::StepHeadKind::dense_logits;
}

template <class T>
void upload_flush_staged(State& st, T* host_pinned, T* dev_dst, const T& val, Stream stream,
                         bool arm_event = true) {
    if (st.flush_gdn_h2d_in_flight && st.ev_flush_gdn_h2d_done) {
        cuda::sync_stage(st.ev_flush_gdn_h2d_done);
        st.flush_gdn_h2d_in_flight = false;
    }
    *host_pinned = val;
    CUDA_CHECK(cudaMemcpyAsync(dev_dst, host_pinned, sizeof(T), cudaMemcpyHostToDevice, stream));
    if (arm_event && st.ev_flush_gdn_h2d_done) {
        st.ev_flush_gdn_h2d_done.record(stream);
        st.flush_gdn_h2d_in_flight = true;
    }
}

}  // namespace

class Qwen4Verify final : public models::ModelVerify {
  public:
    Qwen4Verify(Model& rt, const std::vector<int32_t>* slot0_pages, spec::Drafter& drafter,
                int max_wide_rows) noexcept
        : models::ModelVerify(rt, slot0_pages),
          rt_(rt),
          drafter_(drafter),
          max_wide_rows_(max_wide_rows) {}

    const uint16_t* taps_ptr() const noexcept {
        return rt_.wants_raw_hc_ ? reinterpret_cast<const uint16_t*>(rt_.state_->dev_hc_mid)
                                 : (drafter_.has_taps() ? rt_.state_->dev_taps : nullptr);
    }

    int stage_ple_tree_async(const void* src_spec, const seppia::kernels::TreeSpec* dev_tree_spec,
                             seppia::kernels::TreeSpec* fallback_host_buf,
                             std::span<const int32_t> prev_tokens, int tree_m,
                             Stream compute_stream) {
        perf::Range nvtx_range("stage_ple_tree_async");
        State& st = *rt_.state_;
        const Weights& w = *rt_.weights_;
        if (!st.has_ple || tree_m <= 0) return 0;
        SEPPIA_CHECK(tree_m <= k_qwen4_max_tree_nodes && tree_m <= st.ple_max_stage_tokens,
                     "qwen4: tree_m exceeds PLE staging capacity");
        const int slot = st.ple_ring.next_slot();
        const auto idx = static_cast<std::size_t>(slot);
        st.ple_prefetch.wait_slot(slot);
        const Stream copy_stream = st.ple_copy_stream.get();

        seppia::kernels::TreeSpec* const ring_buf = st.host_tree_spec_ring[idx];
        seppia::kernels::TreeSpec* const host_tree_buf =
            ring_buf != nullptr ? ring_buf : fallback_host_buf;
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
            CUDA_CHECK(cudaMemcpyAsync(host_tree_buf, dev_tree_spec,
                                       sizeof(seppia::kernels::TreeSpec), cudaMemcpyDeviceToHost,
                                       copy_stream));
            st.tree_spec_d2h_ev[idx].record(copy_stream);
            if (!st.tree_spec_d2h_ev[idx].is_ready()) cuda::sync_stage(st.tree_spec_d2h_ev[idx]);
        }

        const PleParams& pp = w.ple_table.params;
        const std::size_t n_rows =
            static_cast<std::size_t>(tree_m) * static_cast<std::size_t>(pp.n_heads);
        constexpr std::size_t k_max_tree_rows =
            static_cast<std::size_t>(k_qwen4_max_tree_nodes) *
            static_cast<std::size_t>(k_max_ple_heads);
        std::array<int32_t, k_max_tree_rows> row_ids{};
        const std::span<int32_t> ids(row_ids.data(), n_rows);
        hash_tokens(
            pp, std::span<const int32_t>(host_tree_buf->tokens, static_cast<std::size_t>(tree_m)),
            prev_tokens, ids,
            std::span<const int8_t>(host_tree_buf->parent, static_cast<std::size_t>(tree_m)));
        rt_.stage_ple_rows_deduped(slot, ids, tree_m, copy_stream);
        st.ple_ready_event[idx].wait(compute_stream);
        return slot;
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

    spec::VerifyMode mode(const Sampling& sampling, bool has_modifiers, const spec::Drafter& d,
                          int pos, int) override {
        const State& st = *rt_.state_;
        const Weights& w = *rt_.weights_;
        const seppia::kernels::head::SamplingParams sp = spec::to_sampling_params(sampling);
        const nn::StepHeadKind head_kind = pick_solo_head_kind(w, st, sp, has_modifiers, false);
        const bool fast_greedy = (head_kind == nn::StepHeadKind::pruned_argmax);
        const bool fast_topk = (head_kind == nn::StepHeadKind::pruned_topk);
        const SoloTreeVerifyInput tree_in =
            rt_.solo_tree_verify_input(d, sampling, has_modifiers);
        const bool supports_tree = can_solo_tree_verify(tree_in);
        if (d.supports_tree_mode() && !supports_tree && !tree_disabled_noted_) {
            tree_disabled_noted_ = true;
            const char* reason = tree_in.embed_on_host ? "embed_on_host (UVA unavailable)"
                               : !tree_in.tree_ple_ok    ? "PLE copy stream unavailable"
                               : !tree_in.tree_kv_ok     ? "unsupported KV format"
                               : tree_in.has_modifiers   ? "active logit modifiers"
                                                         : "dense logits workspace unavailable";
            perf::state().note("tree_verify_disabled", reason);
        }

        const bool sealed_kv_wide_ready =
            !kv::is_sealed(st.kv.format) || st.kv.num_layers == 0 ||
            (rt_.slot0_block_table() != nullptr && st.has_solo_stash(st.gdn_stash_max_rows));
        spec::VerifyMode vm = plan_solo_verify_mode(SoloVerifyModeInput{
            .supports_tree = supports_tree,
            .fast_greedy = fast_greedy,
            .fast_topk = fast_topk,
            .dense_tree = tree_in.dense_tree,
            .sealed_kv_wide_ready = sealed_kv_wide_ready,
            .pos = pos,
            .indexer_compress_ratio = rt_.model_.indexer_compress_ratio,
            .wants_sparse_qsa = rt_.wants_sparse_qsa(pos + k_max_decode_m),
        });
        vm.allow_branching_tree = supports_tree;
        return vm;
    }

    spec::VerifyStepOutcome verify_step(const spec::VerifyStepRequest& req,
                                        spec::Drafter& d) override {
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
            const nn::StepHeadKind head_kind =
                pick_solo_head_kind(w, st, req.sampling, req.has_modifiers, req.constrain_round);
            const bool use_fast_greedy = (head_kind == nn::StepHeadKind::pruned_argmax);
            const bool use_fast_topk = (head_kind == nn::StepHeadKind::pruned_topk);
            rt.set_inputs(tok_arr, req.pos);
            rt.ensure_kv_capacity(req.pos + 1);
            rt.stage_embed_if_host(tok_arr);
            rt.stage_ple_slot0_for_step(tok_arr);
            const nn::StepKey key = rt.make_step_key(
                1, static_cast<uint8_t>(head_kind), nn::StepKind::linear_decode,
                rt.current_step_flags(paged_slot0, rt.wants_sparse_qsa(req.pos + 1), false), 1);
            rt.join_async_gdn_commit_if_needed(stream);
            const cuda::GraphOutcome replay =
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
                    (void)nn::apply_single_bitmask(bitmask_buf(st), st.dev_logits, st.dev_logits,
                                               rt.model_.vocab_size, rt.model_.vocab_size,
                                               req.constraint, stream);
                }
                const nn::SlotInput sl_in{
                    .slot_id = 0,
                    .token_id = anchor,
                    .seq_tokens = req.pos,
                    .new_page_id = -1,
                    .new_logical_page = -1,
                    .draft_tokens = 0,
                    .offset_rows = 0,
                };
                const nn::SlotSampling sl_samp{
                    .params = req.sampling,
                    .rng_seed = req.rng.seed,
                    .rng_counter = req.rng.counter,
                    .forced_token_id = -1,
                    .has_modifiers = req.has_modifiers,
                };
                nn::BatchRequest breq{};
                breq.slots = std::span<const nn::SlotInput>(&sl_in, 1);
                breq.sampling = std::span<const nn::SlotSampling>(&sl_samp, 1);
                breq.active_slots = 1;
                breq.bucket_slots = 1;
                breq.total_rows = 1;
                rt.sampler_.stage_request(breq, stream);
                rt.sampler_.emit_apply_and_sample(st.dev_logits, rt.model_.vocab_size, breq, stream,
                                                  req.has_modifiers);
                CUDA_CHECK(cudaMemcpyAsync(st.host_out_token_pinned,
                                           rt.sampler_.sampled_tokens_dev(), sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(st.host_solo_error_pinned,
                                           rt.sampler_.slot_errors_dev(), sizeof(nn::SlotError),
                                           cudaMemcpyDeviceToHost, stream));
                cuda::sync_download(stream);
                st.step_io.in_flight = false;
                if (*st.host_solo_error_pinned != nn::SlotError::none) {
                    throw std::runtime_error("invalid_logits");
                }
                single_tok = *st.host_out_token_pinned;
                if (req.sampling.temperature > 0.0f) outcome.rng_counter_after = req.rng.counter + 1;
            }
            last_was_linear_decode_ = true;
            outcome.accepted = 0;
            outcome.verified_rows = 1;
            outcome.next_token = single_tok;
            outcome.was_graph_capture = (replay.status == cuda::GraphReplay::captured);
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
                    req.tree_spec_dev, st.dev_tree_spec, host_tree_buf,
                    std::span<const int32_t>(in.ple_prev,
                                             static_cast<std::size_t>(ple_prev_count(w))),
                    tree_m, stream);
            }
            st.cur_pos = req.pos;

            const bool overlap_ctx_proj = rt.can_overlap_draft_ctx_proj(tree_m);
            last_tree_ctx_preproj_ = need_taps && overlap_ctx_proj;
            const uint8_t tree_flags = rt.current_step_flags(
                paged_slot0, rt.wants_sparse_qsa(req.pos + tree_m), overlap_ctx_proj);
            const nn::StepHeadKind tree_head =
                (req.head_path == nn::HeadSamplePath::pruned_argmax)
                    ? nn::StepHeadKind::pruned_argmax
                    : ((req.head_path == nn::HeadSamplePath::pruned_topk)
                           ? nn::StepHeadKind::pruned_topk
                           : nn::StepHeadKind::dense_logits);
            const nn::StepKey key = rt.make_step_key(
                tree_m, static_cast<uint8_t>(tree_head),
                is_mega ? nn::StepKind::solo_drafter_mega
                        : nn::StepKind::solo_verify_only,
                tree_flags, 1, static_cast<uint8_t>(tree_ple_slot));
            if (!is_mega && req.snap_mega_rollback) {
                rt.snapshot_mega_rollback_state(req.pos, tree_m, stream);
            }
            rt.join_async_gdn_commit_if_needed(stream);
            const cuda::GraphOutcome replay =
                rt.run_step_graph(key, rt.allow_staged_ple_graph());
            if (st.has_ple && !ple_uva) {
                const auto slot_idx = static_cast<std::size_t>(tree_ple_slot);
                st.ple_consumed_event[slot_idx].record(stream);
                st.ple_ring.set_dev_in_use(tree_ple_slot, true);
            }
            if (!is_mega) {
                if (tree_head == nn::StepHeadKind::pruned_argmax) {
                    seppia::kernels::head::verify_accept_tree_greedy(
                        st.step_out_dev->argmax_tokens, st.dev_tree_spec,
                        &st.step_out_dev->solo_out.accept, &st.step_out_dev->tree_commit,
                        st.step_out_dev->solo_out.emitted, stream);
                } else if (tree_head == nn::StepHeadKind::pruned_topk) {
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
            outcome.stream_synced = true;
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
            outcome.was_graph_capture = (replay.status == cuda::GraphReplay::captured);
            outcome.is_tree_actual = true;
            if (req.sampling.temperature > 0.0f) {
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
                : pick_solo_verify_rows(m, max_wide_rows_);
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

        const nn::StepHeadKind head_kind =
            pick_solo_head_kind(w, st, req.sampling, req.has_modifiers, req.constrain_round);
        const bool use_fast_greedy = (head_kind == nn::StepHeadKind::pruned_argmax);
        const bool use_fast_topk = (head_kind == nn::StepHeadKind::pruned_topk);
        const bool overlap_ctx_proj =
            exec_rows <= k_max_decode_m && rt.can_overlap_draft_ctx_proj(exec_rows);
        const uint8_t step_flags = rt.current_step_flags(
            paged_slot0, rt.wants_sparse_qsa(req.pos + exec_rows), overlap_ctx_proj);
        const nn::StepKey verify_key = rt.make_step_key(
            bucket_rows, static_cast<uint8_t>(head_kind), nn::StepKind::solo_verify_only,
            step_flags, 1);
        last_solo_seal_wide_ =
            step_key_uses_solo_stash(verify_key, st.kv.format, st.kv.num_layers);
        if (last_solo_seal_wide_) {
            SEPPIA_CHECK(st.has_solo_stash(exec_rows), "qwen4: missing verification stash");
            upload_flush_staged(st, st.host_flush_gdn_slots_pinned, st.dev_flush_gdn_slots,
                                seppia::kernels::SlotInput{
                                    .slot_id = 0,
                                    .token_id = step_tokens[0],
                                    .seq_tokens = req.pos,
                                    .new_page_id = -1,
                                    .new_logical_page = -1,
                                    .draft_tokens = exec_rows - 1,
                                    .offset_rows = 0,
                                },
                                stream, false);
        }

        const bool tree_ctx_tail_eager =
            d.supports_tree_mode() && req.path != spec::VerifyPath::wide &&
            req.path != spec::VerifyPath::cascade && m <= k_max_decode_m &&
            tree_linear_bucket > rem_ctx;
        rt.join_async_gdn_commit_if_needed(stream);
        const cuda::GraphOutcome replay =
            rt.run_step_graph(verify_key, !tree_ctx_tail_eager && rt.allow_staged_ple_graph());
        if (need_taps && overlap_ctx_proj && rt.drafter_ != nullptr && st.dev_taps != nullptr) {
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
            outcome.stream_synced = true;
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
            const spec::Proposal clipped =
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
                                       sizeof(seppia::kernels::head::Acceptance),
                                       cudaMemcpyDeviceToHost, stream));
            cuda::sync_download(stream);
            st.step_io.in_flight = false;
            outcome.stream_synced = true;
            accepted = std::clamp(st.host_accept_pinned->accepted, 0, k_draft);
            next_tok = st.host_accept_pinned->next;
            outcome.rng_counter_after = rng.counter;
        } else {
            if (req.constrain_round) {
                nn::apply_batch_bitmask(bitmask_buf(st), st.dev_logits, rt.model_.vocab_size,
                                    rt.model_.vocab_size,
                                    std::span<const int32_t>(step_tokens.data() + 1,
                                                             static_cast<std::size_t>(k_draft)),
                                    req.constraint, stream);
            }
            const nn::SlotInput sl_in{
                .slot_id = 0,
                .token_id = step_tokens[0],
                .seq_tokens = req.pos,
                .new_page_id = -1,
                .new_logical_page = -1,
                .draft_tokens = k_draft,
                .offset_rows = 0,
            };
            const nn::SlotSampling sl_samp{
                .params = req.sampling,
                .rng_seed = req.rng.seed,
                .rng_counter = req.rng.counter,
                .forced_token_id = -1,
                .has_modifiers = req.has_modifiers,
            };
            nn::BatchRequest breq{};
            breq.slots = std::span<const nn::SlotInput>(&sl_in, 1);
            breq.sampling = std::span<const nn::SlotSampling>(&sl_samp, 1);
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
            CUDA_CHECK(cudaMemcpyAsync(st.host_solo_error_pinned, rt.sampler_.slot_errors_dev(),
                                       sizeof(nn::SlotError), cudaMemcpyDeviceToHost, stream));
            cuda::sync_download(stream);
            st.step_io.in_flight = false;
            outcome.stream_synced = true;
            if (*st.host_solo_error_pinned != nn::SlotError::none) {
                throw std::runtime_error("invalid_logits");
            }
            const int acc_total = std::clamp(*st.host_out_token_pinned, 1, m);
            accepted = acc_total - 1;
            next_tok = st.host_draft_tokens_pinned[accepted];
            outcome.rng_counter_after = req.rng.counter + static_cast<uint64_t>(acc_total);
        }

        outcome.accepted = accepted;
        outcome.verified_rows = m;
        outcome.next_token = next_tok;
        outcome.was_graph_capture = (replay.status == cuda::GraphReplay::captured);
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
        const bool is_tree = spec::is_tree_path(sc.path);
        const bool is_mega = (sc.path == spec::VerifyPath::mega);
        const bool async_gdn = (st.num_gdn > 0) && rt.use_async_gdn_commit();
        if (async_gdn) {
            st.pending_gdn.reset();
        } else if (st.num_gdn > 0) {
            st.pending_gdn.arm_solo(last_next_gdn_bank_, sc.tree_commit, sc.round_pos);
        } else {
            st.pending_gdn.reset();
        }

        if (!is_mega) {
            if (is_tree || async_gdn) {
                upload_flush_staged(st, st.host_flush_tree_commit_pinned, st.dev_flush_tree_commit,
                                    sc.tree_commit, stream);
            }
            rt.commit_solo_non_gdn_deferred(sc.keep_rows, sc.round_pos, is_tree,
                                            sc.record_taps && rt.num_taps_ > 0, stream);
            if (last_solo_seal_wide_) {
                static_assert(k_max_step_rows <= kv::k_seal_max_commit_rows);
                upload_flush_staged(st, st.host_flush_gdn_accepted_pinned,
                                    st.dev_flush_gdn_accepted, sc.keep_rows, stream);
                spec::commit_gqa_batch(
                    st.kv.gqa_commit_target(st.seal_kv_stash, gqa_shape_of(rt.model_)),
                    st.dev_flush_gdn_slots, st.dev_flush_gdn_accepted, nullptr, 1, false,
                    st.slots.dev_block_tables, st.slots.max_pages_per_slot, stream);
            }
        } else if (last_snap_mega_rollback_ && sc.truncated) {
            rt.rollback_mega_truncated_state(sc.tree_commit, sc.keep_rows, sc.raw_accepted_rows,
                                             sc.round_pos, stream);
        }

        if (async_gdn) {
            const seppia::kernels::TreeCommit* commit_ptr = nullptr;
            if (is_mega && !sc.truncated) {
                commit_ptr = &st.step_out_dev->tree_commit;
            } else if (is_mega && sc.truncated) {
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
                commit_ptr = st.dev_flush_tree_commit;
            } else {
                commit_ptr = st.dev_flush_tree_commit;
            }
            const seppia::kernels::gdn::HeadMap head_map = first_gdn_head_map(*rt.weights_);
            const seppia::kernels::gdn::Shape shape = make_gdn_shape(
                rt.model_, st.gdn_rec.size(), rt.cfg_.facts.l2_bytes, head_map, 1,
                rt.cfg_.profile.precision.paths.l2_persist_state);
            st.ev_gdn_commit_fork.record(stream);
            st.ev_gdn_commit_fork.wait(st.aux_stream.get());
            seppia::kernels::gdn::commit_all_layers(shape, st.dev_gdn_commit_descs[0], st.num_gdn,
                                                    commit_ptr, 0, st.aux_stream.get());
            st.ev_gdn_commit_done.record(st.aux_stream.get());
            st.gdn_commit_in_flight = true;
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
            if (async_gdn) {
                rt.join_async_gdn_commit_if_needed(stream);
            } else {
                rt.flush_pending_gdn_if_needed(stream);
            }
        }
    }

  private:
    Model& rt_;
    spec::Drafter& drafter_;
    int max_wide_rows_ = k_max_decode_m;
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
    const nn::StepKey key = make_step_key(
        m, static_cast<uint8_t>(nn::StepHeadKind::dense_logits), nn::StepKind::linear_decode,
        current_step_flags(slot0_block_table() != nullptr, wants_sparse_qsa(state_->cur_pos + m)),
        1);
    (void)run_step_graph(key, allow_staged_ple_graph());
    if (state_->has_ple && !ple_uva) {
        state_->ple_consumed_event[0].record(stream_.get());
        state_->ple_ring.set_dev_in_use(0, true);
    }
    return state_->dev_logits;
}

const float* Model::step_logits(std::span<const int32_t> tokens, int pos) {
    sync_pending_draft_prompt();
    flush_pending_gdn_if_needed(stream_.get());
    set_inputs(tokens, pos);
    const float* logits = run_step(static_cast<int>(tokens.size()));
    if (tokens.size() == 1) {
        shift_slot_ple_prev(0, tokens);
        state_->cur_pos = pos + 1;
        if (!state_->slots.host_slot_pos.empty()) state_->slots.host_slot_pos[0] = state_->cur_pos;
    }
    return logits;
}

spec::Stats Model::run_spec_decode(const SpecRequest& req,
                                   FunctionRef<bool(std::span<const int32_t>)> on_tokens) {
    SEPPIA_CHECK(req.drafter != nullptr, "qwen4::run_spec_decode: null drafter");
    spec::Drafter& drafter = *req.drafter;
    SEPPIA_CHECK(req.sampling.forced.empty() && state_->gdn_stash_max_rows >= k_max_decode_m,
                 "qwen4::run_spec_decode: requires unforced sampling and initialized stash");

    const bool seal_wide_ready =
        !kv::is_sealed(state_->kv.format) || state_->kv.num_layers == 0 ||
        (slot0_block_table() != nullptr && state_->has_solo_stash(state_->gdn_stash_max_rows));
    const mem::SoloWideMode solo_wide = mem::plan_solo_wide_mode(
        drafter.kind(), drafter.slot_caps().max_suffix_slots > 0,
        family().caps.max_dflash2_cascade_passes);
    int max_wide_rows = k_max_decode_m;
    if (seal_wide_ready) {
        int raw_wide_cap = std::min(state_->gdn_stash_max_rows, k_max_step_rows);
        if (kv::is_sealed(state_->kv.format) && state_->kv.num_layers > 0) {
            raw_wide_cap = std::min(raw_wide_cap, kv::k_seal_max_exact_verify_rows);
        }
        max_wide_rows =
            mem::floor_solo_wide_bucket_rows(solo_wide, raw_wide_cap, k_max_decode_m);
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
    } scope(*this, req.start_pos);

    const std::vector<int32_t>* slot0_pages =
        (slot0_block_table() != nullptr && !state_->slots.host_slot_pages.empty())
            ? &state_->slots.host_slot_pages[0]
            : nullptr;
    Qwen4Verify vm(*this, slot0_pages, drafter, max_wide_rows);
    spec::VerifyConfig cfg{};
    cfg.sampler = &sampler_;
    cfg.solo_draft_cost = &solo_draft_cost_;
    cfg.spill_moe = weights_->spill_moe.get();
    cfg.pending_spill_settle_rows = &state_->pending_spill_settle_rows;
    cfg.cur_pos = &state_->cur_pos;
    cfg.slot0_pos =
        !state_->slots.host_slot_pos.empty() ? &state_->slots.host_slot_pos[0] : nullptr;
    cfg.taps_dev = vm.taps_ptr();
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

    const spec::Stats stats = spec::run_verify(
        vm, cfg, req.first_logits_dev, req.start_pos, req.max_new_tokens, req.sampling,
        req.stop_ids, drafter, on_tokens, req.cancel, req.prompt_ids, req.sink, &draft_host_io_);
    moe_tier_.refresh_stats();
    return stats;
}

SoloTreeVerifyInput Model::solo_tree_verify_input(const spec::Drafter& drafter,
                                                  const Sampling& sampling,
                                                  bool has_modifiers) const noexcept {
    const State& st = *state_;
    const Weights& w = *weights_;
    const seppia::kernels::head::SamplingParams sp = spec::to_sampling_params(sampling);
    const bool ple_uva = st.has_ple && w.ple_uva.active();
    const bool greedy = (sp.temperature <= 0.0f);
    const int tree_top_k = greedy ? 1 : sp.top_k;
    const bool exl3_greedy = seppia::kernels::dense::exl3_supports_gemv_topk(w.lm_head, 1, 1);
    const nn::HeadSampleQuery head_query{
        .m = k_max_decode_m,
        .top_k = tree_top_k,
        .pruned_max_m = seppia::kernels::head::pruned::k_max_batch_rows,
        .pruned_max_k = k_graph_top_k,
        .has_pruned = st.pruned_head.ready,
        .has_s8tc_q6k = seppia::kernels::dense::supports_s8tc_q6k_topk(
            w.lm_head, k_max_decode_m, tree_top_k),
        .has_exl3_topk = (tree_top_k == 1) && exl3_greedy,
    };
    const bool tree_ple_ok =
        !st.has_ple || ple_uva ||
        (static_cast<bool>(st.ple_copy_stream) && st.has_ple_staging_ring());
    return SoloTreeVerifyInput{
        .kv_resident_active = info_.kv_resident_active,
        .drafter_supports_tree = drafter.supports_tree_mode(),
        .embed_on_host = w.embed_on_host,
        .tree_ple_ok = tree_ple_ok,
        .tree_kv_ok = kv::is_supported_format(st.kv.format),
        .has_modifiers = has_modifiers,
        .head_query = head_query,
        .dense_tree = !has_modifiers && st.dev_logits != nullptr && st.head_scratch != nullptr,
    };
}

bool Model::supports_solo_fastpath(const spec::Drafter& drafter,
                                   const Sampling& sampling) const noexcept {
    if (info_.kv_resident_active || !state_ || !weights_ || !sampling.forced.empty() ||
        state_->gdn_stash_max_rows < k_max_decode_m) {
        return false;
    }
    return allows_solo_fastpath(
        solo_tree_verify_input(drafter, sampling, sampling.has_logit_modifiers()));
}

}  // namespace seppia::models::qwen4
