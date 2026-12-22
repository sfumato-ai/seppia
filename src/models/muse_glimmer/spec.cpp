#include "models/muse_glimmer/internal.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/common/tree_spec.h"
#include "kernels/head/head.h"
#include "models/common/hybrid.h"
#include "models/common/spec/draft_io.h"
#include "models/common/spec/policy.h"
#include "models/common/spec/round.h"
#include "nn/embedding.h"
#include "nn/head.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>

namespace seppia::models::muse_glimmer {
namespace {

models::BitmaskBuf make_bitmask_buf(const State& st) noexcept {
    return {st.host_bitmask_pinned, st.dev_bitmask, st.bitmask_words, st.bitmask_stride_words};
}

int32_t sample_one_from_logits(State& st, int vocab_size, Stream stream,
                               const nn::Sampler& sampler, kernels::head::SamplerRng& rng,
                               const kernels::head::Workspace& hws, const float* logits_dev,
                               const models::LogitModifier& modifier, TokenConstraint* constraint) {
    const float* modified =
        modifier.apply(logits_dev, st.dev_logits, nullptr, 1, vocab_size, stream);
    const float* masked = models::apply_single_bitmask(make_bitmask_buf(st), modified,
                                                       st.dev_logits, vocab_size, vocab_size,
                                                       constraint, stream);
    nn::Ctx c = nn::Ctx::over(st.decode_scratch.data(), st.decode_scratch.capacity_bytes(), stream);
    if (sampler.params.temperature <= 0.0f) {
        sampler.argmax(c, {masked, 1, vocab_size}, st.dev_argmax, vocab_size, hws);
    } else {
        sampler.sample(c, {masked, 1, vocab_size}, rng, st.dev_argmax, vocab_size, hws);
    }
    CUDA_CHECK(cudaMemcpyAsync(st.host_out_token_pinned, st.dev_argmax, sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream));
    cuda::sync_download(stream);
    return *st.host_out_token_pinned;
}

}  // namespace

SpecStats Runtime::run_spec_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                                   const Sampling& sampling, std::span<const int32_t> stop_ids,
                                   draft::Drafter& drafter,
                                   const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                   CancelToken cancel, std::span<const int32_t> prompt_ids,
                                   const SpecRoundHook* hook) {
    SpecStats stats{};
    if (max_new_tokens <= 0) {
        stats.finish = FinishReason::length;
        return stats;
    }

    Stream s = stream_.get();
    State& st = *state_;
    const ArchParams& arch = weights_->arch;
    const int vocab = arch.vocab_size;

    const kernels::head::Workspace hws{st.head_scratch, st.head_scratch_bytes,
                                       st.head_counters, st.head_counter_bytes};
    kernels::head::SamplerRng rng{resolve_seed(sampling.seed), 0};
    kernels::head::SamplingParams sp = to_sampling_params(sampling);
    sp.softcap = 0.0f;
    nn::Sampler sampler{sp};
    models::LogitModifier modifier;
    modifier.begin(st.penalty_buf, sampling, prompt_ids, s);
    TokenConstraint* constraint = sampling.constraint.get();

    const int32_t first_tok =
        sample_one_from_logits(st, vocab, s, sampler, rng, hws, first_logits_dev, modifier,
                               constraint);
    validate_sampled_token(first_tok, vocab);
    if (constraint != nullptr) {
        constraint->accept(first_tok);
        constraint->commit();
    }
    modifier.commit(std::span<const int32_t>(&first_tok, 1), s);
    stats.generated_tokens = 1;

    if (!on_tokens(std::span<const int32_t>(&first_tok, 1))) {
        stats.finish = FinishReason::cancelled;
        return stats;
    }
    if (is_stop_token(first_tok, stop_ids)) {
        stats.finish = FinishReason::stop;
        return stats;
    }
    if (stats.generated_tokens >= max_new_tokens) {
        stats.finish = FinishReason::length;
        return stats;
    }

    int pos = start_pos;
    int32_t anchor = first_tok;
    std::array<int32_t, k_max_step_rows> batch_toks{};
    std::array<int32_t, k_max_step_rows> draft_host{};
    std::array<int32_t, k_max_step_rows> wide_probe{};
    int32_t host_count_tmp = 0;
    draft::SpecPolicy* const spec_policy = hook != nullptr ? hook->spec_policy : nullptr;
    draft::DraftPolicy draft_policy(false);
    auto clock_now = [&]() {
        return (hook != nullptr && hook->clock) ? hook->clock() : std::chrono::steady_clock::now();
    };

    const bool use_taps = (num_taps_ > 0 && st.dev_taps != nullptr);
    const bool tree_hw_ready =
        use_taps && drafter.supports_tree_mode() && sampling.temperature <= 0.0f &&
        !modifier.is_active() && st.pruned_unembed.ready && !weights_->embed_on_host &&
        st.dev_tree_spec != nullptr && st.dev_tree_commit != nullptr &&
        st.dev_tree_emitted != nullptr;
    struct TreeModeResetGuard {
        draft::Drafter& d;
        bool active = false;
        ~TreeModeResetGuard() noexcept {
            if (active) d.set_tree_config(draft::TreeConfig{.enabled = false});
        }
    } tree_mode_guard{drafter, use_taps};
    auto target_tree_nodes_for = [&](int rem_tokens, int verify_nodes) noexcept -> int {
        if (!tree_hw_ready) return 0;
        if (constraint != nullptr && constraint->is_active()) return 0;
        const int cap = std::min({k_max_decode_m, verify_nodes, rem_tokens});
        if (cap >= 16 && (constraint == nullptr || !constraint->may_activate_within(15))) {
            return 16;
        }
        if (cap >= 12 && (constraint == nullptr || !constraint->may_activate_within(11))) {
            return 12;
        }
        if (cap >= 8 && (constraint == nullptr || !constraint->may_activate_within(7))) {
            return 8;
        }
        return 0;
    };
    bool tree_configured = false;
    bool tree_enabled = false;
    int configured_tree_nodes = 0;
    auto sync_tree_mode = [&](int target_nodes) noexcept {
        const bool want = tree_hw_ready && target_nodes >= 8;
        const int next_nodes = want ? target_nodes : 0;
        if (tree_configured && want == tree_enabled && next_nodes == configured_tree_nodes) return;
        tree_configured = true;
        tree_enabled = want;
        configured_tree_nodes = next_nodes;
        drafter.set_tree_config(draft::TreeConfig{
            .enabled = want,
            .target_nodes = configured_tree_nodes,
            .evict_nodes = 0,
            .temp = want ? 1.0f : 0.0f,
            .depth_decay = 1.0f,
            .max_width = 4,
        });
    };
    if (use_taps) {
        const int budget0 = drafter.max_verify_nodes();
        const int cap0 = budget0 > 0 ? std::min(k_max_decode_m, budget0) : k_max_decode_m;
        const SoloConstraintGate init_gate = eval_solo_constraint_gate(
            constraint, max_new_tokens - stats.generated_tokens, 8, 15,
            draft::DraftPolicy::k_cascade_bucket_rows);
        const int rem0 = std::min(init_gate.rem_spec, st.max_ctx - pos);
        sync_tree_mode(target_tree_nodes_for(rem0, cap0));
        drafter.set_sampling(sampler.params.top_k, sampler.params.top_p);
    }

    bool have_pending_prop = false;
    int pending_tree_nodes = 0;
    draft::Proposal pending_prop{};
    bool drafter_in_sync = true;
    const bool init_pending_forced =
        constraint != nullptr && !constraint->pending_forced_tokens().empty();
    if (!use_taps && !init_pending_forced && pos < st.max_ctx &&
        (spec_policy == nullptr || spec_policy->should_speculate())) {
        pending_prop = drafter.propose(anchor, pos, sampling.temperature, rng.seed + rng.counter, s);
        have_pending_prop = true;
    }

    while (stats.generated_tokens < max_new_tokens && pos < st.max_ctx) {
        if (cancel.is_requested()) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            break;
        }
        const int rem_gen = max_new_tokens - stats.generated_tokens;
        const int rem_ctx = st.max_ctx - pos;
        const int round_pos_start = pos;

        const std::span<const int32_t> forced_view =
            constraint != nullptr ? constraint->pending_forced_tokens()
                                  : std::span<const int32_t>{};
        if (!forced_view.empty()) {
            const std::vector<int32_t> forced_seq(forced_view.begin(), forced_view.end());
            const ForcedClosePlan fp =
                plan_forced_close(forced_seq, rem_gen, rem_ctx, stop_ids, cancel.is_requested());
            if (!fp.continue_after) {
                for (int i = 0; i < fp.emit_tokens; ++i) {
                    constraint->accept(forced_seq[static_cast<std::size_t>(i)]);
                    constraint->commit();
                }
                const std::span<const int32_t> fspan(forced_seq.data(),
                                                     static_cast<std::size_t>(fp.emit_tokens));
                modifier.commit(fspan, s);
                stats.generated_tokens += fp.emit_tokens;
                stats.rounds += 1;
                pos = round_pos_start + fp.emit_tokens;
                st.cur_pos = pos;
                if (!st.host_slot_pos.empty()) st.host_slot_pos[0] = pos;
                const bool hit_len = stats.generated_tokens >= max_new_tokens;
                const bool hit_ctx = pos >= st.max_ctx;
                const bool hit_cancel =
                    cancel.is_requested() || (on_tokens && !fspan.empty() && !on_tokens(fspan));
                stats.drafter_synced = false;
                stats.finish = finish_reason_of(hit_cancel, fp.hit_stop, hit_len, hit_ctx);
                break;
            }
            if (hook != nullptr && hook->before_round &&
                !hook->before_round(round_pos_start, fp.emit_tokens + 1)) {
                stats.drafter_synced = false;
                stats.finish = FinishReason::cancelled;
                break;
            }
            flush_pending_swa_if_needed(s);
            std::vector<int32_t> prefill_toks;
            prefill_toks.reserve(static_cast<std::size_t>(fp.emit_tokens + 1));
            prefill_toks.push_back(anchor);
            prefill_toks.insert(prefill_toks.end(), forced_seq.begin(),
                                forced_seq.begin() + fp.emit_tokens);
            std::vector<int32_t> pages_copy;
            if (st.batch_pool_initialized && !st.host_slot_pages.empty()) {
                pages_copy = st.host_slot_pages[0];
            }
            const PrefillResult pr = prefill(
                PrefillRequest{
                    .tokens = prefill_toks,
                    .start_pos = round_pos_start,
                    .record_taps = use_taps,
                    .cancel = cancel,
                    .slot_id = 0,
                    .page_ids = pages_copy,
                    .total_seq_tokens = round_pos_start + fp.emit_tokens + 1,
                    .wants_logits = true,
                },
                &drafter);
            if (pr.cancelled) {
                stats.drafter_synced = false;
                stats.finish = FinishReason::cancelled;
                break;
            }
            for (int i = 0; i < fp.emit_tokens; ++i) {
                constraint->accept(forced_seq[static_cast<std::size_t>(i)]);
                constraint->commit();
            }
            modifier.commit(std::span<const int32_t>(forced_seq.data(),
                                                     static_cast<std::size_t>(fp.emit_tokens)),
                            s);
            const int32_t post_tok = sample_one_from_logits(
                st, vocab, s, sampler, rng, hws, pr.last_logits_dev, modifier, constraint);
            validate_sampled_token(post_tok, vocab);
            constraint->accept(post_tok);
            constraint->commit();
            modifier.commit(std::span<const int32_t>(&post_tok, 1), s);

            std::vector<int32_t> emitted_forced;
            emitted_forced.reserve(static_cast<std::size_t>(fp.emit_tokens + 1));
            emitted_forced.insert(emitted_forced.end(), forced_seq.begin(),
                                  forced_seq.begin() + fp.emit_tokens);
            emitted_forced.push_back(post_tok);
            const std::span<const int32_t> emit_fspan(emitted_forced);

            stats.generated_tokens += fp.emit_tokens + 1;
            stats.rounds += 1;
            pos = round_pos_start + fp.emit_tokens + 1;
            st.cur_pos = pos;
            if (!st.host_slot_pos.empty()) st.host_slot_pos[0] = pos;
            have_pending_prop = false;
            pending_tree_nodes = 0;
            drafter_in_sync = true;
            stats.drafter_synced = true;

            const bool hit_stop = is_stop_token(post_tok, stop_ids);
            const bool hit_len = stats.generated_tokens >= max_new_tokens;
            const bool hit_ctx = pos >= st.max_ctx;
            const bool pre_cancel = cancel.is_requested();
            if (pre_cancel || hit_stop || hit_len || hit_ctx) {
                const bool hit_cancel = pre_cancel || (on_tokens && !on_tokens(emit_fspan));
                stats.finish = finish_reason_of(hit_cancel, hit_stop, hit_len, hit_ctx);
                break;
            }
            anchor = post_tok;
            if ((on_tokens && !on_tokens(emit_fspan)) ||
                (hook != nullptr && hook->after_round && !hook->after_round(pos, emit_fspan))) {
                stats.drafter_synced = false;
                stats.finish = FinishReason::cancelled;
                break;
            }
            continue;
        }

        constexpr int k_min_wide_draft_tokens = 15;
        const SoloConstraintGate pre_gate = eval_solo_constraint_gate(
            constraint, rem_gen, 8, k_min_wide_draft_tokens,
            draft::DraftPolicy::k_cascade_bucket_rows);
        const int budget_nodes = drafter.max_verify_nodes();
        const int verify_cap =
            budget_nodes > 0 ? std::min(k_max_decode_m, budget_nodes) : k_max_decode_m;
        int max_verify = std::min({verify_cap, std::max(1, pre_gate.rem_spec), rem_ctx});
        if (max_verify <= 0) break;

        const bool is_nvfp4 =
            !weights_->blocks.empty() &&
            weights_->blocks[0].mlp.fc2.w.format == weights::DenseFormat::nvfp4;
        const int max_wide_rows =
            kv::is_sealed(st.kv_fmt)
                ? k_max_decode_m
                : ((!is_nvfp4 || cfg_.facts.has_block_scaled_mma || cfg_.facts.has_fp8)
                       ? k_max_step_rows
                       : 64);
        const int page_reserve_rows =
            std::min({std::max(max_verify, max_wide_rows), rem_gen, rem_ctx});

        if (hook != nullptr && hook->before_round && !hook->before_round(pos, page_reserve_rows)) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            break;
        }

        if (pos >= 8192 && max_verify > 2) {
            max_verify = draft_policy.choose_solo_verify_width(pos, max_verify);
        }

        const bool policy_allows_spec =
            (spec_policy == nullptr) || spec_policy->should_speculate();
        int max_draft = policy_allows_spec ? std::min(max_verify - 1, drafter.max_tokens()) : 0;
        if (max_draft > 0 && spec_policy != nullptr) {
            max_draft = spec_policy->choose_draft_depth(max_draft, false);
        }

        const uint64_t captures_before = step_graph_captures_;
        const auto round_t0 = clock_now();

        int k_draft = 0;
        bool used_wide_suffix = false;
        bool used_device_handoff = false;
        bool is_tree = false;
        draft::Proposal prop{};

        const bool fast_greedy_eligible =
            (sampling.temperature <= 0.0f) && !modifier.is_active() && !pre_gate.constrain_round &&
            st.pruned_unembed.ready;
        const int max_linear_draft =
            fast_greedy_eligible ? (max_verify - 1)
                                 : std::min(max_verify - 1, kernels::head::k_fast_max_rows - 1);

        if (max_draft > 0 && fast_greedy_eligible && pre_gate.allow_wide &&
            !kv::is_sealed(st.kv_fmt)) {
            const WideVerifyPolicy wide_policy{
                .max_decode_m = k_max_decode_m,
                .min_wide_draft_tokens = k_min_wide_draft_tokens,
                .max_wide_draft_tokens = max_wide_rows - 1,
                .allow_sampled = false,
            };
            const int wide_k = wide_policy.plan(drafter, wide_probe, max_wide_rows, rem_ctx,
                                                pre_gate.rem_spec, sampling.temperature, constraint);
            if (wide_k >= k_min_wide_draft_tokens) {
                k_draft = wide_k;
                std::copy_n(wide_probe.data(), k_draft, draft_host.data());
                used_wide_suffix = true;
                perf::state().record_wide_suffix(true);
            }
        }

        if (!used_wide_suffix && max_draft > 0) {
            int prop_tree_nodes = 0;
            if (have_pending_prop) {
                prop = pending_prop;
                prop_tree_nodes = pending_tree_nodes;
                have_pending_prop = false;
                pending_tree_nodes = 0;
            } else {
                if (use_taps) {
                    sync_tree_mode(
                        target_tree_nodes_for(std::min(pre_gate.rem_spec, rem_ctx), max_verify));
                }
                prop =
                    drafter.propose(anchor, pos, sampling.temperature, rng.seed + rng.counter, s);
                prop_tree_nodes = configured_tree_nodes;
            }
            const bool tree_constraint_ok =
                !pre_gate.constrain_round && prop_tree_nodes >= 8 &&
                (constraint == nullptr || !constraint->may_activate_within(prop_tree_nodes - 1));
            if (tree_hw_ready && tree_constraint_ok && prop.tree_spec_dev != nullptr &&
                max_verify >= prop_tree_nodes) {
                is_tree = true;
                k_draft = prop_tree_nodes - 1;
            } else if (max_linear_draft > 0) {
                const bool may_activate_linear =
                    constraint != nullptr && constraint->may_activate_within(max_linear_draft);
                const bool can_device_handoff =
                    fast_greedy_eligible && !may_activate_linear && !weights_->embed_on_host &&
                    prop.tokens_dev != nullptr && prop.host_count > 0 &&
                    prop.host_count <= max_linear_draft;
                if (can_device_handoff) {
                    k_draft = prop.host_count;
                    used_device_handoff = true;
                } else {
                    k_draft = models::download_draft_tokens(prop, max_linear_draft, &host_count_tmp,
                                                            draft_host.data(), s);
                    if (constraint != nullptr &&
                        (pre_gate.constrain_round || constraint->may_activate_within(k_draft)) &&
                        k_draft > 0) {
                        k_draft = clip_constrained_draft(
                            constraint,
                            std::span<const int32_t>(draft_host.data(),
                                                     static_cast<std::size_t>(k_draft)));
                    }
                }
            }
        } else {
            have_pending_prop = false;
            pending_tree_nodes = 0;
        }

        const int m = 1 + k_draft;
        SEPPIA_CHECK(!kv::is_sealed(st.kv_fmt) || m <= k_max_decode_m,
                     "muse_glimmer::run_spec_decode: sealed KV solo verify width exceeds "
                     "k_max_decode_m");
        batch_toks[0] = anchor;
        if (!used_device_handoff && !is_tree) {
            for (int i = 0; i < k_draft; ++i) {
                batch_toks[static_cast<std::size_t>(1 + i)] =
                    draft_host[static_cast<std::size_t>(i)];
            }
        }

        flush_pending_swa_if_needed(s);
        ensure_mapped_ctx(pos + m);
        if (is_tree) {
            CUDA_CHECK(cudaMemcpyAsync(st.dev_tree_spec, prop.tree_spec_dev,
                                       sizeof(kernels::TreeSpec), cudaMemcpyDeviceToDevice, s));
            set_inputs(std::span<const int32_t>(&anchor, 1), pos);
            st.step_io.in_host()->active_rows = m;
            stage_step_in(s);
            CUDA_CHECK(cudaMemcpyAsync(st.step_in_dev->tokens, st.dev_tree_spec->tokens,
                                       static_cast<std::size_t>(m) * sizeof(int32_t),
                                       cudaMemcpyDeviceToDevice, s));
        } else if (used_device_handoff) {
            set_inputs(std::span<const int32_t>(&anchor, 1), pos);
            st.step_io.in_host()->active_rows = m;
            stage_step_in(s);
            CUDA_CHECK(cudaMemcpyAsync(st.step_in_dev->tokens + 1, prop.tokens_dev,
                                       static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                                       cudaMemcpyDeviceToDevice, s));
        } else {
            set_inputs(std::span<const int32_t>(batch_toks.data(), static_cast<std::size_t>(m)),
                       pos);
            if (weights_->embed_on_host) {
                nn::Ctx ec = nn::Ctx::over(st.decode_scratch.data(),
                                           st.decode_scratch.capacity_bytes(), s);
                nn::Embedding{weights_->embed, nullptr, &paths(), arch.rms_norm_eps}.forward_host(
                    ec, std::span<const int32_t>(batch_toks.data(), static_cast<std::size_t>(m)),
                    nn::Tensor<__nv_bfloat16>{st.dev_embed_stage, m, model_.hidden});
            }
            stage_step_in(s);
        }

        const int32_t* const bt =
            (st.batch_pool_initialized && !st.host_slot_pages.empty() &&
             !st.host_slot_pages[0].empty())
                ? st.dev_block_tables
                : nullptr;
        const bool defer_swa = (m > 1);
        const bool fast_greedy_verify = fast_greedy_eligible;

        StepGraphKey key{};
        key.bucket_rows = static_cast<uint8_t>(m);
        key.bucket_slots = 1;
        key.head_kind = fast_greedy_verify ? StepHeadKind::pruned_argmax : StepHeadKind::dense_logits;
        key.step_kind = m > 1 ? StepKind::wide_verify : StepKind::linear_decode;
        key.flags = (bt != nullptr ? static_cast<uint16_t>(k_step_paged_kv) : uint16_t{0}) |
                    (edit_plan_.is_active() ? static_cast<uint16_t>(k_step_has_edit) : uint16_t{0}) |
                    (defer_swa ? static_cast<uint16_t>(k_step_defer_swa | k_step_swa_staged)
                               : uint16_t{0}) |
                    (use_taps ? static_cast<uint16_t>(k_step_record_taps) : uint16_t{0}) |
                    (is_tree ? static_cast<uint16_t>(k_step_tree_verify) : uint16_t{0});
        key.kv_generation = st.kv_generation;
        key.edit_plan_hash = edit_plan_.hash;

        run_or_replay_step(key, [&](nn::Ctx& c) {
            forward_step(c, key, m, pos, st.step_in_dev->pos, st.step_in_dev->tokens,
                         weights_->embed_on_host ? st.dev_embed_stage : nullptr, nullptr, 1, false,
                         defer_swa, bt, bt != nullptr ? st.max_pages_per_slot : 0, st.dev_logits,
                         st.dev_y_final, 0, use_taps ? st.dev_taps : nullptr,
                         is_tree ? st.dev_tree_spec : nullptr);
        });

        int accepted_drafts = 0;
        int32_t bonus_tok = 0;
        kernels::TreeCommit round_swa_commit{};
        if (is_tree) {
            kernels::head::verify_accept_tree_greedy(st.dev_argmax, st.dev_tree_spec, st.dev_accept,
                                                     st.dev_tree_commit, st.dev_tree_emitted, s);
            if (st.num_full > 0) {
                kernels::attn::GqaCompactKv ck{
                    .format = st.kv_fmt,
                    .pos0 = static_cast<int64_t>(pos),
                    .pos_dev = nullptr,
                    .layers = st.num_full,
                    .block_table = bt,
                    .max_pages = bt != nullptr ? st.max_pages_per_slot : 0,
                    .shape = kernels::attn::GqaShape{arch.q_heads, arch.kv_heads, arch.head_dim},
                };
                std::copy_n(st.kv_k, st.num_full, ck.k_cache);
                std::copy_n(st.kv_v, st.num_full, ck.v_cache);
                std::copy_n(st.kv_aux, st.num_full, ck.aux_cache);
                std::copy_n(st.kv_k_sink, st.num_full, ck.k_sink);
                std::copy_n(st.kv_v_sink, st.num_full, ck.v_sink);
                std::copy_n(st.kv_k_win, st.num_full, ck.k_win);
                std::copy_n(st.kv_v_win, st.num_full, ck.v_win);
                kernels::attn::gqa_compact_kv(ck, st.dev_tree_commit, s);
            }
            if (use_taps) {
                hybrid_ops::compact_rows_u16(reinterpret_cast<uint16_t*>(st.dev_taps),
                                             num_taps_ * model_.hidden, st.dev_tree_commit, s);
            }
            CUDA_CHECK(cudaMemcpyAsync(st.host_accept_pinned, st.dev_accept,
                                       sizeof(kernels::head::AcceptResult), cudaMemcpyDeviceToHost,
                                       s));
            CUDA_CHECK(cudaMemcpyAsync(st.host_tree_commit_pinned, st.dev_tree_commit,
                                       sizeof(kernels::TreeCommit), cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaMemcpyAsync(st.host_tree_emitted_pinned, st.dev_tree_emitted,
                                       static_cast<std::size_t>(m) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, s));
            cuda::sync_download(s);
            accepted_drafts = std::clamp(st.host_accept_pinned->accepted, 0, m - 1);
            bonus_tok = st.host_accept_pinned->next;
            round_swa_commit = *st.host_tree_commit_pinned;
            for (int i = 0; i < accepted_drafts; ++i) {
                const int32_t dt = st.host_tree_emitted_pinned[i];
                draft_host[static_cast<std::size_t>(i)] = dt;
                batch_toks[static_cast<std::size_t>(1 + i)] = dt;
            }
        } else if (fast_greedy_verify) {
            if (k_draft == 0) {
                CUDA_CHECK(cudaMemcpyAsync(st.host_out_token_pinned, st.dev_argmax,
                                           sizeof(int32_t), cudaMemcpyDeviceToHost, s));
                cuda::sync_download(s);
                bonus_tok = *st.host_out_token_pinned;
            } else if (m > kernels::head::k_fast_max_rows) {
                CUDA_CHECK(cudaMemcpyAsync(st.host_out_token_pinned, st.dev_argmax,
                                           static_cast<std::size_t>(m) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, s));
                if (used_device_handoff) {
                    CUDA_CHECK(cudaMemcpyAsync(st.host_batch_tokens_pinned, prop.tokens_dev,
                                               static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, s));
                }
                cuda::sync_download(s);
                if (used_device_handoff) {
                    for (int i = 0; i < k_draft; ++i) {
                        const int32_t dt = st.host_batch_tokens_pinned[i];
                        draft_host[static_cast<std::size_t>(i)] = dt;
                        batch_toks[static_cast<std::size_t>(1 + i)] = dt;
                    }
                }
                accepted_drafts = 0;
                while (accepted_drafts < k_draft &&
                       st.host_out_token_pinned[accepted_drafts] ==
                           draft_host[static_cast<std::size_t>(accepted_drafts)]) {
                    ++accepted_drafts;
                }
                bonus_tok = st.host_out_token_pinned[accepted_drafts];
            } else if (used_device_handoff) {
                draft::Proposal ver_prop{};
                ver_prop.tokens_dev = prop.tokens_dev;
                ver_prop.max_tokens = k_draft;
                ver_prop.host_count = k_draft;
                kernels::head::verify_accept_greedy(st.dev_argmax, m, ver_prop, st.dev_accept, s);
                CUDA_CHECK(cudaMemcpyAsync(st.host_accept_pinned, st.dev_accept,
                                           sizeof(kernels::head::AcceptResult),
                                           cudaMemcpyDeviceToHost, s));
                CUDA_CHECK(cudaMemcpyAsync(st.host_batch_tokens_pinned, prop.tokens_dev,
                                           static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, s));
                cuda::sync_download(s);
                accepted_drafts = std::clamp(st.host_accept_pinned->accepted, 0, k_draft);
                bonus_tok = st.host_accept_pinned->next;
                for (int i = 0; i < k_draft; ++i) {
                    const int32_t dt = st.host_batch_tokens_pinned[i];
                    draft_host[static_cast<std::size_t>(i)] = dt;
                    batch_toks[static_cast<std::size_t>(1 + i)] = dt;
                }
            } else {
                std::copy_n(draft_host.data(), k_draft, st.host_batch_tokens_pinned);
                CUDA_CHECK(cudaMemcpyAsync(st.dev_prop_tokens, st.host_batch_tokens_pinned,
                                           static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, s));
                draft::Proposal ver_prop{};
                ver_prop.tokens_dev = st.dev_prop_tokens;
                ver_prop.max_tokens = k_draft;
                ver_prop.host_count = k_draft;
                kernels::head::verify_accept_greedy(st.dev_argmax, m, ver_prop, st.dev_accept, s);
                CUDA_CHECK(cudaMemcpyAsync(st.host_accept_pinned, st.dev_accept,
                                           sizeof(kernels::head::AcceptResult),
                                           cudaMemcpyDeviceToHost, s));
                cuda::sync_download(s);
                accepted_drafts = std::clamp(st.host_accept_pinned->accepted, 0, k_draft);
                bonus_tok = st.host_accept_pinned->next;
            }
        } else if (k_draft == 0) {
            bonus_tok = sample_one_from_logits(st, vocab, s, sampler, rng, hws, st.dev_logits,
                                               modifier, constraint);
        } else {
            std::copy_n(draft_host.data(), k_draft, st.host_batch_tokens_pinned);
            CUDA_CHECK(cudaMemcpyAsync(st.dev_prop_tokens, st.host_batch_tokens_pinned,
                                       static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, s));
            const float* mod_logits =
                modifier.apply(st.dev_logits, st.dev_logits, st.dev_prop_tokens, m, vocab, s);
            if (constraint != nullptr && constraint->is_active()) {
                models::apply_batch_bitmask(
                    make_bitmask_buf(st), const_cast<float*>(mod_logits), vocab, vocab,
                    std::span<const int32_t>(draft_host.data(), static_cast<std::size_t>(k_draft)),
                    constraint, s);
            }
            draft::Proposal ver_prop{};
            ver_prop.tokens_dev = st.dev_prop_tokens;
            ver_prop.max_tokens = k_draft;
            ver_prop.host_count = k_draft;
            const kernels::head::VerifyScratch vsc{st.verify_probs, st.verify_resid, nullptr,
                                                   nullptr};
            nn::Ctx c =
                nn::Ctx::over(st.decode_scratch.data(), st.decode_scratch.capacity_bytes(), s);
            sampler.verify(c, {mod_logits, m, vocab}, ver_prop, rng, st.dev_accept, vocab, vsc,
                           hws);
            CUDA_CHECK(cudaMemcpyAsync(st.host_accept_pinned, st.dev_accept,
                                       sizeof(kernels::head::AcceptResult), cudaMemcpyDeviceToHost,
                                       s));
            cuda::sync_download(s);
            accepted_drafts = std::clamp(st.host_accept_pinned->accepted, 0, k_draft);
            bonus_tok = st.host_accept_pinned->next;
        }

        validate_sampled_token(bonus_tok, vocab);
        const int committed = accepted_drafts + 1;

        std::array<int32_t, k_max_step_rows> emitted{};
        for (int i = 0; i < accepted_drafts; ++i) {
            emitted[static_cast<std::size_t>(i)] = draft_host[static_cast<std::size_t>(i)];
        }
        emitted[static_cast<std::size_t>(accepted_drafts)] = bonus_tok;

        const bool all_rows_masked =
            (constraint != nullptr && pre_gate.constrain_round && !is_tree && !fast_greedy_verify);
        const SpecRoundCommit rc = commit_spec_round_tokens(
            std::span<const int32_t>(emitted.data(), static_cast<std::size_t>(committed)), rem_gen,
            stop_ids, constraint, all_rows_masked);
        const int kept = rc.emit_tokens;
        const bool hit_stop = rc.hit_stop;
        const bool truncated_round = rc.constraint_truncated || (kept < committed);
        const bool will_terminate = hit_stop || (stats.generated_tokens + kept >= max_new_tokens) ||
                                    (pos + kept >= st.max_ctx);
        const int keep_acc =
            (will_terminate || truncated_round) ? std::max(0, kept - 1) : accepted_drafts;
        const int round_commit_tokens = keep_acc + 1;

        if (defer_swa) {
            st.pending_swa.solo_active = true;
            st.pending_swa.solo_pos0 = static_cast<int64_t>(pos);
            st.pending_swa.solo_count = keep_acc + 1;
            if (is_tree) {
                round_swa_commit.count = keep_acc + 1;
                st.pending_swa.solo_commit = round_swa_commit;
            } else {
                st.pending_swa.solo_commit = {};
            }
            flush_pending_swa_if_needed(s);
        }

        if ((defer_swa || is_tree) && kv::is_sealed(st.kv_fmt) && st.num_full > 0) {
            kernels::attn::GqaSealStep st_seal{
                .format = st.kv_fmt,
                .pos = st.step_in_dev->pos,
                .m = keep_acc + 1,
                .layers = st.num_full,
                .block_table = bt,
                .max_pages = bt != nullptr ? st.max_pages_per_slot : 0,
                .shape = kernels::attn::GqaShape{arch.q_heads, arch.kv_heads, arch.head_dim},
            };
            std::copy_n(st.kv_k, st.num_full, st_seal.k_cache);
            std::copy_n(st.kv_v, st.num_full, st_seal.v_cache);
            std::copy_n(st.kv_aux, st.num_full, st_seal.aux_cache);
            std::copy_n(st.kv_k_win, st.num_full, st_seal.k_win);
            std::copy_n(st.kv_v_win, st.num_full, st_seal.v_win);
            kernels::attn::gqa_seal_step(st_seal, s);
        }

        const std::span<const int32_t> kept_span(emitted.data(), static_cast<std::size_t>(kept));
        modifier.commit(kept_span, s);

        const auto round_t1 = clock_now();
        const bool was_graph_capture = (step_graph_captures_ != captures_before);
        const double raw_round_ms =
            std::chrono::duration<double, std::milli>(round_t1 - round_t0).count();
        constexpr double k_min_gate_timing_ms = 0.05;
        const double round_ms =
            (!was_graph_capture && raw_round_ms >= k_min_gate_timing_ms) ? raw_round_ms : 0.0;
        if (round_ms > 0.0) {
            draft_policy.observe_cost(m, round_ms);
        }

        if (spec_policy != nullptr) {
            if (k_draft > 0) {
                spec_policy->observe_spec_round(k_draft, accepted_drafts, round_ms);
            } else if (!(was_graph_capture && spec_policy->is_probing_plain())) {
                spec_policy->observe_plain_round(committed, round_ms);
            }
        }
        if (used_wide_suffix) {
            drafter.on_wide_round(k_draft, accepted_drafts);
        }

        const int round_pos = pos;
        const uint16_t* const round_taps_dev =
            use_taps ? reinterpret_cast<const uint16_t*>(st.dev_taps) : nullptr;
        const bool has_pending_forced =
            constraint != nullptr && !constraint->pending_forced_tokens().empty();
        const bool next_wants_spec = (spec_policy == nullptr) || spec_policy->should_speculate();
        if (use_taps) {
            if (will_terminate || !next_wants_spec || has_pending_forced) {
                drafter.finish_round(
                    std::span<const int32_t>(emitted.data(), static_cast<std::size_t>(keep_acc)),
                    nullptr, round_taps_dev, round_pos + 1, s);
                have_pending_prop = false;
                pending_tree_nodes = 0;
            } else {
                const int next_pos = round_pos + round_commit_tokens;
                const SoloConstraintGate next_gate = eval_solo_constraint_gate(
                    constraint, max_new_tokens - (stats.generated_tokens + kept), 8,
                    k_min_wide_draft_tokens, draft::DraftPolicy::k_cascade_bucket_rows);
                const int next_rem = std::min(next_gate.rem_spec, st.max_ctx - next_pos);
                int next_verify = std::min(verify_cap, std::max(1, next_rem));
                if (next_pos >= 8192 && next_verify > 2) {
                    next_verify = draft_policy.choose_solo_verify_width(next_pos, next_verify);
                }
                sync_tree_mode(target_tree_nodes_for(next_rem, next_verify));
                pending_prop = drafter.advance(
                    std::span<const int32_t>(emitted.data(),
                                             static_cast<std::size_t>(round_commit_tokens)),
                    nullptr, round_taps_dev, round_pos + 1, sampling.temperature,
                    rng.seed + rng.counter, s);
                have_pending_prop = true;
                pending_tree_nodes = configured_tree_nodes;
            }
            drafter_in_sync = true;
        } else if (next_wants_spec) {
            if (will_terminate || has_pending_forced) {
                drafter.finish_round(
                    std::span<const int32_t>(emitted.data(), static_cast<std::size_t>(kept)),
                    nullptr, reinterpret_cast<const uint16_t*>(st.dev_y_final), round_pos + 1, s);
                have_pending_prop = false;
            } else {
                pending_prop = drafter.advance(
                    std::span<const int32_t>(emitted.data(),
                                             static_cast<std::size_t>(round_commit_tokens)),
                    nullptr, reinterpret_cast<const uint16_t*>(st.dev_y_final), round_pos + 1,
                    sampling.temperature, rng.seed + rng.counter, s);
                have_pending_prop = true;
            }
            drafter_in_sync = true;
        } else {
            have_pending_prop = false;
            drafter_in_sync = false;
        }
        stats.drafter_synced = drafter_in_sync && !truncated_round;

        pos = round_pos + round_commit_tokens;
        st.cur_pos = pos;
        if (!st.host_slot_pos.empty()) st.host_slot_pos[0] = pos;
        anchor = emitted[static_cast<std::size_t>(kept - 1)];

        if (k_draft > 0) {
            ++stats.rounds;
            stats.draft_tokens += k_draft;
            stats.accepted_tokens += keep_acc;
        }
        stats.generated_tokens += kept;

        if (!on_tokens(kept_span)) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            break;
        }
        if (hook != nullptr && hook->after_round && !hook->after_round(pos, kept_span)) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            break;
        }
        if (hit_stop) {
            stats.finish = FinishReason::stop;
            break;
        }
        if (stats.generated_tokens >= max_new_tokens) {
            stats.finish = FinishReason::length;
            break;
        }
        if (pos >= st.max_ctx) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }
    }

    return stats;
}

}  // namespace seppia::models::muse_glimmer
