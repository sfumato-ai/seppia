#include "models/nemochonk/internal.h"
#include "models/nemochonk/kernels.h"
#include "models/nemochonk/mtp.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/common/tree_spec.h"
#include "kernels/head/head.h"
#include "models/common/dflash2_config.h"
#include "models/common/spec/draft_io.h"
#include "models/common/spec/round.h"
#include "models/common/spec/policy.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace seppia::models::nemochonk {
namespace {

BitmaskBuf bitmask_buf(const State& st) noexcept {
    return {st.host_bitmask_pinned, st.dev_bitmask, st.bitmask_words, st.bitmask_stride_words};
}

int32_t sample_one_from_logits(State& st, int vocab_size, Stream stream,
                               const nn::Sampler& sampler, kernels::head::SamplerRng& rng,
                               const kernels::head::Workspace& hws, const float* logits_dev,
                               const LogitModifier& modifier, TokenConstraint* constraint) {
    const float* modified =
        modifier.apply(logits_dev, st.dev_logits, nullptr, 1, vocab_size, stream);
    const float* masked = apply_single_bitmask(bitmask_buf(st), modified, st.dev_logits,
                                               vocab_size, vocab_size, constraint, stream);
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

std::unique_ptr<draft::Drafter> NemochonkRuntime::make_native_drafter(
    draft::Kind kind, const draft::Settings& settings, int max_ctx_tokens) {
    if (kind == draft::Kind::dspark) {
        throw std::invalid_argument(
            "nemochonk: --drafter " + std::string(draft::name_of(kind)) +
            " is unsupported (use mtp, dflash2, suffix, hybrid, or none)");
    }
    if (kind == draft::Kind::dflash2) {
        return nullptr;
    }
    const bool has_dflash2_src =
        settings.weights_path.has_value() && !settings.weights_path->empty() &&
        dflash2::is_dflash2_checkpoint(*settings.weights_path);
    if (kind == draft::Kind::hybrid && has_dflash2_src) {
        return nullptr;
    }
    const bool has_mtp_src =
        weights_->has_embedded_mtp ||
        (settings.weights_path.has_value() && !settings.weights_path->empty());
    if (kind == draft::Kind::mtp) {
        SEPPIA_CHECK(has_mtp_src,
                     "nemochonk: --drafter mtp requires embedded MTP weights or --drafter-path");
        return std::make_unique<MtpDrafter>(*this, settings, max_ctx_tokens);
    }
    if (kind == draft::Kind::hybrid) {
        if (!has_mtp_src) return nullptr;
        return std::make_unique<MtpHybridDrafter>(*this, settings, max_ctx_tokens);
    }
    return nullptr;
}

void NemochonkRuntime::bind_drafter(draft::Drafter* drafter) {
    drafter_ = drafter;
    mtp_drafter_ = nullptr;
    tap_slot_.clear();
    num_taps_ = 0;
    if (auto* mtp = dynamic_cast<MtpDrafter*>(drafter)) {
        mtp_drafter_ = mtp;
    } else if (auto* hyb = dynamic_cast<MtpHybridDrafter*>(drafter)) {
        mtp_drafter_ = &hyb->mtp();
    }
    if (mtp_drafter_ != nullptr) {
        if (!solo_draft_policy_.is_configured()) {
            solo_draft_policy_.configure(weights_->moe_host_layers > 0);
        }
        mtp_drafter_->bind_policy(&solo_draft_policy_);
    }
    if (drafter != nullptr) {
        const auto tap_layers = drafter->requested_tap_layers();
        if (!tap_layers.empty()) {
            const int n_blocks = static_cast<int>(weights_->layers.size());
            tap_slot_.assign(static_cast<std::size_t>(n_blocks), -1);
            for (int lid : tap_layers) {
                SEPPIA_CHECK(lid >= 0 && lid < n_blocks,
                             "nemochonk::bind_drafter: tap layer out of range");
                SEPPIA_CHECK(tap_slot_[static_cast<std::size_t>(lid)] < 0,
                             "nemochonk::bind_drafter: duplicate tap layer");
                tap_slot_[static_cast<std::size_t>(lid)] = num_taps_++;
            }
            if (drafter->max_verify_nodes() > k_max_decode_m) {
                drafter->set_max_verify_nodes(k_max_decode_m);
            }
        }
    }
    if (state_ != nullptr) {
        state_->prefill_scratch_hwm = 0;
        ensure_taps_buffers();
        measure_and_alloc_decode_scratch();
    }
}

SpecStats NemochonkRuntime::run_spec_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids, draft::Drafter& drafter,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t> prompt_ids, const SpecRoundHook* hook) {
    SpecStats stats{};
    if (max_new_tokens <= 0) {
        stats.finish = FinishReason::length;
        return stats;
    }

    Stream s = stream_.get();
    State& st = *state_;
    const int vocab = model_.vocab_size;

    const kernels::head::Workspace hws{st.head_scratch, st.head_scratch_bytes,
                                       st.head_counters, st.head_counter_bytes};
    kernels::head::SamplerRng rng{resolve_seed(sampling.seed), 0};
    nn::Sampler sampler{to_sampling_params(sampling)};
    LogitModifier modifier;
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
    std::array<int32_t, k_max_decode_m> batch_toks{};
    std::array<int32_t, k_max_decode_m> draft_host{};
    std::array<int32_t, draft::k_suffix_wide_max_tokens> wide_probe{};
    int32_t host_count_tmp = 0;
    if (!solo_draft_policy_.is_configured()) {
        solo_draft_policy_.configure(weights_->moe_host_layers > 0);
    }
    if (mtp_drafter_ != nullptr) {
        mtp_drafter_->bind_policy(&solo_draft_policy_);
        mtp_drafter_->set_deterministic_policy(sampling.seed.has_value());
    }
    draft::SpecPolicy* const spec_policy = hook != nullptr ? hook->spec_policy : nullptr;
    draft::MleDepthController mle_depth{};
    if (mtp_drafter_ != nullptr) {
        mle_depth.set_initial_depth(mtp_drafter_->initial_steps());
    }
    auto* const mtp_hybrid = dynamic_cast<MtpHybridDrafter*>(&drafter);
    auto clock_now = [&]() {
        return (hook != nullptr && hook->clock) ? hook->clock() : std::chrono::steady_clock::now();
    };
    const bool use_taps = (num_taps_ > 0 && st.dev_taps != nullptr);
    const bool tree_hw_ready =
        use_taps && drafter.supports_tree_mode() && weights_->moe_host_layers == 0 &&
        sampling.temperature <= 0.0f && !modifier.is_active() && st.pruned_unembed.ready &&
        !weights_->embed_on_host && st.dev_tree_spec != nullptr && st.dev_tree_commit != nullptr &&
        st.dev_tree_emitted != nullptr && st.dev_taps_compact != nullptr;
    struct TreeModeResetGuard {
        draft::Drafter& d;
        bool active = false;
        ~TreeModeResetGuard() noexcept {
            if (active) d.set_tree_config(draft::TreeConfig{.enabled = false});
        }
    } tree_mode_guard{drafter, use_taps};
    auto sync_tree_mode = [&](bool want) noexcept {
        drafter.set_tree_config(draft::TreeConfig{
            .enabled = want,
            .target_nodes = want ? k_nemochonk_max_tree_nodes : 0,
            .evict_nodes = 0,
            .temp = want ? 1.25f : 0.0f,
            .depth_decay = 0.95f,
            .max_width = 4,
        });
    };
    if (use_taps) {
        const SoloConstraintGate init_gate = eval_solo_constraint_gate(
            constraint, max_new_tokens - stats.generated_tokens, k_nemochonk_max_tree_nodes, 15,
            draft::DraftPolicy::k_cascade_bucket_rows);
        const int rem0 = std::min(init_gate.rem_spec, st.max_ctx - pos);
        sync_tree_mode(tree_hw_ready && init_gate.allow_mega &&
                       rem0 >= k_nemochonk_max_tree_nodes);
        drafter.set_sampling(sampler.params.top_k, sampler.params.top_p);
    }
    bool have_pending_prop = false;
    draft::Proposal pending_prop{};
    bool drafter_in_sync = true;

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
            flush_pending_gdp_if_needed(s);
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
            if (use_taps) {
                const SoloConstraintGate next_gate = eval_solo_constraint_gate(
                    constraint, max_new_tokens - stats.generated_tokens, k_nemochonk_max_tree_nodes,
                    15, draft::DraftPolicy::k_cascade_bucket_rows);
                sync_tree_mode(tree_hw_ready && next_gate.allow_mega &&
                               std::min(next_gate.rem_spec, st.max_ctx - pos) >=
                                   k_nemochonk_max_tree_nodes);
            }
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
            constraint, rem_gen, k_nemochonk_max_tree_nodes, k_min_wide_draft_tokens,
            draft::DraftPolicy::k_cascade_bucket_rows);
        const int budget_nodes = drafter.max_verify_nodes();
        const int verify_cap =
            budget_nodes > 0 ? std::min(k_max_decode_m, budget_nodes) : k_max_decode_m;
        const int max_verify = std::min({verify_cap, std::max(1, pre_gate.rem_spec), rem_ctx});
        if (max_verify <= 0) break;

        if (hook != nullptr && hook->before_round && !hook->before_round(pos, max_verify)) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            break;
        }

        const bool policy_allows_spec =
            (spec_policy == nullptr) || spec_policy->should_speculate();
        int max_draft = policy_allows_spec ? std::min(max_verify - 1, drafter.max_tokens()) : 0;
        if (max_draft > 0 && spec_policy != nullptr) {
            const bool explicit_depth =
                (mtp_drafter_ != nullptr) && mtp_drafter_->max_tokens_explicit();
            max_draft = spec_policy->choose_draft_depth(max_draft, explicit_depth);
        }
        const bool calibrated_mtp_active =
            (mtp_drafter_ != nullptr && sampling.temperature <= 0.0f && st.pruned_unembed.ready);
        int neural_kd = max_draft;
        if (max_draft > 0 && mtp_drafter_ != nullptr) {
            const int base_mtp = std::min(max_draft, mtp_drafter_->max_tokens());
            const int target_depth =
                calibrated_mtp_active
                    ? base_mtp
                    : mle_depth.choose_depth(base_mtp, 1, pos, mtp_drafter_->max_tokens_explicit());
            mtp_drafter_->set_active_steps(target_depth);
            neural_kd = target_depth;
            if (mtp_hybrid == nullptr) max_draft = target_depth;
        }

        const uint64_t captures_before = step_graph_captures_;
        const auto round_t0 = clock_now();

        int k_draft = 0;
        bool used_wide_suffix = false;
        bool used_suffix_bypass = false;
        bool used_device_handoff = false;
        bool is_tree = false;
        draft::Proposal prop{};

        const bool fast_greedy_eligible =
            (sampling.temperature <= 0.0f) && !modifier.is_active() && !pre_gate.constrain_round &&
            st.pruned_unembed.ready;

        if (max_draft > 0 && sampling.temperature <= 0.0f && pre_gate.allow_wide) {
            const int wide_k = drafter.wide_draft_tokens(wide_probe, sampling.temperature);
            if (wide_k >= k_min_wide_draft_tokens) {
                k_draft = std::min(wide_k, max_verify - 1);
                std::copy_n(wide_probe.data(), k_draft, draft_host.data());
                used_wide_suffix = true;
                used_suffix_bypass = true;
            }
        }

        if (!used_wide_suffix && max_draft > 0) {
            if (have_pending_prop) {
                prop = pending_prop;
                have_pending_prop = false;
            } else {
                if (use_taps) {
                    sync_tree_mode(tree_hw_ready && pre_gate.allow_mega &&
                                   max_verify >= k_nemochonk_max_tree_nodes);
                }
                prop =
                    drafter.propose(anchor, pos, sampling.temperature, rng.seed + rng.counter, s);
            }
            used_suffix_bypass = (mtp_hybrid != nullptr && mtp_hybrid->last_used_suffix_bypass());
            if (tree_hw_ready && pre_gate.allow_mega && prop.tree_spec_dev != nullptr &&
                max_verify >= k_nemochonk_max_tree_nodes) {
                is_tree = true;
                k_draft = k_nemochonk_max_tree_nodes - 1;
            } else if (prop.tree_spec_dev == nullptr) {
                const bool want_tail_ext =
                    (mtp_hybrid != nullptr && !used_suffix_bypass && sampling.temperature <= 0.0f &&
                     prop.host_count > 0 && prop.host_count + 2 <= max_verify - 1);
                const bool may_activate_linear =
                    constraint != nullptr && constraint->may_activate_within(max_verify - 1);
                const bool can_device_handoff =
                    fast_greedy_eligible && !may_activate_linear && !weights_->embed_on_host &&
                    !want_tail_ext && prop.tokens_dev != nullptr && prop.host_count > 0 &&
                    prop.host_count <= max_verify - 1;
                if (can_device_handoff) {
                    k_draft = prop.host_count;
                    used_device_handoff = true;
                } else {
                    const std::span<const int32_t> cached_host =
                        (mtp_drafter_ != nullptr && !used_suffix_bypass)
                            ? mtp_drafter_->last_proposed_tokens()
                            : std::span<const int32_t>{};
                    if (!cached_host.empty()) {
                        k_draft = std::min<int>(static_cast<int>(cached_host.size()),
                                                max_verify - 1);
                        std::copy_n(cached_host.data(), k_draft, draft_host.data());
                    } else {
                        k_draft = download_draft_tokens(prop, max_verify - 1, &host_count_tmp,
                                                        draft_host.data(), s);
                    }
                    if (want_tail_ext && k_draft > 0 && k_draft + 2 <= max_verify - 1) {
                        std::array<int32_t, 4> extra_toks{};
                        const int max_add = std::min(4, (max_verify - 1) - k_draft);
                        const int added = mtp_hybrid->extend_draft_with_suffix(
                            std::span<const int32_t>(draft_host.data(),
                                                     static_cast<std::size_t>(k_draft)),
                            max_add, extra_toks);
                        if (added > 0) {
                            std::copy_n(extra_toks.data(), added, draft_host.data() + k_draft);
                            k_draft += added;
                        }
                    }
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
        }

        const int m = 1 + k_draft;
        batch_toks[0] = anchor;
        if (!used_device_handoff && !is_tree) {
            for (int i = 0; i < k_draft; ++i) {
                batch_toks[static_cast<std::size_t>(1 + i)] =
                    draft_host[static_cast<std::size_t>(i)];
            }
        }

        const uint64_t verify_captures_before = step_graph_captures_;
        const auto verify_t0 = clock_now();
        flush_pending_gdp_if_needed(s);
        ensure_mapped_ctx(pos + m, s);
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
                nn::Embedding{weights_->embed, nullptr, &paths(), model_.rms_norm_eps}.forward_host(
                    ec, std::span<const int32_t>(batch_toks.data(), static_cast<std::size_t>(m)),
                    nn::Tensor<__nv_bfloat16>{st.dev_embed_stage, m, model_.hidden});
            }
            stage_step_in(s);
        }

        const int32_t* const bt =
            (st.batch_pool_initialized && !st.host_slot_pages.empty() && !st.host_slot_pages[0].empty())
                ? st.dev_block_tables
                : nullptr;
        const bool sparse = (pos + m > model_.indexer_budget);
        const bool defer_gdp = (m > 1);
        const bool fast_greedy_verify =
            fast_greedy_eligible && m <= kernels::head::pruned::k_max_rows;

        StepGraphKey key{};
        key.bucket_rows = static_cast<uint8_t>(m);
        key.bucket_slots = 1;
        key.head_kind = fast_greedy_verify ? StepHeadKind::pruned_argmax : StepHeadKind::dense_logits;
        key.step_kind = m > 1 ? StepKind::wide_verify : StepKind::linear_decode;
        key.flags = (bt != nullptr ? static_cast<uint16_t>(k_step_paged_kv) : uint16_t{0}) |
                    (sparse ? static_cast<uint16_t>(k_step_sparse_dsa) : uint16_t{0}) |
                    (edit_plan_.is_active() ? static_cast<uint16_t>(k_step_has_edit) : uint16_t{0}) |
                    (defer_gdp ? static_cast<uint16_t>(k_step_defer_gdp) : uint16_t{0}) |
                    (use_taps ? static_cast<uint16_t>(k_step_record_taps) : uint16_t{0}) |
                    (is_tree ? static_cast<uint16_t>(k_step_tree_verify) : uint16_t{0});

        run_or_replay_step(key, [&](nn::Ctx& c) {
            emit_step_body(c, key, m, pos, st.step_in_dev->pos, st.step_in_dev->tokens,
                           weights_->embed_on_host ? st.dev_embed_stage : nullptr, nullptr, 1,
                           false, defer_gdp, bt, bt != nullptr ? st.max_pages_per_slot : 0,
                           st.dev_logits, st.dev_y_final, 0, use_taps ? st.dev_taps : nullptr,
                           is_tree ? st.dev_tree_spec : nullptr);
        });

        int accepted_drafts = 0;
        int32_t bonus_tok = 0;
        kernels::TreeCommit round_gdp_commit{};
        if (is_tree) {
            kernels::head::verify_accept_tree_greedy(st.dev_argmax, st.dev_tree_spec, st.dev_accept,
                                                     st.dev_tree_commit, st.dev_tree_emitted, s);
            if (st.num_dsa > 0) {
                kernels::attn::GqaCompactKv ck{
                    .format = st.kv_fmt,
                    .pos0 = static_cast<int64_t>(pos),
                    .pos_dev = nullptr,
                    .layers = st.num_dsa,
                    .block_table = bt,
                    .max_pages = bt != nullptr ? st.max_pages_per_slot : 0,
                    .shape = kernels::attn::GqaShape{model_.q_heads, model_.kv_heads,
                                                     model_.head_dim},
                };
                std::copy_n(st.kv_k, st.num_dsa, ck.k_cache);
                std::copy_n(st.kv_v, st.num_dsa, ck.v_cache);
                std::copy_n(st.kv_aux, st.num_dsa, ck.aux_cache);
                std::copy_n(st.kv_k_sink, st.num_dsa, ck.k_sink);
                std::copy_n(st.kv_v_sink, st.num_dsa, ck.v_sink);
                std::copy_n(st.kv_k_win, st.num_dsa, ck.k_win);
                std::copy_n(st.kv_v_win, st.num_dsa, ck.v_win);
                kernels::attn::gqa_compact_kv(ck, st.dev_tree_commit, s);
                kernels_nc::compact_qsa_idx_pool(
                    st.idx_k_pool, st.num_dsa, static_cast<int64_t>(pos), model_.indexer_head_dim,
                    bt, bt != nullptr ? st.max_pages_per_slot : 0, st.dev_tree_commit, s);
            }
            kernels_nc::compact_taps_rows_bf16(st.dev_taps, st.dev_taps_compact, st.dev_tree_commit,
                                               num_taps_ * model_.hidden, s);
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
            round_gdp_commit = *st.host_tree_commit_pinned;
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
            if (k_draft > 0) {
                std::copy_n(draft_host.data(), k_draft, st.host_batch_tokens_pinned);
                CUDA_CHECK(cudaMemcpyAsync(st.dev_prop_tokens, st.host_batch_tokens_pinned,
                                           static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, s));
            }
            const float* mod_logits = modifier.apply(st.dev_logits, st.dev_logits,
                                                     st.dev_prop_tokens, m, vocab, s);
            if (constraint != nullptr && constraint->is_active()) {
                apply_batch_bitmask(
                    bitmask_buf(st), const_cast<float*>(mod_logits), vocab, vocab,
                    std::span<const int32_t>(draft_host.data(), static_cast<std::size_t>(k_draft)),
                    constraint, s);
            }
            draft::Proposal ver_prop{};
            ver_prop.tokens_dev = st.dev_prop_tokens;
            ver_prop.max_tokens = k_draft;
            ver_prop.host_count = k_draft;
            const kernels::head::VerifyScratch vsc{st.verify_probs, st.verify_resid, nullptr,
                                                   nullptr};
            nn::Ctx c = nn::Ctx::over(st.decode_scratch.data(), st.decode_scratch.capacity_bytes(),
                                      s);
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
        if (weights_->spill_moe != nullptr && state_->pending_spill_settle_rows > 0) {
            weights_->spill_moe->settle_accepted(committed);
            state_->pending_spill_settle_rows = 0;
            const float miss_ema = weights_->spill_moe->stats().miss_frac_ema;
            solo_draft_policy_.observe_spill_miss_rate(miss_ema);
            if (spec_policy != nullptr) {
                spec_policy->observe_spill_miss_rate(miss_ema);
            }
        }

        std::array<int32_t, k_max_decode_m> emitted{};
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
        const bool will_terminate =
            hit_stop || (stats.generated_tokens + kept >= max_new_tokens) ||
            (pos + kept >= st.max_ctx);
        const int keep_acc =
            (will_terminate || truncated_round) ? std::max(0, kept - 1) : accepted_drafts;
        const int round_commit_tokens = keep_acc + 1;

        if (defer_gdp) {
            if (!is_tree) {
                round_gdp_commit = {};
                for (int j = 0; j < std::min(committed, k_nemochonk_max_tree_nodes); ++j) {
                    round_gdp_commit.path[j] = static_cast<int16_t>(j);
                }
            }
            round_gdp_commit.count =
                static_cast<int32_t>(std::min(keep_acc + 1, k_nemochonk_max_tree_nodes));
            st.pending_gdp.solo_active = true;
            st.pending_gdp.solo_commit = round_gdp_commit;
            flush_pending_gdp_if_needed(s);
        }
        if (is_tree && kv::is_sealed(st.kv_fmt) && st.num_dsa > 0) {
            kernels::attn::GqaSealStep st_seal{
                .format = st.kv_fmt,
                .pos = st.step_in_dev->pos,
                .m = keep_acc + 1,
                .layers = st.num_dsa,
                .block_table = bt,
                .max_pages = bt != nullptr ? st.max_pages_per_slot : 0,
                .shape =
                    kernels::attn::GqaShape{model_.q_heads, model_.kv_heads, model_.head_dim},
            };
            std::copy_n(st.kv_k, st.num_dsa, st_seal.k_cache);
            std::copy_n(st.kv_v, st.num_dsa, st_seal.v_cache);
            std::copy_n(st.kv_aux, st.num_dsa, st_seal.aux_cache);
            std::copy_n(st.kv_k_win, st.num_dsa, st_seal.k_win);
            std::copy_n(st.kv_v_win, st.num_dsa, st_seal.v_win);
            kernels::attn::gqa_seal_step(st_seal, s);
        }

        const std::span<const int32_t> kept_span(emitted.data(), static_cast<std::size_t>(kept));
        modifier.commit(kept_span, s);

        const auto round_t1 = clock_now();
        const bool was_graph_capture = (step_graph_captures_ != captures_before);
        const bool was_verify_capture = (step_graph_captures_ != verify_captures_before);
        const double raw_round_ms =
            std::chrono::duration<double, std::milli>(round_t1 - round_t0).count();
        const double raw_verify_ms =
            std::chrono::duration<double, std::milli>(round_t1 - verify_t0).count();
        constexpr double k_min_gate_timing_ms = 0.05;
        const double round_ms =
            (!was_graph_capture && raw_round_ms >= k_min_gate_timing_ms) ? raw_round_ms : 0.0;
        const double verify_ms =
            (!was_verify_capture && raw_verify_ms >= k_min_gate_timing_ms) ? raw_verify_ms : 0.0;
        if (verify_ms > 0.0) {
            solo_draft_policy_.observe_cost(m, verify_ms);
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
        if (mtp_drafter_ != nullptr && !used_suffix_bypass && k_draft > 0) {
            const std::span<const float> step_probs = mtp_drafter_->last_step_probs();
            if (!step_probs.empty()) {
                const int chain_acc =
                    std::min(accepted_drafts, static_cast<int>(step_probs.size()));
                solo_draft_policy_.observe_chain(step_probs, chain_acc,
                                                 mtp_drafter_->last_draft_step_ms());
            }
            const int neural_obs_kd = std::min(k_draft, neural_kd);
            if (neural_obs_kd > 0) {
                mle_depth.observe(neural_obs_kd, std::min(accepted_drafts, neural_obs_kd));
            }
        }
        if (mtp_hybrid != nullptr) {
            mtp_hybrid->observe_round_timing(used_suffix_bypass, mle_depth.p_hat(), round_ms);
        }

        const int round_pos = pos;
        const uint16_t* const round_taps_dev =
            use_taps
                ? reinterpret_cast<const uint16_t*>(is_tree ? st.dev_taps_compact : st.dev_taps)
                : nullptr;
        const bool has_pending_forced =
            constraint != nullptr && !constraint->pending_forced_tokens().empty();
        const bool next_wants_spec = (spec_policy == nullptr) || spec_policy->should_speculate();
        if (use_taps) {
            if (will_terminate || !next_wants_spec || has_pending_forced) {
                drafter.finish_round(
                    std::span<const int32_t>(emitted.data(), static_cast<std::size_t>(keep_acc)),
                    nullptr, round_taps_dev, round_pos + 1, s);
                have_pending_prop = false;
            } else {
                const SoloConstraintGate next_gate = eval_solo_constraint_gate(
                    constraint, max_new_tokens - (stats.generated_tokens + kept),
                    k_nemochonk_max_tree_nodes, k_min_wide_draft_tokens,
                    draft::DraftPolicy::k_cascade_bucket_rows);
                const int next_rem =
                    std::min(next_gate.rem_spec, st.max_ctx - (round_pos + round_commit_tokens));
                sync_tree_mode(tree_hw_ready && next_gate.allow_mega &&
                               next_rem >= k_nemochonk_max_tree_nodes);
                pending_prop = drafter.advance(
                    std::span<const int32_t>(emitted.data(),
                                             static_cast<std::size_t>(round_commit_tokens)),
                    nullptr, round_taps_dev, round_pos + 1, sampling.temperature,
                    rng.seed + rng.counter, s);
                have_pending_prop = true;
            }
            drafter_in_sync = true;
        } else if (next_wants_spec) {
            const std::span<const int32_t> verified_span(
                batch_toks.data(), static_cast<std::size_t>(round_commit_tokens));
            if (!drafter_in_sync && mtp_drafter_ != nullptr) {
                mtp_drafter_->sync_last_hidden(reinterpret_cast<const uint16_t*>(st.dev_y_final),
                                               round_pos, batch_toks[0], s);
            } else {
                drafter.finish_round(verified_span, nullptr,
                                     reinterpret_cast<const uint16_t*>(st.dev_y_final), round_pos,
                                     s);
            }
            drafter_in_sync = true;
        } else {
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

}  // namespace seppia::models::nemochonk
