#include "engine/loop_impl.h"

#include "core/math.h"
#include "core/perf.h"
#include "kernels/head/pruned_unembed.h"
#include "spec/plan/verify.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace seppia::engine {
namespace {

bool is_stop_id(int32_t token_id, std::span<const int32_t> stop_ids) noexcept {
    for (int32_t stop_id : stop_ids) {
        if (token_id == stop_id) return true;
    }
    return false;
}

bool is_abort(CancelReason reason) noexcept {
    return reason != CancelReason::none && reason != CancelReason::stop_sequence;
}

double expected_accept_sum(const float* probs, int token_count) noexcept {
    if (probs == nullptr || token_count <= 0) return 0.0;
    double expected_tokens = 0.0;
    double joint_prob = 1.0;
    for (int i = 0; i < token_count; ++i) {
        joint_prob *= static_cast<double>(std::clamp(probs[i], 0.0f, 1.0f));
        expected_tokens += joint_prob;
    }
    return expected_tokens;
}

bool is_strong_suffix_cover(int suffix_count, int max_allowed_drafts,
                            const float* suffix_confs) noexcept {
    if (suffix_count <= 0 || max_allowed_drafts <= 0 || suffix_confs == nullptr) return false;
    if (suffix_count >= std::min(max_allowed_drafts, 3) && suffix_confs[0] >= 0.88f) return true;
    return suffix_count >= std::min(max_allowed_drafts, 4) && suffix_confs[0] >= 0.85f;
}

bool bitmask_allows_single_token(const GrammarBitmaskView& view, int word_count,
                                 int vocab_size) noexcept {
    if (!view.has_mask || view.words == nullptr || word_count <= 0 || vocab_size <= 0) return false;
    const int rem_bits = vocab_size % 32;
    const uint32_t tail_mask = (rem_bits == 0) ? 0xFFFFFFFFu : ((uint32_t{1} << rem_bits) - 1u);
    int bits = 0;
    for (int w = 0; w < word_count; ++w) {
        const uint32_t word = (w + 1 == word_count) ? (view.words[w] & tail_mask) : view.words[w];
        bits += std::popcount(word);
        if (bits > 1) return false;
    }
    return bits == 1;
}

}  // namespace

void Loop::Impl::BatchDraftProposals::assign_slot(int decode_index, const int32_t* src_tokens,
                                                  const float* src_confs, int token_count,
                                                  bool from_neural, bool from_suffix) noexcept {
    const auto idx = static_cast<std::size_t>(decode_index);
    counts[idx] = token_count;
    has_neural[idx] = from_neural && (token_count > 0);
    has_suffix[idx] = from_suffix && (token_count > 0);
    if (token_count > 0) {
        const auto dst_offset = static_cast<std::size_t>(decode_index * stride_tokens);
        std::copy_n(src_tokens, token_count, tokens.data() + dst_offset);
        std::copy_n(src_confs, token_count, confidences.data() + dst_offset);
    }
}

AsyncGrammar& Loop::Impl::ensure_grammar_worker() {
    const int bounded_slots = std::clamp(batch_spec_.max_slots, 1, k_grammar_async_max_slots);
    if (grammar_worker_ == nullptr || grammar_worker_->max_slots() < bounded_slots) {
        grammar_worker_ = std::make_unique<AsyncGrammar>(bounded_slots);
    }
    return *grammar_worker_;
}

void Loop::Impl::discard_pending_batch_draft() noexcept {
    pending_batch_draft_ = {};
    if (grammar_worker_ != nullptr) grammar_worker_->cancel_all();
}

void Loop::Impl::invalidate_pending_batch_draft_slot(int32_t slot_id) noexcept {
    if (grammar_worker_ != nullptr) grammar_worker_->cancel_slot(slot_id);
    if (slot_id < 0) return;
    if (pending_batch_draft_.handle.pending) {
        for (int idx = 0; idx < pending_batch_draft_.slot_count; ++idx) {
            auto& entry = pending_batch_draft_.neural[static_cast<std::size_t>(idx)];
            if (entry.slot_id == slot_id) entry.slot_id = -1;
        }
    }
    for (int idx = 0; idx < pending_batch_draft_.suffix_slot_count; ++idx) {
        auto& entry = pending_batch_draft_.suffix[static_cast<std::size_t>(idx)];
        if (entry.slot_id == slot_id) entry.slot_id = -1;
    }
}

void Loop::Impl::release_idle_warm() noexcept {
    if (grammar_worker_ != nullptr) grammar_worker_->cancel_slot(0);
    if (!kv_state_.has_idle_warm()) return;
    kv_state_.clear_idle_warm_metadata();
    release_slot_budget(0);
    try {
        kv_state_.release_slot(0);
    } catch (...) {
    }
    reset_slot_and_drafter(0);
}

bool Loop::Impl::step_solo_spec(ActiveReq& active_req) {
    batch_step_anchor_ = StepAnchor::none;
    discard_pending_batch_draft();
    active_req.solo_spec_tried = true;
    spec::DraftBudget& solo_budget = slot_budget(active_req.slot_id, active_req.req->id);
    const int page_tokens = kv_pool_.config().page_tokens;
    int budget_tokens =
        active_req.req->max_new_tokens - static_cast<int>(active_req.req->committed_gen.size());
    if (!active_req.req->forced_owned.empty()) {
        budget_tokens = std::min(budget_tokens,
                                 static_cast<int>(active_req.req->forced_owned.size()) -
                                     static_cast<int>(active_req.req->committed_gen.size()));
    }
    const int limit = runtime_.max_ctx_tokens();
    const int remaining_ctx_tokens = limit - active_req.seq_tokens;
    if (budget_tokens > remaining_ctx_tokens) {
        active_req.hit_ctx_cap = true;
        budget_tokens = std::max(0, remaining_ctx_tokens);
    }
    if (budget_tokens <= 0) return false;

    static constexpr int k_solo_page_chunk = 16;
    int current_pages = static_cast<int>(kv_pool_.slot_pages(active_req.slot_id).size());
    int last_sealed_pages = active_req.seq_tokens / page_tokens;
    const bool is_sealed_kv = kv::is_sealed(runtime_.kv_format());

    bool handoff_to_batch = false;
    bool callback_cancelled = false;
    bool hit_oom_ctx = false;
    auto spec_round_t0 = now();
    struct SoloSpecSink final : spec::RoundSink {
        Impl& loop;
        ActiveReq& req;
        int limit_tokens;
        int page_tokens_val;
        bool sealed_kv;
        int& current_pages_ref;
        int& last_sealed_pages_ref;
        bool& handoff_ref;
        bool& hit_oom_ref;
        std::chrono::steady_clock::time_point& t0_ref;
        int spec_rounds = 0;
        int spec_accepted = 0;
        bool saw_round = false;

        SoloSpecSink(Impl& l, ActiveReq& r, int lim, int pt, bool sealed, int& cur_p,
                     int& sealed_p, bool& handoff, bool& oom,
                     std::chrono::steady_clock::time_point& t0) noexcept
            : loop(l),
              req(r),
              limit_tokens(lim),
              page_tokens_val(pt),
              sealed_kv(sealed),
              current_pages_ref(cur_p),
              last_sealed_pages_ref(sealed_p),
              handoff_ref(handoff),
              hit_oom_ref(oom),
              t0_ref(t0) {}

        std::chrono::steady_clock::time_point now() override { return loop.now(); }

        bool before_round(int pos_tokens, int max_verify_tokens) override {
            if (loop.is_stopping_requested()) return false;
            if (loop.waiting_count_.load(std::memory_order_acquire) > 0) {
                handoff_ref = true;
                return false;
            }
            if (pos_tokens < 0 || pos_tokens >= limit_tokens || max_verify_tokens < 1) {
                throw std::logic_error("invalid solo verification range");
            }
            const int rows = std::min(max_verify_tokens, limit_tokens - pos_tokens);
            const int needed_pages = math::ceil_div(pos_tokens + rows, page_tokens_val);
            if (needed_pages > current_pages_ref) {
                const int exact_extra = needed_pages - current_pages_ref;
                const int chunk_extra =
                    std::min(math::ceil_div(limit_tokens, page_tokens_val) - current_pages_ref,
                             std::max(exact_extra, k_solo_page_chunk));
                KvStepReserveRequest reserve_req{req.slot_id, chunk_extra};
                std::vector<KvStepAllocation> allocs;
                if (!loop.ensure_pages_for_step(
                        std::span<const KvStepReserveRequest>(&reserve_req, 1), allocs)) {
                    reserve_req.extra_pages = exact_extra;
                    allocs.clear();
                    if (chunk_extra == exact_extra ||
                        !loop.ensure_pages_for_step(
                            std::span<const KvStepReserveRequest>(&reserve_req, 1), allocs)) {
                        hit_oom_ref = true;
                        return false;
                    }
                }
                current_pages_ref += static_cast<int>(allocs.size());
                loop.sync_slot_pages(req.slot_id);
                if (!loop.runtime_.supports_paged_solo_spec() &&
                    !is_identity_pages(loop.kv_pool_.slot_pages(req.slot_id))) {
                    handoff_ref = true;
                    return false;
                }
            }
            if (sealed_kv && !loop.ensure_sealkv_private_page(req, pos_tokens + rows)) {
                hit_oom_ref = true;
                return false;
            }
            return true;
        }

        bool after_round(int new_pos_tokens, std::span<const int32_t> committed,
                         int round_draft_tokens = 0) override {
            if (!committed.empty()) {
                saw_round = true;
                const auto round_t1 = loop.now();
                const double dt_s = std::chrono::duration<double>(round_t1 - t0_ref).count();
                t0_ref = round_t1;
                req.seq_tokens = static_cast<int>(req.all_tokens.size());
                req.kv_synced_tokens = std::max(0, req.seq_tokens - 1);
                loop.used_ctx_tokens_.store(new_pos_tokens, std::memory_order_relaxed);
                const int draft_k = std::max(0, round_draft_tokens);
                if (draft_k > 0) {
                    ++spec_rounds;
                    spec_accepted += std::max(0, static_cast<int>(committed.size()) - 1);
                }
                loop.live_spec_draft_k_ = draft_k;
                loop.live_spec_tokens_per_round_ =
                    spec_rounds > 0
                        ? static_cast<double>(spec_accepted + spec_rounds) /
                              static_cast<double>(spec_rounds)
                        : 0.0;
                if (dt_s > 0.0) {
                    const int64_t now_ns =
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            round_t1.time_since_epoch())
                            .count();
                    loop.publish_live_decode(now_ns, static_cast<int>(committed.size()), dt_s);
                } else {
                    loop.publish_stats_snapshot();
                }
                const int full_pages = std::max(0, req.seq_tokens - 1) / page_tokens_val;
                if (full_pages >= last_sealed_pages_ref + k_solo_page_chunk) {
                    loop.seal_and_sync(req);
                    last_sealed_pages_ref = full_pages;
                }
                ++loop.tick_progress_events_;
            }
            if (loop.is_stopping_requested()) return false;
            if (loop.waiting_count_.load(std::memory_order_acquire) > 0) {
                handoff_ref = true;
                return false;
            }
            return true;
        }
    } sink(*this, active_req, limit, page_tokens, is_sealed_kv, current_pages, last_sealed_pages,
           handoff_to_batch, hit_oom_ctx, spec_round_t0);

    auto on_tokens_chunk = [&](std::span<const int32_t> chunk) -> bool {
        if (!chunk.empty()) {
            ++tick_progress_events_;
            if (!active_req.req->saw_first_token) {
                const auto first_token_at = now();
                active_req.req->stats.ttft_s =
                    std::chrono::duration<double>(first_token_at - active_req.req->submitted_at)
                        .count();
                active_req.req->stats.prefill_s = active_req.req->stats.ttft_s;
                active_req.req->decode_t0 = first_token_at;
                active_req.req->saw_first_token = true;
            }
        }
        active_req.req->committed_gen.insert(active_req.req->committed_gen.end(), chunk.begin(),
                                             chunk.end());
        active_req.all_tokens.insert(active_req.all_tokens.end(), chunk.begin(), chunk.end());
        active_req.seq_tokens = static_cast<int>(active_req.all_tokens.size());
        active_req.req->rng_counter += chunk.size();
        const bool keep =
            !is_stopping_requested() &&
            (active_req.req->stream != nullptr ? active_req.req->stream->on_tokens(chunk) : true);
        if (!keep) callback_cancelled = true;
        return keep;
    };

    const spec::Stats spec_stats = runtime_.run_spec_decode(
        models::SpecRequest{
            .first_logits_dev = active_req.first_logits_dev,
            .start_pos = active_req.seq_tokens,
            .max_new_tokens = budget_tokens,
            .sampling = active_req.req->sampling,
            .stop_ids = active_req.req->stop_ids,
            .drafter = drafter_,
            .suffix = suffix_,
            .budget = &solo_budget,
            .cancel = effective_cancel_token(*active_req.req),
            .prompt_ids = active_req.req->prompt_ids,
            .sink = &sink,
        },
        on_tokens_chunk);

    active_req.req->stats.spec_rounds += spec_stats.rounds;
    active_req.req->stats.spec_plain_rounds += spec_stats.plain_rounds;
    active_req.req->stats.spec_draft_tokens += spec_stats.draft_tokens;
    active_req.req->stats.spec_accepted_tokens += spec_stats.accepted_tokens;
    if (!sink.saw_round) {
        live_spec_draft_k_ =
            spec_stats.rounds > 0 ? (spec_stats.draft_tokens / spec_stats.rounds) : 0;
        const int tot_rounds = active_req.req->stats.spec_rounds;
        live_spec_tokens_per_round_ =
            tot_rounds > 0
                ? static_cast<double>(active_req.req->stats.spec_accepted_tokens + tot_rounds) /
                      static_cast<double>(tot_rounds)
                : 0.0;
        publish_stats_snapshot();
    }
    active_req.req->stats.generated_tokens = static_cast<int>(active_req.req->committed_gen.size());
    active_req.kv_synced_tokens = std::max(0, active_req.seq_tokens - 1);
    active_req.neural_synced_pos = spec_stats.drafter_synced ? active_req.seq_tokens : -1;
    if (suffix_ != nullptr) active_req.suffix_synced_pos = active_req.seq_tokens;

    const int final_pages = static_cast<int>(kv_pool_.slot_pages(active_req.slot_id).size());
    const int keep_pages = math::ceil_div(std::max(1, active_req.seq_tokens), page_tokens);
    if (keep_pages < final_pages) {
        kv_state_.trim_tail_pages(active_req.slot_id, keep_pages);
        sync_slot_pages_trimmed(active_req.slot_id, final_pages);
    }

    const bool forced_exhausted =
        !active_req.req->forced_owned.empty() &&
        active_req.req->committed_gen.size() >= active_req.req->forced_owned.size();
    const bool hit_stop_tail =
        !active_req.req->committed_gen.empty() &&
        is_stop_id(active_req.req->committed_gen.back(), active_req.req->stop_ids);
    const CancelReason cancel = active_req.req->cancel.cancel_reason();
    FinishReason reason = spec_stats.finish;
    if (is_stopping_requested() || is_abort(cancel)) {
        reason = FinishReason::cancelled;
    } else if (hit_oom_ctx || active_req.seq_tokens >= runtime_.max_ctx_tokens()) {
        reason = FinishReason::ctx_limit;
    } else if (hit_stop_tail) {
        reason = FinishReason::stop;
    } else if (forced_exhausted ||
               active_req.req->stats.generated_tokens >= active_req.req->max_new_tokens) {
        reason = FinishReason::length;
    } else if (callback_cancelled || cancel != CancelReason::none) {
        reason = FinishReason::cancelled;
    } else if (handoff_to_batch && reason != FinishReason::stop &&
               reason != FinishReason::ctx_limit) {
        if (!spec_stats.drafter_synced) {
            if (spec::BatchDrafter* bd = batch_drafter(); bd != nullptr) {
                bd->reset_slot(active_req.slot_id, runtime_.stream());
            }
            if (suffix_ != nullptr) {
                suffix_->reset_slot(active_req.slot_id);
            }
            active_req.neural_synced_pos = -1;
            active_req.suffix_synced_pos = 0;
        }
        if (suffix_ != nullptr && active_req.slot_id < suffix_->max_suffix_slots() &&
            active_req.suffix_synced_pos < active_req.seq_tokens) {
            const int sync_from = std::max(0, active_req.suffix_synced_pos);
            const std::span<const int32_t> missing(
                active_req.all_tokens.data() + sync_from,
                static_cast<std::size_t>(active_req.seq_tokens - sync_from));
            if (!missing.empty()) {
                suffix_->observe_slot(active_req.slot_id, sync_from, missing);
            }
            active_req.suffix_synced_pos = active_req.seq_tokens;
        }
        const std::vector<int32_t> penalty_history = resume_penalties(
            active_req.req->prompt_ids, active_req.req->committed_gen,
            active_req.req->sampling.repeat_last_n);
        runtime_.set_slot_modifiers(active_req.slot_id, active_req.req->sampling, penalty_history);
        seal_and_sync(active_req);
        return true;
    }

    if (active_req.hit_ctx_cap && reason == FinishReason::length) reason = FinishReason::ctx_limit;
    finish_active(0, reason, reason != FinishReason::cancelled);
    return true;
}

bool Loop::Impl::commit_tokens_state_only(ActiveReq& active_req, std::span<const int32_t> tokens,
                                          std::span<const TokenLogprob> logprobs,
                                          std::vector<int32_t>& out_tokens,
                                          std::vector<TokenLogprob>& out_logprobs,
                                          FinishReason& out_reason) {
    out_tokens.clear();
    out_logprobs.clear();
    if (tokens.empty()) return true;
    out_tokens.reserve(tokens.size());
    bool keep_going = true;
    out_reason = FinishReason::length;

    for (std::size_t i = 0; i < tokens.size(); ++i) {
        if (is_request_cancelled(*active_req.req)) {
            out_reason = FinishReason::cancelled;
            keep_going = false;
            break;
        }
        const int32_t token_id = tokens[i];
        bool activated_mid_round = false;
        if (active_req.req->sampling.constraint != nullptr) {
            TokenConstraint* const constraint = active_req.req->sampling.constraint.get();
            const bool was_active = constraint->is_active();
            const int mark = constraint->checkpoint();
            if (constraint->try_accept(token_id)) {
                constraint->commit();
                activated_mid_round = (!was_active && constraint->is_active());
            } else {
                constraint->rollback_to(mark);
                if (i == 0) {
                    throw std::runtime_error("constrained_decode: rejected sampled token");
                }
                break;
            }
        }
        out_tokens.push_back(token_id);
        if (i < logprobs.size()) out_logprobs.push_back(logprobs[i]);
        active_req.req->committed_gen.push_back(token_id);
        active_req.all_tokens.push_back(token_id);
        ++active_req.seq_tokens;

        if (is_stop_id(token_id, active_req.req->stop_ids)) {
            out_reason = FinishReason::stop;
            keep_going = false;
            break;
        }
        if (static_cast<int>(active_req.req->committed_gen.size()) >=
                active_req.req->max_new_tokens ||
            (!active_req.req->forced_owned.empty() &&
             active_req.req->committed_gen.size() >= active_req.req->forced_owned.size())) {
            out_reason = active_req.hit_ctx_cap ? FinishReason::ctx_limit : FinishReason::length;
            keep_going = false;
            break;
        }
        if (active_req.seq_tokens >= runtime_.max_ctx_tokens()) {
            out_reason = FinishReason::ctx_limit;
            keep_going = false;
            break;
        }
        if (activated_mid_round && i + 1 < tokens.size()) break;
    }

    if (!out_tokens.empty()) {
        ++tick_progress_events_;
        if (!active_req.req->saw_first_token) {
            const auto first_token_at = now();
            active_req.req->stats.ttft_s =
                std::chrono::duration<double>(first_token_at - active_req.req->submitted_at).count();
            active_req.req->stats.prefill_s = active_req.req->stats.ttft_s;
            active_req.req->decode_t0 = first_token_at;
            active_req.req->saw_first_token = true;
        }
    }
    return keep_going;
}

bool Loop::Impl::commit_tokens(ActiveReq& active_req, std::span<const int32_t> tokens,
                               std::span<const TokenLogprob> logprobs, FinishReason& out_reason) {
    if (tokens.empty()) return true;
    std::vector<int32_t> valid_tokens;
    std::vector<TokenLogprob> valid_logprobs;
    bool keep_going = commit_tokens_state_only(active_req, tokens, logprobs, valid_tokens,
                                               valid_logprobs, out_reason);
    if (!valid_tokens.empty()) {
        if (!valid_logprobs.empty() && active_req.req->stream != nullptr) {
            active_req.req->stream->on_token_logprobs(valid_logprobs);
        }
        const bool stopped =
            active_req.req->stream != nullptr && !active_req.req->stream->on_tokens(valid_tokens);
        if ((stopped && keep_going) || is_abort(active_req.req->cancel.cancel_reason())) {
            out_reason = FinishReason::cancelled;
            keep_going = false;
        }
    }
    if (keep_going) {
        const int bitmask_words = kernels::head::bitmask_words(runtime_.vocab_size());
        const int bitmask_stride_words = kernels::head::bitmask_stride_words(runtime_.vocab_size());
        if (active_req.req->sampling.constraint != nullptr &&
            active_req.req->sampling.constraint->is_active() && bitmask_words > 0) {
            ensure_grammar_worker().prefetch(active_req.slot_id, active_req.req->id,
                                             active_req.seq_tokens,
                                             active_req.req->sampling.constraint, bitmask_words,
                                             bitmask_stride_words);
        }
    } else if (grammar_worker_ != nullptr) {
        grammar_worker_->cancel_slot(active_req.slot_id);
    }
    return keep_going;
}

bool Loop::Impl::try_inject_forced_close(ActiveReq& active_req, FinishReason& out_reason,
                                         bool& out_keep_going) {
    out_keep_going = true;
    TokenConstraint* const constraint = active_req.req->sampling.constraint.get();
    if (constraint == nullptr || nn::wants_logprobs(active_req.req->sampling) ||
        !active_req.req->forced_owned.empty() || active_req.seq_tokens <= 0) {
        return false;
    }
    const std::span<const int32_t> forced_view = constraint->pending_forced_tokens();
    if (forced_view.empty()) return false;

    invalidate_pending_batch_draft_slot(active_req.slot_id);
    const int old_seq = active_req.seq_tokens;
    const std::vector<int32_t> forced_tokens(forced_view.begin(), forced_view.end());
    out_keep_going = commit_tokens(active_req, forced_tokens, {}, out_reason);
    if (!out_keep_going) return true;

    invalidate_pending_batch_draft_slot(active_req.slot_id);
    if (active_req.req->sampling.has_penalties()) {
        const std::vector<int32_t> pen_hist = resume_penalties(
            active_req.req->prompt_ids, active_req.req->committed_gen,
            active_req.req->sampling.repeat_last_n);
        runtime_.set_slot_modifiers(active_req.slot_id, active_req.req->sampling, pen_hist);
    }
    active_req.prefill_pos = old_seq - 1;
    active_req.target_prefill_tokens = active_req.seq_tokens;
    active_req.seq_tokens = old_seq - 1;
    active_req.kv_synced_tokens = old_seq - 1;
    active_req.is_prefilling = true;
    active_req.first_logits_dev = nullptr;
    return true;
}

bool Loop::Impl::inject_forced_closes(std::vector<std::size_t>& decode_indices) {
    bool any_injected = false;
    std::vector<std::tuple<std::size_t, std::exception_ptr, FinishReason>> removals;
    for (std::size_t active_index : decode_indices) {
        ActiveReq& active_req = *active_[active_index];
        bool keep_going = true;
        FinishReason reason = FinishReason::length;
        try {
            if (try_inject_forced_close(active_req, reason, keep_going)) {
                any_injected = true;
                if (!keep_going) {
                    invalidate_pending_batch_draft_slot(active_req.slot_id);
                    removals.emplace_back(active_index, nullptr, reason);
                }
            }
        } catch (...) {
            any_injected = true;
            invalidate_pending_batch_draft_slot(active_req.slot_id);
            removals.emplace_back(active_index, std::current_exception(), FinishReason::stop);
        }
    }
    if (!removals.empty()) {
        std::sort(removals.begin(), removals.end(),
                  [](const auto& a, const auto& b) { return std::get<0>(a) > std::get<0>(b); });
        for (const auto& [active_index, err_ptr, reason] : removals) {
            if (active_index >= active_.size()) continue;
            if (err_ptr) fail_active(active_index, err_ptr);
            else finish_active(active_index, reason, reason != FinishReason::cancelled);
        }
    }
    if (any_injected) {
        decode_indices.clear();
        for (std::size_t i = 0; i < active_.size(); ++i) {
            if (!active_[i]->is_prefilling) decode_indices.push_back(i);
        }
    }
    return any_injected;
}

spec::ProposeSlot Loop::Impl::make_propose_slot(const ActiveReq& active_req,
                                                int max_draft_tokens) noexcept {
    return spec::ProposeSlot{
        .slot_id = active_req.slot_id,
        .anchor_token_id = active_req.all_tokens.empty() ? 0 : active_req.all_tokens.back(),
        .token_pos = active_req.seq_tokens - 1,
        .max_draft_tokens = max_draft_tokens,
        .temperature = active_req.req->sampling.temperature,
        .top_k = active_req.req->sampling.top_k.value_or(0),
        .top_p = active_req.req->sampling.top_p,
        .min_p = active_req.req->sampling.min_p,
        .softcap = 0.0f,
        .rng_seed = active_req.req->resolved_seed,
        .rng_counter = active_req.req->rng_counter,
        .has_gumbel_coupling = (active_req.req->sampling.temperature > 0.0f),
    };
}

int Loop::Impl::max_slot_draft_tokens(const ActiveReq& active_req, int active_decode_count,
                                      int max_verify_rows, int drafter_max_tokens) const noexcept {
    if (max_verify_rows <= active_decode_count || nn::wants_logprobs(active_req.req->sampling) ||
        !active_req.req->forced_owned.empty()) {
        return 0;
    }
    int remaining_gen_tokens =
        active_req.req->max_new_tokens - static_cast<int>(active_req.req->committed_gen.size());
    if (const TokenConstraint* const constraint = active_req.req->sampling.constraint.get();
        constraint != nullptr) {
        const int rem_force = constraint->remaining_before_forced_close();
        if (rem_force >= 0) remaining_gen_tokens = std::min(remaining_gen_tokens, rem_force);
    }
    const int remaining_ctx_tokens = runtime_.max_ctx_tokens() - active_req.seq_tokens;
    const int cap_tokens = std::min({drafter_max_tokens, remaining_gen_tokens - 1,
                                     remaining_ctx_tokens - 1,
                                     max_verify_rows - active_decode_count});
    return std::max(0, cap_tokens);
}

int Loop::Impl::batch_tree_nodes_for_slots(std::span<const std::size_t> active_indices,
                                           int max_neural_slots, int eff_verify_cap,
                                           int drafter_max_tokens, const int* max_allowed_drafts,
                                           const bool* suffix_strong) const noexcept {
    if (!cfg_.use_multi_slot_spec || !batch_spec_.supports_batch_trees || drafter_ == nullptr ||
        !drafter_->caps().supports_tree || batch_drafter() == nullptr) {
        return 0;
    }
    const int n = static_cast<int>(active_indices.size());
    if (spec_timing_.is_batch_spec_paused()) return 0;
    const int max_nodes = spec::batch_tree_nodes(n, eff_verify_cap, drafter_max_tokens,
                                                 live_has_offloaded_experts());
    if (max_nodes < 4 || n * max_nodes > eff_verify_cap) return 0;
    int min_slot_cap = max_nodes - 1;
    for (int i = 0; i < n; ++i) {
        const auto ui = static_cast<std::size_t>(i);
        if (suffix_strong != nullptr && suffix_strong[ui]) return 0;
        const ActiveReq& ar = *active_[active_indices[ui]];
        if (ar.slot_id < 0 || ar.slot_id >= max_neural_slots ||
            ar.neural_synced_pos != ar.seq_tokens) {
            return 0;
        }
        if (!slot_can_speculate(ar, n)) return 0;
        const Sampling& samp = ar.req->sampling;
        if (nn::wants_logprobs(samp) || !ar.req->forced_owned.empty() ||
            samp.has_penalties() || !samp.logit_bias.empty()) {
            return 0;
        }
        if (runtime_.pruned_unembed_active() && samp.temperature > 0.0f &&
            (samp.top_k <= 0 || samp.top_k > kernels::head::pruned::k_max_top_k)) {
            return 0;
        }
        const TokenConstraint* const constraint = ar.req->sampling.constraint.get();
        if (constraint != nullptr &&
            (constraint->is_active() || !constraint->pending_forced_tokens().empty() ||
             constraint->may_activate_within(max_nodes - 1))) {
            return 0;
        }
        const int cap_tokens =
            max_allowed_drafts != nullptr
                ? max_allowed_drafts[ui]
                : max_slot_draft_tokens(ar, n, eff_verify_cap, drafter_max_tokens);
        if (cap_tokens < 3) return 0;
        min_slot_cap = std::min(min_slot_cap, cap_tokens);
    }
    const int nodes = spec_timing_.pick_batch_tree_nodes(
        n, std::min(max_nodes, min_slot_cap + 1), any_stochastic_slot(active_indices));
    return (nodes >= 4 && n * nodes <= eff_verify_cap) ? nodes : 0;
}

int Loop::Impl::reap_pending_batch_draft(std::span<const std::size_t> decode_indices,
                                         std::span<const bool> neural_eligible,
                                         std::span<const int> max_allowed_drafts, bool allow_spec,
                                         BatchDraftProposals& proposals) {
    if (!pending_batch_draft_.handle.pending && pending_batch_draft_.suffix_slot_count <= 0) {
        return 0;
    }
    const PendingBatchDraft pending = std::move(pending_batch_draft_);
    pending_batch_draft_ = {};
    if (pending.slot_stride_tokens <= 0) return 0;

    int matched_slots = 0;
    const int active_decode_count = static_cast<int>(decode_indices.size());
    const auto neural_entries = std::span<const PendingSlotDraft>(
        pending.neural.data(), static_cast<std::size_t>(pending.slot_count));
    const auto suffix_entries = std::span<const PendingSlotDraft>(
        pending.suffix.data(), static_cast<std::size_t>(pending.suffix_slot_count));

    if (spec::BatchDrafter* bd = batch_drafter();
        bd != nullptr && pending.handle.pending && pending.slot_count > 0) {
        if (pending.handle.has_slot_trees) {
            bd->consume_pending_device_draft(pending.handle, runtime_.stream());
        } else {
            std::vector<int32_t> pending_tokens(
                static_cast<std::size_t>(pending.slot_count * pending.slot_stride_tokens), 0);
            std::vector<float> pending_confs(
                static_cast<std::size_t>(pending.slot_count * pending.slot_stride_tokens), 0.0f);
            std::vector<int32_t> pending_counts(static_cast<std::size_t>(pending.slot_count), 0);
            bd->propose_slots_end(pending.handle, pending_tokens, pending_confs, pending_counts,
                                  pending.slot_stride_tokens, runtime_.stream());
            if (allow_spec) {
                for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
                    const auto didx = static_cast<std::size_t>(decode_index);
                    if (!neural_eligible[didx]) continue;
                    const int pidx = match_pending_slot(neural_entries, *active_[decode_indices[didx]]);
                    if (pidx < 0) continue;
                    const int draft_count = std::clamp(
                        pending_counts[static_cast<std::size_t>(pidx)], 0,
                        std::min({max_allowed_drafts[didx], pending.slot_stride_tokens,
                                  proposals.stride_tokens}));
                    const auto src_offset =
                        static_cast<std::size_t>(pidx * pending.slot_stride_tokens);
                    proposals.assign_slot(decode_index, pending_tokens.data() + src_offset,
                                          pending_confs.data() + src_offset, draft_count, true,
                                          false);
                    ++matched_slots;
                }
            }
        }
    }

    if (allow_spec && pending.suffix_slot_count > 0) {
        for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
            const auto didx = static_cast<std::size_t>(decode_index);
            const int sidx = match_pending_slot(suffix_entries, *active_[decode_indices[didx]]);
            if (sidx < 0) continue;
            const auto su = static_cast<std::size_t>(sidx);
            const int draft_count = std::clamp(
                pending.suffix[su].suffix_count, 0,
                std::min({max_allowed_drafts[didx], pending.slot_stride_tokens,
                          proposals.stride_tokens}));
            if (draft_count <= 0) continue;
            const auto src_offset = static_cast<std::size_t>(sidx * pending.slot_stride_tokens);
            const float* suffix_conf_ptr = pending.suffix_confs.data() + src_offset;
            if (proposals.has_neural[didx]) {
                const bool adopt_suffix =
                    expected_accept_sum(suffix_conf_ptr, draft_count) >
                    expected_accept_sum(
                        proposals.confidences.data() +
                            static_cast<std::size_t>(decode_index * proposals.stride_tokens),
                        proposals.counts[didx]) +
                        0.5;
                if (adopt_suffix) {
                    proposals.assign_slot(decode_index, pending.suffix_tokens.data() + src_offset,
                                          suffix_conf_ptr, draft_count, false, true);
                }
            } else if (pending.suffix[su].suffix_strong || !neural_eligible[didx]) {
                proposals.assign_slot(decode_index, pending.suffix_tokens.data() + src_offset,
                                      suffix_conf_ptr, draft_count, false, true);
            }
        }
    }
    return matched_slots;
}

void Loop::Impl::collect_batch_proposals(std::span<const std::size_t> decode_indices,
                                         std::span<const bool> neural_eligible,
                                         std::span<const bool> suffix_eligible,
                                         std::span<const int> max_allowed_drafts, bool fetch_neural,
                                         bool fetch_suffix, int verify_row_cap,
                                         BatchDraftProposals& proposals) {
    const int active_decode_count = static_cast<int>(decode_indices.size());
    const int stride_tokens = proposals.stride_tokens;

    std::array<bool, nn::k_max_active_slots> suffix_strong_cover{};
    std::vector<int32_t> suffix_tokens;
    std::vector<float> suffix_confs;
    std::vector<int32_t> suffix_counts;
    std::vector<int> suffix_decode_indices;
    if (fetch_suffix && suffix_ != nullptr) {
        std::vector<spec::ProposeSlot> suffix_slots;
        suffix_slots.reserve(static_cast<std::size_t>(active_decode_count));
        suffix_decode_indices.reserve(static_cast<std::size_t>(active_decode_count));
        for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
            const auto didx = static_cast<std::size_t>(decode_index);
            if (!suffix_eligible[didx] || proposals.has_suffix[didx]) continue;
            suffix_slots.push_back(
                make_propose_slot(*active_[decode_indices[didx]], max_allowed_drafts[didx]));
            suffix_decode_indices.push_back(decode_index);
        }
        if (!suffix_slots.empty()) {
            suffix_tokens.assign(
                suffix_slots.size() * static_cast<std::size_t>(stride_tokens), 0);
            suffix_confs.assign(
                suffix_slots.size() * static_cast<std::size_t>(stride_tokens), 0.0f);
            suffix_counts.assign(suffix_slots.size(), 0);
            suffix_->propose_slots(suffix_slots, suffix_tokens, suffix_confs, suffix_counts,
                                   stride_tokens);
            for (std::size_t i = 0; i < suffix_slots.size(); ++i) {
                const int decode_index = suffix_decode_indices[i];
                const auto didx = static_cast<std::size_t>(decode_index);
                const std::size_t src_offset = i * static_cast<std::size_t>(stride_tokens);
                int count = std::clamp(suffix_counts[i], 0, suffix_slots[i].max_draft_tokens);
                if (TokenConstraint* c = active_[decode_indices[didx]]->req->sampling.constraint.get();
                    c != nullptr && count > 0) {
                    count = spec::clip_constrained_draft(
                        c, std::span<const int32_t>(suffix_tokens.data() + src_offset,
                                                    static_cast<std::size_t>(count)));
                }
                suffix_counts[i] = count;
                if (count <= 0) continue;
                const float* conf_ptr = suffix_confs.data() + src_offset;
                if (is_strong_suffix_cover(count, max_allowed_drafts[didx], conf_ptr)) {
                    suffix_strong_cover[didx] = true;
                }
                if (proposals.has_neural[didx]) {
                    const bool adopt_suffix =
                        expected_accept_sum(conf_ptr, count) >
                        expected_accept_sum(
                            proposals.confidences.data() +
                                static_cast<std::size_t>(decode_index * stride_tokens),
                            proposals.counts[didx]) +
                            0.5;
                    if (adopt_suffix) {
                        proposals.assign_slot(decode_index, suffix_tokens.data() + src_offset,
                                              conf_ptr, count, false, true);
                    }
                } else if (suffix_strong_cover[didx] || !fetch_neural || !neural_eligible[didx]) {
                    proposals.assign_slot(decode_index, suffix_tokens.data() + src_offset, conf_ptr,
                                          count, false, true);
                }
            }
        }
    }

    if (spec::BatchDrafter* bd = batch_drafter(); fetch_neural && bd != nullptr) {
        std::vector<spec::ProposeSlot> neural_slots;
        std::vector<int> neural_decode_indices;
        neural_slots.reserve(static_cast<std::size_t>(active_decode_count));
        neural_decode_indices.reserve(static_cast<std::size_t>(active_decode_count));
        for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
            const auto didx = static_cast<std::size_t>(decode_index);
            if (!neural_eligible[didx] || proposals.has_neural[didx] ||
                proposals.has_suffix[didx] || suffix_strong_cover[didx]) {
                continue;
            }
            neural_slots.push_back(
                make_propose_slot(*active_[decode_indices[didx]], max_allowed_drafts[didx]));
            neural_decode_indices.push_back(decode_index);
        }
        if (!neural_slots.empty()) {
            std::vector<int32_t> neural_tokens(
                neural_slots.size() * static_cast<std::size_t>(stride_tokens), 0);
            std::vector<float> neural_confs(
                neural_slots.size() * static_cast<std::size_t>(stride_tokens), 0.0f);
            std::vector<int32_t> neural_counts(neural_slots.size(), 0);
            const int neural_row_cap =
                (active_decode_count >= 5) ? std::min(verify_row_cap, 32) : verify_row_cap;
            const spec::BatchProposeHandle handle =
                bd->propose_slots_begin(neural_slots, neural_row_cap, runtime_.stream());
            if (handle.pending) {
                bd->propose_slots_end(handle, neural_tokens, neural_confs, neural_counts,
                                      stride_tokens, runtime_.stream());
            } else {
                bd->propose_slots(neural_slots, neural_tokens, neural_confs, neural_counts,
                                  stride_tokens, runtime_.stream());
            }
            for (std::size_t i = 0; i < neural_slots.size(); ++i) {
                const int decode_index = neural_decode_indices[i];
                const auto didx = static_cast<std::size_t>(decode_index);
                const std::size_t src_offset = i * static_cast<std::size_t>(stride_tokens);
                int draft_count =
                    std::clamp(neural_counts[i], 0, neural_slots[i].max_draft_tokens);
                TokenConstraint* const constraint =
                    active_[decode_indices[didx]]->req->sampling.constraint.get();
                if (constraint != nullptr && draft_count > 0) {
                    draft_count = spec::clip_constrained_draft(
                        constraint, std::span<const int32_t>(neural_tokens.data() + src_offset,
                                                             static_cast<std::size_t>(draft_count)));
                }
                proposals.assign_slot(decode_index, neural_tokens.data() + src_offset,
                                      neural_confs.data() + src_offset, draft_count, true, false);
                const int slack = std::min(max_allowed_drafts[didx], stride_tokens) - draft_count;
                if (draft_count > 0 && slack >= 2 && suffix_ != nullptr && suffix_eligible[didx] &&
                    active_[decode_indices[didx]]->req->sampling.temperature <= 0.0f) {
                    std::array<int32_t, 4> extra_toks{};
                    std::array<float, 4> extra_confs{};
                    const int max_ext = std::min(slack, 4);
                    const std::size_t dst_offset =
                        static_cast<std::size_t>(decode_index * stride_tokens);
                    int ext_count = suffix_->extend_slot(
                        neural_slots[i].slot_id,
                        std::span<const int32_t>(proposals.tokens.data() + dst_offset,
                                                 static_cast<std::size_t>(draft_count)),
                        std::span<int32_t>(extra_toks.data(), static_cast<std::size_t>(max_ext)),
                        std::span<float>(extra_confs.data(), static_cast<std::size_t>(max_ext)));
                    if (ext_count > 0 && constraint != nullptr) {
                        std::array<int32_t, spec::k_suffix_max_tokens> combined{};
                        const int cap = static_cast<int>(combined.size());
                        if (draft_count >= cap) {
                            ext_count = 0;
                        } else {
                            ext_count = std::min(ext_count, cap - draft_count);
                            std::copy_n(proposals.tokens.data() + dst_offset, draft_count,
                                        combined.data());
                            std::copy_n(extra_toks.data(), ext_count,
                                        combined.data() + draft_count);
                            const int clipped = spec::clip_constrained_draft(
                                constraint,
                                std::span<const int32_t>(
                                    combined.data(),
                                    static_cast<std::size_t>(draft_count + ext_count)));
                            ext_count = std::max(0, clipped - draft_count);
                        }
                    }
                    if (ext_count > 0) {
                        std::copy_n(extra_toks.data(), ext_count,
                                    proposals.tokens.data() + dst_offset + draft_count);
                        std::copy_n(extra_confs.data(), ext_count,
                                    proposals.confidences.data() + dst_offset + draft_count);
                        proposals.counts[didx] = draft_count + ext_count;
                    }
                }
            }
        }
    }

    for (std::size_t i = 0; i < suffix_decode_indices.size(); ++i) {
        const int decode_index = suffix_decode_indices[i];
        const auto didx = static_cast<std::size_t>(decode_index);
        const int suffix_draft_count = suffix_counts[i];
        if (suffix_draft_count <= 0 || proposals.has_suffix[didx]) continue;
        const std::size_t src_offset = i * static_cast<std::size_t>(stride_tokens);
        const float* suffix_conf_ptr = suffix_confs.data() + src_offset;
        const bool adopt_suffix =
            !proposals.has_neural[didx] ||
            (expected_accept_sum(suffix_conf_ptr, suffix_draft_count) >
             expected_accept_sum(
                 proposals.confidences.data() +
                     static_cast<std::size_t>(decode_index * stride_tokens),
                 proposals.counts[didx]) +
                 0.5);
        if (adopt_suffix) {
            proposals.assign_slot(decode_index, suffix_tokens.data() + src_offset, suffix_conf_ptr,
                                  suffix_draft_count, false, true);
        }
    }
}

void Loop::Impl::launch_next_batch_draft(std::span<const std::size_t> surviving_active_indices,
                                         int max_neural_slots, int max_suffix_slots,
                                         int max_verify_rows, int drafter_max_tokens,
                                         int stride_tokens) {
    spec::BatchDrafter* const bd = batch_drafter();
    if (!cfg_.use_multi_slot_spec || bd == nullptr || drafter_max_tokens <= 0 ||
        max_neural_slots <= 0 || surviving_active_indices.empty()) {
        return;
    }
    const int surviving_decode_count = static_cast<int>(surviving_active_indices.size());
    if (surviving_decode_count >= 2 && spec_timing_.is_batch_spec_paused()) return;
    const bool has_offloaded = live_has_offloaded_experts();
    if (needs_plain_baseline_probe(surviving_decode_count, has_offloaded)) return;
    const int eff_verify_cap = spec::effective_verify_row_cap(
        surviving_decode_count, max_verify_rows, has_offloaded);
    if (eff_verify_cap <= surviving_decode_count) return;

    std::array<bool, nn::k_max_active_slots> suffix_strong_cover{};
    PendingBatchDraft next_pending{};
    next_pending.slot_stride_tokens = stride_tokens;
    if (suffix_ != nullptr && max_suffix_slots > 0) {
        const int suffix_max_tokens = std::max(drafter_max_tokens, stride_tokens);
        std::vector<spec::ProposeSlot> suffix_slots;
        std::vector<int> suffix_positions;
        suffix_slots.reserve(static_cast<std::size_t>(surviving_decode_count));
        suffix_positions.reserve(static_cast<std::size_t>(surviving_decode_count));
        for (int pos = 0; pos < surviving_decode_count; ++pos) {
            const ActiveReq& ar = *active_[surviving_active_indices[static_cast<std::size_t>(pos)]];
            if (ar.slot_id < 0 || ar.slot_id >= max_suffix_slots) continue;
            if (!slot_can_speculate(ar, surviving_decode_count)) continue;
            const int cap_tokens = max_slot_draft_tokens(
                ar, surviving_decode_count, eff_verify_cap, suffix_max_tokens);
            if (cap_tokens <= 0) continue;
            suffix_slots.push_back(make_propose_slot(ar, cap_tokens));
            suffix_positions.push_back(pos);
        }
        if (!suffix_slots.empty()) {
            next_pending.suffix_tokens.assign(
                suffix_slots.size() * static_cast<std::size_t>(stride_tokens), 0);
            next_pending.suffix_confs.assign(
                suffix_slots.size() * static_cast<std::size_t>(stride_tokens), 0.0f);
            std::vector<int32_t> suffix_counts(suffix_slots.size(), 0);
            suffix_->propose_slots(suffix_slots, next_pending.suffix_tokens,
                                   next_pending.suffix_confs, suffix_counts, stride_tokens);
            for (std::size_t i = 0; i < suffix_slots.size(); ++i) {
                const std::size_t src_offset = i * static_cast<std::size_t>(stride_tokens);
                int count = std::clamp(suffix_counts[i], 0, suffix_slots[i].max_draft_tokens);
                const ActiveReq& ar =
                    *active_[surviving_active_indices[static_cast<std::size_t>(suffix_positions[i])]];
                if (TokenConstraint* c = ar.req->sampling.constraint.get();
                    c != nullptr && count > 0) {
                    count = spec::clip_constrained_draft(
                        c, std::span<const int32_t>(next_pending.suffix_tokens.data() + src_offset,
                                                    static_cast<std::size_t>(count)));
                }
                const bool strong = is_strong_suffix_cover(
                    count, suffix_slots[i].max_draft_tokens, next_pending.suffix_confs.data() + src_offset);
                if (strong) suffix_strong_cover[static_cast<std::size_t>(suffix_positions[i])] = true;
                next_pending.suffix[i] = PendingSlotDraft{
                    .slot_id = ar.slot_id,
                    .request_id = ar.req->id,
                    .slot_generation = slot_generation(ar.slot_id),
                    .anchor_token = ar.all_tokens.empty() ? 0 : ar.all_tokens.back(),
                    .seq_tokens = ar.seq_tokens,
                    .suffix_count = count,
                    .suffix_strong = strong,
                };
            }
            next_pending.suffix_slot_count = static_cast<int>(suffix_slots.size());
        }
    }

    const int tree_nodes = batch_tree_nodes_for_slots(
        surviving_active_indices, max_neural_slots, eff_verify_cap, drafter_max_tokens, nullptr,
        suffix_strong_cover.data());
    std::vector<spec::ProposeSlot> next_slots;
    next_slots.reserve(static_cast<std::size_t>(surviving_decode_count));
    for (int pos = 0; pos < surviving_decode_count; ++pos) {
        if (suffix_strong_cover[static_cast<std::size_t>(pos)]) continue;
        const ActiveReq& ar = *active_[surviving_active_indices[static_cast<std::size_t>(pos)]];
        if (ar.slot_id < 0 || ar.slot_id >= max_neural_slots ||
            ar.neural_synced_pos != ar.seq_tokens) {
            continue;
        }
        if (!slot_can_speculate(ar, surviving_decode_count)) continue;
        const int cap_tokens =
            tree_nodes >= 4
                ? (tree_nodes - 1)
                : max_slot_draft_tokens(ar, surviving_decode_count, eff_verify_cap,
                                        drafter_max_tokens);
        if (cap_tokens <= 0) continue;
        spec::ProposeSlot ps = make_propose_slot(ar, cap_tokens);
        if (tree_nodes >= 4) ps.want_tree = true;
        next_slots.push_back(ps);
        const auto pidx = static_cast<std::size_t>(next_pending.slot_count++);
        next_pending.neural[pidx] = PendingSlotDraft{
            .slot_id = ar.slot_id,
            .request_id = ar.req->id,
            .slot_generation = slot_generation(ar.slot_id),
            .anchor_token = ar.all_tokens.empty() ? 0 : ar.all_tokens.back(),
            .seq_tokens = ar.seq_tokens,
        };
    }
    if (!next_slots.empty()) {
        const int neural_row_cap = (tree_nodes >= 4 || surviving_decode_count >= 5)
                                       ? std::min(eff_verify_cap, 32)
                                       : eff_verify_cap;
        next_pending.handle =
            bd->propose_slots_begin(next_slots, neural_row_cap, runtime_.stream());
    }
    if (next_pending.handle.pending || next_pending.suffix_slot_count > 0) {
        pending_batch_draft_ = std::move(next_pending);
    }
}

Loop::Impl::DecodeStepPlan Loop::Impl::prepare_decode_step() {
    DecodeStepPlan plan{};
    plan.dev_drafts.slot_src_idx.fill(-1);

    for (std::size_t i = active_.size(); i-- > 0;) {
        if (!active_[i]->is_prefilling && is_request_cancelled(*active_[i]->req)) {
            finish_active(i, FinishReason::cancelled, false);
        }
    }
    plan.decode_indices.reserve(active_.size());
    for (std::size_t i = 0; i < active_.size(); ++i) {
        if (!active_[i]->is_prefilling) plan.decode_indices.push_back(i);
    }
    if (plan.decode_indices.empty()) {
        discard_pending_batch_draft();
        batch_step_anchor_ = StepAnchor::none;
        return plan;
    }

    if (inject_forced_closes(plan.decode_indices) && plan.decode_indices.empty()) {
        discard_pending_batch_draft();
        batch_step_anchor_ = StepAnchor::none;
        return plan;
    }

    const bool has_offloaded = live_has_offloaded_experts();
    if (!spec_timing_.is_configured() ||
        spec_timing_.has_offloaded_experts() != has_offloaded) {
        spec_timing_.configure(cfg_.is_moe_model, has_offloaded);
    }

    const int active_decode_count = static_cast<int>(plan.decode_indices.size());
    plan.active_decode_count = active_decode_count;
    plan.bucket_slots = mem::pick_slot_bucket(active_decode_count, batch_spec_.max_slots);
    const int page_tokens = kv_pool_.config().page_tokens;
    spec::BatchDrafter* const bd = batch_drafter();
    plan.drafter_max_tokens = drafter_ ? drafter_->caps().max_tokens : 0;
    plan.max_verify_rows = mem::floor_verify_bucket_rows(
        std::min(batch_spec_.max_spec_verify_rows, nn::k_max_spec_verify_rows));
    const int eff_verify_cap =
        spec::effective_verify_row_cap(active_decode_count, plan.max_verify_rows, has_offloaded);
    plan.max_neural_slots =
        bd != nullptr ? std::min(batch_spec_.max_neural_spec_slots, bd->slot_caps().max_neural_slots)
                      : 0;
    plan.max_suffix_slots =
        suffix_ != nullptr
            ? std::min(batch_spec_.max_suffix_spec_slots, suffix_->max_suffix_slots())
            : 0;
    const bool can_greedy_burst =
        !runtime_.pruned_unembed_active() ||
        std::ranges::all_of(plan.decode_indices, [&](std::size_t idx) noexcept {
            const ActiveReq& ar = *active_[idx];
            const Sampling& samp = ar.req->sampling;
            const TokenConstraint* const c = samp.constraint.get();
            const bool has_constraint = c != nullptr && c->is_active();
            return (samp.temperature <= 0.0f || samp.top_k == 1) && !nn::wants_logprobs(samp) &&
                   !samp.has_penalties() && samp.logit_bias.empty() && !has_constraint;
        });
    const int suffix_max_tokens =
        (suffix_ != nullptr && plan.max_suffix_slots > 0 && eff_verify_cap > active_decode_count &&
         can_greedy_burst)
            ? std::max(plan.drafter_max_tokens,
                       std::min({suffix_->max_tokens(), spec::k_batch_suffix_burst_tokens,
                                 eff_verify_cap - active_decode_count}))
            : plan.drafter_max_tokens;
    const bool need_plain_probe =
        needs_plain_baseline_probe(active_decode_count, has_offloaded);
    const bool allow_spec =
        cfg_.use_multi_slot_spec && (plan.max_neural_slots > 0 || plan.max_suffix_slots > 0) &&
        (plan.drafter_max_tokens > 0 || suffix_max_tokens > 0) &&
        eff_verify_cap > active_decode_count && !need_plain_probe &&
        !(active_decode_count >= 2 && spec_timing_.is_batch_spec_paused());
    plan.stride_tokens = std::max(1, suffix_max_tokens);

    std::array<int, nn::k_max_active_slots> max_allowed_drafts{};
    std::array<bool, nn::k_max_active_slots> neural_eligible{};
    std::array<bool, nn::k_max_active_slots> suffix_eligible{};
    bool any_neural_eligible = false;
    bool any_suffix_eligible = false;
    bool wants_reanchor = false;
    for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
        const auto didx = static_cast<std::size_t>(decode_index);
        const ActiveReq& ar = *active_[plan.decode_indices[didx]];
        const int cap_limit = (ar.slot_id >= 0 && ar.slot_id < plan.max_suffix_slots)
                                  ? suffix_max_tokens
                                  : plan.drafter_max_tokens;
        const int cap_tokens =
            (allow_spec && slot_can_speculate(ar, active_decode_count))
                ? max_slot_draft_tokens(ar, active_decode_count, plan.max_verify_rows, cap_limit)
                : 0;
        max_allowed_drafts[didx] = cap_tokens;
        if (ar.slot_id >= 0 && ar.slot_id < plan.max_neural_slots) {
            if (cap_tokens > 0) {
                if (ar.neural_synced_pos == ar.seq_tokens) {
                    neural_eligible[didx] = true;
                    any_neural_eligible = true;
                } else {
                    wants_reanchor = true;
                }
            }
        }
        if (cap_tokens > 0 && ar.slot_id >= 0 && ar.slot_id < plan.max_suffix_slots) {
            suffix_eligible[didx] = true;
            any_suffix_eligible = true;
        }
    }

    BatchDraftProposals proposals{};
    proposals.stride_tokens = plan.stride_tokens;
    if (allow_spec) {
        proposals.tokens.assign(static_cast<std::size_t>(active_decode_count * plan.stride_tokens),
                                0);
        proposals.confidences.assign(
            static_cast<std::size_t>(active_decode_count * plan.stride_tokens), 0.0f);
    }

    const int bitmask_words = kernels::head::bitmask_words(runtime_.vocab_size());
    const int bitmask_stride_words = kernels::head::bitmask_stride_words(runtime_.vocab_size());
    plan.bitmask_stride_words = bitmask_stride_words;

    std::array<GrammarBitmaskView, nn::k_max_active_slots> acquired_bitmasks{};
    std::vector<std::tuple<std::size_t, int32_t, std::exception_ptr>> acquire_errors;
    for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
        const auto didx = static_cast<std::size_t>(decode_index);
        const std::size_t active_index = plan.decode_indices[didx];
        const ActiveReq& ar = *active_[active_index];
        TokenConstraint* const constraint = ar.req->sampling.constraint.get();
        if (constraint == nullptr) continue;
        if (constraint->is_active() && bitmask_words > 0) {
            try {
                acquired_bitmasks[didx] = ensure_grammar_worker().acquire(
                    ar.slot_id, ar.req->id, ar.seq_tokens, constraint, bitmask_words,
                    bitmask_stride_words);
            } catch (...) {
                acquire_errors.emplace_back(active_index, ar.slot_id, std::current_exception());
            }
        } else if (grammar_worker_ != nullptr) {
            grammar_worker_->cancel_slot(ar.slot_id);
        }
    }
    if (!acquire_errors.empty()) {
        std::sort(acquire_errors.begin(), acquire_errors.end(),
                  [](const auto& a, const auto& b) { return std::get<0>(a) > std::get<0>(b); });
        for (const auto& [active_index, slot_id, err_ptr] : acquire_errors) {
            invalidate_pending_batch_draft_slot(slot_id);
            if (active_index < active_.size()) fail_active(active_index, err_ptr);
        }
        batch_step_anchor_ = StepAnchor::none;
        return plan;
    }

    any_neural_eligible = false;
    any_suffix_eligible = false;
    for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
        const auto didx = static_cast<std::size_t>(decode_index);
        if (bitmask_allows_single_token(acquired_bitmasks[didx], bitmask_words,
                                        runtime_.vocab_size())) {
            max_allowed_drafts[didx] = 0;
            neural_eligible[didx] = false;
            suffix_eligible[didx] = false;
        }
        any_neural_eligible = any_neural_eligible || neural_eligible[didx];
        any_suffix_eligible = any_suffix_eligible || suffix_eligible[didx];
    }

    bool used_device_draft = false;
    bool used_batch_tree = false;
    const auto pending_neural = std::span<const PendingSlotDraft>(
        pending_batch_draft_.neural.data(),
        static_cast<std::size_t>(pending_batch_draft_.slot_count));
    const auto pending_suffix = std::span<const PendingSlotDraft>(
        pending_batch_draft_.suffix.data(),
        static_cast<std::size_t>(pending_batch_draft_.suffix_slot_count));

    if (allow_spec && batch_spec_.supports_batch_trees && bd != nullptr &&
        pending_batch_draft_.handle.pending && pending_batch_draft_.handle.has_slot_trees &&
        pending_batch_draft_.handle.slot_trees_dev != nullptr &&
        pending_batch_draft_.handle.tree_nodes >= 4 && pending_batch_draft_.slot_count > 0) {
        const int pending_tree_nodes = pending_batch_draft_.handle.tree_nodes;
        std::array<int8_t, nn::k_max_active_slots> matched_batch_idx{};
        matched_batch_idx.fill(-1);
        bool can_tree_reap =
            (active_decode_count >= 2 && active_decode_count <= kernels::k_max_batch_tree_slots &&
             active_decode_count * pending_tree_nodes <= eff_verify_cap);

        for (int decode_index = 0; can_tree_reap && decode_index < active_decode_count;
             ++decode_index) {
            const auto didx = static_cast<std::size_t>(decode_index);
            const ActiveReq& ar = *active_[plan.decode_indices[didx]];
            TokenConstraint* const constraint = ar.req->sampling.constraint.get();
            if (!neural_eligible[didx] || max_allowed_drafts[didx] < pending_tree_nodes - 1 ||
                nn::wants_logprobs(ar.req->sampling) || !ar.req->forced_owned.empty() ||
                ar.req->sampling.has_penalties() || !ar.req->sampling.logit_bias.empty() ||
                (constraint != nullptr &&
                 (constraint->is_active() || !constraint->pending_forced_tokens().empty() ||
                  constraint->may_activate_within(pending_tree_nodes - 1)))) {
                can_tree_reap = false;
                break;
            }
            if (const int si = match_pending_slot(pending_suffix, ar);
                si >= 0 && pending_suffix[static_cast<std::size_t>(si)].suffix_strong &&
                pending_suffix[static_cast<std::size_t>(si)].suffix_count > 0) {
                can_tree_reap = false;
                break;
            }
            const int pidx = match_pending_slot(pending_neural, ar);
            if (pidx < 0 || pidx >= spec::k_max_handle_slots) {
                can_tree_reap = false;
                break;
            }
            const int8_t bidx =
                pending_batch_draft_.handle.request_to_batch_idx[static_cast<std::size_t>(pidx)];
            if (bidx < 0) {
                can_tree_reap = false;
                break;
            }
            matched_batch_idx[didx] = bidx;
        }
        if (can_tree_reap) {
            const PendingBatchDraft pending = std::move(pending_batch_draft_);
            pending_batch_draft_ = {};
            bd->consume_pending_device_draft(pending.handle, runtime_.stream());
            plan.dev_drafts.slot_trees_dev =
                static_cast<const kernels::TreeSpec*>(pending.handle.slot_trees_dev);
            plan.dev_drafts.use_trees = true;
            for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
                plan.dev_drafts.slot_src_idx[static_cast<std::size_t>(decode_index)] =
                    matched_batch_idx[static_cast<std::size_t>(decode_index)];
            }
            used_device_draft = true;
            used_batch_tree = true;
            plan.batch_tree_nodes = pending_tree_nodes;
        }
    }

    if (!used_device_draft && allow_spec && batch_spec_.supports_device_drafts &&
        bd != nullptr && pending_batch_draft_.handle.pending &&
        !pending_batch_draft_.handle.has_slot_trees &&
        pending_batch_draft_.handle.draft_tokens_dev != nullptr &&
        pending_batch_draft_.handle.max_draft_tokens > 0 &&
        pending_batch_draft_.slot_count > 0 && pending_batch_draft_.slot_stride_tokens > 0) {
        std::array<int8_t, nn::k_max_active_slots> matched_batch_idx{};
        matched_batch_idx.fill(-1);
        std::array<int, nn::k_max_active_slots> matched_suffix_idx{};
        matched_suffix_idx.fill(-1);
        bool can_device_reap = true;
        int device_neural_count = 0;

        for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
            const auto didx = static_cast<std::size_t>(decode_index);
            const ActiveReq& ar = *active_[plan.decode_indices[didx]];
            TokenConstraint* const constraint = ar.req->sampling.constraint.get();
            if (constraint != nullptr &&
                (constraint->is_active() || !constraint->pending_forced_tokens().empty() ||
                 constraint->may_activate_within(pending_batch_draft_.handle.max_draft_tokens))) {
                can_device_reap = false;
                break;
            }
            if (const int sfx_idx = match_pending_slot(pending_suffix, ar); sfx_idx >= 0) {
                const auto su = static_cast<std::size_t>(sfx_idx);
                if (pending_suffix[su].suffix_strong && pending_suffix[su].suffix_count > 0) {
                    matched_suffix_idx[didx] = sfx_idx;
                    continue;
                }
                if (pending_suffix[su].suffix_count > 0 && neural_eligible[didx]) {
                    const std::size_t sfx_off =
                        su * static_cast<std::size_t>(pending_batch_draft_.slot_stride_tokens);
                    if (expected_accept_sum(pending_batch_draft_.suffix_confs.data() + sfx_off,
                                            pending_suffix[su].suffix_count) >= 2.0) {
                        can_device_reap = false;
                        break;
                    }
                }
            }
            if (!neural_eligible[didx]) continue;
            const int pidx = match_pending_slot(pending_neural, ar);
            if (pidx < 0 || pidx >= spec::k_max_handle_slots) {
                can_device_reap = false;
                break;
            }
            const int8_t bidx =
                pending_batch_draft_.handle.request_to_batch_idx[static_cast<std::size_t>(pidx)];
            if (bidx < 0) {
                can_device_reap = false;
                break;
            }
            matched_batch_idx[didx] = bidx;
            ++device_neural_count;
        }
        if (can_device_reap && device_neural_count > 0) {
            const PendingBatchDraft pending = std::move(pending_batch_draft_);
            pending_batch_draft_ = {};
            bd->consume_pending_device_draft(pending.handle, runtime_.stream());
            plan.dev_drafts.tokens_dev = pending.handle.draft_tokens_dev;
            plan.dev_drafts.stride_tokens = pending.handle.draft_stride_tokens;
            const std::array<int32_t, 16> zero_toks{};
            std::array<float, 16> slot_confs{};
            for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
                const auto didx = static_cast<std::size_t>(decode_index);
                if (matched_suffix_idx[didx] >= 0) {
                    const auto su = static_cast<std::size_t>(matched_suffix_idx[didx]);
                    const int draft_count = std::clamp(
                        pending.suffix[su].suffix_count, 0,
                        std::min({max_allowed_drafts[didx], pending.slot_stride_tokens,
                                  proposals.stride_tokens}));
                    const std::size_t src_offset =
                        su * static_cast<std::size_t>(pending.slot_stride_tokens);
                    proposals.assign_slot(decode_index, pending.suffix_tokens.data() + src_offset,
                                          pending.suffix_confs.data() + src_offset, draft_count,
                                          false, true);
                } else if (matched_batch_idx[didx] >= 0) {
                    const ActiveReq& ar = *active_[plan.decode_indices[didx]];
                    const int bidx = matched_batch_idx[didx];
                    const int handle_slot_drafts =
                        (pending.handle.has_slot_draft_counts && bidx < spec::k_max_handle_slots)
                            ? static_cast<int>(
                                  pending.handle.draft_counts[static_cast<std::size_t>(bidx)])
                            : pending.handle.max_draft_tokens;
                    const int draft_count = std::clamp(
                        std::min(handle_slot_drafts, plan.drafter_max_tokens), 0,
                        std::min({max_allowed_drafts[didx], proposals.stride_tokens, 16}));
                    slot_confs.fill(ar.slot_accept_rate());
                    proposals.assign_slot(decode_index, zero_toks.data(), slot_confs.data(),
                                          draft_count, true, false);
                    plan.dev_drafts.slot_src_idx[didx] = matched_batch_idx[didx];
                }
            }
            used_device_draft = true;
        }
    }

    if (!used_device_draft) {
        (void)reap_pending_batch_draft(plan.decode_indices, neural_eligible, max_allowed_drafts,
                                       allow_spec, proposals);
        if (allow_spec) {
            const int fresh_tree_nodes = batch_tree_nodes_for_slots(
                plan.decode_indices, plan.max_neural_slots, eff_verify_cap,
                plan.drafter_max_tokens, max_allowed_drafts.data(), nullptr);
            bool try_fresh_tree = (fresh_tree_nodes >= 4);
            for (int decode_index = 0; try_fresh_tree && decode_index < active_decode_count;
                 ++decode_index) {
                const auto didx = static_cast<std::size_t>(decode_index);
                if (proposals.has_suffix[didx] || proposals.has_neural[didx]) try_fresh_tree = false;
            }
            if (try_fresh_tree && bd != nullptr) {
                std::vector<spec::ProposeSlot> tree_slots;
                tree_slots.reserve(static_cast<std::size_t>(active_decode_count));
                for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
                    spec::ProposeSlot ps = make_propose_slot(
                        *active_[plan.decode_indices[static_cast<std::size_t>(decode_index)]],
                        fresh_tree_nodes - 1);
                    ps.want_tree = true;
                    tree_slots.push_back(ps);
                }
                const spec::BatchProposeHandle th = bd->propose_slots_begin(
                    tree_slots, std::min(eff_verify_cap, 32), runtime_.stream());
                if (th.pending && th.has_slot_trees && th.slot_trees_dev != nullptr &&
                    th.tree_nodes >= 4) {
                    bool all_mapped = true;
                    for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
                        const auto didx = static_cast<std::size_t>(decode_index);
                        if (didx >= spec::k_max_handle_slots || th.request_to_batch_idx[didx] < 0) {
                            all_mapped = false;
                            break;
                        }
                    }
                    bd->consume_pending_device_draft(th, runtime_.stream());
                    if (all_mapped) {
                        plan.dev_drafts.slot_trees_dev =
                            static_cast<const kernels::TreeSpec*>(th.slot_trees_dev);
                        plan.dev_drafts.use_trees = true;
                        for (int decode_index = 0; decode_index < active_decode_count;
                             ++decode_index) {
                            const auto didx = static_cast<std::size_t>(decode_index);
                            plan.dev_drafts.slot_src_idx[didx] = th.request_to_batch_idx[didx];
                        }
                        used_batch_tree = true;
                        plan.batch_tree_nodes = th.tree_nodes;
                    }
                } else if (th.pending) {
                    bd->consume_pending_device_draft(th, runtime_.stream());
                }
            }
            if (!used_batch_tree) {
                for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
                    const auto didx = static_cast<std::size_t>(decode_index);
                    if (proposals.counts[didx] <= 0) continue;
                    TokenConstraint* const c =
                        active_[plan.decode_indices[didx]]->req->sampling.constraint.get();
                    if (c == nullptr) continue;
                    const std::size_t off =
                        static_cast<std::size_t>(decode_index * plan.stride_tokens);
                    const int clipped = spec::clip_constrained_draft(
                        c, std::span<const int32_t>(proposals.tokens.data() + off,
                                                    static_cast<std::size_t>(proposals.counts[didx])));
                    proposals.counts[didx] = clipped;
                    if (clipped == 0) {
                        proposals.has_neural[didx] = false;
                        proposals.has_suffix[didx] = false;
                    }
                }
                collect_batch_proposals(plan.decode_indices, neural_eligible, suffix_eligible,
                                        max_allowed_drafts, any_neural_eligible,
                                        any_suffix_eligible, eff_verify_cap, proposals);
            }
        }
    }

    spec::BatchWindowPlan window_plan{};
    std::array<int32_t, nn::k_max_active_slots> chosen_draft_counts{};
    if (used_batch_tree) {
        window_plan.use_spec = true;
        window_plan.total_rows = active_decode_count * plan.batch_tree_nodes;
        window_plan.verify_bucket_rows = mem::pick_verify_bucket_rows(std::max(
            window_plan.total_rows, plan.bucket_slots * spec::Timing::k_min_batch_tree_nodes));
        for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
            const auto didx = static_cast<std::size_t>(decode_index);
            chosen_draft_counts[didx] = plan.batch_tree_nodes - 1;
            window_plan.chosen_drafts[didx] = plan.batch_tree_nodes - 1;
        }
    } else {
        if (active_decode_count >= 2 && allow_spec) {
            if (!batch_spec_.supports_batch_trees) {
                perf::state().record_batch_tree(false, "unsupported", false);
            } else if (drafter_ == nullptr || !drafter_->caps().supports_tree) {
                perf::state().record_batch_tree(false, "no_tree_drafter", false);
            } else if (active_decode_count > kernels::k_max_batch_tree_slots) {
                perf::state().record_batch_tree(false, "slot_cap", false);
            }
        }
        std::array<spec::SlotDraftCandidate, nn::k_max_active_slots> candidates{};
        for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
            const auto didx = static_cast<std::size_t>(decode_index);
            const ActiveReq& ar = *active_[plan.decode_indices[didx]];
            const int draft_count = proposals.counts[didx];
            const std::size_t conf_off =
                static_cast<std::size_t>(decode_index * plan.stride_tokens);
            const float* conf_ptr =
                (allow_spec && draft_count > 0 && !proposals.confidences.empty() &&
                 conf_off + static_cast<std::size_t>(draft_count) <= proposals.confidences.size())
                    ? (proposals.confidences.data() + conf_off)
                    : nullptr;
            candidates[didx] = spec::SlotDraftCandidate{
                .slot_id = ar.slot_id,
                .max_allowed_drafts = max_allowed_drafts[didx],
                .proposed_count = draft_count,
                .has_neural = proposals.has_neural[didx],
                .has_suffix = proposals.has_suffix[didx],
                .step_probs = (draft_count > 0) ? conf_ptr : nullptr,
            };
        }
        const auto cand_span = std::span<const spec::SlotDraftCandidate>(
            candidates.data(), static_cast<std::size_t>(active_decode_count));
        spec::DraftBudget temp_batch_budget{};
        spec::DraftBudget* active_budget = &temp_batch_budget;
        if (active_decode_count == 1) {
            const ActiveReq& ar = *active_[plan.decode_indices[0]];
            active_budget = &slot_budget(ar.slot_id, ar.req->id);
        }
        active_budget->timing = &spec_timing_;
        active_budget->stops =
            spec::make_stop_config(cfg_.spec_mode, plan.max_verify_rows, default_min_prob());
        active_budget->spill_miss_rate = spill_miss_rate_;
        window_plan =
            allow_spec ? spec::pick_batch_window(*active_budget, cand_span, plan.max_verify_rows,
                                                 batch_spec_.max_slots)
                       : spec::BatchWindowPlan{.total_rows = active_decode_count};
        if (window_plan.use_spec) {
            plan.draft_tokens_flat.reserve(static_cast<std::size_t>(
                std::max(0, window_plan.total_rows - active_decode_count)));
            for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
                const auto didx = static_cast<std::size_t>(decode_index);
                const int draft_count =
                    std::clamp(window_plan.chosen_drafts[didx], 0, proposals.counts[didx]);
                chosen_draft_counts[didx] = draft_count;
                if (draft_count > 0) {
                    const int32_t* slot_tokens =
                        proposals.tokens.data() +
                        static_cast<std::size_t>(decode_index * plan.stride_tokens);
                    plan.draft_tokens_flat.insert(plan.draft_tokens_flat.end(), slot_tokens,
                                                  slot_tokens + draft_count);
                }
            }
        }
    }

    for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
        const auto didx = static_cast<std::size_t>(decode_index);
        ActiveReq& ar = *active_[plan.decode_indices[didx]];
        const int start_pos = std::max(0, ar.seq_tokens - 1);
        if (!ensure_sealkv_private_page(ar, start_pos + 1 + chosen_draft_counts[didx])) {
            if (active_.size() == 1) finish_active(0, FinishReason::ctx_limit, true);
            else preempt_one_victim();
            batch_step_anchor_ = StepAnchor::none;
            return plan;
        }
    }

    std::vector<KvStepReserveRequest> reserve_reqs;
    reserve_reqs.reserve(static_cast<std::size_t>(active_decode_count));
    auto build_reserve_reqs = [&] {
        reserve_reqs.clear();
        for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
            const auto didx = static_cast<std::size_t>(decode_index);
            const ActiveReq& ar = *active_[plan.decode_indices[didx]];
            const int cur_pages = static_cast<int>(kv_pool_.slot_pages(ar.slot_id).size());
            const int start_pos = std::max(0, ar.seq_tokens - 1);
            const int needed = math::ceil_div(start_pos + 1 + chosen_draft_counts[didx], page_tokens);
            reserve_reqs.push_back(KvStepReserveRequest{ar.slot_id, std::max(0, needed - cur_pages)});
        }
    };
    build_reserve_reqs();
    std::vector<KvStepAllocation> allocs;
    if (!ensure_pages_for_step(reserve_reqs, allocs)) {
        bool recovered = false;
        if (window_plan.use_spec) {
            window_plan.use_spec = false;
            plan.batch_tree_nodes = 0;
            plan.draft_tokens_flat.clear();
            chosen_draft_counts.fill(0);
            build_reserve_reqs();
            allocs.clear();
            recovered = ensure_pages_for_step(reserve_reqs, allocs);
            if (recovered) {
                perf::state().note("spec_kv_page_fallback",
                                   "dropped to 1-token decode under KV page pressure");
            }
        }
        if (!recovered) {
            if (active_.size() == 1) finish_active(0, FinishReason::ctx_limit, true);
            else preempt_one_victim();
            batch_step_anchor_ = StepAnchor::none;
            return plan;
        }
    }

    std::array<int, nn::k_max_active_slots> new_pages_per_slot{};
    std::array<int32_t, nn::k_max_active_slots> single_new_page_id{};
    std::array<int32_t, nn::k_max_active_slots> single_new_logical_page{};
    single_new_page_id.fill(-1);
    single_new_logical_page.fill(-1);
    for (const KvStepAllocation& alloc : allocs) {
        for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
            const auto didx = static_cast<std::size_t>(decode_index);
            if (active_[plan.decode_indices[didx]]->slot_id == alloc.slot_id) {
                ++new_pages_per_slot[didx];
                single_new_page_id[didx] = alloc.page_id;
                single_new_logical_page[didx] = alloc.logical_page_idx;
                break;
            }
        }
    }

    int row_cursor = 0;
    for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
        const auto didx = static_cast<std::size_t>(decode_index);
        ActiveReq& ar = *active_[plan.decode_indices[didx]];
        if (new_pages_per_slot[didx] >= 2) {
            sync_slot_pages(ar.slot_id);
            single_new_page_id[didx] = -1;
            single_new_logical_page[didx] = -1;
        }
        const int draft_tokens = chosen_draft_counts[didx];
        plan.slot_inputs[didx] = nn::SlotInput{
            .slot_id = ar.slot_id,
            .token_id = ar.all_tokens.empty() ? 0 : ar.all_tokens.back(),
            .seq_tokens = std::max(0, ar.seq_tokens - 1),
            .new_page_id = single_new_page_id[didx],
            .new_logical_page = single_new_logical_page[didx],
            .draft_tokens = draft_tokens,
            .offset_rows = row_cursor,
        };
        row_cursor += 1 + draft_tokens;

        nn::SlotSampling sampling_cfg = build_slot_sampling(ar, window_plan.use_spec);
        const GrammarBitmaskView& mask_view = acquired_bitmasks[didx];
        if (sampling_cfg.has_bitmask && mask_view.has_mask && mask_view.words != nullptr &&
            bitmask_words > 0) {
            if (active_decode_count == 1 && mask_view.stride_words == bitmask_stride_words) {
                plan.bitmasks_host_ptr = mask_view.words;
                plan.any_bitmask = true;
            } else {
                if (!plan.any_bitmask) {
                    const std::size_t req_words =
                        static_cast<std::size_t>(active_decode_count) *
                        static_cast<std::size_t>(bitmask_stride_words);
                    if (packed_grammar_bitmasks_.size() < req_words) {
                        packed_grammar_bitmasks_.resize(req_words, 0xFFFFFFFFu);
                    }
                    std::fill_n(packed_grammar_bitmasks_.data(), req_words, 0xFFFFFFFFu);
                    plan.bitmasks_host_ptr = packed_grammar_bitmasks_.data();
                    plan.any_bitmask = true;
                }
                std::copy_n(mask_view.words, bitmask_words,
                            packed_grammar_bitmasks_.data() +
                                didx * static_cast<std::size_t>(bitmask_stride_words));
            }
        } else {
            sampling_cfg.has_bitmask = false;
        }
        plan.slot_sampling[didx] = sampling_cfg;
    }

    plan.row_cursor = row_cursor;
    plan.use_spec = window_plan.use_spec;
    if (plan.use_spec && active_decode_count == 1) {
        if (used_batch_tree) {
            plan.slot0_round_kind = spec::RoundKind::neural_tree;
        } else if (proposals.has_suffix[0] && !proposals.has_neural[0]) {
            plan.slot0_round_kind = chosen_draft_counts[0] >= spec::k_min_wide_draft_tokens
                                        ? spec::RoundKind::suffix_wide
                                        : spec::RoundKind::suffix_short;
        } else {
            plan.slot0_round_kind = spec::RoundKind::neural_linear;
        }
    }
    plan.verify_bucket_rows =
        plan.use_spec
            ? std::min(mem::pick_verify_bucket_rows(std::max(row_cursor, plan.bucket_slots)),
                       plan.max_verify_rows)
            : 0;
    plan.record_taps = drafter_ != nullptr && drafter_->caps().has_taps &&
                       (any_neural_eligible || wants_reanchor);
    plan.ready = true;
    return plan;
}

void Loop::Impl::step_decode(const DecodeStepPlan& plan) {
    const auto step_t0 = now();
    const nn::BatchOut batch_result = runtime_.step_batch(nn::BatchRequest{
        .bucket_slots = plan.bucket_slots,
        .verify_bucket_rows = plan.verify_bucket_rows,
        .active_slots = plan.active_decode_count,
        .total_rows = plan.row_cursor,
        .slots = std::span<const nn::SlotInput>(plan.slot_inputs.data(),
                                                static_cast<std::size_t>(plan.bucket_slots)),
        .sampling = std::span<const nn::SlotSampling>(plan.slot_sampling.data(),
                                                      static_cast<std::size_t>(plan.bucket_slots)),
        .draft_token_ids = plan.draft_tokens_flat,
        .dev_drafts = plan.dev_drafts,
        .bitmasks_host = plan.any_bitmask ? plan.bitmasks_host_ptr : nullptr,
        .bitmask_stride_words = plan.any_bitmask ? plan.bitmask_stride_words : 0,
        .record_taps = plan.record_taps,
        .allow_graph = true,
    });
    const auto step_t1 = now();
    const bool has_prev = batch_step_anchor_ != StepAnchor::none;
    const bool clean_plain_timing =
        batch_step_anchor_ == StepAnchor::clean_plain && !plan.record_taps;
    double gate_step_ms = 0.0;
    if (!batch_result.was_graph_capture) {
        const double exec_ms = std::chrono::duration<double, std::milli>(step_t1 - step_t0).count();
        const int verify_rows =
            plan.verify_bucket_rows > 0 ? plan.verify_bucket_rows : plan.bucket_slots;
        const bool is_tree = plan.batch_tree_nodes >= spec::Timing::k_min_batch_tree_nodes;
        double round_ms = exec_ms;
        if (has_prev) {
            const double full_ms =
                std::chrono::duration<double, std::milli>(step_t1 - batch_prev_step_end_).count();
            if (full_ms >= exec_ms && full_ms <= exec_ms + 20.0) round_ms = full_ms;
        } else if (plan.use_spec && plan.verify_bucket_rows > 0 && exec_ms >= 0.5) {
            const float est_draft_ms = spec_timing_.draft_pass_cost_ms();
            if (std::isfinite(est_draft_ms) && est_draft_ms > 0.0f) {
                round_ms = exec_ms + static_cast<double>(est_draft_ms);
            }
        }
        if (round_ms >= spec::k_min_gate_timing_ms) {
            gate_step_ms = round_ms;
            if (plan.active_decode_count != 1 && (plan.use_spec || clean_plain_timing)) {
                spec_timing_.observe_latency(plan.active_decode_count, verify_rows, is_tree,
                                             static_cast<float>(round_ms),
                                             batch_result.was_graph_capture, spill_miss_rate_);
            }
        }
    }
    batch_prev_step_end_ = step_t1;

    commit_decode_delta(plan, batch_result, gate_step_ms, clean_plain_timing);
}

void Loop::Impl::commit_decode_delta(const DecodeStepPlan& plan, const nn::BatchOut& batch_result,
                                     double step_round_ms, bool clean_plain_timing) {
    struct PendingSlotEmit {
        std::size_t active_index = 0;
        int32_t slot_id = -1;
        std::vector<int32_t> tokens;
        std::vector<TokenLogprob> logprobs;
        FinishReason reason = FinishReason::length;
        bool keep_going = true;
        bool grammar_rejected = false;
        bool inject_forced_close = false;
        std::exception_ptr error;
    };

    const int page_tokens = kv_pool_.config().page_tokens;
    const int bitmask_words = kernels::head::bitmask_words(runtime_.vocab_size());
    const int bitmask_stride_words = kernels::head::bitmask_stride_words(runtime_.vocab_size());
    const int active_decode_count = plan.active_decode_count;
    std::vector<PendingSlotEmit> emits(static_cast<std::size_t>(active_decode_count));
    std::vector<spec::ObserveSlot> observed_slots;
    std::vector<std::size_t> surviving_active_indices;
    observed_slots.reserve(static_cast<std::size_t>(active_decode_count));
    surviving_active_indices.reserve(static_cast<std::size_t>(active_decode_count));
    int tree_accept_sum = 0;
    int tree_accept_slots = 0;
    int total_committed_tokens = 0;
    int solo_accepted_drafts = 0;

    std::vector<int32_t> sampled_tokens_override;
    std::vector<int32_t> slot_accepted_snapshot;
    std::vector<nn::SlotError> slot_errors_snapshot;
    std::vector<kernels::SlotTreeCommit> slot_tree_commits_snapshot;
    std::vector<TokenLogprob> logprobs_snapshot;
    std::span<const int32_t> sampled_tokens_view = batch_result.sampled_tokens;
    std::span<const int32_t> slot_accepted_view = batch_result.slot_accepted_tokens;
    std::span<const nn::SlotError> slot_errors_view = batch_result.slot_errors;
    std::span<const kernels::SlotTreeCommit> slot_tree_commits_view =
        batch_result.slot_tree_commits;
    std::span<const TokenLogprob> logprobs_view = batch_result.logprobs;
    auto snapshot_batch_views = [&]() {
        if (!sampled_tokens_override.empty()) return;
        sampled_tokens_override.assign(sampled_tokens_view.begin(), sampled_tokens_view.end());
        slot_accepted_snapshot.assign(slot_accepted_view.begin(), slot_accepted_view.end());
        slot_errors_snapshot.assign(slot_errors_view.begin(), slot_errors_view.end());
        slot_tree_commits_snapshot.assign(slot_tree_commits_view.begin(),
                                          slot_tree_commits_view.end());
        logprobs_snapshot.assign(logprobs_view.begin(), logprobs_view.end());
        sampled_tokens_view = sampled_tokens_override;
        slot_accepted_view = slot_accepted_snapshot;
        slot_errors_view = slot_errors_snapshot;
        slot_tree_commits_view = slot_tree_commits_snapshot;
        logprobs_view = logprobs_snapshot;
    };
    std::vector<uint32_t> bonus_bitmask_words;
    int step_draft_k_max = 0;
    int step_spec_rounds_sum = 0;
    int step_spec_accepted_sum = 0;

    for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
        const auto didx = static_cast<std::size_t>(decode_index);
        const std::size_t active_index = plan.decode_indices[didx];
        ActiveReq& ar = *active_[active_index];
        PendingSlotEmit& emit = emits[didx];
        emit.active_index = active_index;
        emit.slot_id = ar.slot_id;

        const nn::SlotError slot_error =
            didx < slot_errors_view.size() ? slot_errors_view[didx] : nn::SlotError::none;
        if (slot_error == nn::SlotError::invalid_logits) {
            emit.keep_going = false;
            emit.error = std::make_exception_ptr(std::runtime_error("invalid_logits"));
            emit.reason = FinishReason::stop;
            continue;
        }
        const int row_offset = plan.slot_inputs[didx].offset_rows;
        const int raw_accepted = didx < slot_accepted_view.size() ? slot_accepted_view[didx] : 1;
        const int accepted_tokens =
            std::clamp(raw_accepted, 0, 1 + plan.slot_inputs[didx].draft_tokens);
        const int start_pos = ar.seq_tokens;

        std::span<const int32_t> token_slice{};
        if (accepted_tokens > 0 &&
            static_cast<std::size_t>(row_offset + accepted_tokens) <= sampled_tokens_view.size()) {
            token_slice = sampled_tokens_view.subspan(static_cast<std::size_t>(row_offset),
                                                      static_cast<std::size_t>(accepted_tokens));
        }
        std::span<const TokenLogprob> logprob_slice{};
        if (nn::wants_logprobs(ar.req->sampling) && didx < logprobs_view.size()) {
            logprob_slice = logprobs_view.subspan(didx, 1);
        }

        try {
            emit.keep_going = commit_tokens_state_only(ar, token_slice, logprob_slice, emit.tokens,
                                                       emit.logprobs, emit.reason);
        } catch (...) {
            emit.keep_going = false;
            emit.error = std::current_exception();
            emit.reason = FinishReason::stop;
            continue;
        }
        int committed_tokens = ar.seq_tokens - start_pos;
        if (emit.keep_going && committed_tokens > 0 &&
            committed_tokens + 1 == static_cast<int>(token_slice.size()) &&
            batch_result.logits_dev != nullptr && batch_result.logits_row_stride_elems > 0 &&
            ar.req->sampling.constraint != nullptr && ar.req->sampling.constraint->is_active() &&
            bitmask_words > 0) {
            snapshot_batch_views();
            TokenConstraint* const constraint = ar.req->sampling.constraint.get();
            bonus_bitmask_words.assign(static_cast<std::size_t>(bitmask_stride_words), 0xFFFFFFFFu);
            const bool masked = constraint->fill_bitmask(bonus_bitmask_words.data(), bitmask_words);
            nn::SlotSampling bonus_sampling = build_slot_sampling(ar, false);
            bonus_sampling.rng_counter += static_cast<uint64_t>(committed_tokens);
            bonus_sampling.has_bitmask = masked;
            bonus_sampling.has_modifiers = false;
            const nn::SlotSample resampled = runtime_.sample_logits(models::SampleRequest{
                .slot_id = ar.slot_id,
                .logits_dev = batch_result.logits_dev,
                .logits_stride_elems = batch_result.logits_row_stride_elems,
                .row_idx = row_offset + committed_tokens,
                .sampling = bonus_sampling,
                .bitmask_host = masked ? bonus_bitmask_words.data() : nullptr,
                .bitmask_stride_words = masked ? bitmask_stride_words : 0,
            });
            if (resampled.error == nn::SlotError::none && resampled.token_id >= 0) {
                const std::array<int32_t, 1> bonus_arr{resampled.token_id};
                std::vector<int32_t> bonus_out;
                std::vector<TokenLogprob> bonus_lp_out;
                try {
                    emit.keep_going = commit_tokens_state_only(ar, bonus_arr, {}, bonus_out,
                                                               bonus_lp_out, emit.reason);
                    if (!bonus_out.empty()) {
                        emit.tokens.push_back(bonus_out[0]);
                        committed_tokens = ar.seq_tokens - start_pos;
                        sampled_tokens_override[static_cast<std::size_t>(
                            row_offset + committed_tokens - 1)] = bonus_out[0];
                        if (ar.req->sampling.has_penalties()) {
                            const std::vector<int32_t> pen_hist = resume_penalties(
                                ar.req->prompt_ids, ar.req->committed_gen,
                                ar.req->sampling.repeat_last_n);
                            runtime_.set_slot_modifiers(ar.slot_id, ar.req->sampling, pen_hist);
                        }
                    }
                } catch (...) {
                    emit.keep_going = false;
                    emit.error = std::current_exception();
                    emit.reason = FinishReason::stop;
                    continue;
                }
            }
        }
        emit.grammar_rejected =
            emit.keep_going && (committed_tokens < static_cast<int>(token_slice.size()));
        if (plan.use_spec && plan.slot_inputs[didx].draft_tokens > 0) {
            ++ar.req->stats.spec_rounds;
            ar.req->stats.spec_draft_tokens += plan.slot_inputs[didx].draft_tokens;
            step_draft_k_max = std::max(step_draft_k_max, plan.slot_inputs[didx].draft_tokens);
            const int eff_accepted = emit.grammar_rejected ? committed_tokens : accepted_tokens;
            const int accepted_drafts = std::max(0, eff_accepted - 1);
            if (didx == 0) solo_accepted_drafts = accepted_drafts;
            ar.req->stats.spec_accepted_tokens += accepted_drafts;
            if (plan.batch_tree_nodes >= spec::Timing::k_min_batch_tree_nodes) {
                tree_accept_sum += accepted_drafts;
                ++tree_accept_slots;
            }
            const int proposed = plan.slot_inputs[didx].draft_tokens;
            constexpr float k_slot_accept_decay = 0.85f;
            ar.slot_accept_ok =
                k_slot_accept_decay * ar.slot_accept_ok + static_cast<float>(accepted_drafts);
            ar.slot_accept_trials = k_slot_accept_decay * ar.slot_accept_trials +
                                    static_cast<float>(std::min(proposed, accepted_drafts + 1));
        } else if (has_spec_source() && !emit.grammar_rejected && committed_tokens > 0) {
            ++ar.req->stats.spec_plain_rounds;
        }
        if (ar.req->stats.spec_rounds > 0) {
            step_spec_rounds_sum += ar.req->stats.spec_rounds;
            step_spec_accepted_sum += ar.req->stats.spec_accepted_tokens;
        }
        total_committed_tokens += committed_tokens;
        ar.req->rng_counter += static_cast<uint64_t>(committed_tokens);
        ar.kv_synced_tokens = (!emit.grammar_rejected && committed_tokens == accepted_tokens)
                                  ? std::max(0, ar.seq_tokens - 1)
                                  : -1;

        const int after_pages = static_cast<int>(kv_pool_.slot_pages(ar.slot_id).size());
        const int keep_pages = math::ceil_div(std::max(1, ar.seq_tokens), page_tokens);
        if (keep_pages < after_pages) {
            kv_state_.trim_tail_pages(ar.slot_id, keep_pages);
            sync_slot_pages_trimmed(ar.slot_id, after_pages);
        }
        if (emit.grammar_rejected) {
            ar.neural_synced_pos = -1;
            continue;
        }
        if (has_spec_source() && committed_tokens > 0 &&
            (emit.keep_going || committed_tokens == accepted_tokens)) {
            spec::ObserveSlot obs{ar.slot_id, start_pos, row_offset, committed_tokens};
            if (didx < slot_tree_commits_view.size() && slot_tree_commits_view[didx].count > 0) {
                obs.has_tree_path = true;
                for (int j = 0; j < kernels::k_max_tree_nodes; ++j) {
                    obs.tree_path[j] = slot_tree_commits_view[didx].path[j];
                }
            }
            observed_slots.push_back(obs);
            if (suffix_ != nullptr) ar.suffix_synced_pos = ar.seq_tokens;
            if (plan.record_taps) ar.neural_synced_pos = ar.seq_tokens;
        }
        if (emit.keep_going) {
            seal_and_sync(ar);
            TokenConstraint* const c = ar.req->sampling.constraint.get();
            if (!nn::wants_logprobs(ar.req->sampling) && ar.req->forced_owned.empty() &&
                c != nullptr && !c->pending_forced_tokens().empty()) {
                emit.inject_forced_close = true;
            } else {
                surviving_active_indices.push_back(active_index);
            }
        }
    }

    const bool any_stochastic = any_stochastic_slot(plan.decode_indices);
    if (plan.batch_tree_nodes >= spec::Timing::k_min_batch_tree_nodes &&
        tree_accept_slots > 0) {
        spec_timing_.observe_batch_tree_accept(
            plan.batch_tree_nodes,
            static_cast<float>(tree_accept_sum) / static_cast<float>(tree_accept_slots),
            any_stochastic);
    }
    live_spec_draft_k_ = step_draft_k_max;
    live_spec_tokens_per_round_ =
        step_spec_rounds_sum > 0
            ? static_cast<double>(step_spec_accepted_sum + step_spec_rounds_sum) /
                  static_cast<double>(step_spec_rounds_sum)
            : 0.0;
    if (total_committed_tokens > 0 && step_round_ms > 0.0) {
        const auto t_now = now();
        const int64_t now_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(t_now.time_since_epoch()).count();
        publish_live_decode(now_ns, total_committed_tokens, step_round_ms / 1000.0);
    } else if (total_committed_tokens > 0) {
        publish_stats_snapshot();
    }
    if (live_has_offloaded_experts()) {
        update_spill_miss_rate(runtime_.spill_stats().miss_frac_ema);
    }
    if (active_decode_count == 1 && !emits[0].error) {
        const ActiveReq& ar = *active_[plan.decode_indices[0]];
        const int proposed = plan.use_spec ? plan.slot_inputs[0].draft_tokens : 0;
        const int verify_rows =
            plan.verify_bucket_rows > 0 ? plan.verify_bucket_rows : plan.bucket_slots;
        const spec::RoundKind round_kind =
            proposed > 0 ? plan.slot0_round_kind : spec::RoundKind::plain;
        spec::DraftBudget& b = slot_budget(ar.slot_id, ar.req->id);
        b.timing = &spec_timing_;
        b.spill_miss_rate = spill_miss_rate_;
        const float solo_obs_ms =
            (proposed > 0 || clean_plain_timing) ? static_cast<float>(step_round_ms) : 0.0f;
        spec::observe_round(
            b, spec::RoundObs{
                   .slots = 1,
                   .verify_rows = verify_rows,
                   .draft_tokens = proposed,
                   .accepted_tokens = solo_accepted_drafts,
                   .round_ms = solo_obs_ms,
                   .verify_ms = solo_obs_ms,
                   .draft_ms = 0.0f,
                   .spill_miss_rate = spill_miss_rate_,
                   .kind = round_kind,
                   .stochastic = any_stochastic,
                   .was_graph_capture = batch_result.was_graph_capture,
               });
    } else if (active_decode_count >= 2 && step_round_ms > 0.0) {
        spec_timing_.observe_batch_round(active_decode_count, total_committed_tokens, plan.use_spec,
                                         static_cast<float>(step_round_ms));
    }
    const bool did_neural_observe =
        !observed_slots.empty() && plan.record_taps &&
        batch_result.verified_taps_bf16_dev != nullptr;
    if (did_neural_observe) {
        if (spec::BatchDrafter* bd = batch_drafter(); bd != nullptr) {
            bd->observe_slots(observed_slots, sampled_tokens_view,
                              batch_result.verified_taps_bf16_dev,
                              batch_result.tap_row_stride_elems, runtime_.stream());
        }
    }
    if (!observed_slots.empty() && suffix_ != nullptr) {
        suffix_->observe_slots(observed_slots, sampled_tokens_view);
    }

    launch_next_batch_draft(surviving_active_indices, plan.max_neural_slots, plan.max_suffix_slots,
                            plan.max_verify_rows, plan.drafter_max_tokens, plan.stride_tokens);
    batch_step_anchor_ =
        (plan.use_spec || did_neural_observe || pending_batch_draft_.handle.pending)
            ? StepAnchor::dirty
            : StepAnchor::clean_plain;

    if (bitmask_words > 0) {
        for (std::size_t active_index : surviving_active_indices) {
            ActiveReq& ar = *active_[active_index];
            if (ar.req->sampling.constraint != nullptr && ar.req->sampling.constraint->is_active()) {
                ensure_grammar_worker().prefetch(ar.slot_id, ar.req->id, ar.seq_tokens,
                                                 ar.req->sampling.constraint, bitmask_words,
                                                 bitmask_stride_words);
            }
        }
    }

    std::vector<std::tuple<std::size_t, std::exception_ptr, FinishReason>> removals;
    std::vector<std::size_t> forced_close_targets;
    std::vector<ActiveReq*> resync_targets;
    for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
        PendingSlotEmit& emit = emits[static_cast<std::size_t>(decode_index)];
        ActiveReq& ar = *active_[emit.active_index];
        if (!emit.error && !emit.tokens.empty()) {
            try {
                if (!emit.logprobs.empty() && ar.req->stream != nullptr) {
                    ar.req->stream->on_token_logprobs(emit.logprobs);
                }
                const bool stopped =
                    ar.req->stream != nullptr && !ar.req->stream->on_tokens(emit.tokens);
                if ((stopped && emit.keep_going) ||
                    is_abort(effective_cancel_token(*ar.req).cancel_reason())) {
                    emit.reason = FinishReason::cancelled;
                    emit.keep_going = false;
                }
            } catch (...) {
                emit.error = std::current_exception();
                emit.reason = FinishReason::stop;
                emit.keep_going = false;
            }
        }
        if (!emit.keep_going) {
            invalidate_pending_batch_draft_slot(emit.slot_id);
            removals.emplace_back(emit.active_index, emit.error, emit.reason);
        } else if (emit.inject_forced_close) {
            forced_close_targets.push_back(emit.active_index);
        } else if (emit.grammar_rejected) {
            resync_targets.push_back(&ar);
        }
    }

    std::vector<ActiveReq*> forced_close_ptrs;
    forced_close_ptrs.reserve(forced_close_targets.size());
    for (std::size_t idx : forced_close_targets) forced_close_ptrs.push_back(active_[idx].get());

    std::sort(removals.begin(), removals.end(),
              [](const auto& a, const auto& b) { return std::get<0>(a) > std::get<0>(b); });
    for (const auto& [active_index, err_ptr, reason] : removals) {
        if (active_index >= active_.size()) continue;
        if (err_ptr) fail_active(active_index, err_ptr);
        else finish_active(active_index, reason, reason != FinishReason::cancelled);
    }

    if (!forced_close_ptrs.empty()) {
        std::vector<std::size_t> live_forced_indices;
        live_forced_indices.reserve(forced_close_ptrs.size());
        for (ActiveReq* ptr : forced_close_ptrs) {
            for (std::size_t i = 0; i < active_.size(); ++i) {
                if (active_[i].get() == ptr) {
                    live_forced_indices.push_back(i);
                    break;
                }
            }
        }
        (void)inject_forced_closes(live_forced_indices);
    }

    if (!resync_targets.empty()) batch_step_anchor_ = StepAnchor::none;
    for (ActiveReq* target : resync_targets) {
        const int32_t old_slot_id = target->slot_id;
        target->slot_id = -1;
        invalidate_pending_batch_draft_slot(old_slot_id);
        release_slot_budget(old_slot_id);
        kv_state_.release_slot(old_slot_id);
        reset_slot_and_drafter(old_slot_id);

        const std::shared_ptr<Request>& req = target->req;
        const PrefixMatch match =
            req->cache_prompt
                ? kv_pool_.match_prefix(target->all_tokens, req->image_digests, req->tenant_ns)
                : PrefixMatch{};
        const bool use_l1_match =
            req->cache_prompt &&
            (!match.page_ids.empty() || !match.checkpoint_tail_pages.empty()) &&
            match.reused_tokens > 0 &&
            match.reused_tokens < static_cast<int>(target->all_tokens.size());
        const int32_t new_slot_id = kv_pool_.admit_slot(
            req->id, use_l1_match ? match : PrefixMatch{}, 1, req->tenant_ns, old_slot_id);
        if (new_slot_id < 0) {
            req->is_resumed = true;
            {
                std::lock_guard lock(mu_);
                waiting_.push_front(req);
                sync_waiting_gauges_locked();
            }
            for (std::size_t idx = 0; idx < active_.size(); ++idx) {
                if (active_[idx].get() == target) {
                    active_.erase(active_.begin() + static_cast<std::ptrdiff_t>(idx));
                    active_request_count_.store(static_cast<int>(active_.size()),
                                                std::memory_order_release);
                    break;
                }
            }
            publish_stats_snapshot();
            continue;
        }

        auto slot_scope = make_admit_scope(new_slot_id);
        if (new_slot_id != old_slot_id) invalidate_pending_batch_draft_slot(new_slot_id);
        const int start_pos_tokens = use_l1_match ? match.reused_tokens : 0;
        if (use_l1_match && match.checkpoint_slot >= 0) {
            runtime_.copy_slot(nn::SlotRef{new_slot_id, nn::SlotKind::active},
                               nn::SlotRef{match.checkpoint_slot, nn::SlotKind::checkpoint});
            if (!match.checkpoint_tail_pages.empty()) {
                const std::vector<int32_t> slot_pids = kv_pool_.slot_pages(new_slot_id);
                runtime_.copy_kv_pages(
                    std::span<const int32_t>(slot_pids.data() + match.page_ids.size(),
                                             match.checkpoint_tail_pages.size()),
                    match.checkpoint_tail_pages);
            }
        } else if (start_pos_tokens == 0) {
            runtime_.reset_slot(new_slot_id);
        }
        bump_slot_generation(new_slot_id);
        sync_slot_pages(new_slot_id);
        bind_slot_budget(new_slot_id, req->id);
        slot_scope.spec_bound = true;
        if (spec::BatchDrafter* bd = batch_drafter(); bd != nullptr) {
            bd->reset_slot(new_slot_id, runtime_.stream());
        }
        if (suffix_ != nullptr) {
            suffix_->reset_slot(new_slot_id);
            if (start_pos_tokens > 0) {
                suffix_->observe_slot(
                    new_slot_id, 0,
                    std::span<const int32_t>(target->all_tokens.data(),
                                             static_cast<std::size_t>(start_pos_tokens)));
            }
        }
        const std::vector<int32_t> penalty_history =
            resume_penalties(req->prompt_ids, req->committed_gen, req->sampling.repeat_last_n);
        runtime_.set_slot_modifiers(new_slot_id, req->sampling, penalty_history);

        target->slot_id = new_slot_id;
        slot_scope.commit();
        target->target_prefill_tokens = static_cast<int>(target->all_tokens.size());
        target->prefill_pos = start_pos_tokens;
        target->seq_tokens = start_pos_tokens;
        target->kv_synced_tokens = start_pos_tokens;
        target->neural_synced_pos = -1;
        target->suffix_synced_pos = start_pos_tokens;
        target->is_prefilling = true;
        target->first_logits_dev = nullptr;
    }
}

void Loop::Impl::step_batched_decode() {
    const DecodeStepPlan plan = prepare_decode_step();
    if (!plan.ready) return;
    step_decode(plan);
}

}  // namespace seppia::engine
