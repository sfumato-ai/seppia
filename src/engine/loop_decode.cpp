#include "engine/loop.h"

#include "core/checked.h"
#include "core/math.h"
#include "core/perf.h"
#include "engine/grammar_async.h"
#include "spec/round.h"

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
    if (suffix_count >= std::min(max_allowed_drafts, 3) && suffix_confs[0] >= 0.88f) {
        return true;
    }
    const int strong_min_tokens = std::min(max_allowed_drafts, 4);
    return suffix_count >= strong_min_tokens && suffix_confs[0] >= 0.85f;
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

void Loop::BatchDraftProposals::assign_slot(int decode_index, const int32_t* src_tokens,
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

AsyncGrammar& Loop::ensure_grammar_worker() {
    const int bounded_slots = std::clamp(batch_spec_.max_slots, 1, k_grammar_async_max_slots);
    if (grammar_worker_ == nullptr || grammar_worker_->max_slots() < bounded_slots) {
        grammar_worker_ = std::make_unique<AsyncGrammar>(bounded_slots);
    }
    return *grammar_worker_;
}

void Loop::discard_pending_batch_draft() noexcept {
    pending_batch_draft_ = {};
    if (grammar_worker_ != nullptr) grammar_worker_->cancel_all();
}

void Loop::invalidate_pending_batch_draft_slot(int32_t slot_id) noexcept {
    if (grammar_worker_ != nullptr) grammar_worker_->cancel_slot(slot_id);
    if (slot_id < 0) return;
    if (pending_batch_draft_.handle.pending) {
        for (int idx = 0; idx < pending_batch_draft_.slot_count; ++idx) {
            if (pending_batch_draft_.slot_ids[static_cast<std::size_t>(idx)] == slot_id) {
                pending_batch_draft_.slot_ids[static_cast<std::size_t>(idx)] = -1;
            }
        }
    }
    for (int idx = 0; idx < pending_batch_draft_.suffix_slot_count; ++idx) {
        if (pending_batch_draft_.suffix_slot_ids[static_cast<std::size_t>(idx)] == slot_id) {
            pending_batch_draft_.suffix_slot_ids[static_cast<std::size_t>(idx)] = -1;
        }
    }
}

void Loop::release_idle_warm() noexcept {
    if (grammar_worker_ != nullptr) grammar_worker_->cancel_slot(0);
    if (!kv_state_.has_idle_warm()) return;
    kv_state_.clear_idle_warm_metadata();
    spec_gate_.release_slot(0);
    try {
        kv_state_.release_slot(0);
    } catch (...) {
    }
    reset_slot_and_drafter(0);
}

bool Loop::try_admit_idle_warm(const std::shared_ptr<Request>& req,
                               std::vector<int32_t>& full_tokens) {
    if (!kv_state_.has_idle_warm()) return false;
    if (!req->cache_prompt) {
        if (store_ != nullptr && cfg_.cache_isolation != tier::CacheIsolation::off) {
            (void)park_idle_warm_to_tier();
        }
        release_idle_warm();
        return false;
    }
    if (!active_.empty() || cfg_.cache_isolation == tier::CacheIsolation::off) {
        release_idle_warm();
        return false;
    }
    if (!req->cache_parkable) {
        if (store_ != nullptr) (void)park_idle_warm_to_tier();
        release_idle_warm();
        return false;
    }
    const WarmSlot& warm_ref = kv_state_.idle_warm();
    const uint64_t effective_tenant_ns =
        tier::effective_tenant_ns(cfg_.cache_isolation, req->tenant_ns);
    const std::size_t cached_tokens = warm_ref.tokens.size();
    bool matches = (effective_tenant_ns == warm_ref.tenant_ns) &&
                   (full_tokens.size() > cached_tokens) &&
                   std::equal(warm_ref.tokens.begin(), warm_ref.tokens.end(),
                              full_tokens.begin());
    if (matches && (!warm_ref.image_digests.empty() || !req->image_digests.empty())) {
        std::size_t prefix_image_count = 0;
        for (const auto& image : req->image_digests) {
            if (image.start_token >= static_cast<int>(cached_tokens)) break;
            if (image.start_token + image.token_count > static_cast<int>(cached_tokens) ||
                prefix_image_count >= warm_ref.image_digests.size() ||
                !(warm_ref.image_digests[prefix_image_count++] == image)) {
                matches = false;
                break;
            }
        }
        if (prefix_image_count != warm_ref.image_digests.size()) matches = false;
    }
    if (!matches) {
        if (store_ != nullptr) {
            uint64_t protected_id = 0;
            const int min_toks = kv_pool_.config().min_prefix_align_tokens;
            if (const auto incoming_hit = store_->find_prefix(
                    full_tokens, min_toks, effective_tenant_ns, req->image_digests)) {
                protected_id = incoming_hit->id;
            }
            (void)park_idle_warm_to_tier(protected_id, true);
        }
        release_idle_warm();
        return false;
    }

    const int page_tokens = kv_pool_.config().page_tokens;
    const int slot0_pages = static_cast<int>(kv_pool_.slot_pages(0).size());
    const AdmitHeadroom headroom = compute_admit_headroom(*req);
    const int min_gen_tokens = (headroom.remaining_gen_tokens > 1) ? 1 : 0;
    const int pref_gen_tokens =
        (headroom.remaining_gen_tokens > 0)
            ? std::min(256, std::max(page_tokens, headroom.remaining_gen_tokens))
            : 0;
    const int min_total_pages = checked::narrow<int>(
        checked::ceil_div(checked::add(full_tokens.size(), min_gen_tokens), page_tokens));
    const int pref_total_pages = checked::narrow<int>(checked::ceil_div(
        checked::add(full_tokens.size(),
                     pref_gen_tokens + headroom.spec_tokens + headroom.seal_tail_tokens),
        page_tokens));
    const int min_delta_pages = std::max(0, min_total_pages - slot0_pages);
    const int pref_delta_pages = std::max(0, pref_total_pages - slot0_pages);

    KvPoolStats ks = kv_pool_.stats();
    const int avail_pages = ks.free_pages + ks.evictable_unpinned_pages();
    if (avail_pages < pref_delta_pages) {
        const int max_possible_avail = avail_pages + (ks.reserved_max_pages - ks.mapped_pages);
        if (max_possible_avail < min_delta_pages) {
            if (store_ != nullptr) (void)park_idle_warm_to_tier(0, true);
            release_idle_warm();
            if (max_possible_avail + ks.active_pinned_checkpoint_pages >= min_delta_pages) {
                return false;
            }
            throw std::runtime_error(
                "engine::Loop::try_admit_idle_warm: prompt exceeds KV pool capacity");
        }
        const int min_needed_mapped =
            ks.mapped_pages + std::max(0, min_delta_pages - avail_pages);
        const int pref_needed_mapped =
            std::min(ks.reserved_max_pages,
                     ks.mapped_pages + std::max(0, pref_delta_pages - avail_pages));
        const int grow_step =
            ks.mapped_pages +
            std::min(ks.reserved_max_pages - ks.mapped_pages,
                     std::max(1, kv_pool_.config().grow_step_pages));
        (void)try_grow_kv_pages(min_needed_mapped, std::max(pref_needed_mapped, grow_step));
        ks = kv_pool_.stats();
        const int post_avail = ks.free_pages + ks.evictable_unpinned_pages();
        if (post_avail < min_delta_pages) {
            if (store_ != nullptr) (void)park_idle_warm_to_tier(0, true);
            release_idle_warm();
            if (post_avail + ks.active_pinned_checkpoint_pages >= min_delta_pages) return false;
            throw std::runtime_error(
                "engine::Loop::try_admit_idle_warm: prompt exceeds KV pool capacity after growth "
                "refusal");
        }
    }

    const WarmSlot warm = kv_state_.take_idle_warm();
    const int start_pos_tokens = static_cast<int>(cached_tokens);
    const int saved_split = warm.saved_split;
    const bool drafter_synced = warm.drafter_synced;
    auto slot_scope = make_admit_scope(0);
    if (grammar_worker_ != nullptr) grammar_worker_->cancel_slot(0);

    kv_pool_.rebind_slot_request(0, req->id);
    const int mapped = kv_pool_.stats().mapped_pages;
    if (!is_request_cancelled(*req) && pref_total_pages <= mapped) {
        restore_expert_cache(mapped);
    }
    sync_slot_pages(0);
    spec_gate_.bind_slot(0, req->id);
    slot_scope.spec_bound = true;
    if (drafter_ != nullptr) {
        if (drafter_synced) drafter_->retain_slot_prefix(0, start_pos_tokens, runtime_.stream());
        else drafter_->reset_slot(0, runtime_.stream());
    }

    const std::vector<int32_t> penalty_history =
        resume_penalties(req->prompt_ids, req->committed_gen, req->sampling.repeat_last_n);
    runtime_.set_slot_modifiers(0, req->sampling, penalty_history);

    auto active_req = std::make_unique<ActiveReq>();
    active_req->req = req;
    active_req->slot_id = 0;
    active_req->all_tokens = std::move(full_tokens);
    active_req->target_prefill_tokens = static_cast<int>(active_req->all_tokens.size());
    active_req->prefill_pos = start_pos_tokens;
    active_req->seq_tokens = start_pos_tokens;
    active_req->kv_synced_tokens = start_pos_tokens;
    active_req->highest_saved_split = saved_split;
    active_req->neural_synced_pos = drafter_synced ? start_pos_tokens : -1;
    active_req->suffix_synced_pos = start_pos_tokens;
    active_req->is_prefilling = true;

    if (drafter_ != nullptr && !drafter_synced && start_pos_tokens > 0) {
        drafter_->observe_slot(
            0, 0,
            std::span<const int32_t>(active_req->all_tokens.data(),
                                     static_cast<std::size_t>(start_pos_tokens)),
            nullptr, runtime_.stream());
    }
    active_.reserve(active_.size() + 1);
    if (!req->billing_frozen) {
        req->stats.reused_tokens = start_pos_tokens;
        req->stats.reuse = ReuseMode::extend;
        req->billing_frozen = true;
    }
    active_.push_back(std::move(active_req));
    slot_scope.commit();
    active_request_count_.store(static_cast<int>(active_.size()), std::memory_order_release);
    return true;
}

bool Loop::step_solo_spec(ActiveReq& active_req) {
    discard_pending_batch_draft();
    active_req.solo_spec_tried = true;
    spec::SpecGate& solo_gate = spec_gate_.lone(active_req.slot_id, active_req.req->id);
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
    struct SoloSpecSink final : models::SpecRoundSink {
        Loop& loop;
        ActiveReq& req;
        spec::SpecGate* solo_gate_ptr;
        int limit_tokens;
        int page_tokens_val;
        bool sealed_kv;
        int& current_pages_ref;
        int& last_sealed_pages_ref;
        bool& handoff_ref;
        bool& hit_oom_ref;
        std::chrono::steady_clock::time_point& t0_ref;

        SoloSpecSink(Loop& l, ActiveReq& r, spec::SpecGate* g, int lim, int pt, bool sealed,
                     int& cur_p, int& sealed_p, bool& handoff, bool& oom,
                     std::chrono::steady_clock::time_point& t0) noexcept
            : loop(l),
              req(r),
              solo_gate_ptr(g),
              limit_tokens(lim),
              page_tokens_val(pt),
              sealed_kv(sealed),
              current_pages_ref(cur_p),
              last_sealed_pages_ref(sealed_p),
              handoff_ref(handoff),
              hit_oom_ref(oom),
              t0_ref(t0) {}

        spec::SpecGate* gate() noexcept override { return solo_gate_ptr; }
        std::chrono::steady_clock::time_point now() override { return loop.now(); }

        bool before_round(int pos_tokens, int max_verify_tokens) override {
            if (loop.is_stopping_requested()) return false;
            if (pos_tokens < 0 || pos_tokens >= limit_tokens || max_verify_tokens < 1) {
                throw std::logic_error("invalid solo verification range");
            }
            const int rows = std::min(max_verify_tokens, limit_tokens - pos_tokens);
            const int needed_pages = math::ceil_div(pos_tokens + rows, page_tokens_val);
            if (needed_pages > current_pages_ref) {
                const int exact_extra_pages = needed_pages - current_pages_ref;
                const int chunk_extra_pages =
                    std::min(math::ceil_div(limit_tokens, page_tokens_val) - current_pages_ref,
                             std::max(exact_extra_pages, k_solo_page_chunk));
                KvStepReserveRequest reserve_req{req.slot_id, chunk_extra_pages};
                std::vector<KvStepAllocation> allocs;
                if (!loop.ensure_pages_for_step(
                        std::span<const KvStepReserveRequest>(&reserve_req, 1), allocs)) {
                    reserve_req.extra_pages = exact_extra_pages;
                    allocs.clear();
                    if (chunk_extra_pages == exact_extra_pages ||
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

        bool after_round(int new_pos_tokens, std::span<const int32_t> committed) override {
            if (!committed.empty()) {
                const auto round_t1 = loop.now();
                const double dt_s = std::chrono::duration<double>(round_t1 - t0_ref).count();
                t0_ref = round_t1;
                if (dt_s > 0.0) {
                    const int64_t now_ns =
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            round_t1.time_since_epoch())
                            .count();
                    loop.publish_live_decode(now_ns, static_cast<int>(committed.size()), dt_s);
                }
                req.seq_tokens = static_cast<int>(req.all_tokens.size());
                req.kv_synced_tokens = std::max(0, req.seq_tokens - 1);
                loop.used_ctx_tokens_.store(new_pos_tokens, std::memory_order_relaxed);
                const int full_pages = std::max(0, req.seq_tokens - 1) / page_tokens_val;
                if (full_pages >= last_sealed_pages_ref + k_solo_page_chunk) {
                    loop.seal_and_sync(req);
                    last_sealed_pages_ref = full_pages;
                }
                ++loop.tick_progress_events_;
            }
            if (loop.is_stopping_requested()) return false;
            if (loop.waiting_requests() > 0) {
                handoff_ref = true;
                return false;
            }
            return true;
        }
    } sink(*this, active_req, &solo_gate, limit, page_tokens, is_sealed_kv, current_pages,
           last_sealed_pages, handoff_to_batch, hit_oom_ctx, spec_round_t0);

    auto on_tokens_chunk = [&](std::span<const int32_t> chunk) -> bool {
        if (!chunk.empty() && !active_req.req->saw_first_token) {
            const auto first_token_at = now();
            active_req.req->stats.ttft_s =
                std::chrono::duration<double>(first_token_at - active_req.req->submitted_at).count();
            active_req.req->stats.prefill_s = active_req.req->stats.ttft_s;
            active_req.req->decode_t0 = first_token_at;
            active_req.req->saw_first_token = true;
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

    const models::SpecStats spec_stats = runtime_.run_spec_decode(
        active_req.first_logits_dev, active_req.seq_tokens, budget_tokens, active_req.req->sampling,
        active_req.req->stop_ids, *drafter_, on_tokens_chunk,
        effective_cancel_token(*active_req.req), active_req.req->prompt_ids, &sink);

    active_req.req->stats.spec_rounds += spec_stats.rounds;
    active_req.req->stats.spec_draft_tokens += spec_stats.draft_tokens;
    active_req.req->stats.spec_accepted_tokens += spec_stats.accepted_tokens;
    active_req.req->stats.generated_tokens = static_cast<int>(active_req.req->committed_gen.size());
    active_req.kv_synced_tokens = std::max(0, active_req.seq_tokens - 1);
    active_req.neural_synced_pos = spec_stats.drafter_synced ? active_req.seq_tokens : -1;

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

bool Loop::commit_tokens_state_only(ActiveReq& active_req, std::span<const int32_t> tokens,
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
        if (activated_mid_round && i + 1 < tokens.size()) {
            break;
        }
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

bool Loop::commit_tokens(ActiveReq& active_req, std::span<const int32_t> tokens,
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

bool Loop::try_inject_forced_close(ActiveReq& active_req, FinishReason& out_reason,
                                   bool& out_keep_going) {
    out_keep_going = true;
    TokenConstraint* const constraint = active_req.req->sampling.constraint.get();
    if (constraint == nullptr || models::wants_logprobs(active_req.req->sampling) ||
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

draft::ProposeSlot Loop::make_propose_slot(const ActiveReq& active_req,
                                           int max_draft_tokens) noexcept {
    return draft::ProposeSlot{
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

int Loop::max_slot_draft_tokens(const ActiveReq& active_req, int active_decode_count,
                                int max_verify_rows, int drafter_max_tokens) const noexcept {
    if (max_verify_rows <= active_decode_count ||
        models::wants_logprobs(active_req.req->sampling) ||
        !active_req.req->forced_owned.empty()) {
        return 0;
    }
    int remaining_gen_tokens =
        active_req.req->max_new_tokens - static_cast<int>(active_req.req->committed_gen.size());
    if (const TokenConstraint* const constraint = active_req.req->sampling.constraint.get();
        constraint != nullptr) {
        const int rem_force = constraint->remaining_before_forced_close();
        if (rem_force >= 0) {
            remaining_gen_tokens = std::min(remaining_gen_tokens, rem_force);
        }
    }
    const int remaining_ctx_tokens = runtime_.max_ctx_tokens() - active_req.seq_tokens;
    const int cap_tokens = std::min({drafter_max_tokens, remaining_gen_tokens - 1,
                                     remaining_ctx_tokens - 1,
                                     max_verify_rows - active_decode_count});
    return std::max(0, cap_tokens);
}

int Loop::batch_tree_nodes_for_slots(std::span<const std::size_t> active_indices,
                                     int max_neural_slots, int eff_verify_cap,
                                     int drafter_max_tokens, const int* max_allowed_drafts,
                                     const bool* suffix_strong) const noexcept {
    if (!cfg_.use_multi_slot_spec || !batch_spec_.supports_batch_trees || drafter_ == nullptr ||
        !drafter_->supports_tree_mode() || batch_draft_policy_.is_batch_spec_paused()) {
        return 0;
    }
    const int n = static_cast<int>(active_indices.size());
    const int max_nodes = spec::batch_tree_nodes(n, eff_verify_cap, drafter_max_tokens,
                                                  batch_spec_.has_offloaded_experts);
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
        const spec::SpecGate& slot_gate = spec_gate_.slot_policy(ar.slot_id);
        if (!slot_gate.should_speculate() || slot_gate.has_confidence_early_stop()) {
            return 0;
        }
        if (models::wants_logprobs(ar.req->sampling) || !ar.req->forced_owned.empty() ||
            ar.req->sampling.has_penalties() || !ar.req->sampling.logit_bias.empty()) {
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
    const int eff_max_nodes = std::min(max_nodes, min_slot_cap + 1);
    const int nodes = batch_draft_policy_.pick_batch_tree_nodes(n, eff_max_nodes, false);
    if (nodes < 4 || n * nodes > eff_verify_cap) return 0;
    return nodes;
}

int Loop::reap_pending_batch_draft(std::span<const std::size_t> decode_indices,
                                   std::span<const bool> neural_eligible,
                                   std::span<const int> max_allowed_drafts, bool allow_spec,
                                   BatchDraftProposals& proposals) {
    if (!pending_batch_draft_.handle.pending && pending_batch_draft_.suffix_slot_count <= 0) {
        return 0;
    }
    const PendingBatchDraft pending = std::move(pending_batch_draft_);
    pending_batch_draft_ = {};
    if (drafter_ == nullptr || pending.slot_stride_tokens <= 0) return 0;

    int matched_slots = 0;
    const int active_decode_count = static_cast<int>(decode_indices.size());

    if (pending.handle.pending && pending.slot_count > 0) {
        if (pending.handle.has_slot_trees) {
            drafter_->consume_pending_device_draft(pending.handle, runtime_.stream());
        } else {
            std::vector<int32_t> pending_tokens(
                static_cast<std::size_t>(pending.slot_count * pending.slot_stride_tokens), 0);
            std::vector<float> pending_confs(
                static_cast<std::size_t>(pending.slot_count * pending.slot_stride_tokens), 0.0f);
            std::vector<int32_t> pending_counts(static_cast<std::size_t>(pending.slot_count), 0);
            drafter_->propose_slots_end(pending.handle, pending_tokens, pending_confs,
                                        pending_counts, pending.slot_stride_tokens,
                                        runtime_.stream());
            if (allow_spec) {
                for (int pending_index = 0; pending_index < pending.slot_count; ++pending_index) {
                    const auto pidx = static_cast<std::size_t>(pending_index);
                    const int32_t slot_id = pending.slot_ids[pidx];
                    if (slot_id < 0) continue;
                    for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
                        const auto didx = static_cast<std::size_t>(decode_index);
                        if (!neural_eligible[didx]) continue;
                        const ActiveReq& active_req = *active_[decode_indices[didx]];
                        const int32_t anchor_token =
                            active_req.all_tokens.empty() ? 0 : active_req.all_tokens.back();
                        if (active_req.slot_id != slot_id ||
                            anchor_token != pending.anchor_tokens[pidx] ||
                            active_req.seq_tokens != pending.seq_tokens[pidx]) {
                            continue;
                        }
                        const int draft_count = std::clamp(
                            pending_counts[pidx], 0,
                            std::min({max_allowed_drafts[didx], pending.slot_stride_tokens,
                                      proposals.stride_tokens}));
                        const auto src_offset =
                            static_cast<std::size_t>(pending_index * pending.slot_stride_tokens);
                        proposals.assign_slot(decode_index, pending_tokens.data() + src_offset,
                                              pending_confs.data() + src_offset, draft_count, true,
                                              false);
                        ++matched_slots;
                        break;
                    }
                }
            }
        }
    }

    if (allow_spec && pending.suffix_slot_count > 0) {
        for (int sidx_i = 0; sidx_i < pending.suffix_slot_count; ++sidx_i) {
            const auto sidx = static_cast<std::size_t>(sidx_i);
            const int32_t slot_id = pending.suffix_slot_ids[sidx];
            if (slot_id < 0) continue;
            for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
                const auto didx = static_cast<std::size_t>(decode_index);
                const ActiveReq& active_req = *active_[decode_indices[didx]];
                const int32_t anchor_token =
                    active_req.all_tokens.empty() ? 0 : active_req.all_tokens.back();
                if (active_req.slot_id != slot_id ||
                    anchor_token != pending.suffix_anchor_tokens[sidx] ||
                    active_req.seq_tokens != pending.suffix_seq_tokens[sidx]) {
                    continue;
                }
                const int draft_count = std::clamp(
                    pending.suffix_counts[sidx], 0,
                    std::min({max_allowed_drafts[didx], pending.slot_stride_tokens,
                              proposals.stride_tokens}));
                const auto src_offset =
                    static_cast<std::size_t>(sidx_i * pending.slot_stride_tokens);
                const float* suffix_conf_ptr = pending.suffix_confs.data() + src_offset;
                if (draft_count <= 0) break;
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
                } else if (pending.suffix_strong[sidx] || !neural_eligible[didx]) {
                    proposals.assign_slot(decode_index, pending.suffix_tokens.data() + src_offset,
                                          suffix_conf_ptr, draft_count, false, true);
                }
                break;
            }
        }
    }
    return matched_slots;
}

void Loop::collect_batch_proposals(std::span<const std::size_t> decode_indices,
                                   std::span<const bool> neural_eligible,
                                   std::span<const bool> suffix_eligible,
                                   std::span<const int> max_allowed_drafts, bool fetch_neural,
                                   bool fetch_suffix, int verify_row_cap,
                                   BatchDraftProposals& proposals) {
    const int active_decode_count = static_cast<int>(decode_indices.size());
    const int stride_tokens = proposals.stride_tokens;

    std::array<bool, models::k_max_active_slots> suffix_strong_cover{};
    std::vector<int32_t> suffix_tokens;
    std::vector<float> suffix_confs;
    std::vector<int32_t> suffix_counts;
    std::vector<int> suffix_decode_indices;
    if (fetch_suffix) {
        std::vector<draft::ProposeSlot> suffix_slots;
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
            drafter_->propose_slots(draft::Source::suffix, suffix_slots, suffix_tokens,
                                    suffix_confs, suffix_counts, stride_tokens, runtime_.stream());
            for (std::size_t i = 0; i < suffix_slots.size(); ++i) {
                const int decode_index = suffix_decode_indices[i];
                const auto didx = static_cast<std::size_t>(decode_index);
                const std::size_t src_offset = i * static_cast<std::size_t>(stride_tokens);
                int suffix_draft_count =
                    std::clamp(suffix_counts[i], 0, suffix_slots[i].max_draft_tokens);
                TokenConstraint* const constraint =
                    active_[decode_indices[didx]]->req->sampling.constraint.get();
                if (constraint != nullptr && suffix_draft_count > 0) {
                    suffix_draft_count = spec::clip_constrained_draft(
                        constraint, std::span<const int32_t>(suffix_tokens.data() + src_offset,
                                                             static_cast<std::size_t>(
                                                                 suffix_draft_count)));
                }
                suffix_counts[i] = suffix_draft_count;
                if (suffix_draft_count <= 0) continue;
                const float* suffix_conf_ptr = suffix_confs.data() + src_offset;
                if (is_strong_suffix_cover(suffix_draft_count, max_allowed_drafts[didx],
                                           suffix_conf_ptr)) {
                    suffix_strong_cover[didx] = true;
                }
                if (proposals.has_neural[didx]) {
                    const bool adopt_suffix =
                        expected_accept_sum(suffix_conf_ptr, suffix_draft_count) >
                        expected_accept_sum(
                            proposals.confidences.data() +
                                static_cast<std::size_t>(decode_index * stride_tokens),
                            proposals.counts[didx]) +
                            0.5;
                    if (adopt_suffix) {
                        proposals.assign_slot(decode_index, suffix_tokens.data() + src_offset,
                                              suffix_conf_ptr, suffix_draft_count, false, true);
                    }
                } else if (suffix_strong_cover[didx] || !fetch_neural || !neural_eligible[didx]) {
                    proposals.assign_slot(decode_index, suffix_tokens.data() + src_offset,
                                          suffix_conf_ptr, suffix_draft_count, false, true);
                }
            }
        }
    }

    if (fetch_neural) {
        std::vector<draft::ProposeSlot> neural_slots;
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
            const draft::BatchProposeHandle handle = drafter_->propose_slots_begin(
                draft::Source::neural, neural_slots, neural_row_cap, runtime_.stream());
            if (handle.pending) {
                drafter_->propose_slots_end(handle, neural_tokens, neural_confs, neural_counts,
                                            stride_tokens, runtime_.stream());
            } else {
                drafter_->propose_slots(draft::Source::neural, neural_slots, neural_tokens,
                                        neural_confs, neural_counts, stride_tokens,
                                        runtime_.stream());
            }
            for (std::size_t i = 0; i < neural_slots.size(); ++i) {
                const int decode_index = neural_decode_indices[i];
                const std::size_t src_offset = i * static_cast<std::size_t>(stride_tokens);
                int draft_count =
                    std::clamp(neural_counts[i], 0, neural_slots[i].max_draft_tokens);
                TokenConstraint* const constraint =
                    active_[decode_indices[static_cast<std::size_t>(decode_index)]]
                        ->req->sampling.constraint.get();
                if (constraint != nullptr && draft_count > 0) {
                    draft_count = spec::clip_constrained_draft(
                        constraint, std::span<const int32_t>(neural_tokens.data() + src_offset,
                                                             static_cast<std::size_t>(draft_count)));
                }
                proposals.assign_slot(decode_index, neural_tokens.data() + src_offset,
                                      neural_confs.data() + src_offset, draft_count, true, false);
                const auto didx = static_cast<std::size_t>(decode_index);
                const int slack = std::min(max_allowed_drafts[didx], stride_tokens) - draft_count;
                if (draft_count > 0 && slack >= 2 && suffix_eligible[didx] &&
                    active_[decode_indices[didx]]->req->sampling.temperature <= 0.0f) {
                    std::array<int32_t, 4> extra_toks{};
                    std::array<float, 4> extra_confs{};
                    const int max_ext = std::min(slack, 4);
                    const std::size_t dst_offset =
                        static_cast<std::size_t>(decode_index * stride_tokens);
                    int ext_count = drafter_->extend_slot_suffix(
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
                            const int total = draft_count + ext_count;
                            std::copy_n(proposals.tokens.data() + dst_offset, draft_count,
                                        combined.data());
                            std::copy_n(extra_toks.data(), ext_count,
                                        combined.data() + draft_count);
                            const int clipped = spec::clip_constrained_draft(
                                constraint,
                                std::span<const int32_t>(combined.data(),
                                                         static_cast<std::size_t>(total)));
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

    if (!suffix_decode_indices.empty()) {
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
                proposals.assign_slot(decode_index, suffix_tokens.data() + src_offset,
                                      suffix_conf_ptr, suffix_draft_count, false, true);
            }
        }
    }
}

void Loop::commit_batch_results(std::span<const std::size_t> decode_indices,
                                std::span<const models::SlotInput> slot_inputs,
                                const models::BatchResult& batch_result, bool used_spec,
                                int batch_tree_nodes, bool record_taps, int max_neural_slots,
                                int max_suffix_slots, int max_verify_rows, int drafter_max_tokens,
                                int stride_tokens, double step_round_ms) {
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
    const int active_decode_count = static_cast<int>(decode_indices.size());
    std::vector<PendingSlotEmit> emits(static_cast<std::size_t>(active_decode_count));
    std::vector<draft::ObserveSlot> observed_slots;
    std::vector<std::size_t> surviving_active_indices;
    observed_slots.reserve(static_cast<std::size_t>(active_decode_count));
    surviving_active_indices.reserve(static_cast<std::size_t>(active_decode_count));
    int tree_accept_sum = 0;
    int tree_accept_slots = 0;
    int total_committed_tokens = 0;

    std::vector<int32_t> sampled_tokens_override;
    std::vector<int32_t> slot_accepted_snapshot;
    std::vector<models::SlotError> slot_errors_snapshot;
    std::vector<kernels::SlotTreeCommit> slot_tree_commits_snapshot;
    std::vector<TokenLogprob> logprobs_snapshot;
    std::span<const int32_t> sampled_tokens_view = batch_result.sampled_tokens;
    std::span<const int32_t> slot_accepted_view = batch_result.slot_accepted_tokens;
    std::span<const models::SlotError> slot_errors_view = batch_result.slot_errors;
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

    for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
        const auto didx = static_cast<std::size_t>(decode_index);
        const std::size_t active_index = decode_indices[didx];
        ActiveReq& active_req = *active_[active_index];
        PendingSlotEmit& emit = emits[didx];
        emit.active_index = active_index;
        emit.slot_id = active_req.slot_id;

        const models::SlotError slot_error =
            didx < slot_errors_view.size() ? slot_errors_view[didx] : models::SlotError::none;
        if (slot_error == models::SlotError::invalid_logits) {
            emit.keep_going = false;
            emit.error = std::make_exception_ptr(std::runtime_error("invalid_logits"));
            emit.reason = FinishReason::stop;
            continue;
        }
        const int row_offset = slot_inputs[didx].offset_rows;
        const int raw_accepted_tokens =
            didx < slot_accepted_view.size() ? slot_accepted_view[didx] : 1;
        const int accepted_tokens =
            std::clamp(raw_accepted_tokens, 0, 1 + slot_inputs[didx].draft_tokens);

        const int start_pos_tokens = active_req.seq_tokens;
        std::span<const int32_t> token_slice{};
        if (accepted_tokens > 0 &&
            static_cast<std::size_t>(row_offset + accepted_tokens) <= sampled_tokens_view.size()) {
            token_slice = sampled_tokens_view.subspan(static_cast<std::size_t>(row_offset),
                                                      static_cast<std::size_t>(accepted_tokens));
        }
        std::span<const TokenLogprob> logprob_slice{};
        if (models::wants_logprobs(active_req.req->sampling) && didx < logprobs_view.size()) {
            logprob_slice = logprobs_view.subspan(didx, 1);
        }

        try {
            emit.keep_going = commit_tokens_state_only(active_req, token_slice, logprob_slice,
                                                       emit.tokens, emit.logprobs, emit.reason);
        } catch (...) {
            emit.keep_going = false;
            emit.error = std::current_exception();
            emit.reason = FinishReason::stop;
            continue;
        }
        int committed_tokens = active_req.seq_tokens - start_pos_tokens;
        if (emit.keep_going && committed_tokens > 0 &&
            committed_tokens + 1 == static_cast<int>(token_slice.size()) &&
            batch_result.logits_dev != nullptr && batch_result.logits_row_stride_elems > 0 &&
            active_req.req->sampling.constraint != nullptr &&
            active_req.req->sampling.constraint->is_active() && bitmask_words > 0) {
            snapshot_batch_views();
            TokenConstraint* const constraint = active_req.req->sampling.constraint.get();
            bonus_bitmask_words.assign(static_cast<std::size_t>(bitmask_stride_words), 0xFFFFFFFFu);
            const bool masked =
                constraint->fill_bitmask(bonus_bitmask_words.data(), bitmask_words);
            models::SlotSampling bonus_sampling = build_slot_sampling(active_req, false);
            bonus_sampling.rng_counter += static_cast<uint64_t>(committed_tokens);
            bonus_sampling.has_bitmask = masked;
            bonus_sampling.has_modifiers = false;
            const models::SlotSampleResult resampled = runtime_.sample_logits_row(
                active_req.slot_id, batch_result.logits_dev, batch_result.logits_row_stride_elems,
                row_offset + committed_tokens, bonus_sampling,
                masked ? bonus_bitmask_words.data() : nullptr, masked ? bitmask_stride_words : 0);
            if (resampled.error == models::SlotError::none && resampled.token_id >= 0) {
                const std::array<int32_t, 1> bonus_arr{resampled.token_id};
                std::vector<int32_t> bonus_out;
                std::vector<TokenLogprob> bonus_lp_out;
                try {
                    emit.keep_going = commit_tokens_state_only(
                        active_req, bonus_arr, {}, bonus_out, bonus_lp_out, emit.reason);
                    if (!bonus_out.empty()) {
                        emit.tokens.push_back(bonus_out[0]);
                        committed_tokens = active_req.seq_tokens - start_pos_tokens;
                        sampled_tokens_override[static_cast<std::size_t>(
                            row_offset + committed_tokens - 1)] = bonus_out[0];
                        if (active_req.req->sampling.has_penalties()) {
                            const std::vector<int32_t> pen_hist = resume_penalties(
                                active_req.req->prompt_ids, active_req.req->committed_gen,
                                active_req.req->sampling.repeat_last_n);
                            runtime_.set_slot_modifiers(active_req.slot_id,
                                                        active_req.req->sampling, pen_hist);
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
        spec::SpecGate& slot_gate = (active_decode_count == 1)
                                           ? spec_gate_.lone(active_req.slot_id, active_req.req->id)
                                           : spec_gate_.slot(active_req.slot_id, active_req.req->id);
        if (used_spec && slot_inputs[didx].draft_tokens > 0) {
            ++active_req.req->stats.spec_rounds;
            active_req.req->stats.spec_draft_tokens += slot_inputs[didx].draft_tokens;
            const int effective_accepted =
                emit.grammar_rejected ? committed_tokens : accepted_tokens;
            const int accepted_drafts = std::max(0, effective_accepted - 1);
            active_req.req->stats.spec_accepted_tokens += accepted_drafts;
            if (batch_tree_nodes >= spec::DraftCostModel::k_min_batch_tree_nodes) {
                tree_accept_sum += accepted_drafts;
                ++tree_accept_slots;
            }
            const int proposed_drafts = slot_inputs[didx].draft_tokens;
            const int tested_drafts = std::min(proposed_drafts, accepted_drafts + 1);
            constexpr float k_slot_accept_decay = 0.85f;
            active_req.slot_accept_ok =
                k_slot_accept_decay * active_req.slot_accept_ok +
                static_cast<float>(accepted_drafts);
            active_req.slot_accept_trials =
                k_slot_accept_decay * active_req.slot_accept_trials +
                static_cast<float>(tested_drafts);
            slot_gate.observe_spec_round(proposed_drafts, accepted_drafts, step_round_ms);
        } else if (drafter_ != nullptr && !emit.grammar_rejected && committed_tokens > 0) {
            slot_gate.observe_plain_round(committed_tokens, step_round_ms);
        }
        total_committed_tokens += committed_tokens;
        active_req.req->rng_counter += static_cast<uint64_t>(committed_tokens);
        active_req.kv_synced_tokens =
            (!emit.grammar_rejected && committed_tokens == accepted_tokens)
                ? std::max(0, active_req.seq_tokens - 1)
                : -1;

        const int after_pages = static_cast<int>(kv_pool_.slot_pages(active_req.slot_id).size());
        const int keep_pages = math::ceil_div(std::max(1, active_req.seq_tokens), page_tokens);
        if (keep_pages < after_pages) {
            kv_state_.trim_tail_pages(active_req.slot_id, keep_pages);
            sync_slot_pages_trimmed(active_req.slot_id, after_pages);
        }
        if (emit.grammar_rejected) {
            active_req.neural_synced_pos = -1;
            continue;
        }
        if (drafter_ != nullptr && committed_tokens > 0 &&
            (emit.keep_going || committed_tokens == accepted_tokens)) {
            draft::ObserveSlot obs{active_req.slot_id, start_pos_tokens, row_offset,
                                   committed_tokens};
            if (didx < slot_tree_commits_view.size() && slot_tree_commits_view[didx].count > 0) {
                obs.has_tree_path = true;
                for (int j = 0; j < kernels::k_max_tree_nodes; ++j) {
                    obs.tree_path[j] = slot_tree_commits_view[didx].path[j];
                }
            }
            observed_slots.push_back(obs);
            active_req.suffix_synced_pos = active_req.seq_tokens;
            if (record_taps) active_req.neural_synced_pos = active_req.seq_tokens;
        }
        if (emit.keep_going) {
            seal_and_sync(active_req);
            TokenConstraint* const c = active_req.req->sampling.constraint.get();
            const bool has_forced_close = !models::wants_logprobs(active_req.req->sampling) &&
                                          active_req.req->forced_owned.empty() && c != nullptr &&
                                          !c->pending_forced_tokens().empty();
            if (has_forced_close) {
                emit.inject_forced_close = true;
            } else {
                surviving_active_indices.push_back(active_index);
            }
        }
    }

    if (batch_tree_nodes >= spec::DraftCostModel::k_min_batch_tree_nodes && tree_accept_slots > 0) {
        batch_draft_policy_.observe_batch_tree_accept(
            batch_tree_nodes,
            static_cast<double>(tree_accept_sum) / static_cast<double>(tree_accept_slots));
    }
    if (total_committed_tokens > 0 && step_round_ms > 0.0) {
        const auto t_now = now();
        const int64_t now_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(t_now.time_since_epoch()).count();
        publish_live_decode(now_ns, total_committed_tokens, step_round_ms / 1000.0);
    }
    if (batch_spec_.has_offloaded_experts) {
        const float miss_ema = runtime_.spill_stats().miss_frac_ema;
        batch_draft_policy_.observe_spill_miss_rate(miss_ema);
        spec_gate_.observe_spill_miss_rate(miss_ema);
    }
    if (active_decode_count >= 2 && step_round_ms > 0.0) {
        if (used_spec) {
            batch_draft_policy_.observe_batch_spec_round(active_decode_count,
                                                         total_committed_tokens, step_round_ms);
        } else {
            batch_draft_policy_.observe_batch_plain_round(active_decode_count, step_round_ms);
        }
    }

    if (drafter_ != nullptr && !observed_slots.empty()) {
        drafter_->observe_slots(observed_slots, sampled_tokens_view,
                                batch_result.verified_taps_bf16_dev,
                                batch_result.tap_row_stride_elems, runtime_.stream());
    }

    launch_next_batch_draft(surviving_active_indices, max_neural_slots, max_suffix_slots,
                            max_verify_rows, drafter_max_tokens, stride_tokens);

    if (bitmask_words > 0) {
        for (std::size_t active_index : surviving_active_indices) {
            ActiveReq& active_req = *active_[active_index];
            if (active_req.req->sampling.constraint != nullptr &&
                active_req.req->sampling.constraint->is_active()) {
                ensure_grammar_worker().prefetch(active_req.slot_id, active_req.req->id,
                                                 active_req.seq_tokens,
                                                 active_req.req->sampling.constraint, bitmask_words,
                                                 bitmask_stride_words);
            }
        }
    }

    std::vector<std::tuple<std::size_t, std::exception_ptr, FinishReason>> removals;
    std::vector<ActiveReq*> resync_targets;
    for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
        PendingSlotEmit& emit = emits[static_cast<std::size_t>(decode_index)];
        ActiveReq& active_req = *active_[emit.active_index];
        if (!emit.error && !emit.tokens.empty()) {
            try {
                if (!emit.logprobs.empty() && active_req.req->stream != nullptr) {
                    active_req.req->stream->on_token_logprobs(emit.logprobs);
                }
                const bool stopped = active_req.req->stream != nullptr &&
                                     !active_req.req->stream->on_tokens(emit.tokens);
                if ((stopped && emit.keep_going) || is_abort(active_req.req->cancel.cancel_reason())) {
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
            bool forced_keep = true;
            FinishReason forced_reason = emit.reason;
            try {
                if (try_inject_forced_close(active_req, forced_reason, forced_keep) &&
                    !forced_keep) {
                    invalidate_pending_batch_draft_slot(emit.slot_id);
                    removals.emplace_back(emit.active_index, nullptr, forced_reason);
                }
            } catch (...) {
                invalidate_pending_batch_draft_slot(emit.slot_id);
                removals.emplace_back(emit.active_index, std::current_exception(),
                                      FinishReason::stop);
            }
        } else if (emit.grammar_rejected) {
            resync_targets.push_back(&active_req);
        }
    }

    std::sort(removals.begin(), removals.end(),
              [](const auto& lhs, const auto& rhs) { return std::get<0>(lhs) > std::get<0>(rhs); });
    for (const auto& [active_index, err_ptr, reason] : removals) {
        if (active_index >= active_.size()) continue;
        if (err_ptr) fail_active(active_index, err_ptr);
        else finish_active(active_index, reason, reason != FinishReason::cancelled);
    }

    for (ActiveReq* target : resync_targets) {
        const int32_t old_slot_id = target->slot_id;
        target->slot_id = -1;
        invalidate_pending_batch_draft_slot(old_slot_id);
        spec_gate_.release_slot(old_slot_id);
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
        const PrefixMatch admit_match = use_l1_match ? match : PrefixMatch{};
        const int32_t new_slot_id =
            kv_pool_.admit_slot(req->id, admit_match, 1, req->tenant_ns, old_slot_id);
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
            continue;
        }

        auto slot_scope = make_admit_scope(new_slot_id);
        if (new_slot_id != old_slot_id) invalidate_pending_batch_draft_slot(new_slot_id);
        const int start_pos_tokens = use_l1_match ? match.reused_tokens : 0;
        if (use_l1_match && match.checkpoint_slot >= 0) {
            runtime_.copy_slot(models::SlotRef{new_slot_id, models::SlotKind::active},
                               models::SlotRef{match.checkpoint_slot, models::SlotKind::checkpoint});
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
        sync_slot_pages(new_slot_id);
        spec_gate_.bind_slot(new_slot_id, req->id);
        slot_scope.spec_bound = true;
        if (drafter_ != nullptr) {
            drafter_->reset_slot(new_slot_id, runtime_.stream());
            if (start_pos_tokens > 0) {
                drafter_->observe_slot(
                    new_slot_id, 0,
                    std::span<const int32_t>(target->all_tokens.data(),
                                             static_cast<std::size_t>(start_pos_tokens)),
                    nullptr, runtime_.stream());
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

void Loop::launch_next_batch_draft(std::span<const std::size_t> surviving_active_indices,
                                   int max_neural_slots, int max_suffix_slots, int max_verify_rows,
                                   int drafter_max_tokens, int stride_tokens) {
    if (!cfg_.use_multi_slot_spec || drafter_ == nullptr || drafter_max_tokens <= 0 ||
        max_neural_slots <= 0 || surviving_active_indices.empty()) {
        return;
    }
    const int surviving_decode_count = static_cast<int>(surviving_active_indices.size());
    const int eff_verify_cap = spec::effective_verify_row_cap(
        surviving_decode_count, max_verify_rows, batch_spec_.has_offloaded_experts);
    if (eff_verify_cap <= surviving_decode_count) return;

    std::array<bool, models::k_max_active_slots> suffix_strong_cover{};
    PendingBatchDraft next_pending{};
    next_pending.slot_stride_tokens = stride_tokens;
    if (max_suffix_slots > 0) {
        const int suffix_max_tokens = std::max(drafter_max_tokens, stride_tokens);
        std::vector<draft::ProposeSlot> suffix_slots;
        std::vector<int> suffix_positions;
        suffix_slots.reserve(static_cast<std::size_t>(surviving_decode_count));
        suffix_positions.reserve(static_cast<std::size_t>(surviving_decode_count));
        for (int pos = 0; pos < surviving_decode_count; ++pos) {
            const ActiveReq& active_req = *active_[surviving_active_indices[static_cast<std::size_t>(pos)]];
            if (active_req.slot_id < 0 || active_req.slot_id >= max_suffix_slots) continue;
            const spec::SpecGate& slot_gate = spec_gate_.slot_policy(active_req.slot_id);
            if (!slot_gate.should_speculate()) continue;
            const int raw_cap_tokens = max_slot_draft_tokens(
                active_req, surviving_decode_count, eff_verify_cap, suffix_max_tokens);
            const int cap_tokens = slot_gate.pick_draft_depth(raw_cap_tokens);
            if (cap_tokens <= 0) continue;
            suffix_slots.push_back(make_propose_slot(active_req, cap_tokens));
            suffix_positions.push_back(pos);
        }
        if (!suffix_slots.empty()) {
            next_pending.suffix_tokens.assign(
                suffix_slots.size() * static_cast<std::size_t>(stride_tokens), 0);
            next_pending.suffix_confs.assign(
                suffix_slots.size() * static_cast<std::size_t>(stride_tokens), 0.0f);
            std::vector<int32_t> suffix_counts(suffix_slots.size(), 0);
            drafter_->propose_slots(draft::Source::suffix, suffix_slots, next_pending.suffix_tokens,
                                    next_pending.suffix_confs, suffix_counts, stride_tokens,
                                    runtime_.stream());
            for (std::size_t i = 0; i < suffix_slots.size(); ++i) {
                const std::size_t src_offset = i * static_cast<std::size_t>(stride_tokens);
                int count = std::clamp(suffix_counts[i], 0, suffix_slots[i].max_draft_tokens);
                const ActiveReq& active_req =
                    *active_[surviving_active_indices[static_cast<std::size_t>(suffix_positions[i])]];
                TokenConstraint* const constraint = active_req.req->sampling.constraint.get();
                if (constraint != nullptr && count > 0) {
                    count = spec::clip_constrained_draft(
                        constraint,
                        std::span<const int32_t>(next_pending.suffix_tokens.data() + src_offset,
                                                 static_cast<std::size_t>(count)));
                }
                const float* conf_ptr = next_pending.suffix_confs.data() + src_offset;
                const bool strong =
                    is_strong_suffix_cover(count, suffix_slots[i].max_draft_tokens, conf_ptr);
                if (strong) {
                    suffix_strong_cover[static_cast<std::size_t>(suffix_positions[i])] = true;
                }
                next_pending.suffix_slot_ids[i] = active_req.slot_id;
                next_pending.suffix_anchor_tokens[i] =
                    active_req.all_tokens.empty() ? 0 : active_req.all_tokens.back();
                next_pending.suffix_seq_tokens[i] = active_req.seq_tokens;
                next_pending.suffix_counts[i] = count;
                next_pending.suffix_strong[i] = strong;
            }
            next_pending.suffix_slot_count = static_cast<int>(suffix_slots.size());
        }
    }

    const int tree_nodes = batch_tree_nodes_for_slots(
        surviving_active_indices, max_neural_slots, eff_verify_cap, drafter_max_tokens, nullptr,
        suffix_strong_cover.data());
    std::vector<draft::ProposeSlot> next_slots;
    next_slots.reserve(static_cast<std::size_t>(surviving_decode_count));
    for (int pos = 0; pos < surviving_decode_count; ++pos) {
        if (suffix_strong_cover[static_cast<std::size_t>(pos)]) continue;
        const ActiveReq& active_req = *active_[surviving_active_indices[static_cast<std::size_t>(pos)]];
        if (active_req.slot_id < 0 || active_req.slot_id >= max_neural_slots ||
            active_req.neural_synced_pos != active_req.seq_tokens) {
            continue;
        }
        const spec::SpecGate& slot_gate = spec_gate_.slot_policy(active_req.slot_id);
        if (!slot_gate.should_speculate()) continue;
        const int raw_cap_tokens =
            tree_nodes >= 4
                ? (tree_nodes - 1)
                : max_slot_draft_tokens(active_req, surviving_decode_count, eff_verify_cap,
                                        drafter_max_tokens);
        const int cap_tokens =
            (tree_nodes >= 4) ? raw_cap_tokens : slot_gate.pick_draft_depth(raw_cap_tokens);
        if (cap_tokens <= 0) continue;
        draft::ProposeSlot ps = make_propose_slot(active_req, cap_tokens);
        if (tree_nodes >= 4) ps.want_tree = true;
        next_slots.push_back(ps);
        const auto pending_index = static_cast<std::size_t>(next_pending.slot_count++);
        next_pending.slot_ids[pending_index] = active_req.slot_id;
        next_pending.anchor_tokens[pending_index] =
            active_req.all_tokens.empty() ? 0 : active_req.all_tokens.back();
        next_pending.seq_tokens[pending_index] = active_req.seq_tokens;
    }
    if (!next_slots.empty()) {
        const int neural_row_cap = (tree_nodes >= 4 || surviving_decode_count >= 5)
                                       ? std::min(eff_verify_cap, 32)
                                       : eff_verify_cap;
        next_pending.handle = drafter_->propose_slots_begin(
            draft::Source::neural, next_slots, neural_row_cap, runtime_.stream());
    }
    if (next_pending.handle.pending || next_pending.suffix_slot_count > 0) {
        pending_batch_draft_ = std::move(next_pending);
    }
}

void Loop::step_batched_decode() {
    runtime_.sync_pending_draft_prompt();
    for (std::size_t i = active_.size(); i-- > 0;) {
        if (!active_[i]->is_prefilling && is_request_cancelled(*active_[i]->req)) {
            finish_active(i, FinishReason::cancelled, false);
        }
    }
    std::vector<std::size_t> decode_indices;
    decode_indices.reserve(active_.size());
    for (std::size_t i = 0; i < active_.size(); ++i) {
        if (!active_[i]->is_prefilling) decode_indices.push_back(i);
    }
    if (decode_indices.empty()) {
        discard_pending_batch_draft();
        has_batch_prev_step_end_ = false;
        return;
    }

    bool any_forced_injected = false;
    std::vector<std::tuple<std::size_t, std::exception_ptr, FinishReason>> forced_removals;
    for (std::size_t active_index : decode_indices) {
        ActiveReq& active_req = *active_[active_index];
        bool keep_going = true;
        FinishReason reason = FinishReason::length;
        try {
            if (try_inject_forced_close(active_req, reason, keep_going)) {
                any_forced_injected = true;
                if (!keep_going) {
                    invalidate_pending_batch_draft_slot(active_req.slot_id);
                    forced_removals.emplace_back(active_index, nullptr, reason);
                }
            }
        } catch (...) {
            any_forced_injected = true;
            invalidate_pending_batch_draft_slot(active_req.slot_id);
            forced_removals.emplace_back(active_index, std::current_exception(),
                                         FinishReason::stop);
        }
    }
    if (!forced_removals.empty()) {
        std::sort(forced_removals.begin(), forced_removals.end(),
                  [](const auto& lhs, const auto& rhs) {
                      return std::get<0>(lhs) > std::get<0>(rhs);
                  });
        for (const auto& [active_index, err_ptr, reason] : forced_removals) {
            if (active_index >= active_.size()) continue;
            if (err_ptr) fail_active(active_index, err_ptr);
            else finish_active(active_index, reason, reason != FinishReason::cancelled);
        }
    }
    if (any_forced_injected) {
        decode_indices.clear();
        for (std::size_t i = 0; i < active_.size(); ++i) {
            if (!active_[i]->is_prefilling) decode_indices.push_back(i);
        }
        if (decode_indices.empty()) {
            discard_pending_batch_draft();
            return;
        }
    }

    if (!batch_draft_policy_.is_configured()) {
        batch_draft_policy_.configure(batch_spec_.has_offloaded_experts);
    }

    const int active_decode_count = static_cast<int>(decode_indices.size());
    const int bucket_slots = models::pick_slot_bucket(active_decode_count, batch_spec_.max_slots);
    const int page_tokens = kv_pool_.config().page_tokens;
    const draft::SlotCaps slot_caps = drafter_ ? drafter_->slot_caps() : draft::SlotCaps{};
    const int drafter_max_tokens = drafter_ ? drafter_->max_tokens() : 0;
    const int max_verify_rows = models::floor_verify_bucket_rows(
        std::min(batch_spec_.max_spec_verify_rows, models::k_max_spec_verify_rows));
    const int eff_verify_cap = spec::effective_verify_row_cap(
        active_decode_count, max_verify_rows, batch_spec_.has_offloaded_experts);
    const int max_neural_slots =
        std::min(batch_spec_.max_neural_spec_slots, slot_caps.max_neural_slots);
    const int max_suffix_slots =
        std::min(batch_spec_.max_suffix_spec_slots, slot_caps.max_suffix_slots);
    const bool allow_spec = cfg_.use_multi_slot_spec && drafter_ != nullptr &&
                            drafter_max_tokens > 0 && eff_verify_cap > active_decode_count &&
                            !(active_decode_count >= 2 &&
                              batch_draft_policy_.is_batch_spec_paused());
    constexpr int k_batch_suffix_burst_tokens = 12;
    const int suffix_max_tokens =
        (max_suffix_slots > 0 && eff_verify_cap > active_decode_count)
            ? std::max(drafter_max_tokens,
                       std::min(k_batch_suffix_burst_tokens, eff_verify_cap - active_decode_count))
            : drafter_max_tokens;

    std::array<int, models::k_max_active_slots> max_allowed_drafts{};
    std::array<bool, models::k_max_active_slots> neural_eligible{};
    std::array<bool, models::k_max_active_slots> suffix_eligible{};
    bool any_neural_eligible = false;
    bool any_suffix_eligible = false;
    bool wants_reanchor = false;
    for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
        const auto didx = static_cast<std::size_t>(decode_index);
        const ActiveReq& active_req = *active_[decode_indices[didx]];
        spec::SpecGate& slot_gate = (active_decode_count == 1)
                                           ? spec_gate_.lone(active_req.slot_id, active_req.req->id)
                                           : spec_gate_.slot(active_req.slot_id, active_req.req->id);
        const int cap_limit = (active_req.slot_id >= 0 && active_req.slot_id < max_suffix_slots)
                                  ? suffix_max_tokens
                                  : drafter_max_tokens;
        const bool slot_allow_spec = allow_spec && slot_gate.should_speculate();
        const int raw_cap_tokens =
            slot_allow_spec
                ? max_slot_draft_tokens(active_req, active_decode_count, max_verify_rows, cap_limit)
                : 0;
        const int cap_tokens =
            raw_cap_tokens > 0 ? slot_gate.pick_draft_depth(raw_cap_tokens) : 0;
        max_allowed_drafts[didx] = cap_tokens;
        if (active_req.slot_id >= 0 && active_req.slot_id < max_neural_slots) {
            if (cap_tokens > 0) {
                if (active_req.neural_synced_pos == active_req.seq_tokens) {
                    neural_eligible[didx] = true;
                    any_neural_eligible = true;
                } else {
                    wants_reanchor = true;
                }
            } else if (allow_spec && slot_gate.is_probing_plain() &&
                       active_req.neural_synced_pos == active_req.seq_tokens) {
                wants_reanchor = true;
            }
        }
        if (cap_tokens > 0 && active_req.slot_id >= 0 && active_req.slot_id < max_suffix_slots) {
            suffix_eligible[didx] = true;
            any_suffix_eligible = true;
        }
    }

    const int stride_tokens = std::max(1, suffix_max_tokens);
    BatchDraftProposals proposals{};
    proposals.stride_tokens = stride_tokens;
    if (allow_spec) {
        proposals.tokens.assign(static_cast<std::size_t>(active_decode_count * stride_tokens), 0);
        proposals.confidences.assign(static_cast<std::size_t>(active_decode_count * stride_tokens),
                                     0.0f);
    }

    const int bitmask_words = kernels::head::bitmask_words(runtime_.vocab_size());
    const int bitmask_stride_words = kernels::head::bitmask_stride_words(runtime_.vocab_size());

    std::array<GrammarBitmaskView, models::k_max_active_slots> acquired_bitmasks{};
    std::vector<std::tuple<std::size_t, int32_t, std::exception_ptr>> acquire_errors;
    for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
        const auto didx = static_cast<std::size_t>(decode_index);
        const std::size_t active_index = decode_indices[didx];
        const ActiveReq& active_req = *active_[active_index];
        TokenConstraint* const constraint = active_req.req->sampling.constraint.get();
        if (constraint == nullptr) continue;
        if (constraint->is_active() && bitmask_words > 0) {
            try {
                acquired_bitmasks[didx] = ensure_grammar_worker().acquire(
                    active_req.slot_id, active_req.req->id, active_req.seq_tokens, constraint,
                    bitmask_words, bitmask_stride_words);
            } catch (...) {
                acquire_errors.emplace_back(active_index, active_req.slot_id,
                                            std::current_exception());
            }
        } else if (grammar_worker_ != nullptr) {
            grammar_worker_->cancel_slot(active_req.slot_id);
        }
    }
    if (!acquire_errors.empty()) {
        std::sort(acquire_errors.begin(), acquire_errors.end(),
                  [](const auto& lhs, const auto& rhs) {
                      return std::get<0>(lhs) > std::get<0>(rhs);
                  });
        for (const auto& [active_index, slot_id, err_ptr] : acquire_errors) {
            invalidate_pending_batch_draft_slot(slot_id);
            if (active_index < active_.size()) fail_active(active_index, err_ptr);
        }
        return;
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

    models::DeviceDraftSource dev_drafts{};
    dev_drafts.slot_src_idx.fill(-1);
    bool used_device_draft = false;
    bool used_batch_tree = false;
    int batch_tree_nodes = 0;

    if (allow_spec && batch_spec_.supports_batch_trees && drafter_ != nullptr &&
        pending_batch_draft_.handle.pending && pending_batch_draft_.handle.has_slot_trees &&
        pending_batch_draft_.handle.slot_trees_dev != nullptr &&
        pending_batch_draft_.handle.tree_nodes >= 4 && pending_batch_draft_.slot_count > 0) {
        const int pending_tree_nodes = pending_batch_draft_.handle.tree_nodes;
        std::array<int8_t, models::k_max_active_slots> matched_batch_idx{};
        matched_batch_idx.fill(-1);
        bool can_tree_reap =
            (active_decode_count >= 2 && active_decode_count <= kernels::k_max_batch_tree_slots &&
             active_decode_count * pending_tree_nodes <= eff_verify_cap);

        for (int decode_index = 0; can_tree_reap && decode_index < active_decode_count;
             ++decode_index) {
            const auto didx = static_cast<std::size_t>(decode_index);
            const ActiveReq& active_req = *active_[decode_indices[didx]];
            if (!neural_eligible[didx] || max_allowed_drafts[didx] < pending_tree_nodes - 1 ||
                models::wants_logprobs(active_req.req->sampling) ||
                !active_req.req->forced_owned.empty() ||
                active_req.req->sampling.has_penalties() ||
                !active_req.req->sampling.logit_bias.empty()) {
                can_tree_reap = false;
                break;
            }
            TokenConstraint* const constraint = active_req.req->sampling.constraint.get();
            if (constraint != nullptr &&
                (constraint->is_active() || !constraint->pending_forced_tokens().empty() ||
                 constraint->may_activate_within(pending_tree_nodes - 1))) {
                can_tree_reap = false;
                break;
            }
            const int32_t anchor_token =
                active_req.all_tokens.empty() ? 0 : active_req.all_tokens.back();
            for (int si = 0; si < pending_batch_draft_.suffix_slot_count; ++si) {
                const auto su = static_cast<std::size_t>(si);
                if (pending_batch_draft_.suffix_slot_ids[su] == active_req.slot_id &&
                    pending_batch_draft_.suffix_anchor_tokens[su] == anchor_token &&
                    pending_batch_draft_.suffix_seq_tokens[su] == active_req.seq_tokens &&
                    pending_batch_draft_.suffix_strong[su] &&
                    pending_batch_draft_.suffix_counts[su] > 0) {
                    can_tree_reap = false;
                    break;
                }
            }
            if (!can_tree_reap) break;
            int found_pidx = -1;
            for (int pi = 0; pi < pending_batch_draft_.slot_count; ++pi) {
                const auto pu = static_cast<std::size_t>(pi);
                if (pending_batch_draft_.slot_ids[pu] == active_req.slot_id &&
                    pending_batch_draft_.anchor_tokens[pu] == anchor_token &&
                    pending_batch_draft_.seq_tokens[pu] == active_req.seq_tokens) {
                    found_pidx = pi;
                    break;
                }
            }
            if (found_pidx < 0 || found_pidx >= draft::k_max_handle_slots) {
                can_tree_reap = false;
                break;
            }
            const int8_t bidx =
                pending_batch_draft_.handle.request_to_batch_idx[static_cast<std::size_t>(found_pidx)];
            if (bidx < 0) {
                can_tree_reap = false;
                break;
            }
            matched_batch_idx[didx] = bidx;
        }

        if (can_tree_reap) {
            const PendingBatchDraft pending = std::move(pending_batch_draft_);
            pending_batch_draft_ = {};
            drafter_->consume_pending_device_draft(pending.handle, runtime_.stream());
            dev_drafts.slot_trees_dev =
                static_cast<const kernels::TreeSpec*>(pending.handle.slot_trees_dev);
            dev_drafts.use_trees = true;
            for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
                const auto didx = static_cast<std::size_t>(decode_index);
                dev_drafts.slot_src_idx[didx] = matched_batch_idx[didx];
            }
            used_device_draft = true;
            used_batch_tree = true;
            batch_tree_nodes = pending_tree_nodes;
        }
    }

    if (!used_device_draft && allow_spec && batch_spec_.supports_device_drafts &&
        drafter_ != nullptr && pending_batch_draft_.handle.pending &&
        !pending_batch_draft_.handle.has_slot_trees &&
        pending_batch_draft_.handle.draft_tokens_dev != nullptr &&
        pending_batch_draft_.handle.max_draft_tokens > 0 &&
        pending_batch_draft_.slot_count > 0 && pending_batch_draft_.slot_stride_tokens > 0) {
        std::array<int8_t, models::k_max_active_slots> matched_batch_idx{};
        matched_batch_idx.fill(-1);
        std::array<int, models::k_max_active_slots> matched_suffix_idx{};
        matched_suffix_idx.fill(-1);
        bool can_device_reap = true;
        int device_neural_count = 0;

        for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
            const auto didx = static_cast<std::size_t>(decode_index);
            const ActiveReq& active_req = *active_[decode_indices[didx]];
            const spec::SpecGate& slot_gate = spec_gate_.slot_policy(active_req.slot_id);
            if (neural_eligible[didx] && slot_gate.has_confidence_early_stop()) {
                can_device_reap = false;
                break;
            }
            TokenConstraint* const constraint = active_req.req->sampling.constraint.get();
            if (constraint != nullptr &&
                (constraint->is_active() || !constraint->pending_forced_tokens().empty() ||
                 constraint->may_activate_within(pending_batch_draft_.handle.max_draft_tokens))) {
                can_device_reap = false;
                break;
            }
            const int32_t anchor_token =
                active_req.all_tokens.empty() ? 0 : active_req.all_tokens.back();
            int sfx_idx = -1;
            for (int si = 0; si < pending_batch_draft_.suffix_slot_count; ++si) {
                const auto su = static_cast<std::size_t>(si);
                if (pending_batch_draft_.suffix_slot_ids[su] == active_req.slot_id &&
                    pending_batch_draft_.suffix_anchor_tokens[su] == anchor_token &&
                    pending_batch_draft_.suffix_seq_tokens[su] == active_req.seq_tokens) {
                    sfx_idx = si;
                    break;
                }
            }
            if (sfx_idx >= 0) {
                const auto su = static_cast<std::size_t>(sfx_idx);
                if (pending_batch_draft_.suffix_strong[su] &&
                    pending_batch_draft_.suffix_counts[su] > 0) {
                    matched_suffix_idx[didx] = sfx_idx;
                    continue;
                }
                if (pending_batch_draft_.suffix_counts[su] > 0 && neural_eligible[didx]) {
                    const std::size_t sfx_off =
                        su * static_cast<std::size_t>(pending_batch_draft_.slot_stride_tokens);
                    if (expected_accept_sum(pending_batch_draft_.suffix_confs.data() + sfx_off,
                                            pending_batch_draft_.suffix_counts[su]) >= 2.0) {
                        can_device_reap = false;
                        break;
                    }
                }
            }
            if (!neural_eligible[didx]) continue;
            int found_pidx = -1;
            for (int pi = 0; pi < pending_batch_draft_.slot_count; ++pi) {
                const auto pu = static_cast<std::size_t>(pi);
                if (pending_batch_draft_.slot_ids[pu] == active_req.slot_id &&
                    pending_batch_draft_.anchor_tokens[pu] == anchor_token &&
                    pending_batch_draft_.seq_tokens[pu] == active_req.seq_tokens) {
                    found_pidx = pi;
                    break;
                }
            }
            if (found_pidx < 0 || found_pidx >= draft::k_max_handle_slots) {
                can_device_reap = false;
                break;
            }
            const int8_t bidx =
                pending_batch_draft_.handle.request_to_batch_idx[static_cast<std::size_t>(found_pidx)];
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
            drafter_->consume_pending_device_draft(pending.handle, runtime_.stream());
            dev_drafts.tokens_dev = pending.handle.draft_tokens_dev;
            dev_drafts.stride_tokens = pending.handle.draft_stride_tokens;
            const std::array<int32_t, 16> zero_toks{};
            std::array<float, 16> slot_confs{};
            for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
                const auto didx = static_cast<std::size_t>(decode_index);
                if (matched_suffix_idx[didx] >= 0) {
                    const auto su = static_cast<std::size_t>(matched_suffix_idx[didx]);
                    const int draft_count = std::clamp(
                        pending.suffix_counts[su], 0,
                        std::min({max_allowed_drafts[didx], pending.slot_stride_tokens,
                                  proposals.stride_tokens}));
                    const std::size_t src_offset =
                        su * static_cast<std::size_t>(pending.slot_stride_tokens);
                    proposals.assign_slot(decode_index, pending.suffix_tokens.data() + src_offset,
                                          pending.suffix_confs.data() + src_offset, draft_count,
                                          false, true);
                } else if (matched_batch_idx[didx] >= 0) {
                    const ActiveReq& active_req = *active_[decode_indices[didx]];
                    const int bidx = matched_batch_idx[didx];
                    const int handle_slot_drafts =
                        (pending.handle.has_slot_draft_counts && bidx < draft::k_max_handle_slots)
                            ? static_cast<int>(
                                  pending.handle.draft_counts[static_cast<std::size_t>(bidx)])
                            : pending.handle.max_draft_tokens;
                    const int draft_count = std::clamp(
                        std::min(handle_slot_drafts, drafter_max_tokens), 0,
                        std::min({max_allowed_drafts[didx], proposals.stride_tokens, 16}));
                    slot_confs.fill(active_req.slot_accept_rate());
                    proposals.assign_slot(decode_index, zero_toks.data(), slot_confs.data(),
                                          draft_count, true, false);
                    dev_drafts.slot_src_idx[didx] = matched_batch_idx[didx];
                }
            }
            used_device_draft = true;
        }
    }

    if (!used_device_draft) {
        const int matched_pending = reap_pending_batch_draft(
            decode_indices, neural_eligible, max_allowed_drafts, allow_spec, proposals);
        if (allow_spec) {
            (void)matched_pending;
            const int fresh_tree_nodes = batch_tree_nodes_for_slots(
                decode_indices, max_neural_slots, eff_verify_cap, drafter_max_tokens,
                max_allowed_drafts.data(), nullptr);
            bool try_fresh_tree = (fresh_tree_nodes >= 4);
            for (int decode_index = 0; try_fresh_tree && decode_index < active_decode_count;
                 ++decode_index) {
                const auto didx = static_cast<std::size_t>(decode_index);
                if (proposals.has_suffix[didx] || proposals.has_neural[didx]) {
                    try_fresh_tree = false;
                }
            }
            if (try_fresh_tree) {
                std::vector<draft::ProposeSlot> tree_slots;
                tree_slots.reserve(static_cast<std::size_t>(active_decode_count));
                for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
                    const ActiveReq& active_req = *active_[decode_indices[static_cast<std::size_t>(decode_index)]];
                    draft::ProposeSlot ps = make_propose_slot(active_req, fresh_tree_nodes - 1);
                    ps.want_tree = true;
                    tree_slots.push_back(ps);
                }
                const draft::BatchProposeHandle th = drafter_->propose_slots_begin(
                    draft::Source::neural, tree_slots, std::min(eff_verify_cap, 32),
                    runtime_.stream());
                if (th.pending && th.has_slot_trees && th.slot_trees_dev != nullptr &&
                    th.tree_nodes >= 4) {
                    bool all_mapped = true;
                    for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
                        const auto didx = static_cast<std::size_t>(decode_index);
                        if (didx >= draft::k_max_handle_slots ||
                            th.request_to_batch_idx[didx] < 0) {
                            all_mapped = false;
                            break;
                        }
                    }
                    drafter_->consume_pending_device_draft(th, runtime_.stream());
                    if (all_mapped) {
                        dev_drafts.slot_trees_dev =
                            static_cast<const kernels::TreeSpec*>(th.slot_trees_dev);
                        dev_drafts.use_trees = true;
                        for (int decode_index = 0; decode_index < active_decode_count;
                             ++decode_index) {
                            const auto didx = static_cast<std::size_t>(decode_index);
                            dev_drafts.slot_src_idx[didx] = th.request_to_batch_idx[didx];
                        }
                        used_device_draft = true;
                        used_batch_tree = true;
                        batch_tree_nodes = th.tree_nodes;
                    }
                } else if (th.pending) {
                    drafter_->consume_pending_device_draft(th, runtime_.stream());
                }
            }
            if (!used_batch_tree) {
                for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
                    const auto didx = static_cast<std::size_t>(decode_index);
                    if (proposals.counts[didx] <= 0) continue;
                    TokenConstraint* const constraint =
                        active_[decode_indices[didx]]->req->sampling.constraint.get();
                    if (constraint == nullptr) continue;
                    const std::size_t slot_offset =
                        static_cast<std::size_t>(decode_index * stride_tokens);
                    const int clipped_tokens = spec::clip_constrained_draft(
                        constraint,
                        std::span<const int32_t>(proposals.tokens.data() + slot_offset,
                                                 static_cast<std::size_t>(proposals.counts[didx])));
                    proposals.counts[didx] = clipped_tokens;
                    if (clipped_tokens == 0) {
                        proposals.has_neural[didx] = false;
                        proposals.has_suffix[didx] = false;
                    }
                }
                collect_batch_proposals(decode_indices, neural_eligible, suffix_eligible,
                                        max_allowed_drafts, any_neural_eligible,
                                        any_suffix_eligible, eff_verify_cap, proposals);
            }
        }
    }

    spec::BatchWindowPlan window_plan{};
    std::array<int32_t, models::k_max_active_slots> chosen_draft_counts{};
    std::vector<int32_t> draft_tokens_flat;
    if (used_batch_tree) {
        window_plan.use_spec = true;
        window_plan.total_rows = active_decode_count * batch_tree_nodes;
        window_plan.verify_bucket_rows =
            models::pick_verify_bucket_rows(std::max(window_plan.total_rows, bucket_slots));
        for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
            const auto didx = static_cast<std::size_t>(decode_index);
            chosen_draft_counts[didx] = batch_tree_nodes - 1;
            window_plan.chosen_drafts[didx] = batch_tree_nodes - 1;
        }
    } else {
        if (active_decode_count >= 2 && allow_spec) {
            if (!batch_spec_.supports_batch_trees) {
                perf::state().record_batch_tree(false, "unsupported", false);
            } else if (drafter_ == nullptr || !drafter_->supports_tree_mode()) {
                perf::state().record_batch_tree(false, "no_tree_drafter", false);
            } else if (active_decode_count > kernels::k_max_batch_tree_slots) {
                perf::state().record_batch_tree(false, "slot_cap", false);
            }
        }
        bool any_warming_candidate = false;
        std::array<spec::SlotDraftCandidate, models::k_max_active_slots> candidates{};
        for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
            const auto didx = static_cast<std::size_t>(decode_index);
            const ActiveReq& active_req = *active_[decode_indices[didx]];
            const spec::SpecGate& slot_gate = spec_gate_.slot_policy(active_req.slot_id);
            int draft_count = proposals.counts[didx];
            const std::size_t slot_conf_offset =
                static_cast<std::size_t>(decode_index * stride_tokens);
            const float* slot_conf_ptr =
                (allow_spec && draft_count > 0 && !proposals.confidences.empty() &&
                 slot_conf_offset + static_cast<std::size_t>(draft_count) <=
                     proposals.confidences.size())
                    ? (proposals.confidences.data() + slot_conf_offset)
                    : nullptr;
            if (slot_conf_ptr != nullptr && slot_gate.has_confidence_early_stop()) {
                draft_count = slot_gate.trim_draft_by_confidence(
                    std::span<const float>(slot_conf_ptr, static_cast<std::size_t>(draft_count)),
                    max_allowed_drafts[didx]);
                proposals.counts[didx] = draft_count;
                if (draft_count == 0) {
                    proposals.has_neural[didx] = false;
                    proposals.has_suffix[didx] = false;
                }
            }
            if (allow_spec && draft_count > 0 &&
                (slot_gate.is_warming() || slot_gate.is_confirming())) {
                any_warming_candidate = true;
            }
            candidates[didx] = spec::SlotDraftCandidate{
                .slot_id = active_req.slot_id,
                .max_allowed_drafts = max_allowed_drafts[didx],
                .proposed_count = draft_count,
                .has_neural = proposals.has_neural[didx],
                .has_suffix = proposals.has_suffix[didx],
                .step_probs = (draft_count > 0) ? slot_conf_ptr : nullptr,
            };
        }

        const auto cand_span = std::span<const spec::SlotDraftCandidate>(
            candidates.data(), static_cast<std::size_t>(active_decode_count));
        window_plan =
            allow_spec ? spec::plan_batch_window(cand_span, max_verify_rows,
                                                 batch_spec_.has_offloaded_experts, 0.15f,
                                                 batch_spec_.max_slots, &batch_draft_policy_)
                       : spec::BatchWindowPlan{.total_rows = active_decode_count};
        if (allow_spec && !window_plan.use_spec && any_warming_candidate) {
            window_plan = spec::plan_batch_window(cand_span, max_verify_rows,
                                                  batch_spec_.has_offloaded_experts, 0.15f,
                                                  batch_spec_.max_slots, nullptr);
        }

        if (window_plan.use_spec) {
            draft_tokens_flat.reserve(static_cast<std::size_t>(
                std::max(0, window_plan.total_rows - active_decode_count)));
            for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
                const auto didx = static_cast<std::size_t>(decode_index);
                const int draft_count =
                    std::clamp(window_plan.chosen_drafts[didx], 0, proposals.counts[didx]);
                chosen_draft_counts[didx] = draft_count;
                if (draft_count > 0) {
                    const int32_t* slot_tokens =
                        proposals.tokens.data() +
                        static_cast<std::size_t>(decode_index * stride_tokens);
                    draft_tokens_flat.insert(draft_tokens_flat.end(), slot_tokens,
                                             slot_tokens + draft_count);
                }
            }
        }
    }

    for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
        const auto didx = static_cast<std::size_t>(decode_index);
        ActiveReq& active_req = *active_[decode_indices[didx]];
        const int start_pos_tokens = std::max(0, active_req.seq_tokens - 1);
        if (!ensure_sealkv_private_page(active_req,
                                        start_pos_tokens + 1 + chosen_draft_counts[didx])) {
            if (active_.size() == 1) finish_active(0, FinishReason::ctx_limit, true);
            else preempt_one_victim();
            return;
        }
    }

    std::vector<KvStepReserveRequest> reserve_reqs;
    reserve_reqs.reserve(static_cast<std::size_t>(active_decode_count));
    auto build_reserve_reqs = [&] {
        reserve_reqs.clear();
        for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
            const auto didx = static_cast<std::size_t>(decode_index);
            const ActiveReq& active_req = *active_[decode_indices[didx]];
            const int current_pages =
                static_cast<int>(kv_pool_.slot_pages(active_req.slot_id).size());
            const int start_pos_tokens = std::max(0, active_req.seq_tokens - 1);
            const int needed_pages =
                math::ceil_div(start_pos_tokens + 1 + chosen_draft_counts[didx], page_tokens);
            reserve_reqs.push_back(KvStepReserveRequest{
                active_req.slot_id, std::max(0, needed_pages - current_pages)});
        }
    };
    build_reserve_reqs();
    std::vector<KvStepAllocation> allocs;
    if (!ensure_pages_for_step(reserve_reqs, allocs)) {
        bool recovered = false;
        if (window_plan.use_spec) {
            window_plan.use_spec = false;
            batch_tree_nodes = 0;
            draft_tokens_flat.clear();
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
            return;
        }
    }

    std::array<int, models::k_max_active_slots> new_pages_per_slot{};
    std::array<int32_t, models::k_max_active_slots> single_new_page_id{};
    std::array<int32_t, models::k_max_active_slots> single_new_logical_page{};
    single_new_page_id.fill(-1);
    single_new_logical_page.fill(-1);
    for (const KvStepAllocation& alloc : allocs) {
        for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
            const auto didx = static_cast<std::size_t>(decode_index);
            if (active_[decode_indices[didx]]->slot_id == alloc.slot_id) {
                ++new_pages_per_slot[didx];
                single_new_page_id[didx] = alloc.page_id;
                single_new_logical_page[didx] = alloc.logical_page_idx;
                break;
            }
        }
    }

    std::array<models::SlotInput, models::k_max_active_slots> slot_inputs{};
    std::array<models::SlotSampling, models::k_max_active_slots> slot_sampling{};
    const uint32_t* bitmasks_host_ptr = nullptr;
    bool any_bitmask = false;

    int row_cursor = 0;
    for (int decode_index = 0; decode_index < active_decode_count; ++decode_index) {
        const auto didx = static_cast<std::size_t>(decode_index);
        ActiveReq& active_req = *active_[decode_indices[didx]];
        if (new_pages_per_slot[didx] >= 2) {
            sync_slot_pages(active_req.slot_id);
            single_new_page_id[didx] = -1;
            single_new_logical_page[didx] = -1;
        }
        const int draft_tokens = chosen_draft_counts[didx];
        slot_inputs[didx] = models::SlotInput{
            .slot_id = active_req.slot_id,
            .token_id = active_req.all_tokens.empty() ? 0 : active_req.all_tokens.back(),
            .seq_tokens = std::max(0, active_req.seq_tokens - 1),
            .new_page_id = single_new_page_id[didx],
            .new_logical_page = single_new_logical_page[didx],
            .draft_tokens = draft_tokens,
            .offset_rows = row_cursor,
        };
        row_cursor += 1 + draft_tokens;

        models::SlotSampling sampling_cfg = build_slot_sampling(active_req, window_plan.use_spec);
        const GrammarBitmaskView& mask_view = acquired_bitmasks[didx];
        if (sampling_cfg.has_bitmask && mask_view.has_mask && mask_view.words != nullptr &&
            bitmask_words > 0) {
            if (active_decode_count == 1 && mask_view.stride_words == bitmask_stride_words) {
                bitmasks_host_ptr = mask_view.words;
                any_bitmask = true;
            } else {
                if (!any_bitmask) {
                    const std::size_t required_words =
                        static_cast<std::size_t>(active_decode_count) *
                        static_cast<std::size_t>(bitmask_stride_words);
                    if (packed_grammar_bitmasks_.size() < required_words) {
                        packed_grammar_bitmasks_.resize(required_words, 0xFFFFFFFFu);
                    }
                    std::fill_n(packed_grammar_bitmasks_.data(), required_words, 0xFFFFFFFFu);
                    bitmasks_host_ptr = packed_grammar_bitmasks_.data();
                    any_bitmask = true;
                }
                std::copy_n(mask_view.words, bitmask_words,
                            packed_grammar_bitmasks_.data() +
                                didx * static_cast<std::size_t>(bitmask_stride_words));
            }
        } else {
            sampling_cfg.has_bitmask = false;
        }
        slot_sampling[didx] = sampling_cfg;
    }

    const int verify_bucket_rows =
        window_plan.use_spec
            ? std::min(models::pick_verify_bucket_rows(std::max(row_cursor, bucket_slots)),
                       max_verify_rows)
            : 0;
    const bool record_taps = drafter_ != nullptr && drafter_->has_taps() &&
                             (any_neural_eligible || wants_reanchor);

    const auto step_t0 = now();
    const models::BatchResult batch_result = runtime_.step_batch(models::BatchRequest{
        .bucket_slots = bucket_slots,
        .verify_bucket_rows = verify_bucket_rows,
        .active_slots = active_decode_count,
        .total_rows = row_cursor,
        .slots = std::span<const models::SlotInput>(slot_inputs.data(),
                                                    static_cast<std::size_t>(bucket_slots)),
        .sampling = std::span<const models::SlotSampling>(slot_sampling.data(),
                                                          static_cast<std::size_t>(bucket_slots)),
        .draft_token_ids = draft_tokens_flat,
        .dev_drafts = dev_drafts,
        .bitmasks_host = any_bitmask ? bitmasks_host_ptr : nullptr,
        .bitmask_stride_words = any_bitmask ? bitmask_stride_words : 0,
        .record_taps = record_taps,
        .allow_graph = true,
    });
    const auto step_t1 = now();
    double gate_step_ms = 0.0;
    if (!batch_result.was_graph_capture) {
        const double exec_ms =
            std::chrono::duration<double, std::milli>(step_t1 - step_t0).count();
        constexpr double k_min_gate_timing_ms = 0.05;
        if (exec_ms >= k_min_gate_timing_ms) gate_step_ms = exec_ms;
        double round_ms = (verify_bucket_rows > 0 && exec_ms >= 0.5) ? (exec_ms + 2.5) : exec_ms;
        if (has_batch_prev_step_end_) {
            const double full_ms =
                std::chrono::duration<double, std::milli>(step_t1 - batch_prev_step_end_).count();
            if (full_ms >= exec_ms && full_ms <= exec_ms + 20.0) {
                round_ms = full_ms;
            }
        }
        if (round_ms >= k_min_gate_timing_ms) {
            const int observed_rows = verify_bucket_rows > 0 ? verify_bucket_rows : bucket_slots;
            batch_draft_policy_.observe_cost(observed_rows, round_ms);
        }
    }
    batch_prev_step_end_ = step_t1;
    has_batch_prev_step_end_ = true;

    commit_batch_results(decode_indices, slot_inputs, batch_result, window_plan.use_spec,
                         used_batch_tree ? batch_tree_nodes : 0, record_taps, max_neural_slots,
                         max_suffix_slots, max_verify_rows, drafter_max_tokens, stride_tokens,
                         gate_step_ms);
}

}  // namespace seppia::engine
