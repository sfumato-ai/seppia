#include "engine/loop.h"

#include "core/math.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace seppia::engine {
namespace {

bool is_stop_id(int32_t tok, std::span<const int32_t> stops) noexcept {
    for (int32_t s : stops) {
        if (tok == s) return true;
    }
    return false;
}

double expected_accept_sum(const float* probs, int count) noexcept {
    if (probs == nullptr || count <= 0) return 0.0;
    double sum = 0.0;
    double joint = 1.0;
    for (int i = 0; i < count; ++i) {
        joint *= static_cast<double>(std::clamp(probs[i], 0.0f, 1.0f));
        sum += joint;
    }
    return sum;
}

int max_verify_bucket_le(int cap) noexcept {
    int best = 0;
    for (int b : models::k_verify_bucket_rows) {
        if (b <= cap) best = b;
    }
    return best;
}

}  // namespace

void Loop::discard_pending_batch_draft() noexcept { pending_batch_draft_ = {}; }

void Loop::release_idle_slot0() noexcept {
    if (!idle_slot0_.active) return;
    idle_slot0_ = {};
    try {
        kv_pool_.release_slot(0);
    } catch (...) {
    }
    reset_slot_and_drafter(0);
}

bool Loop::try_admit_idle_slot0(const std::shared_ptr<Request>& req,
                                std::vector<int32_t>& full_tokens) {
    if (!idle_slot0_.active) return false;
    if (!active_.empty() || cfg_.cache_isolation == tier::CacheIsolation::off) {
        release_idle_slot0();
        return false;
    }
    const uint64_t eff_tenant =
        cfg_.cache_isolation == tier::CacheIsolation::tenant ? req->tenant_ns : 0ULL;
    const std::size_t n_cached = idle_slot0_.tokens.size();
    bool matches = (eff_tenant == idle_slot0_.tenant_ns) && (full_tokens.size() > n_cached) &&
                   std::equal(idle_slot0_.tokens.begin(), idle_slot0_.tokens.end(),
                              full_tokens.begin());
    if (matches && (!idle_slot0_.image_digests.empty() || !req->image_digests.empty())) {
        std::size_t prefix_imgs = 0;
        for (const auto& img : req->image_digests) {
            if (img.start_token >= static_cast<int>(n_cached)) break;
            if (img.start_token + img.token_count > static_cast<int>(n_cached) ||
                prefix_imgs >= idle_slot0_.image_digests.size()) {
                matches = false;
                break;
            }
            if (!(idle_slot0_.image_digests[prefix_imgs++] == img)) {
                matches = false;
                break;
            }
        }
        if (prefix_imgs != idle_slot0_.image_digests.size()) matches = false;
    }
    if (!matches) {
        release_idle_slot0();
        return false;
    }

    const int start_pos = static_cast<int>(n_cached);
    const int page_tokens = kv_pool_.config().page_tokens;
    const bool drafter_synced = idle_slot0_.drafter_synced;
    idle_slot0_ = {};

    kv_pool_.rebind_slot_request(0, req->id);
    sync_slot_pages(0);
    if (drafter_ != nullptr) {
        if (drafter_synced) {
            drafter_->retain_slot_prefix(0, start_pos, runtime_.stream());
        } else {
            drafter_->reset_slot(0, runtime_.stream());
        }
    }

    const std::vector<int32_t> pen_hist =
        plan::resume_penalties(req->prompt_ids, req->committed_gen, req->sampling.repeat_last_n);
    runtime_.set_slot_modifiers(0, req->sampling, pen_hist);

    auto ar = std::make_unique<ActiveReq>();
    ar->req = req;
    ar->slot_id = 0;
    ar->all_tokens = std::move(full_tokens);
    ar->target_prefill_tokens = static_cast<int>(ar->all_tokens.size());
    ar->prefill_pos = start_pos;
    ar->seq_tokens = start_pos;
    ar->kv_synced_tokens = start_pos;
    ar->highest_saved_split = (start_pos / page_tokens) * page_tokens;
    ar->neural_synced_pos = drafter_synced ? start_pos : -1;
    ar->suffix_synced_pos = start_pos;
    ar->is_prefilling = true;

    if (!req->billing_frozen) {
        req->stats.reused_tokens = start_pos;
        req->stats.reuse = ReuseMode::extend;
        req->billing_frozen = true;
    }
    if (drafter_ != nullptr && !drafter_synced && start_pos > 0) {
        drafter_->observe_slot(
            0, 0,
            std::span<const int32_t>(ar->all_tokens.data(), static_cast<std::size_t>(start_pos)),
            nullptr, runtime_.stream());
    }
    active_.push_back(std::move(ar));
    active_request_count_.store(static_cast<int>(active_.size()), std::memory_order_relaxed);
    return true;
}

bool Loop::step_solo_spec(ActiveReq& ar) {
    discard_pending_batch_draft();
    ar.solo_spec_tried = true;
    const int page_tokens = kv_pool_.config().page_tokens;
    int budget = ar.req->max_new_tokens - static_cast<int>(ar.req->committed_gen.size());
    if (!ar.req->forced_owned.empty()) {
        budget = std::min(budget, static_cast<int>(ar.req->forced_owned.size()) -
                                      static_cast<int>(ar.req->committed_gen.size()));
    }
    const int rem_ctx = runtime_.max_ctx_tokens() - ar.seq_tokens;
    if (budget > rem_ctx) {
        ar.hit_ctx_cap = true;
        budget = std::max(0, rem_ctx);
    }
    if (budget <= 0) return false;

    constexpr int k_solo_page_chunk = 16;
    int cur_pages = static_cast<int>(kv_pool_.slot_pages(ar.slot_id).size());
    int last_sealed_pages = ar.seq_tokens / page_tokens;
    const bool is_sealed_kv = kv::is_sealed(runtime_.kv_format());

    bool handoff_to_batch = false;
    bool hit_oom_ctx = false;
    models::SpecRoundHook hook{};
    hook.before_round = [&](int pos_tokens, int max_verify_tokens) -> bool {
        const int need_pages = math::ceil_div(pos_tokens + std::max(1, max_verify_tokens), page_tokens);
        if (need_pages > cur_pages) {
            const int exact_extra = need_pages - cur_pages;
            const int chunk_extra = std::max(exact_extra, k_solo_page_chunk);
            KvStepReserveRequest rreq{ar.slot_id, chunk_extra};
            std::vector<KvStepAllocation> allocs;
            if (!ensure_pages_for_step(std::span<const KvStepReserveRequest>(&rreq, 1), allocs)) {
                rreq.extra_pages = exact_extra;
                allocs.clear();
                if (!ensure_pages_for_step(std::span<const KvStepReserveRequest>(&rreq, 1), allocs)) {
                    hit_oom_ctx = true;
                    return false;
                }
            }
            cur_pages += static_cast<int>(allocs.size());
            sync_slot_pages(ar.slot_id);
            if (!runtime_.supports_paged_solo_spec() &&
                !is_identity_pages(kv_pool_.slot_pages(ar.slot_id))) {
                handoff_to_batch = true;
                return false;
            }
        }
        if (is_sealed_kv) ensure_sealkv_private_page(ar);
        return true;
    };
    hook.after_round = [&](int new_pos_tokens, std::span<const int32_t> committed) -> bool {
        if (!committed.empty()) {
            ar.seq_tokens = static_cast<int>(ar.all_tokens.size());
            used_ctx_tokens_.store(new_pos_tokens, std::memory_order_relaxed);
            const int full_pages = std::max(0, ar.seq_tokens - 1) / page_tokens;
            if (full_pages >= last_sealed_pages + k_solo_page_chunk) {
                seal_and_sync(ar);
                last_sealed_pages = full_pages;
            }
        }
        if (waiting_count_.load(std::memory_order_acquire) > 0) {
            handoff_to_batch = true;
            return false;
        }
        return true;
    };

    auto emit_cb = [&](std::span<const int32_t> chunk) -> bool {
        if (!chunk.empty() && !ar.req->saw_first_token) {
            const auto t1 = now();
            ar.req->stats.ttft_s = std::chrono::duration<double>(t1 - ar.req->submitted_at).count();
            ar.req->stats.prefill_s = ar.req->stats.ttft_s;
            ar.req->decode_t0 = t1;
            ar.req->saw_first_token = true;
        }
        ar.req->committed_gen.insert(ar.req->committed_gen.end(), chunk.begin(), chunk.end());
        ar.all_tokens.insert(ar.all_tokens.end(), chunk.begin(), chunk.end());
        ar.seq_tokens = static_cast<int>(ar.all_tokens.size());
        ar.req->rng_counter += chunk.size();
        return ar.req->on_tokens ? ar.req->on_tokens(chunk) : true;
    };

    const models::SpecStats dec = runtime_.run_spec_decode(
        ar.first_logits_dev, ar.seq_tokens, budget, ar.req->sampling, ar.req->stop_ids, *drafter_,
        emit_cb, ar.req->cancel, ar.req->prompt_ids, &hook);

    ar.req->stats.spec_rounds += dec.rounds;
    ar.req->stats.spec_accepted_tokens += dec.accepted_tokens;
    ar.req->stats.generated_tokens = static_cast<int>(ar.req->committed_gen.size());
    ar.kv_synced_tokens = std::max(0, ar.seq_tokens - 1);
    ar.neural_synced_pos = dec.drafter_synced ? ar.seq_tokens : -1;

    const int final_pages = static_cast<int>(kv_pool_.slot_pages(ar.slot_id).size());
    const int keep_pages = math::ceil_div(std::max(1, ar.seq_tokens), page_tokens);
    if (keep_pages < final_pages) {
        kv_pool_.trim_tail_pages(ar.slot_id, keep_pages);
        sync_slot_pages_trimmed(ar.slot_id, final_pages);
    }

    if (handoff_to_batch && !ar.req->cancel.is_requested() &&
        static_cast<int>(ar.req->committed_gen.size()) < ar.req->max_new_tokens &&
        dec.finish != FinishReason::stop && dec.finish != FinishReason::cancelled) {
        seal_and_sync(ar);
        return true;
    }

    FinishReason reason = hit_oom_ctx
                              ? FinishReason::ctx_limit
                              : ((ar.hit_ctx_cap && dec.finish == FinishReason::length)
                                     ? FinishReason::ctx_limit
                                     : dec.finish);
    finish_active(0, reason, reason != FinishReason::cancelled);
    return true;
}

bool Loop::commit_tokens(ActiveReq& ar, std::span<const int32_t> tokens,
                         std::span<const TokenLogprob> logprobs, FinishReason& out_reason) {
    if (tokens.empty()) return true;
    std::vector<int32_t> valid;
    std::vector<TokenLogprob> valid_lp;
    valid.reserve(tokens.size());
    bool keep_going = true;
    out_reason = FinishReason::length;

    for (std::size_t i = 0; i < tokens.size(); ++i) {
        if (ar.req->cancel.is_requested()) {
            out_reason = FinishReason::cancelled;
            keep_going = false;
            break;
        }
        const int32_t tok = tokens[i];
        if (ar.req->sampling.constraint != nullptr) {
            (void)ar.req->sampling.constraint->try_accept(tok);
            ar.req->sampling.constraint->commit();
        }
        valid.push_back(tok);
        if (i < logprobs.size()) valid_lp.push_back(logprobs[i]);
        ar.req->committed_gen.push_back(tok);
        ar.all_tokens.push_back(tok);
        ++ar.seq_tokens;

        if (is_stop_id(tok, ar.req->stop_ids)) {
            out_reason = FinishReason::stop;
            keep_going = false;
            break;
        }
        if (static_cast<int>(ar.req->committed_gen.size()) >= ar.req->max_new_tokens ||
            (!ar.req->forced_owned.empty() &&
             ar.req->committed_gen.size() >= ar.req->forced_owned.size())) {
            out_reason = ar.hit_ctx_cap ? FinishReason::ctx_limit : FinishReason::length;
            keep_going = false;
            break;
        }
        if (ar.seq_tokens >= runtime_.max_ctx_tokens()) {
            out_reason = FinishReason::ctx_limit;
            keep_going = false;
            break;
        }
    }

    if (!valid.empty()) {
        if (!ar.req->saw_first_token) {
            const auto t1 = now();
            ar.req->stats.ttft_s = std::chrono::duration<double>(t1 - ar.req->submitted_at).count();
            ar.req->stats.prefill_s = ar.req->stats.ttft_s;
            ar.req->decode_t0 = t1;
            ar.req->saw_first_token = true;
        }
        if (!valid_lp.empty() && ar.req->on_token_logprobs) {
            ar.req->on_token_logprobs(valid_lp);
        }
        if (ar.req->on_tokens && !ar.req->on_tokens(valid)) {
            out_reason = FinishReason::cancelled;
            keep_going = false;
        }
    }
    return keep_going;
}

void Loop::step_batched_decode() {
    std::vector<std::size_t> dec_indices;
    dec_indices.reserve(active_.size());
    for (std::size_t i = 0; i < active_.size(); ++i) {
        if (!active_[i]->is_prefilling) dec_indices.push_back(i);
    }
    if (dec_indices.empty()) {
        discard_pending_batch_draft();
        return;
    }

    const int n_dec = static_cast<int>(dec_indices.size());
    const int bucket_slots = models::pick_slot_bucket(n_dec);
    const int page_tokens = kv_pool_.config().page_tokens;
    const draft::SlotCaps caps = drafter_ ? drafter_->slot_caps() : draft::SlotCaps{};
    const int drafter_max_k = drafter_ ? drafter_->max_tokens() : 0;
    const int max_verify_rows = max_verify_bucket_le(batch_spec_.max_spec_verify_rows);
    const int max_neural = std::min(batch_spec_.max_neural_spec_slots, caps.max_neural_slots);
    const int max_suffix = std::min(batch_spec_.max_suffix_spec_slots, caps.max_suffix_slots);
    const bool allow_spec = cfg_.use_multi_slot_spec && drafter_ != nullptr && drafter_max_k > 0 &&
                            max_verify_rows > n_dec;

    const auto compute_max_allowed = [&](const ActiveReq& ar, int active_dec) noexcept -> int {
        if (!allow_spec || max_verify_rows <= active_dec) return 0;
        if (ar.req->sampling.logprobs) return 0;
        if (ar.req->sampling.constraint != nullptr &&
            (ar.req->sampling.constraint->is_active() ||
             ar.req->sampling.constraint->may_activate_mid_round())) {
            return 0;
        }
        int rem_gen = ar.req->max_new_tokens - static_cast<int>(ar.req->committed_gen.size());
        if (!ar.req->forced_owned.empty()) {
            rem_gen = std::min(rem_gen, static_cast<int>(ar.req->forced_owned.size()) -
                                            static_cast<int>(ar.req->committed_gen.size()));
        }
        const int rem_ctx = runtime_.max_ctx_tokens() - ar.seq_tokens;
        const int cap = std::min({drafter_max_k, rem_gen - 1, rem_ctx - 1, max_verify_rows - active_dec});
        return std::max(0, cap);
    };

    const auto make_propose_slot = [](const ActiveReq& ar, int max_k) noexcept -> draft::ProposeSlot {
        return draft::ProposeSlot{
            .slot_id = ar.slot_id,
            .anchor_token_id = ar.all_tokens.empty() ? 0 : ar.all_tokens.back(),
            .token_pos = ar.seq_tokens - 1,
            .max_draft_tokens = max_k,
            .temperature = ar.req->sampling.temperature,
            .top_k = ar.req->sampling.top_k.value_or(0),
            .top_p = ar.req->sampling.top_p,
            .min_p = ar.req->sampling.min_p,
            .softcap = 0.0f,
            .rng_seed = ar.req->resolved_seed,
            .rng_counter = ar.req->rng_counter,
            .has_gumbel_coupling = (ar.req->sampling.temperature > 0.0f),
        };
    };

    std::array<int, models::k_max_active_slots> max_allowed{};
    std::array<bool, models::k_max_active_slots> neural_eligible{};
    std::array<bool, models::k_max_active_slots> suffix_eligible{};
    bool any_neural_eligible = false;
    bool any_suffix_eligible = false;
    bool wants_reanchor = false;
    for (int i = 0; i < n_dec; ++i) {
        const ActiveReq& ar = *active_[dec_indices[static_cast<std::size_t>(i)]];
        const int cap = compute_max_allowed(ar, n_dec);
        max_allowed[static_cast<std::size_t>(i)] = cap;
        if (cap > 0 && ar.slot_id >= 0 && ar.slot_id < max_neural) {
            if (ar.neural_synced_pos == ar.seq_tokens) {
                neural_eligible[static_cast<std::size_t>(i)] = true;
                any_neural_eligible = true;
            } else {
                wants_reanchor = true;
            }
        }
        if (cap > 0 && ar.slot_id >= 0 && ar.slot_id < max_suffix) {
            suffix_eligible[static_cast<std::size_t>(i)] = true;
            any_suffix_eligible = true;
        }
    }

    const int stride = std::max(1, drafter_max_k);
    std::vector<int32_t> slot_prop_toks;
    std::vector<float> slot_prop_confs;
    std::array<int32_t, models::k_max_active_slots> slot_prop_cnts{};
    std::array<bool, models::k_max_active_slots> slot_has_neural{};
    std::array<bool, models::k_max_active_slots> slot_has_suffix{};
    if (allow_spec) {
        slot_prop_toks.assign(static_cast<std::size_t>(n_dec * stride), 0);
        slot_prop_confs.assign(static_cast<std::size_t>(n_dec * stride), 0.0f);
    }

    int matched_pending = 0;
    if (pending_batch_draft_.handle.pending) {
        const PendingBatchDraft p = pending_batch_draft_;
        pending_batch_draft_ = {};
        if (drafter_ != nullptr && p.count > 0 && p.stride > 0) {
            std::vector<int32_t> p_toks(static_cast<std::size_t>(p.count * p.stride), 0);
            std::vector<float> p_confs(static_cast<std::size_t>(p.count * p.stride), 0.0f);
            std::vector<int32_t> p_cnts(static_cast<std::size_t>(p.count), 0);
            drafter_->propose_slots_end(p.handle, p_toks, p_confs, p_cnts, p.stride,
                                        runtime_.stream());
            cost_model_.observe_draft(
                std::chrono::duration<double, std::milli>(now() - p.started_at).count());
            if (allow_spec) {
                for (int pi = 0; pi < p.count; ++pi) {
                    const int32_t sid = p.slot_ids[static_cast<std::size_t>(pi)];
                    for (int di = 0; di < n_dec; ++di) {
                        if (!neural_eligible[static_cast<std::size_t>(di)]) continue;
                        const ActiveReq& ar = *active_[dec_indices[static_cast<std::size_t>(di)]];
                        const int32_t anchor = ar.all_tokens.empty() ? 0 : ar.all_tokens.back();
                        if (ar.slot_id != sid || anchor != p.anchor_tokens[static_cast<std::size_t>(pi)] ||
                            ar.seq_tokens != p.seq_tokens[static_cast<std::size_t>(pi)]) {
                            continue;
                        }
                        const int cnt = std::clamp(p_cnts[static_cast<std::size_t>(pi)], 0,
                                                   std::min(max_allowed[static_cast<std::size_t>(di)],
                                                            std::min(p.stride, stride)));
                        slot_prop_cnts[static_cast<std::size_t>(di)] = cnt;
                        slot_has_neural[static_cast<std::size_t>(di)] = (cnt > 0);
                        if (cnt > 0) {
                            const int32_t* src_t =
                                p_toks.data() + static_cast<std::size_t>(pi * p.stride);
                            const float* src_c =
                                p_confs.data() + static_cast<std::size_t>(pi * p.stride);
                            int32_t* dst_t =
                                slot_prop_toks.data() + static_cast<std::size_t>(di * stride);
                            float* dst_c =
                                slot_prop_confs.data() + static_cast<std::size_t>(di * stride);
                            std::copy_n(src_t, cnt, dst_t);
                            std::copy_n(src_c, cnt, dst_c);
                        }
                        ++matched_pending;
                        break;
                    }
                }
            }
        }
    }

    if (allow_spec && any_neural_eligible && matched_pending == 0) {
        std::vector<draft::ProposeSlot> preqs;
        std::vector<int> preq_to_dec;
        preqs.reserve(static_cast<std::size_t>(n_dec));
        preq_to_dec.reserve(static_cast<std::size_t>(n_dec));
        for (int i = 0; i < n_dec; ++i) {
            if (!neural_eligible[static_cast<std::size_t>(i)]) continue;
            const ActiveReq& ar = *active_[dec_indices[static_cast<std::size_t>(i)]];
            preqs.push_back(make_propose_slot(ar, max_allowed[static_cast<std::size_t>(i)]));
            preq_to_dec.push_back(i);
        }
        if (!preqs.empty()) {
            std::vector<int32_t> n_toks(preqs.size() * static_cast<std::size_t>(stride), 0);
            std::vector<float> n_confs(preqs.size() * static_cast<std::size_t>(stride), 0.0f);
            std::vector<int32_t> n_cnts(preqs.size(), 0);
            const auto t_d0 = now();
            const draft::BatchProposeHandle h = drafter_->propose_slots_begin(
                draft::Source::neural, preqs, max_verify_rows, runtime_.stream());
            if (h.pending) {
                drafter_->propose_slots_end(h, n_toks, n_confs, n_cnts, stride, runtime_.stream());
            } else {
                drafter_->propose_slots(draft::Source::neural, preqs, n_toks, n_confs, n_cnts,
                                        stride, runtime_.stream());
            }
            cost_model_.observe_draft(
                std::chrono::duration<double, std::milli>(now() - t_d0).count());
            for (std::size_t k = 0; k < preqs.size(); ++k) {
                const int di = preq_to_dec[k];
                const int cnt = std::clamp(n_cnts[k], 0, preqs[k].max_draft_tokens);
                slot_prop_cnts[static_cast<std::size_t>(di)] = cnt;
                slot_has_neural[static_cast<std::size_t>(di)] = (cnt > 0);
                if (cnt > 0) {
                    std::copy_n(n_toks.data() + k * static_cast<std::size_t>(stride), cnt,
                                slot_prop_toks.data() + static_cast<std::size_t>(di * stride));
                    std::copy_n(n_confs.data() + k * static_cast<std::size_t>(stride), cnt,
                                slot_prop_confs.data() + static_cast<std::size_t>(di * stride));
                }
            }
        }
    }

    if (allow_spec && any_suffix_eligible) {
        std::vector<draft::ProposeSlot> sreqs;
        std::vector<int> sreq_to_dec;
        sreqs.reserve(static_cast<std::size_t>(n_dec));
        sreq_to_dec.reserve(static_cast<std::size_t>(n_dec));
        for (int i = 0; i < n_dec; ++i) {
            if (!suffix_eligible[static_cast<std::size_t>(i)]) continue;
            const ActiveReq& ar = *active_[dec_indices[static_cast<std::size_t>(i)]];
            sreqs.push_back(make_propose_slot(ar, max_allowed[static_cast<std::size_t>(i)]));
            sreq_to_dec.push_back(i);
        }
        if (!sreqs.empty()) {
            std::vector<int32_t> s_toks(sreqs.size() * static_cast<std::size_t>(stride), 0);
            std::vector<float> s_confs(sreqs.size() * static_cast<std::size_t>(stride), 0.0f);
            std::vector<int32_t> s_cnts(sreqs.size(), 0);
            drafter_->propose_slots(draft::Source::suffix, sreqs, s_toks, s_confs, s_cnts, stride,
                                    runtime_.stream());
            for (std::size_t k = 0; k < sreqs.size(); ++k) {
                const int di = sreq_to_dec[k];
                const int scnt = std::clamp(s_cnts[k], 0, sreqs[k].max_draft_tokens);
                if (scnt <= 0) continue;
                const float* sc_ptr = s_confs.data() + k * static_cast<std::size_t>(stride);
                const bool adopt =
                    !slot_has_neural[static_cast<std::size_t>(di)] ||
                    (expected_accept_sum(sc_ptr, scnt) >
                     expected_accept_sum(slot_prop_confs.data() + static_cast<std::size_t>(di * stride),
                                         slot_prop_cnts[static_cast<std::size_t>(di)]) +
                         0.5);
                if (adopt) {
                    slot_prop_cnts[static_cast<std::size_t>(di)] = scnt;
                    slot_has_neural[static_cast<std::size_t>(di)] = false;
                    slot_has_suffix[static_cast<std::size_t>(di)] = true;
                    std::copy_n(s_toks.data() + k * static_cast<std::size_t>(stride), scnt,
                                slot_prop_toks.data() + static_cast<std::size_t>(di * stride));
                    std::copy_n(sc_ptr, scnt,
                                slot_prop_confs.data() + static_cast<std::size_t>(di * stride));
                }
            }
        }
    }

    std::array<draft::SlotDraftCandidate, models::k_max_active_slots> cands{};
    for (int i = 0; i < n_dec; ++i) {
        const ActiveReq& ar = *active_[dec_indices[static_cast<std::size_t>(i)]];
        const int cnt = slot_prop_cnts[static_cast<std::size_t>(i)];
        cands[static_cast<std::size_t>(i)] = draft::SlotDraftCandidate{
            .slot_id = ar.slot_id,
            .max_allowed_drafts = max_allowed[static_cast<std::size_t>(i)],
            .proposed_count = cnt,
            .has_neural = slot_has_neural[static_cast<std::size_t>(i)],
            .has_suffix = slot_has_suffix[static_cast<std::size_t>(i)],
            .step_probs = (allow_spec && cnt > 0)
                              ? (slot_prop_confs.data() + static_cast<std::size_t>(i * stride))
                              : nullptr,
        };
    }

    const draft::BatchWindowPlan plan =
        allow_spec ? draft::plan_batch_window(
                         std::span<const draft::SlotDraftCandidate>(cands.data(),
                                                                    static_cast<std::size_t>(n_dec)),
                         cost_model_, max_verify_rows)
                   : draft::BatchWindowPlan{.total_rows = n_dec};

    std::array<int32_t, models::k_max_active_slots> slot_draft_n{};
    std::vector<int32_t> draft_tokens_flat;
    if (plan.use_spec) {
        draft_tokens_flat.reserve(static_cast<std::size_t>(std::max(0, plan.total_rows - n_dec)));
        for (int i = 0; i < n_dec; ++i) {
            const int cnt = std::clamp(plan.chosen_drafts[static_cast<std::size_t>(i)], 0,
                                       slot_prop_cnts[static_cast<std::size_t>(i)]);
            slot_draft_n[static_cast<std::size_t>(i)] = cnt;
            if (cnt > 0) {
                const int32_t* base = slot_prop_toks.data() + static_cast<std::size_t>(i * stride);
                draft_tokens_flat.insert(draft_tokens_flat.end(), base, base + cnt);
            }
        }
    }

    std::vector<KvStepReserveRequest> rreqs;
    rreqs.reserve(static_cast<std::size_t>(n_dec));
    for (int i = 0; i < n_dec; ++i) {
        const ActiveReq& ar = *active_[dec_indices[static_cast<std::size_t>(i)]];
        const int cur_pages = static_cast<int>(kv_pool_.slot_pages(ar.slot_id).size());
        const int pos0 = std::max(0, ar.seq_tokens - 1);
        const int need_pages =
            math::ceil_div(pos0 + 1 + slot_draft_n[static_cast<std::size_t>(i)], page_tokens);
        rreqs.push_back(KvStepReserveRequest{ar.slot_id, std::max(0, need_pages - cur_pages)});
    }
    std::vector<KvStepAllocation> allocs;
    if (!ensure_pages_for_step(rreqs, allocs)) {
        if (active_.size() == 1) {
            finish_active(0, FinishReason::ctx_limit, true);
            return;
        }
        preempt_one_victim();
        return;
    }

    std::array<int, models::k_max_active_slots> new_pages_per_dec{};
    std::array<int32_t, models::k_max_active_slots> single_new_pid{};
    std::array<int32_t, models::k_max_active_slots> single_new_lidx{};
    single_new_pid.fill(-1);
    single_new_lidx.fill(-1);
    for (const KvStepAllocation& a : allocs) {
        for (int i = 0; i < n_dec; ++i) {
            if (active_[dec_indices[static_cast<std::size_t>(i)]]->slot_id == a.slot_id) {
                ++new_pages_per_dec[static_cast<std::size_t>(i)];
                single_new_pid[static_cast<std::size_t>(i)] = a.page_id;
                single_new_lidx[static_cast<std::size_t>(i)] = a.logical_page_idx;
                break;
            }
        }
    }

    std::array<models::SlotInput, models::k_max_active_slots> slot_inputs{};
    std::array<models::SlotSampling, models::k_max_active_slots> slot_sampling{};
    const int words = kernels::head::bitmask_words(runtime_.vocab_size());
    const int stride_bm = kernels::head::bitmask_stride_words(runtime_.vocab_size());
    bool any_bitmask = false;
    std::vector<uint32_t> bitmasks_host;

    int row_cursor = 0;
    for (int i = 0; i < n_dec; ++i) {
        ActiveReq& ar = *active_[dec_indices[static_cast<std::size_t>(i)]];
        ensure_sealkv_private_page(ar);
        if (new_pages_per_dec[static_cast<std::size_t>(i)] >= 2) {
            sync_slot_pages(ar.slot_id);
            single_new_pid[static_cast<std::size_t>(i)] = -1;
            single_new_lidx[static_cast<std::size_t>(i)] = -1;
        }
        const int d = slot_draft_n[static_cast<std::size_t>(i)];
        slot_inputs[static_cast<std::size_t>(i)] = models::SlotInput{
            .slot_id = ar.slot_id,
            .token_id = ar.all_tokens.empty() ? 0 : ar.all_tokens.back(),
            .seq_tokens = std::max(0, ar.seq_tokens - 1),
            .new_page_id = single_new_pid[static_cast<std::size_t>(i)],
            .new_logical_page = single_new_lidx[static_cast<std::size_t>(i)],
            .draft_tokens = d,
            .offset_rows = row_cursor,
        };
        row_cursor += 1 + d;

        models::SlotSampling ss = build_slot_sampling(ar, plan.use_spec);
        if (ss.has_bitmask && words > 0) {
            if (!any_bitmask) {
                bitmasks_host.assign(
                    static_cast<std::size_t>(n_dec) * static_cast<std::size_t>(stride_bm),
                    0xFFFFFFFFu);
                any_bitmask = true;
            }
            if (!ar.req->sampling.constraint->fill_bitmask(
                    bitmasks_host.data() + static_cast<std::size_t>(i) * stride_bm, words)) {
                ss.has_bitmask = false;
            }
        }
        slot_sampling[static_cast<std::size_t>(i)] = ss;
    }

    const int verify_bucket =
        plan.use_spec ? models::pick_verify_bucket_rows(std::max(row_cursor, bucket_slots)) : 0;
    const bool record_taps = drafter_ != nullptr && drafter_->has_taps() &&
                             (any_neural_eligible || wants_reanchor);

    const auto t0 = now();
    const models::BatchResult res = runtime_.step_batch(models::BatchRequest{
        .bucket_slots = bucket_slots,
        .verify_bucket_rows = verify_bucket,
        .active_slots = n_dec,
        .total_rows = row_cursor,
        .slots = std::span<const models::SlotInput>(slot_inputs.data(),
                                                    static_cast<std::size_t>(bucket_slots)),
        .sampling = std::span<const models::SlotSampling>(slot_sampling.data(),
                                                          static_cast<std::size_t>(bucket_slots)),
        .draft_token_ids = draft_tokens_flat,
        .bitmasks_host = any_bitmask ? bitmasks_host.data() : nullptr,
        .bitmask_stride_words = any_bitmask ? stride_bm : 0,
        .record_taps = record_taps,
        .allow_graph = true,
    });
    const double step_ms = std::chrono::duration<double, std::milli>(now() - t0).count();
    const int observed_rows = verify_bucket > 0 ? verify_bucket : bucket_slots;
    cost_model_.observe_verify(observed_rows, step_ms, res.was_graph_capture);

    std::vector<draft::ObserveSlot> obs_slots;
    std::vector<std::pair<std::size_t, FinishReason>> to_finish;
    std::vector<std::pair<std::size_t, std::exception_ptr>> to_fail;

    for (int i = 0; i < n_dec; ++i) {
        const std::size_t aidx = dec_indices[static_cast<std::size_t>(i)];
        ActiveReq& ar = *active_[aidx];
        const models::SlotError err =
            static_cast<std::size_t>(i) < res.slot_errors.size() ? res.slot_errors[static_cast<std::size_t>(i)]
                                                                 : models::SlotError::none;
        if (err == models::SlotError::invalid_logits) {
            to_fail.emplace_back(aidx, std::make_exception_ptr(std::runtime_error("invalid_logits")));
            continue;
        }
        const int off = slot_inputs[static_cast<std::size_t>(i)].offset_rows;
        const int acc = static_cast<std::size_t>(i) < res.slot_accepted_tokens.size()
                            ? res.slot_accepted_tokens[static_cast<std::size_t>(i)]
                            : 1;
        const int safe_acc =
            std::clamp(acc, 0, 1 + slot_inputs[static_cast<std::size_t>(i)].draft_tokens);
        if (plan.use_spec && slot_inputs[static_cast<std::size_t>(i)].draft_tokens > 0) {
            ++ar.req->stats.spec_rounds;
            ar.req->stats.spec_accepted_tokens += std::max(0, safe_acc - 1);
        }

        const int start_pos = ar.seq_tokens;
        std::span<const int32_t> tok_slice{};
        if (safe_acc > 0 && static_cast<std::size_t>(off + safe_acc) <= res.sampled_tokens.size()) {
            tok_slice = res.sampled_tokens.subspan(static_cast<std::size_t>(off),
                                                   static_cast<std::size_t>(safe_acc));
        }
        std::span<const TokenLogprob> lp_slice{};
        if (ar.req->sampling.logprobs && static_cast<std::size_t>(i) < res.logprobs.size()) {
            lp_slice = res.logprobs.subspan(static_cast<std::size_t>(i), 1);
        }

        FinishReason reason = FinishReason::length;
        bool keep_going = true;
        try {
            keep_going = commit_tokens(ar, tok_slice, lp_slice, reason);
        } catch (...) {
            to_fail.emplace_back(aidx, std::current_exception());
            continue;
        }
        const int committed_n = ar.seq_tokens - start_pos;
        ar.req->rng_counter += static_cast<uint64_t>(committed_n);
        ar.kv_synced_tokens = (committed_n == safe_acc) ? std::max(0, ar.seq_tokens - 1) : -1;

        const int after_pages = static_cast<int>(kv_pool_.slot_pages(ar.slot_id).size());
        const int keep_pages = math::ceil_div(std::max(1, ar.seq_tokens), page_tokens);
        if (keep_pages < after_pages) {
            kv_pool_.trim_tail_pages(ar.slot_id, keep_pages);
            sync_slot_pages_trimmed(ar.slot_id, after_pages);
        }
        if (drafter_ != nullptr && committed_n > 0 && (keep_going || committed_n == safe_acc)) {
            obs_slots.push_back(draft::ObserveSlot{ar.slot_id, start_pos, off, committed_n});
            ar.suffix_synced_pos = ar.seq_tokens;
            if (record_taps) ar.neural_synced_pos = ar.seq_tokens;
        }
        if (keep_going) {
            seal_and_sync(ar);
        } else {
            to_finish.emplace_back(aidx, reason);
        }
    }

    if (drafter_ != nullptr && !obs_slots.empty()) {
        drafter_->observe_slots(obs_slots, res.sampled_tokens, res.verified_taps_bf16_dev,
                                res.tap_row_stride_elems, runtime_.stream());
    }

    std::vector<std::tuple<std::size_t, std::exception_ptr, FinishReason>> removals;
    for (const auto& [idx, ep] : to_fail) removals.emplace_back(idx, ep, FinishReason::stop);
    for (const auto& [idx, r] : to_finish) removals.emplace_back(idx, nullptr, r);
    std::sort(removals.begin(), removals.end(),
              [](const auto& a, const auto& b) { return std::get<0>(a) > std::get<0>(b); });
    for (const auto& [idx, ep, reason] : removals) {
        if (idx >= active_.size()) continue;
        if (ep) {
            fail_active(idx, ep);
        } else {
            finish_active(idx, reason, reason != FinishReason::cancelled);
        }
    }

    if (cfg_.use_multi_slot_spec && drafter_ != nullptr && drafter_max_k > 0 && max_neural > 0 &&
        waiting_count_.load(std::memory_order_acquire) == 0 && !active_.empty()) {
        bool any_prefilling = false;
        int surv_dec = 0;
        for (const auto& ar : active_) {
            if (ar->is_prefilling) {
                any_prefilling = true;
                break;
            }
            ++surv_dec;
        }
        if (!any_prefilling && surv_dec > 0 && max_verify_rows > surv_dec) {
            std::vector<draft::ProposeSlot> next_preqs;
            next_preqs.reserve(static_cast<std::size_t>(surv_dec));
            PendingBatchDraft next_p{};
            next_p.stride = stride;
            for (const auto& ar : active_) {
                if (ar->slot_id < 0 || ar->slot_id >= max_neural ||
                    ar->neural_synced_pos != ar->seq_tokens) {
                    continue;
                }
                const int cap = compute_max_allowed(*ar, surv_dec);
                if (cap <= 0) continue;
                next_preqs.push_back(make_propose_slot(*ar, cap));
                const std::size_t pi = static_cast<std::size_t>(next_p.count++);
                next_p.slot_ids[pi] = ar->slot_id;
                next_p.anchor_tokens[pi] = ar->all_tokens.empty() ? 0 : ar->all_tokens.back();
                next_p.seq_tokens[pi] = ar->seq_tokens;
            }
            if (!next_preqs.empty()) {
                next_p.started_at = now();
                next_p.handle = drafter_->propose_slots_begin(
                    draft::Source::neural, next_preqs, max_verify_rows, runtime_.stream());
                if (next_p.handle.pending) pending_batch_draft_ = next_p;
            }
        }
    }
}

}  // namespace seppia::engine
