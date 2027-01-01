#pragma once

#include "engine/grammar_async.h"
#include "engine/kv_state.h"
#include "spec/plan/verify.h"

#include <cmath>
#include "engine/loop.h"
#include "engine/schedule.h"
#include "spec/suffix.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <utility>
#include <vector>

namespace seppia::engine {

inline bool prefix_images_match(int prefix_tokens, std::span<const tier::ImageDigest> prefix_images,
                                std::span<const tier::ImageDigest> full_images) noexcept {
    std::size_t idx = 0;
    for (const tier::ImageDigest& img : full_images) {
        if (img.start_token >= prefix_tokens) break;
        if (img.start_token + img.token_count > prefix_tokens || idx >= prefix_images.size() ||
            !(prefix_images[idx++] == img)) {
            return false;
        }
    }
    return idx == prefix_images.size();
}

struct KvShrinkOpts {
    bool park_before_evict = false;
    uint64_t protected_id = 0;
    bool force_evict_unparked = false;
    bool release_to_driver = false;
};

struct ParkPrefixOpts {
    bool warmed_prefix = false;
    uint64_t protected_id = 0;
    bool skip_live_checkpoint = false;
    bool allow_active_state = true;
    uint64_t* out_store_id = nullptr;
    bool force_sync = false;
};

struct Loop::Impl {
    struct Request {
        uint64_t id = 0;
        std::vector<int32_t> prompt_ids;
        std::vector<PromptImage> images;
        std::vector<tier::ImageDigest> image_digests;
        std::array<int, 4> checkpoint_splits{0, 0, 0, 0};
        int checkpoint_split_count = 0;
        uint64_t tenant_ns = 0;
        bool cache_parkable = true;
        int max_new_tokens = 0;
        Sampling sampling{};
        std::vector<int32_t> forced_owned;
        std::vector<int32_t> stop_ids;
        TokenStream* stream = nullptr;
        CancelToken cancel{};
        std::atomic<uint8_t> caller_cancel{0};

        uint64_t resolved_seed = 0;
        uint64_t rng_counter = 0;
        std::vector<int32_t> committed_gen;
        bool billing_frozen = false;
        bool has_restore_miss = false;
        bool prefill_notified = false;
        bool is_warm_only = false;
        bool is_resumed = false;
        GenerateStats stats{};
        std::chrono::steady_clock::time_point submitted_at{};
        std::chrono::steady_clock::time_point decode_t0{};
        bool saw_first_token = false;

        std::mutex done_mu;
        std::condition_variable done_cv;
        bool done = false;
        std::exception_ptr error;
        WarmStats warm_stats{};
        bool cache_prompt = true;
    };

    struct ActiveReq {
        std::shared_ptr<Request> req;
        int32_t slot_id = -1;
        std::vector<int32_t> all_tokens;
        int target_prefill_tokens = 0;
        int prefill_pos = 0;
        int seq_tokens = 0;
        int kv_synced_tokens = 0;
        int yields_so_far = 0;
        int neural_synced_pos = -1;
        int suffix_synced_pos = -1;
        bool is_prefilling = true;
        bool solo_spec_tried = false;
        bool hit_ctx_cap = false;
        const float* first_logits_dev = nullptr;
        int next_checkpoint_split_idx = 0;
        int highest_saved_split = 0;
        float slot_accept_ok = 2.4f;
        float slot_accept_trials = 4.0f;

        float slot_accept_rate() const noexcept {
            const float rate =
                (slot_accept_trials > 0.0f) ? (slot_accept_ok / slot_accept_trials) : 0.60f;
            return std::clamp(rate, 0.10f, 0.96f);
        }
    };

    struct SplitPlan {
        int chunk = 0;
        int next_pos = 0;
        int split_to_save = 0;
        int next_split_idx = 0;
        bool split_is_intermediate = false;
        bool split_is_prompt_end = false;
        bool is_final = false;
    };

    struct ControlCmd {
        enum class Kind : uint8_t { clear_caches, force_park };
        Kind kind = Kind::clear_caches;
        tier::TierMask mask = tier::TierMask::all;
        std::size_t parked_count = 0;
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        std::exception_ptr error;
    };

    struct BgParkJob {
        tier::Entry entry;
        std::vector<std::byte> blob;
        uint64_t key_hash = 0;
        uint64_t protected_id = 0;
        uint64_t submit_generation = 0;
    };

    struct SlotScope {
        Impl* owner = nullptr;
        KvState::AdmitScope admit;
        bool spec_bound = false;

        SlotScope(Impl& self, int32_t slot_id)
            : owner(&self), admit(self.kv_state_.kv_admit(slot_id)) {}
        ~SlotScope() noexcept { discard(); }

        SlotScope(const SlotScope&) = delete;
        SlotScope& operator=(const SlotScope&) = delete;
        SlotScope(SlotScope&& other) noexcept
            : owner(std::exchange(other.owner, nullptr)),
              admit(std::move(other.admit)),
              spec_bound(std::exchange(other.spec_bound, false)) {}
        SlotScope& operator=(SlotScope&&) = delete;

        void commit() noexcept { admit.commit(); }
        void discard() noexcept {
            const int32_t sid = admit.slot_id();
            if (sid < 0 || owner == nullptr) return;
            if (admit.restore_order == 0) {
                owner->invalidate_pending_batch_draft_slot(sid);
                if (spec_bound) owner->release_slot_budget(sid);
                owner->reset_slot_and_drafter(sid);
                (void)admit.discard();
            } else if (admit.discard()) {
                owner->invalidate_pending_batch_draft_slot(sid);
                if (spec_bound) owner->release_slot_budget(sid);
                owner->reset_slot_and_drafter(sid);
            }
        }
        int32_t slot_id() const noexcept { return admit.slot_id(); }
    };

    struct PendingSlotDraft {
        int32_t slot_id = -1;
        uint64_t request_id = 0;
        uint64_t slot_generation = 0;
        int32_t anchor_token = 0;
        int32_t seq_tokens = 0;
        int32_t suffix_count = 0;
        bool suffix_strong = false;
    };

    struct PendingBatchDraft {
        spec::BatchProposeHandle handle{};
        int slot_count = 0;
        int slot_stride_tokens = 0;
        std::array<PendingSlotDraft, nn::k_max_active_slots> neural{};
        int suffix_slot_count = 0;
        std::array<PendingSlotDraft, nn::k_max_active_slots> suffix{};
        std::vector<int32_t> suffix_tokens;
        std::vector<float> suffix_confs;
    };

    struct BatchDraftProposals {
        int stride_tokens = 1;
        std::vector<int32_t> tokens;
        std::vector<float> confidences;
        std::array<int32_t, nn::k_max_active_slots> counts{};
        std::array<bool, nn::k_max_active_slots> has_neural{};
        std::array<bool, nn::k_max_active_slots> has_suffix{};

        void assign_slot(int decode_index, const int32_t* src_tokens, const float* src_confs,
                         int token_count, bool from_neural, bool from_suffix) noexcept;
    };

    struct DecodeStepPlan {
        bool ready = false;
        std::vector<std::size_t> decode_indices;
        int active_decode_count = 0;
        int bucket_slots = 1;
        int verify_bucket_rows = 0;
        int row_cursor = 0;
        int max_neural_slots = 0;
        int max_suffix_slots = 0;
        int max_verify_rows = 0;
        int drafter_max_tokens = 0;
        int stride_tokens = 1;
        int batch_tree_nodes = 0;
        bool use_spec = false;
        spec::RoundKind slot0_round_kind = spec::RoundKind::plain;
        bool record_taps = false;
        bool any_bitmask = false;
        const uint32_t* bitmasks_host_ptr = nullptr;
        int bitmask_stride_words = 0;
        std::array<nn::SlotInput, nn::k_max_active_slots> slot_inputs{};
        std::array<nn::SlotSampling, nn::k_max_active_slots> slot_sampling{};
        std::vector<int32_t> draft_tokens_flat;
        nn::DeviceDraftSource dev_drafts{};
    };

    struct LiveRateWindow {
        static constexpr int k_cap = 16;
        static constexpr int64_t k_window_ns = 1'000'000'000LL;
        struct Sample {
            int64_t end_ns = 0;
            int tokens = 0;
            double dur_s = 0.0;
        };
        std::array<Sample, k_cap> ring{};
        int head = 0;
        int count = 0;

        void clear() noexcept {
            head = 0;
            count = 0;
        }

        double record(int64_t now_ns, int tokens, double dur_s) noexcept {
            if (tokens <= 0 || !(dur_s > 0.0)) return 0.0;
            const int idx = (head + count) % k_cap;
            if (count == k_cap) {
                head = (head + 1) % k_cap;
            } else {
                ++count;
            }
            ring[static_cast<std::size_t>(idx)] = Sample{now_ns, tokens, dur_s};
            while (count > 1 &&
                   (now_ns - ring[static_cast<std::size_t>(head)].end_ns) > k_window_ns) {
                head = (head + 1) % k_cap;
                --count;
            }
            int sum_tok = 0;
            double sum_s = 0.0;
            for (int i = 0; i < count; ++i) {
                const Sample& s = ring[static_cast<std::size_t>((head + i) % k_cap)];
                sum_tok += s.tokens;
                sum_s += s.dur_s;
            }
            return sum_s > 0.0 ? static_cast<double>(sum_tok) / sum_s : 0.0;
        }
    };

    struct AdmitHeadroom {
        int remaining_gen_tokens = 0;
        int spec_tokens = 0;
        int seal_tail_tokens = 0;
    };

    Impl(models::Model& runtime, spec::Drafter* drafter, tier::Store* store,
         const LoopConfig& config, std::unique_ptr<LoopDevice> device,
         spec::SuffixPool* suffix);
    ~Impl() noexcept;

    void stop() noexcept;
    GenerateStats generate(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                           std::span<const int32_t> stop_ids, TokenStream& stream,
                           CancelToken cancel);
    WarmStats warm_prefix(std::span<const int32_t> prefix, uint64_t tenant_ns, CancelToken cancel);
    void clear_caches(tier::TierMask mask);
    std::size_t force_park_to_disk();
    bool set_max_active_slots(int max_slots) noexcept;
    LoopStats stats() const;
    std::vector<LayerResidency> layer_residency() const;

    uint64_t bump_slot_generation(int32_t slot_id) noexcept {
        if (slot_id < 0 || slot_id >= nn::k_max_active_slots) return 0;
        return ++slot_generations_[static_cast<std::size_t>(slot_id)];
    }

    uint64_t slot_generation(int32_t slot_id) const noexcept {
        if (slot_id < 0 || slot_id >= nn::k_max_active_slots) return 0;
        return slot_generations_[static_cast<std::size_t>(slot_id)];
    }

    int match_pending_slot(std::span<const PendingSlotDraft> entries,
                           const ActiveReq& ar) const noexcept {
        const int32_t anchor = ar.all_tokens.empty() ? 0 : ar.all_tokens.back();
        const uint64_t gen = slot_generation(ar.slot_id);
        for (int i = 0; i < static_cast<int>(entries.size()); ++i) {
            const PendingSlotDraft& e = entries[static_cast<std::size_t>(i)];
            if (e.slot_id == ar.slot_id && e.request_id == ar.req->id &&
                e.slot_generation == gen && e.anchor_token == anchor &&
                e.seq_tokens == ar.seq_tokens) {
                return i;
            }
        }
        return -1;
    }

    SlotScope make_admit_scope(int32_t slot_id);
    void discard_pending_batch_draft() noexcept;
    void invalidate_pending_batch_draft_slot(int32_t slot_id) noexcept;
    AsyncGrammar& ensure_grammar_worker();
    void release_idle_warm() noexcept;
    int park_idle_warm_to_tier(uint64_t protected_id = 0, bool skip_live_checkpoint = false,
                               uint64_t* out_store_id = nullptr, bool force_sync = false);
    bool park_cached_branches_above(int page_limit, uint64_t protected_id = 0);
    int sync_shrink_kv_pages(int desired_pages, KvShrinkOpts opts = {});
    void reclaim_kv_for_vision_scratch(std::span<const PromptImage> chunk_imgs);
    KvEvictMode ensure_kv_capacity(int need_pages, uint64_t protected_id = 0);
    int effective_prefill_chunk_tokens() const noexcept;
    bool try_grow_kv_pages(int min_needed_pages, int preferred_pages);
    void restore_expert_cache(int mapped_pages);
    void maybe_reclaim_idle_vmm(bool force_now);
    void publish_stats_snapshot() noexcept;
    void publish_live_prefill(int64_t now_ns, int tokens, double dur_s) noexcept;
    void publish_live_decode(int64_t now_ns, int tokens, double dur_s) noexcept;
    void clear_live_prefill() noexcept;
    void clear_live_decode() noexcept;
    void refresh_elastic_cache_gauges() noexcept;
    void worker_main() noexcept;
    void handle_worker_exception(std::exception_ptr ep, bool known_fatal) noexcept;
    bool check_device_fatal_noexcept() const noexcept;
    void worker_tick();
    void handle_control_cmds();
    void sync_waiting_gauges_locked() noexcept;
    bool is_stopping_requested() const noexcept {
        return stop_cancel_flag_.load(std::memory_order_acquire) != 0;
    }
    bool is_request_cancelled(const Request& req) const noexcept {
        return req.cancel.is_requested() ||
               req.caller_cancel.load(std::memory_order_acquire) != 0 || is_stopping_requested();
    }
    CancelToken effective_cancel_token(const Request& req) const noexcept {
        if (req.cancel.has_source()) {
            return CancelToken{
                req.cancel.reason != nullptr ? req.cancel.reason : req.cancel.secondary,
                &req.caller_cancel,
            };
        }
        return CancelToken{&req.caller_cancel, &stop_cancel_flag_};
    }
    AdmitHeadroom compute_admit_headroom(const Request& req) const noexcept;
    void compact_cancelled_waiting();
    void force_release_orphan_slots_and_evict_l1() noexcept;
    void try_admit_waiting();
    bool admit_session(std::shared_ptr<Request> req);
    SplitPlan plan_prefill_split(const ActiveReq& active_req, int max_chunk_tokens) const noexcept;
    void finish_prefill_slot(ActiveReq& active_req, const SplitPlan& split,
                             const models::PrefillOut& result, bool allow_solo_spec);
    void step_prefill_sessions(std::size_t leader_idx, int decode_count, bool allow_packed);
    bool step_solo_spec(ActiveReq& active_req);
    DecodeStepPlan prepare_decode_step();
    void step_decode(const DecodeStepPlan& plan);
    void commit_decode_delta(const DecodeStepPlan& plan, const nn::BatchOut& batch_result,
                             double step_round_ms, bool clean_plain_timing);
    void step_batched_decode();
    bool inject_forced_closes(std::vector<std::size_t>& decode_indices);
    static spec::ProposeSlot make_propose_slot(const ActiveReq& active_req,
                                                int max_draft_tokens) noexcept;
    int max_slot_draft_tokens(const ActiveReq& active_req, int active_decode_count,
                              int max_verify_rows, int drafter_max_tokens) const noexcept;
    int batch_tree_nodes_for_slots(std::span<const std::size_t> active_indices, int max_neural_slots,
                                   int eff_verify_cap, int drafter_max_tokens,
                                   const int* max_allowed_drafts = nullptr,
                                   const bool* suffix_strong = nullptr) const noexcept;
    int reap_pending_batch_draft(std::span<const std::size_t> decode_indices,
                                 std::span<const bool> neural_eligible,
                                 std::span<const int> max_allowed_drafts, bool allow_spec,
                                 BatchDraftProposals& proposals);
    void collect_batch_proposals(std::span<const std::size_t> decode_indices,
                                 std::span<const bool> neural_eligible,
                                 std::span<const bool> suffix_eligible,
                                 std::span<const int> max_allowed_drafts, bool fetch_neural,
                                 bool fetch_suffix, int verify_row_cap,
                                 BatchDraftProposals& proposals);
    void launch_next_batch_draft(std::span<const std::size_t> surviving_active_indices,
                                 int max_neural_slots, int max_suffix_slots, int max_verify_rows,
                                 int drafter_max_tokens, int stride_tokens);
    void finish_active(std::size_t idx, FinishReason reason, bool allow_seal);
    void fail_active(std::size_t idx, std::exception_ptr ep);
    void preempt_one_victim();
    bool ensure_pages_for_step(std::span<const KvStepReserveRequest> reqs,
                               std::vector<KvStepAllocation>& out_allocs);
    bool ensure_sealkv_private_page(ActiveReq& ar, int next_pos_tokens = 0);
    void sync_slot_pages(int32_t slot_id);
    void sync_slot_pages_trimmed(int32_t slot_id, int prev_pages);
    void seal_and_sync(ActiveReq& ar, bool force_seal_tail = false);
    static bool is_identity_pages(std::span<const int32_t> pages) noexcept;
    void reset_slot_and_drafter(int32_t slot_id) noexcept;
    nn::SlotSampling build_slot_sampling(const ActiveReq& ar, bool has_gumbel) const noexcept;
    bool commit_tokens_state_only(ActiveReq& active_req, std::span<const int32_t> tokens,
                                  std::span<const TokenLogprob> logprobs,
                                  std::vector<int32_t>& out_tokens,
                                  std::vector<TokenLogprob>& out_logprobs,
                                  FinishReason& out_reason);
    bool try_inject_forced_close(ActiveReq& active_req, FinishReason& out_reason,
                                 bool& out_keep_going);
    bool commit_tokens(ActiveReq& ar, std::span<const int32_t> tokens,
                       std::span<const TokenLogprob> logprobs, FinishReason& out_reason);
    void reload_tier_index();
    void drain_store_evictions();
    bool park_snapshot_to_tier(tier::Entry entry, std::span<const int32_t> page_ids,
                               std::optional<nn::SlotRef> state_slot, bool sync_disk,
                               uint64_t protected_id = 0, uint64_t* out_store_id = nullptr);
    int park_prefix_for_slot(int32_t slot_id, std::span<const int32_t> tokens,
                             std::span<const tier::ImageDigest> image_digests, uint64_t eff_tenant,
                             int highest_saved_split, int prompt_tokens,
                             ParkPrefixOpts opts = {});
    void park_evicted_checkpoint(const KvEvictedCheckpoint& evicted);
    bool park_active_to_tier(const ActiveReq& ar, bool warmed_prefix);
    std::size_t run_force_park_on_worker();
    bool enqueue_bg_park(tier::Entry& entry, std::vector<std::byte> blob, uint64_t protected_id = 0,
                         uint64_t submit_generation = 0);
    bool bg_park_is_active() const noexcept;
    bool bg_park_has_matching_prefix(std::span<const int32_t> tokens,
                                     std::span<const tier::ImageDigest> image_digests,
                                     uint64_t eff_tenant, int min_tokens = 1,
                                     bool allow_equal = false) const noexcept;
    void cancel_bg_park() noexcept;
    void drain_bg_park() noexcept;
    void stop_bg_park() noexcept;
    void bg_park_main() noexcept;
    std::chrono::steady_clock::time_point now() const;
    bool live_has_offloaded_experts() const noexcept {
        if (batch_spec_.has_offloaded_experts) return true;
        const models::MoeTier* moe = runtime_.moe();
        return moe != nullptr && moe->has_remapped_experts();
    }

    spec::BatchDrafter* batch_drafter() const noexcept {
        return drafter_ != nullptr ? drafter_->batch() : nullptr;
    }
    bool has_spec_source() const noexcept { return drafter_ != nullptr || suffix_ != nullptr; }
    int max_spec_draft_tokens() const noexcept {
        const int n = drafter_ != nullptr ? drafter_->caps().max_tokens : 0;
        const int s = suffix_ != nullptr ? suffix_->max_tokens() : 0;
        return std::max(n, s);
    }

    static std::size_t budget_slot_index(int32_t slot_id) noexcept {
        return static_cast<std::size_t>(std::clamp(slot_id, 0, nn::k_max_active_slots - 1));
    }

    float default_min_prob() const noexcept {
        return (std::isfinite(cfg_.spec_min_confidence) && cfg_.spec_min_confidence > 0.0f)
                   ? std::clamp(cfg_.spec_min_confidence, 0.0f, 1.0f)
                   : 0.05f;
    }

    void reset_all_slot_budgets() noexcept {
        slot_budget_req_ids_.fill(0);
        spill_miss_rate_ = 0.0f;
        for (spec::DraftBudget& b : slot_budgets_) {
            b.timing = &spec_timing_;
            b.reset_slot(cfg_.spec_mode, spec::k_max_spec_step_rows, default_min_prob());
            b.spill_miss_rate = 0.0f;
        }
    }

    void bind_slot_budget(int32_t slot_id, uint64_t request_id) noexcept {
        if (slot_id < 0 || slot_id >= nn::k_max_active_slots) return;
        const std::size_t idx = static_cast<std::size_t>(slot_id);
        if (slot_budget_req_ids_[idx] == request_id && request_id != 0) return;
        slot_budget_req_ids_[idx] = request_id;
        slot_budgets_[idx].timing = &spec_timing_;
        slot_budgets_[idx].reset_slot(cfg_.spec_mode, spec::k_max_spec_step_rows,
                                      default_min_prob());
        slot_budgets_[idx].spill_miss_rate = spill_miss_rate_;
    }

    void release_slot_budget(int32_t slot_id) noexcept {
        if (slot_id < 0 || slot_id >= nn::k_max_active_slots) return;
        const std::size_t idx = static_cast<std::size_t>(slot_id);
        slot_budget_req_ids_[idx] = 0;
        slot_budgets_[idx].timing = &spec_timing_;
        slot_budgets_[idx].reset_slot(cfg_.spec_mode, spec::k_max_spec_step_rows,
                                      default_min_prob());
        slot_budgets_[idx].spill_miss_rate = spill_miss_rate_;
    }

    spec::DraftBudget& slot_budget(int32_t slot_id, uint64_t request_id) noexcept {
        const std::size_t idx = budget_slot_index(slot_id);
        bind_slot_budget(static_cast<int32_t>(idx), request_id);
        return slot_budgets_[idx];
    }

    const spec::DraftBudget& slot_budget_view(int32_t slot_id) const noexcept {
        return slot_budgets_[budget_slot_index(slot_id)];
    }

    void update_spill_miss_rate(float miss_frac_ema) noexcept {
        spill_miss_rate_ = (std::isfinite(miss_frac_ema) && miss_frac_ema > 0.0f)
                               ? std::min(miss_frac_ema, 1.0f)
                               : 0.0f;
        for (spec::DraftBudget& b : slot_budgets_) {
            b.spill_miss_rate = spill_miss_rate_;
        }
    }

    bool any_stochastic_slot(std::span<const std::size_t> active_indices) const noexcept {
        for (std::size_t active_idx : active_indices) {
            if (active_[active_idx]->req->sampling.temperature > 0.0f) return true;
        }
        return false;
    }

    bool slot_can_speculate(const ActiveReq& ar, int active_decode_count) const noexcept {
        return active_decode_count != 1 || slot_budget_view(ar.slot_id).cooldown_rounds <= 0;
    }

    models::Model& runtime_;
    spec::Drafter* drafter_ = nullptr;
    spec::SuffixPool* suffix_ = nullptr;
    tier::Store* store_ = nullptr;
    LoopConfig cfg_{};
    std::unique_ptr<LoopDevice> device_;

    nn::BatchSpec batch_spec_{};
    spec::Timing spec_timing_{};
    std::array<spec::DraftBudget, nn::k_max_active_slots> slot_budgets_{};
    std::array<uint64_t, nn::k_max_active_slots> slot_budget_req_ids_{};
    float spill_miss_rate_ = 0.0f;
    enum class StepAnchor : uint8_t { none, dirty, clean_plain };

    bool needs_plain_baseline_probe(int decode_count, bool has_offloaded) const noexcept {
        if (cfg_.spec_mode == spec::SpecMode::fixed || decode_count <= 0) return false;
        const int plain_bucket = mem::pick_slot_bucket(decode_count, batch_spec_.max_slots);
        return !spec_timing_.latency.is_measured(
            {decode_count, plain_bucket, false, has_offloaded});
    }

    std::chrono::steady_clock::time_point batch_prev_step_end_{};
    StepAnchor batch_step_anchor_ = StepAnchor::none;
    KvPool kv_pool_;
    KvState kv_state_;
    int init_mapped_pages_ = 0;
    std::array<uint64_t, nn::k_max_active_slots> slot_generations_{};
    PendingBatchDraft pending_batch_draft_{};
    std::unique_ptr<AsyncGrammar> grammar_worker_;
    std::vector<uint32_t> packed_grammar_bitmasks_;

    // Lock-order race/deadlock fence: stop_mu_ -> mu_ -> stats_mu_ (stats_mu_ is a leaf lock).
    std::mutex stop_mu_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    bool stopping_ = false;
    std::atomic<uint8_t> stop_cancel_flag_{0};
    uint64_t next_req_id_ = 1;
    std::vector<std::weak_ptr<Request>> live_reqs_;
    std::deque<std::shared_ptr<Request>> waiting_;
    std::deque<std::shared_ptr<ControlCmd>> control_cmds_;
    std::vector<std::unique_ptr<ActiveReq>> active_;

    std::chrono::steady_clock::time_point idle_since_{};
    bool has_idle_since_ = false;
    bool idle_reclaim_blocked_ = false;
    bool defer_admit_after_preempt_ = false;
    uint64_t tick_progress_events_ = 0;
    uint64_t tick_counter_ = 0;
    uint64_t zero_progress_streak_ = 0;
    double measured_prefill_tok_s_ = 0.0;
    double decode_credit_ms_ = 0.0;
    bool burst_idle_ = true;
    LiveRateWindow prefill_rate_window_{};
    LiveRateWindow decode_rate_window_{};
    double live_prefill_tok_s_ = 0.0;
    double live_decode_tok_s_ = 0.0;
    int live_spec_draft_k_ = 0;
    double live_spec_tokens_per_round_ = 0.0;

    std::atomic<int> waiting_count_{0};
    std::atomic<int> parked_request_count_{0};
    std::atomic<int> active_request_count_{0};
    std::atomic<int> max_active_slots_{1};
    std::atomic<bool> fatal_device_error_{false};
    std::atomic<int> used_ctx_tokens_{0};
    mutable std::mutex stats_mu_;
    LoopStats stats_snapshot_{};
    moe::CacheSummary cache_state_{};
    models::KvMemoryStats kv_memory_{};
    std::atomic<uint64_t> max_zero_progress_streak_{0};
    std::thread worker_;

    mutable std::mutex bg_park_mu_;
    std::condition_variable bg_park_cv_;
    std::condition_variable bg_park_idle_cv_;
    std::deque<BgParkJob> bg_park_queue_;
    tier::Entry bg_park_active_entry_{};
    std::size_t bg_park_queued_bytes_ = 0;
    std::size_t bg_park_inflight_bytes_ = 0;
    bool bg_park_busy_ = false;
    bool bg_park_stopping_ = false;
    std::thread bg_park_worker_;
};

}  // namespace seppia::engine
