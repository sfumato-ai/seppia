#pragma once

#include "engine/grammar_async.h"
#include "engine/kv_pool.h"
#include "engine/plan.h"
#include "models/common/model.h"
#include "models/common/spec/policy.h"
#include "seppia/draft.h"
#include "seppia/engine.h"
#include "seppia/tier.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <utility>
#include <vector>

namespace seppia::engine {

using ClockFn = std::function<std::chrono::steady_clock::time_point()>;

enum class WorkerRole { parking, serving };

struct LoopHostOps {
    std::function<void(WorkerRole)> on_worker_start;
    std::function<void()> on_worker_stop;
    std::function<void()> drain_stream;
    std::function<void()> fence_park_reads;
    std::function<bool()> is_device_fatal;
    std::function<std::pair<std::size_t, std::size_t>()> query_vram_bytes;
    std::function<std::optional<std::size_t>()> query_vram_headroom_bytes;
    std::function<bool(const tier::Entry& entry, std::span<const int32_t> page_ids,
                       std::optional<models::SlotRef> state_slot, uint64_t protected_id,
                       uint64_t& out_store_id)>
        park_pages;
    std::function<bool(std::span<const int32_t> page_ids,
                       std::optional<models::SlotRef> state_slot,
                       std::vector<std::byte>& out_blob)>
        snapshot_pages_to_bytes;
    std::function<bool(uint64_t store_id, std::span<const int32_t> page_ids,
                       std::optional<models::SlotRef> state_slot, CancelToken cancel)>
        restore_pages;
    std::function<void(uint64_t tick_id)> on_tick_end;
};

inline constexpr int k_idle_vmm_reclaim_disabled = -1;

constexpr int resolve_idle_vmm_reclaim_ms(int option_ms) noexcept {
    return option_ms <= 0 ? k_idle_vmm_reclaim_disabled : option_ms;
}

struct LoopConfig {
    int prefill_chunk_tokens = 2048;
    int min_park_tokens = 256;
    int itl_target_ms = 0;
    int idle_vmm_reclaim_ms = 60000;
    std::size_t vram_floor_bytes = 0;
    bool use_multi_slot_spec = true;
    bool sync_bg_park = false;
    tier::CacheIsolation cache_isolation = tier::CacheIsolation::global;
    int32_t default_lora = k_no_lora;
    std::vector<uint64_t> lora_keys;
    draft::SpecGateConfig spec_policy{};
    gpu::KvFormatFootprint kv_layout{};
    bool uses_kv_resident = false;
};

struct LoopStats {
    int active_slots = 0;
    int max_slots = 1;
    int used_ctx_tokens = 0;
    uint64_t preemptions = 0;
    int parked_requests = 0;
    KvPoolStats kv{};
    int moe_cache_live_slots = 0;
    int moe_cache_max_slots = 0;
    int moe_cache_direct_experts = 0;
    double live_prefill_tok_s = 0.0;
    double live_decode_tok_s = 0.0;
    std::size_t kv_vmm_committed_bytes = 0;
    std::size_t kv_vmm_reserved_bytes = 0;
};

class Loop {
  public:
    Loop(models::ModelRuntime& runtime, draft::Drafter* drafter, tier::Store* store,
         const LoopConfig& config, LoopHostOps ops = {}, ClockFn clock = {});
    ~Loop() noexcept;

    Loop(const Loop&) = delete;
    Loop& operator=(const Loop&) = delete;

    void stop() noexcept;

    GenerateStats generate(
        const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
        std::span<const int32_t> stop_ids,
        const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel = {},
        const std::function<void(int reused_tokens, int cache_created_tokens)>& on_prefill = {},
        const std::function<void(std::span<const TokenLogprob>)>& on_token_logprobs = {},
        const std::function<void(int done, int total)>& on_prefill_progress = {});

    WarmStats warm_prefix(std::span<const int32_t> prefix, uint64_t tenant_ns = 0);

    void clear_caches(tier::TierMask mask = tier::TierMask::all);
    bool set_loras(std::vector<std::pair<std::filesystem::path, float>> loras,
                   std::vector<uint64_t> lora_keys);
    std::size_t force_park_to_disk();
    bool set_max_active_slots(int max_slots) noexcept;
    int max_active_slots() const noexcept {  // dead-wiring-ok: test-hook
        return max_active_slots_.load(std::memory_order_acquire);
    }
    uint64_t max_zero_progress_streak() const noexcept {  // dead-wiring-ok: test-hook
        return max_zero_progress_streak_.load(std::memory_order_acquire);
    }
    bool is_healthy() const noexcept {
        return !fatal_device_error_.load(std::memory_order_acquire);
    }

    int waiting_requests() const noexcept {
        return waiting_count_.load(std::memory_order_acquire);
    }
    LoopStats stats() const;
    std::vector<LayerResidency> layer_residency() const;
    const KvPool& kv_pool() const noexcept { return kv_pool_; }

  private:
    struct Request {
        uint64_t id = 0;
        std::vector<int32_t> prompt_ids;
        std::vector<PromptImage> images;
        std::vector<tier::ImageDigest> image_digests;
        std::array<int, 4> checkpoint_splits{0, 0, 0, 0};
        int checkpoint_split_count = 0;
        uint64_t tenant_ns = 0;
        int32_t lora = k_no_lora;
        bool cache_parkable = true;
        int max_new_tokens = 0;
        Sampling sampling{};
        std::vector<int32_t> forced_owned;
        std::vector<int32_t> stop_ids;
        std::function<bool(std::span<const int32_t>)> on_tokens;
        CancelToken cancel{};
        std::function<void(int, int)> on_prefill;
        std::function<void(std::span<const TokenLogprob>)> on_token_logprobs;
        std::function<void(int, int)> on_prefill_progress;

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
        enum class Kind : uint8_t { clear_caches, force_park, set_loras };
        Kind kind = Kind::clear_caches;
        tier::TierMask mask = tier::TierMask::all;
        std::size_t parked_count = 0;
        std::vector<std::pair<std::filesystem::path, float>> loras;
        std::vector<uint64_t> lora_keys;
        bool is_applied = false;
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
    };

    struct AdmitSlotGuard {
        Loop& loop;
        int32_t slot_id = -1;
        bool spec_bound = false;
        uint64_t restore_order = 0;
        void release() noexcept { slot_id = -1; }
        ~AdmitSlotGuard() noexcept { discard(); }
        void discard() noexcept {
            if (slot_id < 0) return;
            try {
                if (restore_order && !loop.kv_pool_.release_admission(slot_id, restore_order)) {
                    release();
                    return;
                }
                loop.invalidate_pending_batch_draft_slot(slot_id);
                if (spec_bound) loop.spec_gate_.release_slot(slot_id);
                if (!restore_order) loop.kv_pool_.release_slot(slot_id);
                loop.flush_invalidated_kv_pages();
            } catch (...) {
            }
            loop.reset_slot_and_drafter(slot_id);
            release();
        }
    };

    struct IdleSlot0 {
        bool active = false;
        uint64_t tenant_ns = 0;
        int prompt_tokens = 0;
        int saved_split = 0;
        std::vector<int32_t> tokens;
        std::vector<tier::ImageDigest> image_digests;
        bool drafter_synced = false;
    };

    struct PendingBatchDraft {
        draft::BatchProposeHandle handle{};
        int slot_count = 0;
        int slot_stride_tokens = 0;
        std::array<int32_t, models::k_max_active_slots> slot_ids{};
        std::array<int32_t, models::k_max_active_slots> anchor_tokens{};
        std::array<int32_t, models::k_max_active_slots> seq_tokens{};
        int suffix_slot_count = 0;
        std::array<int32_t, models::k_max_active_slots> suffix_slot_ids{};
        std::array<int32_t, models::k_max_active_slots> suffix_anchor_tokens{};
        std::array<int32_t, models::k_max_active_slots> suffix_seq_tokens{};
        std::array<int32_t, models::k_max_active_slots> suffix_counts{};
        std::array<bool, models::k_max_active_slots> suffix_strong{};
        std::vector<int32_t> suffix_tokens;
        std::vector<float> suffix_confs;
    };

    struct BatchDraftProposals {
        int stride_tokens = 1;
        std::vector<int32_t> tokens;
        std::vector<float> confidences;
        std::array<int32_t, models::k_max_active_slots> counts{};
        std::array<bool, models::k_max_active_slots> has_neural{};
        std::array<bool, models::k_max_active_slots> has_suffix{};

        void assign_slot(int decode_index, const int32_t* src_tokens, const float* src_confs,
                         int token_count, bool from_neural, bool from_suffix) noexcept;
    };

    void discard_pending_batch_draft() noexcept;
    void invalidate_pending_batch_draft_slot(int32_t slot_id) noexcept;
    GrammarAsyncWorker& ensure_grammar_worker();
    void release_idle_slot0() noexcept;
    int park_idle_slot0_to_tier(uint64_t protected_id = 0, bool skip_live_checkpoint = false,
                                uint64_t* out_store_id = nullptr, bool force_sync = false);
    bool park_cached_branches_above(int page_limit, uint64_t protected_id = 0);
    bool try_admit_idle_slot0(const std::shared_ptr<Request>& req,
                              std::vector<int32_t>& full_tokens);
    void flush_invalidated_kv_pages();
    int sync_shrink_kv_pages(int desired_pages, bool park_before_evict = false,
                             uint64_t protected_id = 0, bool force_evict_unparked = false,
                             bool release_to_driver = false);
    void reclaim_kv_for_vision_scratch(std::span<const PromptImage> chunk_imgs);
    KvEvictMode ensure_kv_capacity(int need_pages, uint64_t protected_id = 0);
    int effective_prefill_chunk_tokens() const noexcept;
    bool try_grow_kv_pages(int min_needed_pages, int preferred_pages);
    void restore_expert_cache(int mapped_pages);
    void maybe_reclaim_idle_vmm(bool force_now);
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
    uint64_t lora_key(int32_t lora) const;
    void run_control_cmd(const std::shared_ptr<ControlCmd>& cmd);
    std::size_t kv_vram_extent(int pages) const noexcept;
    std::size_t context_growth_bytes() const;
    void sync_waiting_gauges_locked() noexcept;
    bool is_stopping_requested() const noexcept {
        return stop_cancel_flag_.load(std::memory_order_acquire) != 0;
    }
    bool is_request_cancelled(const Request& req) const noexcept {
        return req.cancel.is_requested() || is_stopping_requested();
    }
    CancelToken effective_cancel_token(const Request& req) const noexcept {
        return req.cancel.reason != nullptr ? req.cancel : CancelToken{&stop_cancel_flag_};
    }
    struct AdmitHeadroom {
        int remaining_gen_tokens = 0;
        int spec_tokens = 0;
        int seal_tail_tokens = 0;
    };

    AdmitHeadroom compute_admit_headroom(const Request& req) const noexcept;
    void compact_cancelled_waiting();
    void force_release_orphan_slots_and_evict_l1() noexcept;
    void try_admit_waiting();
    bool admit_one(std::shared_ptr<Request> req);
    SplitPlan plan_prefill_split(const ActiveReq& active_req, int max_chunk_tokens) const noexcept;
    void finish_prefill_slot(ActiveReq& active_req, const SplitPlan& split,
                             const models::PrefillResult& result, bool allow_solo_spec);
    void step_prefill(ActiveReq& ar);
    void step_prefill_batch(std::size_t leader_idx, int decode_count);
    bool step_solo_spec(ActiveReq& active_req);
    void step_batched_decode();
    static draft::ProposeSlot make_propose_slot(const ActiveReq& active_req,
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
    void commit_batch_results(std::span<const std::size_t> decode_indices,
                              std::span<const models::SlotInput> slot_inputs,
                              const models::BatchResult& batch_result, bool used_spec,
                              int batch_tree_nodes, bool record_taps, int max_neural_slots,
                              int max_suffix_slots, int max_verify_rows, int drafter_max_tokens,
                              int stride_tokens, double step_round_ms);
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
    models::SlotSampling build_slot_sampling(const ActiveReq& ar, bool has_gumbel) const noexcept;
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
    void fence_park_reads() noexcept;
    void fence_park_slot(models::SlotRef dst_slot) noexcept;
    void record_park_read(std::optional<models::SlotRef> state_slot) noexcept;
    bool park_snapshot_to_tier(tier::Entry entry, std::span<const int32_t> page_ids,
                               std::optional<models::SlotRef> state_slot, bool sync_disk,
                               uint64_t protected_id = 0, uint64_t* out_store_id = nullptr);
    int park_prefix_for_slot(int32_t slot_id, std::span<const int32_t> tokens,
                             std::span<const tier::ImageDigest> image_digests, uint64_t eff_tenant,
                             int highest_saved_split, int prompt_tokens, bool warmed_prefix,
                             uint64_t protected_id = 0, bool skip_live_checkpoint = false,
                             bool allow_active_state = true, uint64_t* out_store_id = nullptr,
                             bool force_sync = false);
    void park_evicted_checkpoint(const KvEvictedCheckpoint& evicted);
    bool park_active_to_tier(const ActiveReq& ar, bool warmed_prefix);
    std::size_t run_force_park_on_worker();
    void enqueue_bg_park(tier::Entry entry, std::vector<std::byte> blob, uint64_t protected_id = 0);
    bool bg_park_has_matching_prefix(std::span<const int32_t> tokens,
                                     std::span<const tier::ImageDigest> image_digests,
                                     uint64_t eff_tenant, int min_tokens = 1,
                                     bool allow_equal = false) const noexcept;
    void cancel_bg_park() noexcept;
    void drain_bg_park() noexcept;
    void stop_bg_park() noexcept;
    void bg_park_main() noexcept;
    std::chrono::steady_clock::time_point now() const;

    models::ModelRuntime& runtime_;
    draft::Drafter* drafter_ = nullptr;
    tier::Store* store_ = nullptr;
    LoopConfig cfg_{};
    LoopHostOps ops_{};
    ClockFn clock_{};

    models::BatchSpec batch_spec_{};
    draft::DraftCostModel batch_draft_policy_{};
    draft::BatchSpecGate spec_gate_{};
    std::chrono::steady_clock::time_point batch_prev_step_end_{};
    bool has_batch_prev_step_end_ = false;
    KvPool kv_pool_;
    int init_mapped_pages_ = 0;
    PendingBatchDraft pending_batch_draft_{};
    std::unique_ptr<GrammarAsyncWorker> grammar_worker_;
    std::vector<uint32_t> packed_grammar_bitmasks_;

    std::mutex stop_mu_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    bool stopping_ = false;
    std::atomic<uint8_t> stop_cancel_flag_{0};
    uint64_t next_req_id_ = 1;
    std::deque<std::shared_ptr<Request>> waiting_;
    std::deque<std::shared_ptr<ControlCmd>> control_cmds_;
    std::vector<std::unique_ptr<ActiveReq>> active_;

    IdleSlot0 idle_slot0_{};
    uint64_t park_read_active_mask_ = 0;
    uint64_t park_read_ckpt_mask_ = 0;
    bool park_read_pending_ = false;
    bool park_read_overflow_ = false;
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

    std::atomic<int> waiting_count_{0};
    std::atomic<int> parked_request_count_{0};
    std::atomic<int> active_request_count_{0};
    std::atomic<int> max_active_slots_{1};
    std::atomic<bool> fatal_device_error_{false};
    std::atomic<int> used_ctx_tokens_{0};
    mutable std::mutex gauges_mu_;
    models::ElasticCacheState cache_state_{};
    models::KvMemoryStats kv_memory_{};
    std::atomic<uint64_t> live_prefill_tok_s_bits_{0};
    std::atomic<uint64_t> live_decode_tok_s_bits_{0};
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
