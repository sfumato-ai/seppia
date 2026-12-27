#include "engine/loop.h"

#include "core/admission.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/fault.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "models/common/spill_moe.h"
#include "seppia/vram.h"
#include "tier/prefix.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <future>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace seppia::engine {
namespace {

constexpr double k_mixed_decode_to_prefill_ratio = 1.0;
constexpr double k_max_decode_credit_ms = 250.0;
constexpr double k_min_credit_eps_ms = 1e-6;
constexpr std::size_t k_max_sync_park_branches = 8;

std::exception_ptr clone_exception(const std::exception_ptr& ep) noexcept {
    if (!ep) return nullptr;
    try {
        std::rethrow_exception(ep);
    } catch (const DeviceError& e) {
        return std::make_exception_ptr(e);
    } catch (const admission::Exhausted& e) {
        return std::make_exception_ptr(e);
    } catch (const std::invalid_argument& e) {
        return std::make_exception_ptr(e);
    } catch (const std::out_of_range& e) {
        return std::make_exception_ptr(e);
    } catch (const std::logic_error& e) {
        return std::make_exception_ptr(e);
    } catch (const std::bad_alloc& e) {
        return std::make_exception_ptr(e);
    } catch (const std::runtime_error& e) {
        return std::make_exception_ptr(e);
    } catch (const std::exception& e) {
        return std::make_exception_ptr(std::runtime_error(e.what()));
    } catch (...) {
        return std::make_exception_ptr(
            std::runtime_error("engine::Loop: unknown worker exception"));
    }
}

std::exception_ptr take_recipient_exception(std::exception_ptr& ep,
                                            std::size_t remaining) noexcept {
    return remaining <= 1 ? std::move(ep) : clone_exception(ep);
}

bool is_current_source(const tier::Store& store, const tier::Meta& source) {
    const auto current = store.meta(source.id);
    if (current.get() == &source) return true;
    if (!current || store.kind() != tier::Kind::host_and_disk ||
        source.resident != tier::Location::disk) return false;
    return current->id == source.id && current->resident == source.resident &&
           current->payload_bytes == source.payload_bytes &&
           tier::same_entry(current->entry, source.entry);
}

struct CheckpointSave {
    KvPool& pool;
    int32_t slot;

    CheckpointSave(KvPool& owner, int32_t id) noexcept : pool(owner), slot(id) {}
    CheckpointSave(const CheckpointSave&) = delete;
    CheckpointSave& operator=(const CheckpointSave&) = delete;

    void commit() noexcept { slot = -1; }
    ~CheckpointSave() noexcept {
        if (slot < 0) return;
        try {
            pool.discard_checkpoint(slot);
        } catch (...) {
        }
    }
};

KvPoolConfig make_pool_config(const models::BatchSpec& spec, kv::Format kv_fmt,
                              tier::CacheIsolation isolation) noexcept {
    KvPoolConfig cfg{};
    cfg.page_tokens = spec.page_tokens > 0 ? spec.page_tokens : 16;
    cfg.min_prefix_align_tokens =
        spec.min_prefix_align_tokens >= cfg.page_tokens ? spec.min_prefix_align_tokens : cfg.page_tokens;
    cfg.max_slots = std::clamp(spec.max_slots, 1, models::k_max_active_slots);
    cfg.reserved_max_pages = std::max(1, spec.max_kv_pages);
    cfg.mapped_pages = std::clamp(spec.mapped_kv_pages, 0, cfg.reserved_max_pages);
    cfg.grow_step_pages = std::max(1, std::min(512, cfg.reserved_max_pages));
    cfg.checkpoint_slots = std::max(0, spec.checkpoint_slots);
    cfg.branch_mode = spec.branch_mode;
    cfg.isolation = isolation;
    cfg.kv_format = kv_fmt;
    return cfg;
}

}  // namespace

Loop::Loop(models::ModelRuntime& runtime, draft::Drafter* drafter, tier::Store* store,
           const LoopConfig& config, LoopHostOps ops, ClockFn clock)
    : runtime_(runtime),
      drafter_(drafter),
      store_(store),
      cfg_(config),
      ops_(std::move(ops)),
      clock_(std::move(clock)),
      batch_spec_(runtime.batch_spec()),
      spec_gate_(config.spec_policy),
      kv_pool_(make_pool_config(batch_spec_, runtime.kv_format(), config.cache_isolation)),
      init_mapped_pages_(kv_pool_.stats().mapped_pages),
      max_active_slots_(kv_pool_.config().max_slots) {
    reload_tier_index();
    const auto start = [this](std::thread& worker, WorkerRole role) {
        std::promise<void> startup;
        auto ready = startup.get_future();
        worker = std::thread([this, role, startup = std::move(startup)]() mutable {
            try {
                if (ops_.on_worker_start) ops_.on_worker_start(role);
                if (role == WorkerRole::serving) {
                    const models::BatchSpec refreshed = runtime_.batch_spec();
                    if (refreshed.max_kv_pages > 0 &&
                        refreshed.max_kv_pages < kv_pool_.config().reserved_max_pages) {
                        kv_pool_.clamp_reserved_max_pages(refreshed.max_kv_pages);
                    }
                    batch_spec_ = refreshed;
                    refresh_elastic_cache_gauges();
                }
            } catch (...) {
                startup.set_exception(std::current_exception());
                return;
            }
            startup.set_value();
            if (role == WorkerRole::parking) bg_park_main();
            else worker_main();
        });
        ready.get();
    };
    try {
        if (!cfg_.sync_bg_park && store_ != nullptr && ops_.snapshot_pages_to_bytes != nullptr) {
            start(bg_park_worker_, WorkerRole::parking);
        }
        start(worker_, WorkerRole::serving);
    } catch (...) {
        stop();
        throw;
    }
}

Loop::~Loop() noexcept { stop(); }

void Loop::stop() noexcept {
    std::lock_guard stop_lock(stop_mu_);
    {
        std::lock_guard lock(mu_);
        if (stopping_) return;
        stopping_ = true;
        stop_cancel_flag_.store(static_cast<uint8_t>(CancelReason::shutdown),
                                std::memory_order_release);
    }
    cancel_bg_park();
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
    stop_bg_park();
    grammar_worker_.reset();
}

std::chrono::steady_clock::time_point Loop::now() const {
    auto t = clock_ ? clock_() : std::chrono::steady_clock::now();
    int64_t jump_s = 0;
    if (fault::should_fail(fault::Point::clock_jump, 0, &jump_s)) {
        t += std::chrono::seconds(jump_s != 0 ? jump_s : 3600);
    }
    return t;
}

GenerateStats Loop::generate(
    const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    const std::function<void(int reused_tokens, int cache_created_tokens)>& on_prefill,
    const std::function<void(std::span<const TokenLogprob>)>& on_token_logprobs,
    const std::function<void(int done, int total)>& on_prefill_progress) {
    const image::GridSpec vision_grid = runtime_.vision_grid();
    const int max_prompt = plan::max_prompt_tokens(
        runtime_.max_ctx_tokens(), kv_pool_.config().reserved_max_pages,
        kv_pool_.config().page_tokens, runtime_.kv_format(), batch_spec_.checkpoint_slots > 0);
    plan::validate(prompt, max_new_tokens, sampling, max_prompt + 1,
                   effective_prefill_chunk_tokens(), runtime_.has_vision(), vision_grid,
                   runtime_.supports_logprobs(), runtime_.supports_sliced_vision());

    auto req = std::make_shared<Request>();
    req->prompt_ids.assign(prompt.ids.begin(), prompt.ids.end());
    req->images.assign(prompt.images.begin(), prompt.images.end());
    if (!req->images.empty()) {
        req->image_digests = compute_image_digests(req->images, vision_grid);
    }
    req->cache_prompt = prompt.cache_prompt;
    req->checkpoint_splits = prompt.checkpoint_splits;
    req->checkpoint_split_count =
        req->cache_prompt ? std::clamp(prompt.checkpoint_split_count, 0, 4) : 0;
    req->lora = prompt.lora.value_or(cfg_.default_lora);
    req->cache_parkable = prompt.cache_parkable;
    req->max_new_tokens = max_new_tokens;
    req->sampling = sampling;
    if (!sampling.forced.empty()) {
        req->forced_owned.assign(sampling.forced.begin(), sampling.forced.end());
        req->sampling.forced = req->forced_owned;
    }
    req->stop_ids.assign(stop_ids.begin(), stop_ids.end());
    req->on_tokens = on_tokens;
    req->cancel = cancel;
    req->on_prefill = on_prefill;
    req->on_token_logprobs = on_token_logprobs;
    req->on_prefill_progress = on_prefill_progress;
    req->resolved_seed = models::resolve_seed(sampling.seed);
    req->stats.prompt_tokens = static_cast<int>(req->prompt_ids.size());
    req->submitted_at = now();

    {
        std::lock_guard lock(mu_);
        if (stopping_) throw std::runtime_error("engine::Loop: loop stopped");
        if (fatal_device_error_.load(std::memory_order_acquire)) {
            throw DeviceError(0, true, "engine::Loop: fatal device error");
        }
        req->tenant_ns = tier::lora_tenant_ns(prompt.tenant_ns, lora_key(req->lora));
        req->id = next_req_id_++;
        waiting_.push_back(req);
        sync_waiting_gauges_locked();
    }
    cv_.notify_one();

    std::unique_lock done_lock(req->done_mu);
    req->done_cv.wait(done_lock, [&] { return req->done; });
    std::exception_ptr err = std::move(req->error);
    done_lock.unlock();
    if (err) std::rethrow_exception(std::move(err));
    return req->stats;
}

uint64_t Loop::lora_key(int32_t lora) const {
    return lora == k_no_lora ? 0 : cfg_.lora_keys.at(static_cast<std::size_t>(lora));
}

WarmStats Loop::warm_prefix(std::span<const int32_t> prefix, uint64_t tenant_ns) {
    if (prefix.empty()) throw std::invalid_argument("engine::Loop::warm_prefix: prefix is empty");
    if (static_cast<int>(prefix.size()) >= runtime_.max_ctx_tokens()) {
        throw std::invalid_argument("engine::Loop::warm_prefix: prefix exceeds max_ctx_tokens");
    }
    auto req = std::make_shared<Request>();
    req->prompt_ids.assign(prefix.begin(), prefix.end());
    req->lora = cfg_.default_lora;
    req->max_new_tokens = 0;
    req->resolved_seed = models::resolve_seed(std::nullopt);
    req->is_warm_only = true;
    req->stats.prompt_tokens = static_cast<int>(req->prompt_ids.size());
    req->submitted_at = now();
    {
        std::lock_guard lock(mu_);
        if (stopping_) throw std::runtime_error("engine::Loop: loop stopped");
        if (fatal_device_error_.load(std::memory_order_acquire)) {
            throw DeviceError(0, true, "engine::Loop: fatal device error");
        }
        req->tenant_ns = tier::lora_tenant_ns(tenant_ns, lora_key(req->lora));
        req->id = next_req_id_++;
        waiting_.push_back(req);
        sync_waiting_gauges_locked();
    }
    cv_.notify_one();
    std::unique_lock done_lock(req->done_mu);
    req->done_cv.wait(done_lock, [&] { return req->done; });
    std::exception_ptr err = std::move(req->error);
    done_lock.unlock();
    if (err) std::rethrow_exception(std::move(err));
    WarmStats out = req->warm_stats;
    out.prefix_tokens = req->stats.prompt_tokens;
    out.reused_tokens = req->stats.reused_tokens;
    out.reuse = req->stats.reuse;
    out.prefill_s = req->stats.prefill_s;
    if (store_ != nullptr) out.parking = store_->stats();
    return out;
}

void Loop::clear_caches(tier::TierMask mask) {
    auto cmd = std::make_shared<ControlCmd>();
    cmd->kind = ControlCmd::Kind::clear_caches;
    cmd->mask = mask;
    run_control_cmd(cmd);
}

bool Loop::set_loras(std::vector<std::pair<std::filesystem::path, float>> loras,
                     std::vector<uint64_t> lora_keys) {
    auto cmd = std::make_shared<ControlCmd>();
    cmd->kind = ControlCmd::Kind::set_loras;
    cmd->loras = std::move(loras);
    cmd->lora_keys = std::move(lora_keys);
    run_control_cmd(cmd);
    return cmd->is_applied;
}

void Loop::run_control_cmd(const std::shared_ptr<ControlCmd>& cmd) {
    {
        std::lock_guard lock(mu_);
        if (stopping_) return;
        if (fatal_device_error_.load(std::memory_order_acquire)) {
            throw DeviceError(0, true, "engine::Loop: fatal device error");
        }
        control_cmds_.push_back(cmd);
    }
    cv_.notify_one();
    std::unique_lock lk(cmd->mu);
    cmd->cv.wait(lk, [&] { return cmd->done; });
    std::exception_ptr err = std::move(cmd->error);
    lk.unlock();
    if (err) std::rethrow_exception(std::move(err));
}

bool Loop::set_max_active_slots(int max_slots) noexcept {
    const int cap = kv_pool_.config().max_slots;
    if (max_slots < 1 || max_slots > cap) return false;
    max_active_slots_.store(max_slots, std::memory_order_release);
    return true;
}

LoopStats Loop::stats() const {
    const KvPoolStats ks = kv_pool_.stats();
    const int active_slots = active_request_count_.load(std::memory_order_acquire);
    const double live_pf =
        active_slots > 0
            ? std::bit_cast<double>(live_prefill_tok_s_bits_.load(std::memory_order_acquire))
            : 0.0;
    const double live_dec =
        active_slots > 0
            ? std::bit_cast<double>(live_decode_tok_s_bits_.load(std::memory_order_acquire))
            : 0.0;
    std::lock_guard lock(gauges_mu_);
    return LoopStats{
        active_slots,
        max_active_slots_.load(std::memory_order_acquire),
        used_ctx_tokens_.load(std::memory_order_relaxed),
        ks.preemptions,
        parked_request_count_.load(std::memory_order_acquire),
        ks,
        cache_state_.live_slots,
        cache_state_.max_slots,
        cache_state_.direct_experts,
        live_pf,
        live_dec,
        kv_memory_.committed_bytes,
        kv_memory_.reserved_bytes,
    };
}

std::vector<LayerResidency> Loop::layer_residency() const {
    std::lock_guard lock(gauges_mu_);
    return cache_state_.layer_residency;
}

void Loop::publish_live_prefill(int64_t now_ns, int tokens, double dur_s) noexcept {
    const double rate = prefill_rate_window_.record(now_ns, tokens, dur_s);
    live_prefill_tok_s_bits_.store(std::bit_cast<uint64_t>(rate), std::memory_order_release);
}

void Loop::publish_live_decode(int64_t now_ns, int tokens, double dur_s) noexcept {
    const double rate = decode_rate_window_.record(now_ns, tokens, dur_s);
    live_decode_tok_s_bits_.store(std::bit_cast<uint64_t>(rate), std::memory_order_release);
}

void Loop::clear_live_prefill() noexcept {
    prefill_rate_window_.clear();
    live_prefill_tok_s_bits_.store(0, std::memory_order_release);
}

void Loop::clear_live_decode() noexcept {
    decode_rate_window_.clear();
    live_decode_tok_s_bits_.store(0, std::memory_order_release);
}

void Loop::refresh_elastic_cache_gauges() noexcept {
    const models::ElasticCacheState ecs = runtime_.elastic_cache_state();
    const models::KvMemoryStats km = runtime_.kv_memory_stats();
    std::lock_guard lock(gauges_mu_);
    cache_state_ = ecs;
    kv_memory_ = km;
}

int Loop::effective_prefill_chunk_tokens() const noexcept {
    const int rt = runtime_.effective_prefill_chunk_tokens();
    return rt > 0 ? std::min(cfg_.prefill_chunk_tokens, rt) : cfg_.prefill_chunk_tokens;
}

void Loop::fence_park_reads() noexcept {
    if (!park_read_pending_) return;
    park_read_active_mask_ = 0;
    park_read_ckpt_mask_ = 0;
    park_read_pending_ = false;
    park_read_overflow_ = false;
    if (!ops_.fence_park_reads) return;
    try {
        ops_.fence_park_reads();
    } catch (const std::exception& error) {
        perf::state().note("park_read_fence_error", error.what());
    } catch (...) {
        perf::state().note("park_read_fence_error", "unknown error while fencing KV park reads");
    }
}

void Loop::record_park_read(std::optional<models::SlotRef> state_slot) noexcept {
    park_read_pending_ = true;
    if (!state_slot.has_value()) return;
    if (state_slot->id < 0 || state_slot->id >= 64) {
        park_read_overflow_ = true;
        return;
    }
    const uint64_t bit = uint64_t{1} << static_cast<unsigned>(state_slot->id);
    if (state_slot->kind == models::SlotKind::checkpoint) {
        park_read_ckpt_mask_ |= bit;
    } else {
        park_read_active_mask_ |= bit;
    }
}

void Loop::fence_park_slot(models::SlotRef dst_slot) noexcept {
    if (!park_read_pending_) return;
    const uint64_t mask = (dst_slot.kind == models::SlotKind::checkpoint)
                              ? park_read_ckpt_mask_
                              : park_read_active_mask_;
    const bool overlaps = park_read_overflow_ ||
                          ((dst_slot.id < 0 || dst_slot.id >= 64)
                               ? (mask != 0)
                               : ((mask & (uint64_t{1} << static_cast<unsigned>(dst_slot.id))) !=
                                  0));
    if (overlaps) fence_park_reads();
}

void Loop::flush_invalidated_kv_pages() {
    const std::vector<int32_t> freed = kv_pool_.take_freed_pages();
    if (!freed.empty()) runtime_.invalidate_kv_pages(freed);
}

int Loop::sync_shrink_kv_pages(int desired_pages, bool park_before_evict, uint64_t protected_id,
                               bool force_evict_unparked, bool release_to_driver) {
    const int floor_pages = std::max(desired_pages, init_mapped_pages_);
    if (park_before_evict && !force_evict_unparked) {
        const auto unparked = kv_pool_.recent_unparked_branches(
            cfg_.min_park_tokens, k_max_sync_park_branches + 1, floor_pages);
        if (!unparked.empty()) {
            if (store_ == nullptr || unparked.size() > k_max_sync_park_branches ||
                !park_cached_branches_above(floor_pages, protected_id)) {
                return kv_pool_.stats().mapped_pages;
            }
        }
    } else if (park_before_evict && store_ != nullptr) {
        (void)park_cached_branches_above(floor_pages, protected_id);
    }
    (void)kv_pool_.evict_cached_above(floor_pages);
    const int pool_after = kv_pool_.shrink_mapped(floor_pages);
    flush_invalidated_kv_pages();
    fence_park_reads();
    const int rt_after = runtime_.shrink_kv_pages(pool_after, release_to_driver);
    SEPPIA_CHECK(rt_after >= pool_after,
                 "engine::Loop: runtime shrank below KvPool live page floor");
    if (rt_after > pool_after) kv_pool_.grow_mapped(rt_after);
    refresh_elastic_cache_gauges();
    return rt_after;
}

std::size_t Loop::kv_vram_extent(int pages) const noexcept {
    const std::size_t granularity =
        std::max(cfg_.kv_layout.granularity_bytes, cfg_.kv_layout.vmm_grow_chunk_bytes);
    const auto extent = cfg_.uses_kv_resident
                            ? cfg_.kv_layout.index_plane_extent(pages, granularity)
                            : cfg_.kv_layout.extent(pages, granularity);
    return extent.value_or(0);
}

std::size_t Loop::context_growth_bytes() const {
    if (runtime_.elastic_cache_state().max_slots > 0) return 0;
    const KvPoolStats pool = kv_pool_.stats();
    const int context_pages = std::min(
        pool.reserved_max_pages,
        math::ceil_div(runtime_.max_ctx_tokens(), kv_pool_.config().page_tokens));
    return vram::sat_sub(kv_vram_extent(context_pages), kv_vram_extent(pool.mapped_pages));
}

void Loop::reclaim_kv_for_vision_scratch(std::span<const PromptImage> chunk_imgs) {
    if (chunk_imgs.empty() || (!ops_.query_vram_headroom_bytes && !ops_.query_vram_bytes)) return;
    const KvPoolStats ks = kv_pool_.stats();
    if (ks.mapped_pages <= init_mapped_pages_) return;
    const std::size_t vis_need = runtime_.vision_encode_scratch_bytes(chunk_imgs);
    if (vis_need == 0) return;

    std::size_t deficit = 0;
    bool resolved = false;
    if (ops_.query_vram_headroom_bytes) {
        if (const auto headroom = ops_.query_vram_headroom_bytes()) {
            resolved = true;
            if (*headroom >= vis_need) return;
            deficit = vis_need - *headroom;
        }
    }
    if (!resolved) {
        if (!ops_.query_vram_bytes) return;
        const auto [free_vram, total_vram] = ops_.query_vram_bytes();
        if (total_vram == 0 || free_vram > total_vram) return;
        const std::size_t need_free = models::vision_host::sum(cfg_.vram_floor_bytes, vis_need);
        if (free_vram >= need_free) return;
        deficit = need_free - free_vram;
    }

    int target_pages = init_mapped_pages_;
    const bool has_layout = cfg_.kv_layout.bytes_per_page() > 0;
    if (has_layout) {
        const std::size_t cur_bytes = kv_vram_extent(ks.mapped_pages);
        int lo = init_mapped_pages_;
        int hi = ks.mapped_pages;
        while (lo < hi) {
            const int mid = lo + (hi - lo + 1) / 2;
            const std::size_t freed = vram::sat_sub(cur_bytes, kv_vram_extent(mid));
            if (freed >= deficit) lo = mid;
            else hi = mid - 1;
        }
        target_pages = lo;
    } else if (batch_spec_.kv_page_bytes > 0) {
        const int elastic_pages = ks.mapped_pages - init_mapped_pages_;
        const std::size_t pages_needed = 1 + (deficit - 1) / batch_spec_.kv_page_bytes;
        const int reclaim_pages = static_cast<int>(
            std::min<std::size_t>(static_cast<std::size_t>(elastic_pages), pages_needed));
        target_pages = std::max(init_mapped_pages_, ks.mapped_pages - reclaim_pages);
    }
    if (target_pages >= ks.mapped_pages) return;
    uint64_t idle_store_id = 0;
    if (idle_slot0_.active) {
        (void)park_idle_slot0_to_tier(0, false, &idle_store_id, true);
        release_idle_slot0();
    }
    const int after =
        sync_shrink_kv_pages(target_pages, store_ != nullptr, idle_store_id, true, true);
    if (after < ks.mapped_pages) {
        perf::state().note("kv_shrink_for_vision_scratch",
                           "reclaimed idle elastic KV pages before vision encode");
    }
}

bool Loop::try_grow_kv_pages(int min_needed_pages, int preferred_pages) {
    KvPoolStats ks = kv_pool_.stats();
    const int min_target =
        std::min(ks.reserved_max_pages, std::max(ks.mapped_pages, min_needed_pages));
    const int want = std::min(ks.reserved_max_pages, std::max(min_target, preferred_pages));
    auto grow = [&](int target, int min_req) {
        int grown;
        try {
            if (fault::should_fail(fault::Point::vram_oom)) {
                throw admission::Exhausted(admission::Resource{admission::ResourceKind::device, 0},
                                           "fault: vram_oom");
            }
            grown = runtime_.grow_kv_pages(target, min_req);
        } catch (const admission::Exhausted&) {
            if (runtime_.batch_spec().mapped_kv_pages != ks.mapped_pages) {
                throw std::logic_error("KV pressure changed the committed mapping");
            }
            if (target == min_target && !ks.active_slots) throw;
            return;
        }
        if (grown < ks.mapped_pages || grown > ks.reserved_max_pages ||
            runtime_.batch_spec().mapped_kv_pages != grown) {
            throw std::logic_error("invalid KV growth result");
        }
        if (grown == ks.mapped_pages) return;
        kv_pool_.grow_mapped(grown);
        refresh_elastic_cache_gauges();
        ks = kv_pool_.stats();
    };
    if (want > ks.mapped_pages) grow(want, min_target);
    if (ks.mapped_pages < min_target && want > min_target) grow(min_target, min_target);
    return ks.mapped_pages >= min_target;
}

void Loop::restore_expert_cache(int mapped_pages) {
    if (!runtime_.elastic_cache_state().is_degraded() ||
        kv_pool_.stats().mapped_pages != mapped_pages) return;
    fence_park_reads();
    if (runtime_.shrink_kv_pages(mapped_pages) != mapped_pages ||
        runtime_.batch_spec().mapped_kv_pages != mapped_pages) {
        throw std::logic_error("expert restoration changed the committed KV mapping");
    }
    refresh_elastic_cache_gauges();
}

void Loop::maybe_reclaim_idle_vmm(bool force_now) {
    if (!active_.empty()) {
        has_idle_since_ = false;
        return;
    }
    if (!force_now && cfg_.idle_vmm_reclaim_ms <= 0) {
        has_idle_since_ = false;
        return;
    }
    const KvPoolStats ks = kv_pool_.stats();
    if (ks.mapped_pages <= init_mapped_pages_) {
        has_idle_since_ = false;
        return;
    }
    if (!force_now && cfg_.idle_vmm_reclaim_ms > 0) {
        const auto cur = now();
        if (!has_idle_since_) {
            idle_since_ = cur;
            has_idle_since_ = true;
            return;
        }
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(cur - idle_since_).count();
        if (elapsed_ms < cfg_.idle_vmm_reclaim_ms) return;
    }
    if (store_ == nullptr) {
        if (idle_slot0_.active) release_idle_slot0();
        (void)kv_pool_.evict_cached_above(init_mapped_pages_);
        const int live_pages = kv_pool_.highest_live_page_id() + 1;
        const int target_pages = std::max(init_mapped_pages_, live_pages);
        const int after = sync_shrink_kv_pages(target_pages, false, 0, true, true);
        if (after >= ks.mapped_pages && runtime_.elastic_cache_state().is_degraded()) {
            idle_reclaim_blocked_ = true;
        }
        has_idle_since_ = false;
        return;
    }
    uint64_t idle_store_id = 0;
    if (idle_slot0_.active) {
        const int parked_tokens = park_idle_slot0_to_tier(0, false, &idle_store_id, true);
        const int idle_tokens = static_cast<int>(idle_slot0_.tokens.size());
        if (parked_tokens <= 0 || (idle_tokens - parked_tokens) > cfg_.min_park_tokens ||
            idle_store_id == 0 || store_->meta(idle_store_id) == nullptr) {
            idle_reclaim_blocked_ = true;
            has_idle_since_ = false;
            perf::state().note_engine("idle_vmm_reclaim_skipped",
                                      "warm session exceeds tier budget; preserving L1 VRAM");
            return;
        }
    }
    if (kv_pool_.recent_unparked_branches(cfg_.min_park_tokens, k_max_sync_park_branches + 1,
                                          init_mapped_pages_)
            .size() > k_max_sync_park_branches ||
        !park_cached_branches_above(init_mapped_pages_, idle_store_id)) {
        idle_reclaim_blocked_ = true;
        has_idle_since_ = false;
        return;
    }
    if (idle_slot0_.active) {
        if (idle_store_id == 0 || store_->meta(idle_store_id) == nullptr) {
            idle_reclaim_blocked_ = true;
            has_idle_since_ = false;
            perf::state().note_engine(
                "idle_vmm_reclaim_skipped",
                "warm session evicted from tier before reclaim; preserving L1 VRAM");
            return;
        }
        release_idle_slot0();
    }
    (void)sync_shrink_kv_pages(init_mapped_pages_, true, idle_store_id, false, true);
    has_idle_since_ = false;
}

void Loop::reset_slot_and_drafter(int32_t slot_id) noexcept {
    if (slot_id < 0) return;
    fence_park_slot(models::SlotRef{slot_id, models::SlotKind::active});
    try {
        runtime_.reset_slot(slot_id);
    } catch (...) {
    }
    if (drafter_ != nullptr) {
        try {
            drafter_->reset_slot(slot_id, runtime_.stream());
        } catch (...) {
        }
    }
}

void Loop::sync_slot_pages(int32_t slot_id) {
    const std::vector<int32_t> pages = kv_pool_.slot_pages(slot_id);
    runtime_.set_slot_pages(slot_id, pages);
}

void Loop::sync_slot_pages_trimmed(int32_t slot_id, int prev_pages) {
    std::vector<int32_t> pages = kv_pool_.slot_pages(slot_id);
    const int cur = static_cast<int>(pages.size());
    if (prev_pages > cur) {
        pages.resize(static_cast<std::size_t>(prev_pages), -1);
    }
    runtime_.set_slot_pages(slot_id, pages);
}

bool Loop::is_identity_pages(std::span<const int32_t> pages) noexcept {
    for (std::size_t i = 0; i < pages.size(); ++i) {
        if (pages[i] != static_cast<int32_t>(i)) return false;
    }
    return true;
}

void Loop::seal_and_sync(ActiveReq& ar, bool force_seal_tail) {
    if (!ar.req->cache_parkable || !ar.req->cache_prompt || ar.kv_synced_tokens <= 0) return;
    const int raw_kv = (ar.is_prefilling || ar.req->committed_gen.empty())
                           ? ar.seq_tokens
                           : std::max(0, ar.seq_tokens - 1);
    const int kv_tokens =
        std::clamp(std::min(raw_kv, ar.kv_synced_tokens), 0, static_cast<int>(ar.all_tokens.size()));
    const KvSealResult sr = kv_pool_.seal_pages(
        ar.slot_id,
        std::span<const int32_t>(ar.all_tokens.data(), static_cast<std::size_t>(kv_tokens)),
        ar.req->image_digests, force_seal_tail);
    if (sr.deduplicated_pages > 0) sync_slot_pages(ar.slot_id);
}

bool Loop::ensure_sealkv_private_page(ActiveReq& ar, int next_pos_tokens) {
    if (!kv::is_sealed(runtime_.kv_format())) return true;
    const int start_pos = ar.is_prefilling ? ar.prefill_pos : std::max(0, ar.seq_tokens - 1);
    const int next_pos = next_pos_tokens > 0 ? next_pos_tokens : (start_pos + 1);
    if (next_pos <= kv::k_seal_sink_tokens + kv::k_seal_eff_tail_tokens) return true;
    const int page_tokens = kv_pool_.config().page_tokens;
    const int first_sealed_pos = kv::seal_pack_block_begin(start_pos) * kv::k_seal_block_tokens;
    const int logical_page = first_sealed_pos / page_tokens;
    const std::vector<int32_t> pages = kv_pool_.slot_pages(ar.slot_id);
    if (logical_page < 0 || logical_page >= static_cast<int>(pages.size())) return true;
    const uint64_t evictions_before = kv_pool_.stats().evictions;
    KvCowResult cow = kv_pool_.cow_page(ar.slot_id, logical_page, KvEvictMode::none);
    if (!cow.is_ok) {
        const int need_pages = static_cast<int>(pages.size()) - logical_page;
        const KvEvictMode pol = ensure_kv_capacity(need_pages);
        cow = kv_pool_.cow_page(ar.slot_id, logical_page, pol);
        if (!cow.is_ok && pol != KvEvictMode::all) {
            cow = kv_pool_.cow_page(ar.slot_id, logical_page, KvEvictMode::all);
        }
    }
    if (kv_pool_.stats().evictions != evictions_before) fence_park_reads();
    if (!cow.is_ok) return false;
    if (cow.is_copied) {
        if (!cow.copies.empty()) {
            std::vector<int32_t> dst_pids;
            std::vector<int32_t> src_pids;
            dst_pids.reserve(cow.copies.size());
            src_pids.reserve(cow.copies.size());
            for (const KvCowCopy& cp : cow.copies) {
                src_pids.push_back(cp.old_page_id);
                dst_pids.push_back(cp.new_page_id);
            }
            runtime_.copy_kv_pages(dst_pids, src_pids);
        }
        sync_slot_pages(ar.slot_id);
    }
    return true;
}

models::SlotSampling Loop::build_slot_sampling(const ActiveReq& ar, bool has_gumbel) const noexcept {
    const Sampling& s = ar.req->sampling;
    models::SlotSampling out{};
    out.params.temperature = s.temperature;
    out.params.top_k = s.top_k.value_or(0);
    out.params.top_p = s.top_p;
    out.params.min_p = s.min_p;
    out.penalties.presence = s.presence_penalty;
    out.penalties.frequency = s.frequency_penalty;
    out.penalties.repeat = s.repeat_penalty;
    out.rng_seed = ar.req->resolved_seed;
    out.rng_counter = ar.req->rng_counter;
    const std::size_t gen_n = ar.req->committed_gen.size();
    out.forced_token_id =
        gen_n < ar.req->forced_owned.size() ? ar.req->forced_owned[gen_n] : -1;
    out.logprobs_top_k = models::wants_logprobs(s) ? s.logprobs_top_k : 0;
    out.has_bitmask = (s.constraint != nullptr && s.constraint->is_active());
    out.has_modifiers = s.has_logit_modifiers();
    out.has_gumbel_coupling = has_gumbel && (s.temperature > 0.0f) && (out.forced_token_id < 0);
    out.want_logprobs = models::wants_logprobs(s);
    return out;
}

namespace {

int preferred_pages(const KvPoolStats& ks, int step) noexcept {
    return ks.mapped_pages + std::min(ks.reserved_max_pages - ks.mapped_pages, std::max(1, step));
}

}  // namespace

KvEvictMode Loop::ensure_kv_capacity(int need_pages, uint64_t protected_id) {
    if (need_pages <= 0) return KvEvictMode::none;
    KvPoolStats ks = kv_pool_.stats();
    if (ks.free_pages >= need_pages) return KvEvictMode::none;
    const int avail = ks.free_pages + ks.evictable_unpinned_pages();
    if (avail < need_pages && ks.mapped_pages < ks.reserved_max_pages) {
        const int required = ks.mapped_pages +
                             std::min(ks.reserved_max_pages - ks.mapped_pages, need_pages - avail);
        (void)try_grow_kv_pages(required, preferred_pages(ks, kv_pool_.config().grow_step_pages));
        ks = kv_pool_.stats();
        if (ks.free_pages >= need_pages) return KvEvictMode::none;
    }
    if (ks.free_pages + ks.evictable_unpinned_pages() >= need_pages) {
        if (store_ != nullptr && kv_pool_.needs_eviction_park(need_pages, false)) {
            (void)park_cached_branches_above(0, protected_id);
        }
        return KvEvictMode::unpinned;
    }
    if (store_ != nullptr && kv_pool_.needs_eviction_park(need_pages, true)) {
        (void)park_cached_branches_above(0, protected_id);
    }
    return KvEvictMode::all;
}

bool Loop::ensure_pages_for_step(std::span<const KvStepReserveRequest> reqs,
                                 std::vector<KvStepAllocation>& out_allocs) {
    int need = 0;
    for (const auto& r : reqs) need += std::max(0, r.extra_pages);
    const uint64_t evictions_before = kv_pool_.stats().evictions;
    auto check_evict_fence = [&] {
        if (kv_pool_.stats().evictions != evictions_before) fence_park_reads();
    };
    const KvEvictMode pol = ensure_kv_capacity(need);
    if (kv_pool_.try_reserve_step(reqs, out_allocs, pol)) {
        check_evict_fence();
        return true;
    }
    if (pol != KvEvictMode::all) {
        if (store_ != nullptr && need > 0 && kv_pool_.needs_eviction_park(need, true)) {
            (void)park_cached_branches_above(0);
        }
        if (kv_pool_.try_reserve_step(reqs, out_allocs, KvEvictMode::all)) {
            check_evict_fence();
            return true;
        }
    }
    check_evict_fence();
    return false;
}

bool Loop::check_device_fatal_noexcept() const noexcept {
    if (fault::should_fail(fault::Point::cuda_device_lost) ||
        fault::should_fail(fault::Point::cuda_watchdog_timeout)) {
        return true;
    }
    if (!ops_.is_device_fatal) return false;
    try {
        return ops_.is_device_fatal();
    } catch (...) {
        return false;
    }
}

void Loop::sync_waiting_gauges_locked() noexcept {
    waiting_count_.store(static_cast<int>(waiting_.size()), std::memory_order_release);
    int parked = 0;
    for (const auto& req : waiting_) {
        if (req && req->is_resumed) ++parked;
    }
    parked_request_count_.store(parked, std::memory_order_release);
}

void Loop::handle_worker_exception(std::exception_ptr ep, bool known_fatal) noexcept {
    if (known_fatal || check_device_fatal_noexcept()) {
        fatal_device_error_.store(true, std::memory_order_release);
    }
    try {
        runtime_.recover();
    } catch (...) {
    }
    if (ops_.drain_stream) {
        try {
            ops_.drain_stream();
        } catch (...) {
        }
    }
    has_batch_prev_step_end_ = false;
    discard_pending_batch_draft();
    std::deque<std::shared_ptr<Request>> failed_waiting;
    std::deque<std::shared_ptr<ControlCmd>> failed_cmds;
    if (fatal_device_error_.load(std::memory_order_acquire)) {
        std::lock_guard lock(mu_);
        failed_waiting.swap(waiting_);
        failed_cmds.swap(control_cmds_);
        sync_waiting_gauges_locked();
    }
    std::size_t remaining = active_.size() + failed_waiting.size() + failed_cmds.size();
    while (!active_.empty()) {
        std::exception_ptr slot_err = take_recipient_exception(ep, remaining--);
        try {
            fail_active(active_.size() - 1, std::move(slot_err));
        } catch (...) {
            if (!active_.empty()) active_.pop_back();
            active_request_count_.store(static_cast<int>(active_.size()), std::memory_order_release);
        }
    }
    for (auto& req : failed_waiting) {
        std::exception_ptr owned_err = take_recipient_exception(ep, remaining--);
        {
            std::lock_guard dlk(req->done_mu);
            req->error = std::move(owned_err);
            req->done = true;
        }
        req->done_cv.notify_all();
    }
    for (auto& cmd : failed_cmds) {
        std::exception_ptr owned_err = take_recipient_exception(ep, remaining--);
        {
            std::lock_guard clk(cmd->mu);
            cmd->error = std::move(owned_err);
            cmd->done = true;
        }
        cmd->cv.notify_all();
    }
}

void Loop::worker_main() noexcept {
    for (;;) {
        bool should_reclaim_now = false;
        std::optional<std::chrono::milliseconds> reclaim_wait;
        if (cfg_.idle_vmm_reclaim_ms > 0 && !idle_reclaim_blocked_ && active_.empty() &&
            kv_pool_.stats().mapped_pages > init_mapped_pages_) {
            const auto cur = now();
            if (!has_idle_since_) {
                idle_since_ = cur;
                has_idle_since_ = true;
            }
            const auto elapsed_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(cur - idle_since_).count();
            if (elapsed_ms >= cfg_.idle_vmm_reclaim_ms) {
                should_reclaim_now = true;
            } else {
                reclaim_wait = std::chrono::milliseconds(cfg_.idle_vmm_reclaim_ms - elapsed_ms);
            }
        } else {
            has_idle_since_ = false;
        }
        if (should_reclaim_now) {
            bool has_pending = false;
            {
                std::lock_guard lock(mu_);
                has_pending = stopping_ || !waiting_.empty() || !control_cmds_.empty();
            }
            if (!has_pending) {
                try {
                    maybe_reclaim_idle_vmm(/*force_now=*/true);
                } catch (...) {
                    idle_reclaim_blocked_ = true;
                    has_idle_since_ = false;
                }
                continue;
            }
        }
        bool should_stop = false;
        {
            std::unique_lock lock(mu_);
            auto wake_pred = [&] {
                return stopping_ || !waiting_.empty() || !control_cmds_.empty() || !active_.empty();
            };
            if (reclaim_wait.has_value()) {
                cv_.wait_for(lock, *reclaim_wait, wake_pred);
            } else {
                cv_.wait(lock, wake_pred);
            }
            should_stop = stopping_;
        }
        if (should_stop) {
            discard_pending_batch_draft();
            while (!active_.empty()) {
                std::shared_ptr<Request> req = active_.back()->req;
                const std::size_t idx = active_.size() - 1;
                try {
                    finish_active(idx, FinishReason::cancelled, false);
                } catch (...) {
                    fatal_device_error_.store(true, std::memory_order_release);
                    if (!active_.empty() && active_.back()->req == req) {
                        active_.pop_back();
                        active_request_count_.store(static_cast<int>(active_.size()),
                                                    std::memory_order_release);
                    }
                    if (req) {
                        bool should_notify = false;
                        {
                            std::lock_guard dlk(req->done_mu);
                            if (!req->done) {
                                req->stats.finish = FinishReason::cancelled;
                                req->done = true;
                                should_notify = true;
                            }
                        }
                        if (should_notify) req->done_cv.notify_all();
                    }
                }
            }
            std::deque<std::shared_ptr<Request>> cancelled_waiting;
            std::deque<std::shared_ptr<ControlCmd>> cancelled_cmds;
            {
                std::lock_guard lock(mu_);
                cancelled_waiting.swap(waiting_);
                cancelled_cmds.swap(control_cmds_);
                sync_waiting_gauges_locked();
            }
            for (auto& req : cancelled_waiting) {
                {
                    std::lock_guard dlk(req->done_mu);
                    req->stats.finish = FinishReason::cancelled;
                    req->done = true;
                }
                req->done_cv.notify_all();
            }
            for (auto& cmd : cancelled_cmds) {
                {
                    std::lock_guard clk(cmd->mu);
                    cmd->done = true;
                }
                cmd->cv.notify_all();
            }
            release_idle_slot0();
            try {
                if (ops_.on_worker_stop) ops_.on_worker_stop();
            } catch (...) {
                fatal_device_error_.store(true, std::memory_order_release);
            }
            return;
        }
        std::exception_ptr caught;
        bool known_fatal = false;
        try {
            worker_tick();
        } catch (const DeviceError& e) {
            known_fatal = e.is_fatal();
            caught = std::make_exception_ptr(e);
        } catch (...) {
            caught = std::current_exception();
        }
        if (caught) {
            handle_worker_exception(std::move(caught), known_fatal);
        }
    }
}

void Loop::handle_control_cmds() {
    std::shared_ptr<ControlCmd> cmd;
    {
        std::lock_guard lock(mu_);
        if (control_cmds_.empty() || !active_.empty()) return;
        cmd = std::move(control_cmds_.front());
        control_cmds_.pop_front();
    }
    std::exception_ptr cmd_err;
    bool cmd_fatal = false;
    try {
        if (ops_.drain_stream) ops_.drain_stream();
        if (cmd->kind == ControlCmd::Kind::force_park) {
            cmd->parked_count = run_force_park_on_worker();
        } else if (cmd->kind == ControlCmd::Kind::set_loras) {
            discard_pending_batch_draft();
            const std::size_t reserved_bytes = context_growth_bytes();
            std::lock_guard lock(mu_);
            cmd->is_applied = waiting_.empty() && runtime_.set_loras(cmd->loras, reserved_bytes);
            if (cmd->is_applied) cfg_.lora_keys.swap(cmd->lora_keys);
        } else {
            if (tier::has_tier(cmd->mask, tier::TierMask::l1_vram)) {
                discard_pending_batch_draft();
                release_idle_slot0();
                spec_gate_.reset_all();
                kv_pool_.evict_cached_above(0);
                (void)sync_shrink_kv_pages(init_mapped_pages_, false, 0, true, true);
                fence_park_reads();
                (void)kv_pool_.take_freed_pages();
                runtime_.reset_state();
                if (drafter_ != nullptr) {
                    drafter_->reset(runtime_.stream());
                }
                refresh_elastic_cache_gauges();
                has_idle_since_ = false;
                idle_reclaim_blocked_ = false;
            }
            if (tier::has_tier(cmd->mask, tier::TierMask::l2_ram) ||
                tier::has_tier(cmd->mask, tier::TierMask::l3_disk)) {
                drain_bg_park();
                if (!is_stopping_requested()) {
                    if (store_ != nullptr) store_->clear(cmd->mask);
                    kv_pool_.clear_tier_entries();
                    if (!(tier::has_tier(cmd->mask, tier::TierMask::l2_ram) &&
                          tier::has_tier(cmd->mask, tier::TierMask::l3_disk))) {
                        reload_tier_index();
                    }
                    os::trim_heap();
                }
            }
        }
    } catch (const DeviceError& e) {
        cmd_fatal = e.is_fatal() || check_device_fatal_noexcept();
        if (cmd_fatal) fatal_device_error_.store(true, std::memory_order_release);
        cmd_err = std::make_exception_ptr(e);
    } catch (...) {
        cmd_fatal = check_device_fatal_noexcept();
        if (cmd_fatal) fatal_device_error_.store(true, std::memory_order_release);
        cmd_err = std::current_exception();
    }
    std::exception_ptr fatal_drain_err = cmd_fatal ? clone_exception(cmd_err) : nullptr;
    {
        std::lock_guard clk(cmd->mu);
        cmd->error = std::move(cmd_err);
        cmd->done = true;
    }
    cmd->cv.notify_all();
    if (fatal_drain_err) {
        handle_worker_exception(std::move(fatal_drain_err), true);
    }
}

void Loop::compact_cancelled_waiting() {
    std::vector<std::shared_ptr<Request>> cancelled;
    {
        std::lock_guard lock(mu_);
        if (waiting_.empty()) return;
        for (auto it = waiting_.begin(); it != waiting_.end();) {
            if (*it && is_request_cancelled(**it)) {
                cancelled.push_back(std::move(*it));
                it = waiting_.erase(it);
            } else {
                ++it;
            }
        }
        if (!cancelled.empty()) sync_waiting_gauges_locked();
    }
    for (auto& req : cancelled) {
        {
            std::lock_guard dlk(req->done_mu);
            req->stats.finish = FinishReason::cancelled;
            req->done = true;
        }
        req->done_cv.notify_all();
        ++tick_progress_events_;
    }
}

void Loop::force_release_orphan_slots_and_evict_l1() noexcept {
    discard_pending_batch_draft();
    release_idle_slot0();
    if (active_.empty()) {
        const int max_slots = kv_pool_.config().max_slots;
        for (int32_t s = 0; s < max_slots; ++s) {
            if (kv_pool_.is_slot_active(s)) {
                spec_gate_.release_slot(s);
                try {
                    kv_pool_.release_slot(s);
                } catch (...) {
                }
                reset_slot_and_drafter(s);
            }
        }
    }
    try {
        (void)kv_pool_.evict_cached_above(0);
        flush_invalidated_kv_pages();
    } catch (...) {
    }
    fence_park_reads();
}

Loop::AdmitHeadroom Loop::compute_admit_headroom(const Request& req) const noexcept {
    const int remaining_gen_tokens =
        std::max(0, req.max_new_tokens - static_cast<int>(req.committed_gen.size()));
    const int spec_tokens =
        (remaining_gen_tokens > 1 && drafter_ != nullptr && cfg_.use_multi_slot_spec)
            ? std::min(drafter_->max_tokens(), remaining_gen_tokens - 1)
            : 0;
    const int seal_tail_tokens =
        (kv::is_sealed(runtime_.kv_format()) && batch_spec_.checkpoint_slots > 0 &&
         req.cache_prompt && req.cache_parkable)
            ? kv::k_seal_eff_tail_tokens
            : 0;
    return AdmitHeadroom{remaining_gen_tokens, spec_tokens, seal_tail_tokens};
}

void Loop::try_admit_waiting() {
    for (;;) {
        compact_cancelled_waiting();
        std::shared_ptr<Request> cand;
        {
            std::lock_guard lock(mu_);
            if (waiting_.empty() || stopping_ || !control_cmds_.empty()) return;
            cand = waiting_.front();
        }
        if (is_request_cancelled(*cand)) continue;
        if (fatal_device_error_.load(std::memory_order_acquire)) {
            {
                std::lock_guard lock(mu_);
                if (!waiting_.empty() && waiting_.front() == cand) {
                    waiting_.pop_front();
                    sync_waiting_gauges_locked();
                }
            }
            {
                std::lock_guard dlk(cand->done_mu);
                cand->error = std::make_exception_ptr(
                    DeviceError(0, true, "engine::Loop: fatal device error"));
                cand->done = true;
            }
            cand->done_cv.notify_all();
            ++tick_progress_events_;
            continue;
        }
        auto fail_admit_front = [&](std::exception_ptr ep, bool known_fatal) {
            if (known_fatal || check_device_fatal_noexcept()) {
                fatal_device_error_.store(true, std::memory_order_release);
            }
            if (ops_.drain_stream) {
                try {
                    ops_.drain_stream();
                } catch (...) {
                }
            }
            {
                std::lock_guard lock(mu_);
                if (!waiting_.empty() && waiting_.front() == cand) {
                    waiting_.pop_front();
                    sync_waiting_gauges_locked();
                }
            }
            {
                std::lock_guard dlk(cand->done_mu);
                cand->error = std::move(ep);
                cand->done = true;
            }
            cand->done_cv.notify_all();
            ++tick_progress_events_;
        };
        auto try_admit_front = [&](bool& out_admitted) -> bool {
            std::exception_ptr admit_err;
            bool admit_fatal = false;
            try {
                out_admitted = admit_one(cand);
                return true;
            } catch (const DeviceError& e) {
                admit_fatal = e.is_fatal();
                admit_err = std::make_exception_ptr(e);
            } catch (...) {
                admit_err = std::current_exception();
            }
            fail_admit_front(std::move(admit_err), admit_fatal);
            return false;
        };
        bool admitted = false;
        if (!try_admit_front(admitted)) continue;
        if (!admitted) {
            if (!active_.empty() || is_stopping_requested()) {
                compact_cancelled_waiting();
                return;
            }
            force_release_orphan_slots_and_evict_l1();
            if (!try_admit_front(admitted)) continue;
            if (!admitted) {
                if (!active_.empty() || is_stopping_requested()) return;
                fail_admit_front(
                    std::make_exception_ptr(std::runtime_error(
                        "engine::Loop: request exceeds available KV pool capacity (ctx_limit)")),
                    false);
                continue;
            }
        }
        {
            std::lock_guard lock(mu_);
            if (!waiting_.empty() && waiting_.front() == cand) {
                waiting_.pop_front();
                sync_waiting_gauges_locked();
            }
        }
    }
}

bool Loop::admit_one(std::shared_ptr<Request> req) {
    if (static_cast<int>(active_.size()) >= max_active_slots_.load(std::memory_order_acquire)) {
        return false;
    }
    idle_reclaim_blocked_ = false;
    drain_store_evictions();
    std::vector<int32_t> full_tokens = req->prompt_ids;
    if (!req->committed_gen.empty()) {
        full_tokens.insert(full_tokens.end(), req->committed_gen.begin(), req->committed_gen.end());
    }
    if (try_admit_idle_slot0(req, full_tokens)) return true;

    const int page_tokens = kv_pool_.config().page_tokens;
    const bool allow_cache =
        req->cache_parkable && req->cache_prompt &&
        cfg_.cache_isolation != tier::CacheIsolation::off;
    KvMatchResult match =
        allow_cache ? kv_pool_.match_prefix(full_tokens, req->image_digests, req->tenant_ns)
                    : KvMatchResult{};
    const auto is_tier_match = [&] {
        return match.page_ids.empty() && match.checkpoint_tail_pages.empty() &&
               match.tier_store_id != 0;
    };
    const bool allow_restore = allow_cache && store_ && ops_.restore_pages && !req->has_restore_miss;
    const uint64_t eff_tenant = tier::effective_tenant_ns(cfg_.cache_isolation, req->tenant_ns);
    if (allow_restore && bg_park_has_matching_prefix(full_tokens, req->image_digests, eff_tenant,
                                                     is_tier_match() ? 1 : match.reused_tokens + 1)) {
        drain_bg_park();
        if (is_stopping_requested()) return false;
        match = kv_pool_.match_prefix(full_tokens, req->image_digests, req->tenant_ns);
    }
    std::shared_ptr<const tier::Meta> source;
    if (allow_restore) {
        const int min_tokens =
            std::max(kv_pool_.config().min_prefix_align_tokens,
                     is_tier_match() ? 1 : match.reused_tokens + 1);
        auto hit = store_->find_prefix(full_tokens, min_tokens, eff_tenant, req->image_digests);
        if (hit && (hit->matched_tokens >= static_cast<int>(full_tokens.size()) ||
                    hit->matched_tokens % page_tokens != 0)) {
            hit.reset();
        }
        if (!hit && is_tier_match()) {
            hit = tier::PrefixMatch{match.tier_store_id, match.reused_tokens};
        }
        if (hit) {
            source = store_->meta(hit->id);
            if (!source || source->id != hit->id || source->entry.tenant_ns != eff_tenant ||
                !hit->id || hit->matched_tokens <= 0 || source->entry.tokens.size() >= full_tokens.size() ||
                source->entry.tokens.size() != static_cast<std::size_t>(hit->matched_tokens) ||
                !std::ranges::equal(source->entry.tokens,
                                    std::span(full_tokens).first(source->entry.tokens.size())) ||
                !tier::image_digests_match_prefix(source->entry.image_digests, req->image_digests,
                                                   hit->matched_tokens)) {
                req->has_restore_miss = true;
                kv_pool_.detach_tier_entry(hit->id);
                source.reset();
            } else if (hit->id != match.tier_store_id) {
                (void)kv_pool_.attach_tier_entry(source->entry.tokens, source->entry.image_digests,
                                                 req->tenant_ns, source->id);
            }
        }
    }
    if (is_tier_match()) match = {};
    int l1_reused = match.reused_tokens;
    ReuseMode reuse = l1_reused > 0
                          ? (match.checkpoint_slot >= 0 ? ReuseMode::checkpoint : ReuseMode::extend)
                          : ReuseMode::none;
    int target_reused = source ? checked::narrow<int>(source->entry.tokens.size()) : l1_reused;
    int initial_extra_pages = source ? math::ceil_div(target_reused, page_tokens) : 1;
    std::size_t copy_pages = source ? static_cast<std::size_t>(initial_extra_pages)
                                    : match.checkpoint_tail_pages.size();
    int unmatched = checked::narrow<int>(full_tokens.size()) - target_reused;
    int admit_need_tokens =
        checked::narrow<int>(checked::add(unmatched, checked::mul(copy_pages, page_tokens)));
    int newly_pinned_match_pages =
        (!source && !match.page_ids.empty()) ? kv_pool_.count_unpinned_pages(match.page_ids) : 0;

    auto drop_reuse_match = [&] {
        source.reset();
        match = {};
        l1_reused = 0;
        reuse = ReuseMode::none;
        target_reused = 0;
        initial_extra_pages = 1;
        copy_pages = 0;
        unmatched = checked::narrow<int>(full_tokens.size());
        admit_need_tokens = unmatched;
        newly_pinned_match_pages = 0;
    };

    const bool is_sealed_kv = kv::is_sealed(runtime_.kv_format());
    const bool resumed_with_active = req->is_resumed && !active_.empty();
    const double max_kv_ratio = resumed_with_active ? 0.75 : 0.92;
    const AdmitHeadroom headroom = compute_admit_headroom(*req);
    const int decode_headroom_tokens =
        (headroom.remaining_gen_tokens > 0) ? (resumed_with_active ? 512 : 256) : 0;
    const int admit_headroom_tokens =
        decode_headroom_tokens + headroom.spec_tokens + headroom.seal_tail_tokens;

    const int mapped_on_entry = kv_pool_.stats().mapped_pages;
    bool tried_restore = false;
    if (active_.empty() && mapped_on_entry > init_mapped_pages_ &&
        runtime_.elastic_cache_state().is_degraded()) {
        int max_match_page = 0;
        if (!source) {
            for (int32_t pid : match.page_ids) {
                max_match_page = std::max(max_match_page, static_cast<int>(pid) + 1);
            }
            for (int32_t pid : match.checkpoint_tail_pages) {
                max_match_page = std::max(max_match_page, static_cast<int>(pid) + 1);
            }
        }
        const int matched_pages =
            (!source && l1_reused > 0) ? static_cast<int>(match.page_ids.size()) : 0;
        const int req_need_pages = checked::narrow<int>(
            checked::ceil_div(checked::add(admit_need_tokens, admit_headroom_tokens), page_tokens));
        const int ratio_fit_pages = static_cast<int>(
            std::ceil(static_cast<double>(matched_pages + req_need_pages) / max_kv_ratio));
        const int desired =
            std::max({init_mapped_pages_, max_match_page, matched_pages + req_need_pages,
                      ratio_fit_pages});
        if (desired < mapped_on_entry) {
            (void)sync_shrink_kv_pages(desired, store_ != nullptr, source ? source->id : 0, true,
                                       desired <= init_mapped_pages_);
            tried_restore = true;
            const KvPoolStats post_shrink = kv_pool_.stats();
            if (l1_reused == 0 && post_shrink.mapped_pages <= desired &&
                post_shrink.free_pages < req_need_pages) {
                if (store_ != nullptr) {
                    (void)park_cached_branches_above(0, source ? source->id : 0);
                }
                (void)kv_pool_.evict_cached_above(0);
                flush_invalidated_kv_pages();
            }
        }
    }

    int active_pending_pages = 0;
    if (!active_.empty()) {
        const std::vector<KvSlotSnapshot> snapshots = kv_pool_.active_slot_snapshots();
        const int seal_tail_pages =
            (is_sealed_kv && batch_spec_.checkpoint_slots > 0)
                ? math::ceil_div(kv::k_seal_eff_tail_tokens, page_tokens)
                : 0;
        int64_t pending_sum = 0;
        for (const auto& entry : active_) {
            int current_pages = 0;
            for (const KvSlotSnapshot& snap : snapshots) {
                if (snap.slot_id == entry->slot_id) {
                    current_pages = snap.page_count;
                    break;
                }
            }
            const int entry_remaining_gen_tokens = std::max(
                0, entry->req->max_new_tokens - static_cast<int>(entry->req->committed_gen.size()));
            if (entry->is_prefilling) {
                const int target_tokens =
                    entry->target_prefill_tokens + (entry_remaining_gen_tokens > 0 ? 1 : 0);
                const int target_pages = math::ceil_div(target_tokens, page_tokens);
                pending_sum += std::max(0, target_pages - current_pages);
                if (seal_tail_pages > 0 && entry->req->cache_prompt &&
                    entry->req->cache_parkable) {
                    pending_sum += seal_tail_pages;
                }
            } else if (entry_remaining_gen_tokens > 0) {
                const int entry_spec_tokens =
                    (drafter_ != nullptr && cfg_.use_multi_slot_spec)
                        ? std::min(drafter_->max_tokens(),
                                   std::max(0, entry_remaining_gen_tokens - 1))
                        : 0;
                const int step_growth = std::min(
                    entry_remaining_gen_tokens, std::max(page_tokens, 1 + entry_spec_tokens));
                const int next_pages =
                    math::ceil_div(entry->seq_tokens + step_growth, page_tokens);
                pending_sum += std::max(0, next_pages - current_pages);
                if (is_sealed_kv && entry->seq_tokens >= kv::k_seal_distance_tokens) {
                    const int logical_page =
                        (entry->seq_tokens - kv::k_seal_distance_tokens) / page_tokens;
                    const std::vector<int32_t> slot_pids = kv_pool_.slot_pages(entry->slot_id);
                    if (logical_page >= 0 &&
                        logical_page < static_cast<int>(slot_pids.size()) &&
                        kv_pool_.page_refcount(slot_pids[static_cast<std::size_t>(logical_page)]) >
                            1) {
                        pending_sum += static_cast<int>(slot_pids.size()) - logical_page;
                    }
                }
            }
        }
        active_pending_pages = static_cast<int>(
            std::min<int64_t>(pending_sum, std::numeric_limits<int>::max()));
    }

    KvPoolStats ks = kv_pool_.stats();
    auto min_admit_headroom = [&]() noexcept -> int {
        if (ks.active_slots == 0) {
            return headroom.remaining_gen_tokens > 1 ? 1 : 0;
        }
        if (headroom.remaining_gen_tokens <= 0) return headroom.seal_tail_tokens;
        const int pool_eighth_tokens =
            std::max(page_tokens, (ks.reserved_max_pages / 8) * page_tokens);
        const int min_decode = std::min(decode_headroom_tokens, pool_eighth_tokens);
        return std::max(page_tokens, min_decode) + headroom.spec_tokens + headroom.seal_tail_tokens;
    };
    auto fits = [&](int pages, int lookahead) {
        auto after = ks;
        after.free_pages += pages - after.mapped_pages;
        after.mapped_pages = pages;
        return plan::can_admit(after, page_tokens, admit_need_tokens, lookahead, max_kv_ratio,
                               active_pending_pages, newly_pinned_match_pages);
    };
    auto make_capacity_error = [&](const char* suffix) {
        return std::runtime_error(
            std::string("engine::Loop::admit_one: prompt exceeds KV pool capacity") + suffix +
            " (prompt_tokens=" + std::to_string(full_tokens.size()) +
            " need_tokens=" + std::to_string(admit_need_tokens) +
            " mapped_pages=" + std::to_string(ks.mapped_pages) +
            " reserved_pages=" + std::to_string(ks.reserved_max_pages) +
            " free_pages=" + std::to_string(ks.free_pages) +
            " active_pages=" + std::to_string(ks.active_pages) + ")");
    };
    if (!fits(ks.mapped_pages, admit_headroom_tokens)) {
        if (idle_slot0_.active) {
            if (store_ != nullptr) (void)park_idle_slot0_to_tier(source ? source->id : 0, true);
            release_idle_slot0();
            flush_invalidated_kv_pages();
            ks = kv_pool_.stats();
        }
        const int min_headroom = min_admit_headroom();
        if (!fits(ks.reserved_max_pages, min_headroom) && ks.active_slots == 0 &&
            (source || l1_reused > 0)) {
            drop_reuse_match();
        }
        if (!fits(ks.reserved_max_pages, min_headroom)) {
            if (ks.active_slots) return false;
            throw make_capacity_error("");
        }
        if (!fits(ks.mapped_pages, admit_headroom_tokens)) {
            auto min_pages_for = [&](int lookahead) noexcept {
                int lo = ks.mapped_pages;
                int hi = ks.reserved_max_pages;
                while (lo < hi) {
                    const int mid = lo + (hi - lo) / 2;
                    if (fits(mid, lookahead)) hi = mid;
                    else lo = mid + 1;
                }
                return lo;
            };
            int lo_min = min_pages_for(min_headroom);
            const int lo_pref = fits(ks.reserved_max_pages, admit_headroom_tokens)
                                    ? min_pages_for(admit_headroom_tokens)
                                    : ks.reserved_max_pages;
            const int grow_pref =
                std::max(lo_pref, preferred_pages(ks, kv_pool_.config().grow_step_pages));
            std::exception_ptr grow_err;
            runtime_.sync_pending_draft_prompt();
            discard_pending_batch_draft();
            if (lo_min > ks.mapped_pages || grow_pref > ks.mapped_pages) {
                try {
                    (void)try_grow_kv_pages(lo_min, grow_pref);
                } catch (const admission::Exhausted&) {
                    grow_err = std::current_exception();
                }
            }
            ks = kv_pool_.stats();
            if (!fits(ks.mapped_pages, min_headroom) && !source && !match.page_ids.empty() &&
                ks.cached_unpinned_pages > 0) {
                (void)kv_pool_.evict_unpinned_excluding(match.page_ids);
                flush_invalidated_kv_pages();
                ks = kv_pool_.stats();
                if (!fits(ks.mapped_pages, min_headroom) && ks.cached_unpinned_pages > 0) {
                    if (store_ != nullptr) {
                        (void)park_cached_branches_above(0, 0);
                    }
                    (void)kv_pool_.evict_cached_above(0);
                    flush_invalidated_kv_pages();
                    drop_reuse_match();
                    ks = kv_pool_.stats();
                    if (!fits(ks.reserved_max_pages, min_headroom)) {
                        if (ks.active_slots) return false;
                        throw make_capacity_error("");
                    }
                    lo_min = min_pages_for(min_headroom);
                }
            }
            if (!fits(ks.mapped_pages, min_headroom) && lo_min > ks.mapped_pages) {
                runtime_.clear_caches();
                if (drafter_ != nullptr) drafter_->clear_caches();
                grow_err = nullptr;
                try {
                    (void)try_grow_kv_pages(lo_min, lo_min);
                } catch (const admission::Exhausted&) {
                    grow_err = std::current_exception();
                }
                ks = kv_pool_.stats();
            }
            if (!fits(ks.mapped_pages, min_headroom)) {
                if (ks.active_slots) return false;
                if (grow_err) std::rethrow_exception(grow_err);
                throw make_capacity_error(" after growth refusal");
            }
        }
    }

    std::array<bool, models::k_max_active_slots> occupied{};
    const int max_slots = kv_pool_.config().max_slots;
    for (int i = 0; i < max_slots; ++i) occupied[static_cast<std::size_t>(i)] = kv_pool_.is_slot_active(i);
    const int32_t pref_slot = plan::slot(
        max_slots, std::span<const bool>(occupied.data(), static_cast<std::size_t>(max_slots)));
    if (pref_slot < 0) return false;

    KvMatchResult admit_match = source ? KvMatchResult{} : match;
    const int admit_extra_need =
        static_cast<int>(admit_match.checkpoint_tail_pages.size()) + initial_extra_pages;
    const uint64_t evictions_before_admit = kv_pool_.stats().evictions;
    const KvEvictMode admit_pol =
        ensure_kv_capacity(admit_extra_need, source ? source->id : 0);
    int32_t slot_id = kv_pool_.admit_slot(req->id, admit_match, initial_extra_pages, req->tenant_ns,
                                          pref_slot, admit_pol);
    if (slot_id < 0 && admit_pol != KvEvictMode::all) {
        slot_id = kv_pool_.admit_slot(req->id, admit_match, initial_extra_pages, req->tenant_ns,
                                      pref_slot, KvEvictMode::all);
    }
    if (slot_id < 0) {
        if (!active_.empty() || kv_pool_.stats().active_slots > 0) return false;
        if (source || match.reused_tokens > 0) {
            source.reset();
            match = {};
            l1_reused = 0;
            reuse = ReuseMode::none;
            slot_id = kv_pool_.admit_slot(req->id, KvMatchResult{}, 1, req->tenant_ns, pref_slot,
                                          KvEvictMode::all);
        }
        if (slot_id < 0) {
            throw std::runtime_error("engine::Loop::admit_one: prompt exceeds KV pool capacity");
        }
    }
    if (kv_pool_.stats().evictions != evictions_before_admit) fence_park_reads();

    AdmitSlotGuard slot_guard{*this, slot_id, false};
    invalidate_pending_batch_draft_slot(slot_id);

    int start_pos = l1_reused;
    tier::Location reuse_location = tier::Location::host_ram;
    if (source) {
        const models::SlotRef slot{slot_id, models::SlotKind::active};
        const auto target = kv_pool_.capture_restore(slot_id);
        slot_guard.restore_order = target.admit_order;
        fence_park_slot(slot);
        bool restored = false;
        if (!is_request_cancelled(*req) && is_current_source(*store_, *source)) {
            try {
                restored = ops_.restore_pages(source->id, target.page_ids, slot,
                                              effective_cancel_token(*req));
            } catch (const admission::Exhausted& e) {
                perf::state().note("tier_restore_pressure", e.what());
            }
        }
        drain_store_evictions();
        bool current = is_current_source(*store_, *source);
        if (!kv_pool_.owns_restore(target)) {
            throw std::logic_error("KV restore destination changed during transfer");
        }
        if (restored && current && !is_request_cancelled(*req)) {
            runtime_.unpack_slot_metadata(slot, source->entry.runtime_metadata);
            current = is_current_source(*store_, *source);
            if (!kv_pool_.owns_restore(target)) {
                throw std::logic_error("KV restore destination changed during metadata unpack");
            }
        }
        if (is_request_cancelled(*req)) {
            slot_guard.discard();
            {
                std::lock_guard dlk(req->done_mu);
                req->stats.finish = FinishReason::cancelled;
                req->done = true;
            }
            req->done_cv.notify_all();
            ++tick_progress_events_;
            return true;
        }
        slot_guard.restore_order = 0;
        if (restored && current) {
            start_pos = target_reused;
            reuse = ReuseMode::parked;
            reuse_location = source->resident;
            if (source->resident == tier::Location::disk &&
                store_->kind() == tier::Kind::host_and_disk) {
                const auto& prefix = source->entry.tokens;
                if (const auto promoted =
                        store_->find_prefix(prefix, start_pos, eff_tenant, req->image_digests);
                    promoted && promoted->matched_tokens == start_pos &&
                    promoted->resident == tier::Location::host_ram) {
                    (void)kv_pool_.attach_tier_entry(prefix, req->image_digests, req->tenant_ns,
                                                     promoted->id);
                }
            }
        } else {
            req->has_restore_miss = true;
            if (!current) kv_pool_.detach_tier_entry(source->id);
            kv_pool_.trim_tail_pages(slot_id, 1);
            flush_invalidated_kv_pages();
            start_pos = 0;
            reuse = ReuseMode::none;
            runtime_.reset_slot(slot_id);
        }
    } else if (match.checkpoint_slot >= 0) {
        fence_park_slot(models::SlotRef{slot_id, models::SlotKind::active});
        runtime_.copy_slot(models::SlotRef{slot_id, models::SlotKind::active},
                           models::SlotRef{match.checkpoint_slot, models::SlotKind::checkpoint});
        if (!match.checkpoint_tail_pages.empty()) {
            const std::vector<int32_t> slot_pids = kv_pool_.slot_pages(slot_id);
            runtime_.copy_kv_pages(
                std::span<const int32_t>(slot_pids.data() + match.page_ids.size(),
                                         match.checkpoint_tail_pages.size()),
                match.checkpoint_tail_pages);
        }
    } else if (start_pos == 0) {
        fence_park_slot(models::SlotRef{slot_id, models::SlotKind::active});
        runtime_.reset_slot(slot_id);
    }

    if (!tried_restore && !is_request_cancelled(*req)) restore_expert_cache(mapped_on_entry);
    sync_slot_pages(slot_id);
    spec_gate_.bind_slot(slot_id, req->id);
    slot_guard.spec_bound = true;
    if (drafter_ != nullptr) drafter_->reset_slot(slot_id, runtime_.stream());

    const std::vector<int32_t> pen_hist =
        plan::resume_penalties(req->prompt_ids, req->committed_gen, req->sampling.repeat_last_n);
    runtime_.set_slot_modifiers(slot_id, req->sampling, pen_hist);
    runtime_.set_slot_lora(slot_id, req->lora);

    auto ar = std::make_unique<ActiveReq>();
    ar->req = req;
    ar->slot_id = slot_id;
    ar->all_tokens = std::move(full_tokens);
    ar->target_prefill_tokens = static_cast<int>(ar->all_tokens.size());
    ar->prefill_pos = start_pos;
    ar->seq_tokens = start_pos;
    ar->kv_synced_tokens = start_pos;
    ar->is_prefilling = true;

    if (drafter_ != nullptr && start_pos > 0) {
        drafter_->observe_slot(
            slot_id, 0,
            std::span<const int32_t>(ar->all_tokens.data(), static_cast<std::size_t>(start_pos)),
            nullptr, runtime_.stream());
        ar->suffix_synced_pos = start_pos;
    }

    active_.reserve(active_.size() + 1);
    if (!req->billing_frozen) {
        req->stats.reused_tokens = std::clamp(start_pos, 0, std::max(0, req->stats.prompt_tokens));
        req->stats.reuse = reuse;
        req->stats.reuse_location = reuse_location;
        req->billing_frozen = true;
    }

    active_.push_back(std::move(ar));
    slot_guard.release();
    active_request_count_.store(static_cast<int>(active_.size()), std::memory_order_release);
    return true;
}

Loop::SplitPlan Loop::plan_prefill_split(const ActiveReq& active_req,
                                           int max_chunk_tokens) const noexcept {
    const int remaining_tokens =
        std::max(0, active_req.target_prefill_tokens - active_req.prefill_pos);
    int chunk = std::max(0, max_chunk_tokens);
    int split_to_save = 0;
    bool split_is_intermediate = false;
    int next_split_idx = active_req.next_checkpoint_split_idx;
    const int page_tokens = kv_pool_.config().page_tokens;
    const image::GridSpec vision_grid = runtime_.vision_grid();
    const bool allow_sliced_vision = runtime_.supports_sliced_vision();
    const auto snap_split = [&](int pos, int align_tokens) noexcept -> int {
        return plan::snap_split_before_images(pos, align_tokens, active_req.req->images,
                                              vision_grid, allow_sliced_vision);
    };
    constexpr int k_min_implicit_checkpoint_tokens = 64;
    constexpr int k_min_prompt_end_pin_tokens = 1024;
    constexpr int k_mid_prefill_min_stride = 4096;
    constexpr int k_hybrid_stride_pivot = 16384;
    constexpr int k_hybrid_high_stride = 16384;
    constexpr int k_hybrid_high_scale_threshold = 131072;
    const int min_ckpt_tokens =
        (active_req.req->max_new_tokens == 0)
            ? page_tokens
            : std::max(page_tokens, k_min_implicit_checkpoint_tokens);
    const int full_aligned = (active_req.target_prefill_tokens / page_tokens) * page_tokens;
    const int replay_aligned =
        (std::max(0, active_req.target_prefill_tokens - 1) / page_tokens) * page_tokens;
    const int aligned_end =
        (active_req.req->max_new_tokens > 0 && replay_aligned >= min_ckpt_tokens)
            ? replay_aligned
            : full_aligned;
    bool split_is_prompt_end = false;
    if (active_req.req->cache_prompt) {
        while (next_split_idx < active_req.req->checkpoint_split_count) {
            const int raw_split =
                active_req.req->checkpoint_splits[static_cast<std::size_t>(next_split_idx)];
            const int aligned_split = snap_split(raw_split, page_tokens);
            if (aligned_split < min_ckpt_tokens || aligned_split <= active_req.prefill_pos ||
                aligned_split <= active_req.highest_saved_split ||
                aligned_split >= active_req.target_prefill_tokens) {
                ++next_split_idx;
                continue;
            }
            if (aligned_split < active_req.prefill_pos + chunk) {
                chunk = aligned_split - active_req.prefill_pos;
                split_to_save = aligned_split;
                ++next_split_idx;
            } else if (aligned_split == active_req.prefill_pos + chunk) {
                split_to_save = aligned_split;
                ++next_split_idx;
            }
            break;
        }
        if (split_to_save == 0 && !active_req.req->prefill_notified &&
            active_req.req->max_new_tokens > 0 &&
            batch_spec_.branch_mode == models::BranchMode::checkpointed &&
            batch_spec_.checkpoint_slots >= 2) {
            const SpillStats spill = runtime_.spill_stats();
            const int align = std::max(page_tokens, kv_pool_.config().min_prefix_align_tokens);
            int low_stride = math::align_up(k_mid_prefill_min_stride, align);
            if (aligned_end >= low_stride * 2) {
                const int pivot = math::align_up(k_hybrid_stride_pivot, low_stride);
                int high_stride = math::align_up(k_hybrid_high_stride, align);
                if (batch_spec_.checkpoint_slots <= 2) {
                    while (low_stride < (1 << 20) && static_cast<int64_t>(low_stride) * 2 < aligned_end) {
                        low_stride <<= 1;
                    }
                    high_stride = low_stride;
                } else if (aligned_end > pivot && aligned_end <= pivot * 2) {
                    low_stride = math::align_up(k_mid_prefill_min_stride * 2, align);
                    high_stride = low_stride;
                } else if (aligned_end > k_hybrid_high_scale_threshold) {
                    const int max_mid = std::clamp(batch_spec_.checkpoint_slots - 1, 1, 4);
                    while (high_stride < (1 << 20) &&
                           static_cast<int64_t>(high_stride) * (max_mid + 1) < aligned_end) {
                        high_stride <<= 1;
                    }
                }
                if (spill.is_active) {
                    const int spill_stride =
                        (spill.off_gpu_expert_bytes > 0)
                            ? models::compute_spilled_prefill_split_tokens(
                                  spill.off_gpu_expert_bytes, spill.measured_pcie_gbps)
                            : 32768;
                    high_stride = std::max(high_stride, math::align_up(spill_stride, align));
                    low_stride = high_stride;
                }
                const bool use_low =
                    (low_stride == high_stride) || (active_req.prefill_pos < pivot);
                const int local_stride = use_low ? low_stride : high_stride;
                const int raw_ladder =
                    use_low
                        ? ((active_req.prefill_pos / low_stride) + 1) * low_stride
                        : pivot + (((active_req.prefill_pos - pivot) / high_stride) + 1) * high_stride;
                const int next_ladder = snap_split(raw_ladder, align);
                const int tail_margin = std::max(
                    page_tokens * 2, spill.is_active ? (local_stride / 4) * 3 : local_stride / 4);
                const int end_next = active_req.prefill_pos + std::min(chunk, remaining_tokens);
                const bool near_saved = active_req.highest_saved_split > 0 &&
                                        (next_ladder - active_req.highest_saved_split) <= local_stride / 4;
                bool near_upcoming_explicit = false;
                if (next_split_idx < active_req.req->checkpoint_split_count) {
                    const int upcoming = snap_split(
                        active_req.req->checkpoint_splits[static_cast<std::size_t>(next_split_idx)],
                        page_tokens);
                    if (upcoming >= next_ladder && (upcoming - next_ladder) <= local_stride / 4) {
                        near_upcoming_explicit = true;
                    }
                }
                if (next_ladder >= min_ckpt_tokens && next_ladder > active_req.prefill_pos &&
                    next_ladder <= aligned_end - tail_margin && next_ladder <= end_next &&
                    !near_saved && !near_upcoming_explicit) {
                    if (next_ladder < end_next) chunk = next_ladder - active_req.prefill_pos;
                    split_to_save = next_ladder;
                    split_is_intermediate = true;
                }
            }
        }
        if (split_to_save == 0 && !active_req.req->prefill_notified &&
            batch_spec_.branch_mode == models::BranchMode::checkpointed &&
            batch_spec_.checkpoint_slots > 0) {
            const int snapped_end = snap_split(aligned_end, page_tokens);
            const bool worth_implicit_split = (snapped_end >= min_ckpt_tokens);
            const bool not_near_saved =
                active_req.highest_saved_split == 0 ||
                (snapped_end - active_req.highest_saved_split) > page_tokens;
            if (worth_implicit_split && snapped_end > active_req.prefill_pos && not_near_saved) {
                const int end_next = active_req.prefill_pos + std::min(chunk, remaining_tokens);
                if (snapped_end <= end_next) {
                    if (snapped_end < end_next) chunk = snapped_end - active_req.prefill_pos;
                    split_to_save = snapped_end;
                    split_is_prompt_end =
                        (active_req.req->max_new_tokens > 0 &&
                         snapped_end >= k_min_prompt_end_pin_tokens);
                }
            }
        }
    }
    const int eff_chunk = std::min(chunk, remaining_tokens);
    const int next_pos = active_req.prefill_pos + eff_chunk;
    return SplitPlan{
        .chunk = eff_chunk,
        .next_pos = next_pos,
        .split_to_save = split_to_save,
        .next_split_idx = next_split_idx,
        .split_is_intermediate = split_is_intermediate,
        .split_is_prompt_end = split_is_prompt_end,
        .is_final = (next_pos >= active_req.target_prefill_tokens),
    };
}

void Loop::finish_prefill_slot(ActiveReq& active_req, const SplitPlan& split,
                               const models::PrefillResult& result, bool allow_solo_spec) {
    if (result.processed_tokens > 0) ++tick_progress_events_;
    if (result.cancelled || is_request_cancelled(*active_req.req)) {
        for (std::size_t i = 0; i < active_.size(); ++i) {
            if (active_[i].get() == &active_req) {
                finish_active(i, FinishReason::cancelled, false);
                return;
            }
        }
        return;
    }

    if (drafter_ != nullptr && split.chunk > 0) {
        const draft::SlotCaps dcaps = drafter_->slot_caps();
        if (active_req.slot_id < dcaps.max_suffix_slots) {
            active_req.suffix_synced_pos = split.next_pos;
        }
        if (active_req.slot_id < dcaps.max_neural_slots) {
            active_req.neural_synced_pos = split.next_pos;
        }
    }

    active_req.prefill_pos = split.next_pos;
    active_req.seq_tokens = split.next_pos;
    active_req.kv_synced_tokens = split.next_pos;
    used_ctx_tokens_.store(split.next_pos, std::memory_order_relaxed);
    seal_and_sync(active_req);
    if (active_req.req->on_prefill_progress) {
        const int total_to_prefill =
            std::max(0, active_req.target_prefill_tokens - active_req.req->stats.reused_tokens);
        const int done_prefill =
            std::clamp(split.next_pos - active_req.req->stats.reused_tokens, 0, total_to_prefill);
        active_req.req->on_prefill_progress(done_prefill, total_to_prefill);
    }

    if (active_req.req->cache_prompt && active_req.req->cache_parkable && split.split_to_save > 0 &&
        batch_spec_.checkpoint_slots > 0) {
        KvEvictMode ckpt_pol = KvEvictMode::unpinned;
        if (kv::is_sealed(runtime_.kv_format())) {
            const int page_tokens = kv_pool_.config().page_tokens;
            const int total_pages = split.split_to_save / page_tokens;
            const int sealed_pages =
                std::max(0, split.split_to_save - kv::k_seal_eff_tail_tokens) / page_tokens;
            const int tail_pages = std::max(0, total_pages - sealed_pages);
            ckpt_pol = ensure_kv_capacity(tail_pages);
        }
        const std::span<const int32_t> split_prefix(
            active_req.all_tokens.data(), static_cast<std::size_t>(split.split_to_save));
        const auto ck = kv_pool_.attach_checkpoint(
            active_req.slot_id, split_prefix, active_req.req->image_digests,
            split.split_is_intermediate, split.split_is_prompt_end, ckpt_pol);
        const uint64_t eff_tenant =
            tier::effective_tenant_ns(cfg_.cache_isolation, active_req.req->tenant_ns);
        const auto maybe_park_evicted = [&](const KvEvictedCheckpoint& ev) {
            const bool superseded_by_new =
                ev.tenant_ns == eff_tenant && ev.tokens.size() <= split_prefix.size() &&
                std::equal(ev.tokens.begin(), ev.tokens.end(), split_prefix.begin()) &&
                ev.image_digests.size() <= active_req.req->image_digests.size() &&
                std::equal(ev.image_digests.begin(), ev.image_digests.end(),
                           active_req.req->image_digests.begin());
            if (!(ev.is_intermediate && superseded_by_new)) park_evicted_checkpoint(ev);
        };
        for (const KvEvictedCheckpoint& extra_ev : ck.extra_evicted) {
            maybe_park_evicted(extra_ev);
        }
        if (ck.is_newly_attached) {
            CheckpointSave save(kv_pool_, ck.checkpoint_slot);
            if (ck.evicted.has_value()) maybe_park_evicted(*ck.evicted);
            fence_park_slot(models::SlotRef{ck.checkpoint_slot, models::SlotKind::checkpoint});
            runtime_.copy_slot(models::SlotRef{ck.checkpoint_slot, models::SlotKind::checkpoint},
                               models::SlotRef{active_req.slot_id, models::SlotKind::active});
            if (!ck.tail_dst_pages.empty()) {
                runtime_.copy_kv_pages(ck.tail_dst_pages, ck.tail_src_pages);
            }
            save.commit();
        }
        if (ck.checkpoint_slot >= 0) {
            active_req.highest_saved_split =
                std::max(active_req.highest_saved_split, split.split_to_save);
        }
    }

    if (!split.is_final) return;

    active_req.first_logits_dev = result.last_logits_dev;
    active_req.is_prefilling = false;
    if (!active_req.req->prefill_notified) {
        const int created =
            active_req.highest_saved_split > active_req.req->stats.reused_tokens
                ? (active_req.highest_saved_split - active_req.req->stats.reused_tokens)
                : 0;
        active_req.req->stats.cache_created_tokens = created;
        active_req.req->prefill_notified = true;
        if (active_req.req->on_prefill) {
            active_req.req->on_prefill(active_req.req->stats.reused_tokens, created);
        }
    }

    int remaining_gen =
        active_req.req->max_new_tokens - static_cast<int>(active_req.req->committed_gen.size());
    if (!active_req.req->forced_owned.empty()) {
        const int remaining_forced =
            static_cast<int>(active_req.req->forced_owned.size()) -
            static_cast<int>(active_req.req->committed_gen.size());
        remaining_gen = std::min(remaining_gen, remaining_forced);
    }
    const int remaining_ctx = runtime_.max_ctx_tokens() - active_req.seq_tokens;
    if (remaining_gen > remaining_ctx) {
        active_req.hit_ctx_cap = true;
        remaining_gen = std::max(0, remaining_ctx);
    }

    if (remaining_gen <= 0) {
        for (std::size_t i = 0; i < active_.size(); ++i) {
            if (active_[i].get() == &active_req) {
                finish_active(i,
                              active_req.hit_ctx_cap ? FinishReason::ctx_limit
                                                     : FinishReason::length,
                              true);
                return;
            }
        }
        return;
    }

    if (allow_solo_spec && active_.size() == 1 && active_req.slot_id == 0 && drafter_ != nullptr &&
        !active_req.req->sampling.logprobs && !runtime_.kv_resident_stats().is_active &&
        (runtime_.supports_paged_solo_spec() || is_identity_pages(kv_pool_.slot_pages(0)))) {
        bool has_waiting = false;
        {
            std::lock_guard lock(mu_);
            has_waiting = !waiting_.empty();
        }
        if (!has_waiting && remaining_gen > 1 && active_req.first_logits_dev != nullptr &&
            step_solo_spec(active_req)) {
            return;
        }
    }

    const int words = kernels::head::bitmask_words(runtime_.vocab_size());
    const int stride = kernels::head::bitmask_stride_words(runtime_.vocab_size());
    std::vector<uint32_t> bm_host;
    const uint32_t* bm_ptr = nullptr;
    if (active_req.req->sampling.constraint != nullptr &&
        active_req.req->sampling.constraint->is_active() && words > 0) {
        bm_host.assign(static_cast<std::size_t>(stride), 0xFFFFFFFFu);
        if (active_req.req->sampling.constraint->fill_bitmask(bm_host.data(), words)) {
            bm_ptr = bm_host.data();
        }
    }

    const models::SlotSampling sampling = build_slot_sampling(active_req, false);
    const models::SlotSampleResult sample =
        runtime_.sample_slot_logits(active_req.slot_id, sampling, bm_ptr, bm_ptr ? stride : 0);
    if (sample.error == models::SlotError::invalid_logits) {
        for (std::size_t i = 0; i < active_.size(); ++i) {
            if (active_[i].get() == &active_req) {
                fail_active(i, std::make_exception_ptr(
                                   std::runtime_error("invalid_logits during prefill sample")));
                return;
            }
        }
        return;
    }

    ++active_req.req->rng_counter;
    FinishReason reason = FinishReason::stop;
    std::array<int32_t, 1> tok_arr{sample.token_id};
    std::array<TokenLogprob, 1> lp_arr{};
    std::span<const TokenLogprob> lp_span{};
    if (sample.logprob.has_value()) {
        lp_arr[0] = *sample.logprob;
        lp_span = std::span<const TokenLogprob>(lp_arr.data(), 1);
    }
    const int pre_sample_seq = active_req.seq_tokens;
    const bool keep_going = commit_tokens(active_req, tok_arr, lp_span, reason);
    if (keep_going && drafter_ != nullptr && active_req.seq_tokens > pre_sample_seq) {
        if (active_req.neural_synced_pos == pre_sample_seq) {
            active_req.neural_synced_pos = active_req.seq_tokens;
        }
        const draft::SlotCaps dcaps = drafter_->slot_caps();
        if (active_req.slot_id < dcaps.max_suffix_slots) {
            drafter_->observe_slot(active_req.slot_id, pre_sample_seq, tok_arr, nullptr,
                                   runtime_.stream());
            active_req.suffix_synced_pos = active_req.seq_tokens;
        }
    }
    if (!keep_going) {
        for (std::size_t i = 0; i < active_.size(); ++i) {
            if (active_[i].get() == &active_req) {
                finish_active(i, reason, reason != FinishReason::cancelled);
                return;
            }
        }
    }
}

void Loop::step_prefill(ActiveReq& ar) {
    if (is_request_cancelled(*ar.req)) {
        for (std::size_t i = 0; i < active_.size(); ++i) {
            if (active_[i].get() == &ar) {
                finish_active(i, FinishReason::cancelled, false);
                return;
            }
        }
        return;
    }

    int decode_slots = 0;
    for (const auto& a : active_) {
        if (!a->is_prefilling) ++decode_slots;
    }

    const image::GridSpec vision_grid = runtime_.vision_grid();
    const bool allow_sliced_vision = runtime_.supports_sliced_vision();
    const int chunk_cap = effective_prefill_chunk_tokens();
    const SpillStats spill = runtime_.spill_stats();
    const int prefill_budget =
        (decode_slots == 0 && spill.is_active && spill.mode == SpillMode::hybrid)
            ? std::max(chunk_cap, ar.target_prefill_tokens - ar.prefill_pos)
            : chunk_cap;
    const int max_chunk = plan::chunk_tokens(plan::ChunkInput{
        .start_pos = ar.prefill_pos,
        .prompt_tokens = ar.target_prefill_tokens,
        .prefill_chunk_tokens = prefill_budget,
        .active_decode_slots = decode_slots,
        .itl_target_ms = cfg_.itl_target_ms,
        .measured_prefill_tok_s = measured_prefill_tok_s_,
        .vision_grid = vision_grid,
        .images = ar.req->images,
        .allow_sliced_vision = allow_sliced_vision,
    });
    const SplitPlan split = plan_prefill_split(ar, max_chunk);

    const int page_tokens = kv_pool_.config().page_tokens;
    const int need_pages = math::ceil_div(split.next_pos, page_tokens);
    const int cur_pages = static_cast<int>(kv_pool_.slot_pages(ar.slot_id).size());
    if (need_pages > cur_pages) {
        const KvStepReserveRequest rreq{ar.slot_id, need_pages - cur_pages};
        std::vector<KvStepAllocation> allocs;
        if (!ensure_pages_for_step(std::span<const KvStepReserveRequest>(&rreq, 1), allocs)) {
            if (active_.size() == 1) {
                finish_active(0, FinishReason::ctx_limit, false);
                return;
            }
            preempt_one_victim();
            return;
        }
        sync_slot_pages(ar.slot_id);
    }
    ar.next_checkpoint_split_idx = split.next_split_idx;
    if (ar.prefill_pos > 0 && !ensure_sealkv_private_page(ar, split.next_pos)) {
        if (active_.size() == 1) {
            finish_active(0, FinishReason::ctx_limit, false);
            return;
        }
        preempt_one_victim();
        return;
    }

    const std::vector<int32_t> pages = kv_pool_.slot_pages(ar.slot_id);
    const std::span<const int32_t> tok_span(ar.all_tokens.data() + ar.prefill_pos,
                                            static_cast<std::size_t>(split.chunk));

    std::vector<PromptImage> chunk_imgs;
    for (const PromptImage& img : ar.req->images) {
        const auto end_i = static_cast<int64_t>(img.token_pos) +
                           vision_grid.tokens(img.height_px, img.width_px);
        const bool include = allow_sliced_vision
                                 ? (img.token_pos < split.next_pos && end_i > ar.prefill_pos)
                                 : (img.token_pos >= ar.prefill_pos && end_i <= split.next_pos);
        if (include) chunk_imgs.push_back(img);
    }
    if (!chunk_imgs.empty()) reclaim_kv_for_vision_scratch(chunk_imgs);

    const auto t0 = now();
    models::PrefillResult pre{};
    std::exception_ptr prefill_err;
    try {
        pre = runtime_.prefill(
            models::PrefillRequest{
                .tokens = tok_span,
                .images = chunk_imgs,
                .start_pos = ar.prefill_pos,
                .record_taps = (drafter_ != nullptr && drafter_->has_taps()),
                .cancel = effective_cancel_token(*ar.req),
                .slot_id = ar.slot_id,
                .page_ids = pages,
                .total_seq_tokens = split.next_pos,
                .wants_logits = split.is_final,
            },
            drafter_);
    } catch (const DeviceError& e) {
        if (e.is_fatal() || check_device_fatal_noexcept()) throw;
        prefill_err = std::make_exception_ptr(e);
    } catch (...) {
        if (check_device_fatal_noexcept()) throw;
        prefill_err = std::current_exception();
    }
    if (prefill_err) {
        try {
            runtime_.recover();
        } catch (...) {
        }
        if (ops_.drain_stream) {
            try {
                ops_.drain_stream();
            } catch (...) {
            }
        }
        for (std::size_t i = 0; i < active_.size(); ++i) {
            if (active_[i].get() == &ar) {
                fail_active(i, std::move(prefill_err));
                return;
            }
        }
        return;
    }
    const auto t1 = now();
    const double dt_s = std::chrono::duration<double>(t1 - t0).count();
    if (dt_s > 0.0 && pre.processed_tokens > 0) {
        measured_prefill_tok_s_ = static_cast<double>(pre.processed_tokens) / dt_s;
        const int64_t now_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1.time_since_epoch()).count();
        publish_live_prefill(now_ns, pre.processed_tokens, dt_s);
    }

    finish_prefill_slot(ar, split, pre, true);
}

void Loop::step_prefill_batch(std::size_t leader_idx, int decode_count) {
    ActiveReq* leader = active_[leader_idx].get();
    for (std::size_t i = active_.size(); i-- > 0;) {
        if (active_[i]->is_prefilling && is_request_cancelled(*active_[i]->req)) {
            if (active_[i].get() == leader) leader = nullptr;
            finish_active(i, FinishReason::cancelled, false);
        }
    }
    if (leader == nullptr) {
        for (const auto& entry : active_) {
            if (entry->is_prefilling) {
                leader = entry.get();
                break;
            }
        }
        if (leader == nullptr) return;
    }
    if (!leader->req->images.empty()) {
        step_prefill(*leader);
        return;
    }

    std::vector<ActiveReq*> candidates;
    candidates.reserve(active_.size());
    candidates.push_back(leader);
    std::vector<ActiveReq*> others;
    others.reserve(active_.size());
    for (const auto& entry : active_) {
        if (entry.get() != leader && entry->is_prefilling && entry->req->images.empty()) {
            others.push_back(entry.get());
        }
    }
    std::stable_sort(others.begin(), others.end(), [](const ActiveReq* lhs, const ActiveReq* rhs) {
        return (lhs->target_prefill_tokens - lhs->prefill_pos) <
               (rhs->target_prefill_tokens - rhs->prefill_pos);
    });
    candidates.insert(candidates.end(), others.begin(), others.end());
    if (candidates.size() < 2) {
        step_prefill(*candidates[0]);
        return;
    }

    int total_remaining_tokens = 0;
    for (const ActiveReq* active_req : candidates) {
        total_remaining_tokens += std::max(0, active_req->target_prefill_tokens - active_req->prefill_pos);
    }
    int budget_tokens = std::min(
        plan::chunk_tokens(plan::ChunkInput{
            .start_pos = 0,
            .prompt_tokens = total_remaining_tokens,
            .prefill_chunk_tokens = effective_prefill_chunk_tokens(),
            .active_decode_slots = decode_count,
            .itl_target_ms = cfg_.itl_target_ms,
            .measured_prefill_tok_s = measured_prefill_tok_s_,
            .vision_grid = runtime_.vision_grid(),
            .allow_sliced_vision = runtime_.supports_sliced_vision(),
        }),
        batch_spec_.packed_prefill_cap_tokens);

    struct PackedItem {
        ActiveReq* active_req = nullptr;
        SplitPlan split{};
        int extra_pages = 0;
        std::vector<int32_t> pages;
    };
    const int page_tokens = kv_pool_.config().page_tokens;
    std::vector<PackedItem> packed;
    packed.reserve(candidates.size());
    for (ActiveReq* active_req : candidates) {
        if (budget_tokens <= 0) break;
        const int remaining = active_req->target_prefill_tokens - active_req->prefill_pos;
        if (remaining <= 0) continue;
        const SplitPlan split = plan_prefill_split(*active_req, std::min(remaining, budget_tokens));
        if (split.chunk <= 0) continue;
        const int need_pages = math::ceil_div(split.next_pos, page_tokens);
        const int cur_pages = static_cast<int>(kv_pool_.slot_pages(active_req->slot_id).size());
        const int extra_pages = std::max(0, need_pages - cur_pages);
        packed.push_back(PackedItem{active_req, split, extra_pages, {}});
        budget_tokens -= split.chunk;
    }
    if (packed.size() < 2) {
        step_prefill(*candidates[0]);
        return;
    }

    std::vector<KvStepReserveRequest> reserve_reqs;
    reserve_reqs.reserve(packed.size());
    for (const PackedItem& item : packed) {
        if (item.extra_pages > 0) {
            reserve_reqs.push_back(KvStepReserveRequest{item.active_req->slot_id, item.extra_pages});
        }
    }
    if (!reserve_reqs.empty()) {
        std::vector<KvStepAllocation> allocs;
        if (!ensure_pages_for_step(reserve_reqs, allocs)) {
            step_prefill(*candidates[0]);
            return;
        }
    }
    for (PackedItem& item : packed) {
        item.active_req->next_checkpoint_split_idx = item.split.next_split_idx;
        if (item.extra_pages > 0) sync_slot_pages(item.active_req->slot_id);
        if (item.active_req->prefill_pos > 0 &&
            !ensure_sealkv_private_page(*item.active_req, item.split.next_pos)) {
            step_prefill(*candidates[0]);
            return;
        }
        item.pages = kv_pool_.slot_pages(item.active_req->slot_id);
    }

    const bool record_taps = (drafter_ != nullptr && drafter_->has_taps());
    std::vector<models::PrefillRequest> reqs;
    reqs.reserve(packed.size());
    for (const PackedItem& item : packed) {
        reqs.push_back(models::PrefillRequest{
            .tokens = std::span<const int32_t>(
                item.active_req->all_tokens.data() + item.active_req->prefill_pos,
                static_cast<std::size_t>(item.split.chunk)),
            .images = {},
            .start_pos = item.active_req->prefill_pos,
            .record_taps = record_taps,
            .cancel = effective_cancel_token(*item.active_req->req),
            .slot_id = item.active_req->slot_id,
            .page_ids = item.pages,
            .total_seq_tokens = item.split.next_pos,
            .wants_logits = item.split.is_final,
        });
    }

    const auto t0 = now();
    std::vector<models::PrefillResult> results;
    auto isolate_packed_failure = [&](std::exception_ptr ep) {
        try {
            runtime_.recover();
        } catch (...) {
        }
        if (ops_.drain_stream) {
            try {
                ops_.drain_stream();
            } catch (...) {
            }
        }
        std::vector<std::size_t> matched;
        matched.reserve(packed.size());
        for (const PackedItem& item : packed) {
            for (std::size_t i = 0; i < active_.size(); ++i) {
                if (active_[i].get() == item.active_req) {
                    matched.push_back(i);
                    break;
                }
            }
        }
        std::sort(matched.begin(), matched.end(), std::greater<std::size_t>());
        std::size_t rem = matched.size();
        for (std::size_t idx : matched) {
            fail_active(idx, take_recipient_exception(ep, rem--));
        }
    };
    std::exception_ptr packed_err;
    try {
        results = runtime_.prefill_batch(reqs, drafter_);
    } catch (const DeviceError& e) {
        if (e.is_fatal() || check_device_fatal_noexcept()) throw;
        packed_err = std::make_exception_ptr(e);
    } catch (...) {
        if (check_device_fatal_noexcept()) throw;
        packed_err = std::current_exception();
    }
    if (packed_err) {
        isolate_packed_failure(std::move(packed_err));
        return;
    }
    const auto t1 = now();
    const double dt_s = std::chrono::duration<double>(t1 - t0).count();
    SEPPIA_CHECK(results.size() == packed.size(),
                 "engine::Loop::step_prefill_batch: result count mismatch");
    int total_processed = 0;
    for (const models::PrefillResult& res : results) total_processed += res.processed_tokens;
    if (dt_s > 0.0 && total_processed > 0) {
        measured_prefill_tok_s_ = static_cast<double>(total_processed) / dt_s;
        const int64_t now_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1.time_since_epoch()).count();
        publish_live_prefill(now_ns, total_processed, dt_s);
    }

    for (std::size_t i = 0; i < packed.size(); ++i) {
        finish_prefill_slot(*packed[i].active_req, packed[i].split, results[i], false);
    }
}

void Loop::preempt_one_victim() {
    discard_pending_batch_draft();
    const int32_t vid = plan::victim(kv_pool_.active_slot_snapshots());
    if (vid < 0) return;
    std::size_t vidx = active_.size();
    for (std::size_t i = 0; i < active_.size(); ++i) {
        if (active_[i]->slot_id == vid) {
            vidx = i;
            break;
        }
    }
    if (vidx >= active_.size()) return;
    std::unique_ptr<ActiveReq> victim_ar = std::move(active_[vidx]);
    active_.erase(active_.begin() + static_cast<std::ptrdiff_t>(vidx));
    active_request_count_.store(static_cast<int>(active_.size()), std::memory_order_release);

    (void)kv_pool_.preempt_slot(vid);
    spec_gate_.release_slot(vid);
    reset_slot_and_drafter(vid);
    defer_admit_after_preempt_ = true;
    victim_ar->req->is_resumed = true;
    {
        std::lock_guard lock(mu_);
        waiting_.push_front(std::move(victim_ar->req));
        sync_waiting_gauges_locked();
    }
}

void Loop::finish_active(std::size_t idx, FinishReason reason, bool allow_seal) {
    if (idx >= active_.size()) return;
    std::unique_ptr<ActiveReq> ar = std::move(active_[idx]);
    active_.erase(active_.begin() + static_cast<std::ptrdiff_t>(idx));
    active_request_count_.store(static_cast<int>(active_.size()), std::memory_order_release);
    ++tick_progress_events_;

    struct FinishCleanup {
        Loop& loop;
        ActiveReq& active;
        bool committed = false;

        ~FinishCleanup() noexcept {
            if (committed) return;
            if (active.slot_id >= 0) {
                loop.spec_gate_.release_slot(active.slot_id);
                try {
                    loop.kv_pool_.release_slot(active.slot_id);
                    loop.flush_invalidated_kv_pages();
                } catch (...) {
                }
                try {
                    loop.reset_slot_and_drafter(active.slot_id);
                } catch (...) {
                }
            }
            if (loop.active_.empty()) {
                loop.has_batch_prev_step_end_ = false;
                loop.idle_reclaim_blocked_ = false;
            }
            bool should_notify = false;
            {
                std::lock_guard dlk(active.req->done_mu);
                if (!active.req->done) {
                    active.req->error = clone_exception(std::current_exception());
                    if (!active.req->error) {
                        active.req->error =
                            std::make_exception_ptr(std::runtime_error("finish_active aborted"));
                    }
                    active.req->done = true;
                    should_notify = true;
                }
            }
            if (should_notify) active.req->done_cv.notify_all();
        }
    } cleanup{*this, *ar};

    invalidate_pending_batch_draft_slot(ar->slot_id);
    allow_seal = allow_seal && ar->req->cache_prompt;
    if (allow_seal) {
        seal_and_sync(*ar);
        if (ar->req->is_warm_only) {
            ar->req->warm_stats.parked = park_active_to_tier(*ar, true);
        }
    }

    const auto t_end = now();
    ar->req->stats.generated_tokens = static_cast<int>(ar->req->committed_gen.size());
    if (ar->req->saw_first_token) {
        ar->req->stats.decode_s = ar->req->stats.generated_tokens > 1
                                      ? std::chrono::duration<double>(t_end - ar->req->decode_t0).count()
                                      : 0.0;
    } else {
        ar->req->stats.prefill_s = std::chrono::duration<double>(t_end - ar->req->submitted_at).count();
        ar->req->stats.ttft_s = ar->req->stats.prefill_s;
    }
    if (reason == FinishReason::cancelled && ar->req->cancel.is_stop_sequence() &&
        !is_stopping_requested()) {
        reason = FinishReason::stop;
    }
    ar->req->stats.finish = reason;
    {
        std::lock_guard dlk(ar->req->done_mu);
        ar->req->done = true;
    }
    ar->req->done_cv.notify_all();

    bool park_failed = false;
    std::exception_ptr fatal_park_ep;
    if (allow_seal && !ar->req->is_warm_only && store_ != nullptr &&
        store_->kind() == tier::Kind::disk) {
        try {
            (void)park_active_to_tier(*ar, false);
        } catch (const DeviceError& e) {
            park_failed = true;
            if (e.is_fatal() || check_device_fatal_noexcept()) {
                fatal_park_ep = std::current_exception();
            } else {
                try {
                    perf::state().note_engine("disk_park_failed", e.what());
                } catch (...) {
                }
            }
        } catch (const std::exception& e) {
            park_failed = true;
            if (check_device_fatal_noexcept()) {
                fatal_park_ep = std::current_exception();
            } else {
                try {
                    perf::state().note_engine("disk_park_failed", e.what());
                } catch (...) {
                }
            }
        } catch (...) {
            park_failed = true;
            if (check_device_fatal_noexcept()) {
                fatal_park_ep = std::current_exception();
            }
        }
    }
    spec_gate_.release_slot(ar->slot_id);
    if (active_.empty()) {
        has_batch_prev_step_end_ = false;
        idle_reclaim_blocked_ = false;
    }
    const int kv_tokens = std::min(ar->kv_synced_tokens, static_cast<int>(ar->all_tokens.size()));
    const bool keep_idle_slot0 = !park_failed && allow_seal && ar->req->cache_parkable &&
                                 ar->req->cache_prompt && ar->slot_id == 0 && active_.empty() &&
                                 cfg_.cache_isolation != tier::CacheIsolation::off &&
                                 ar->req->max_new_tokens > 0 && kv_tokens > 0;
    if (keep_idle_slot0) {
        idle_slot0_.active = true;
        idle_slot0_.tenant_ns =
            tier::effective_tenant_ns(cfg_.cache_isolation, ar->req->tenant_ns);
        idle_slot0_.prompt_tokens = static_cast<int>(ar->req->prompt_ids.size());
        idle_slot0_.saved_split = ar->highest_saved_split;
        idle_slot0_.tokens.assign(ar->all_tokens.begin(), ar->all_tokens.begin() + kv_tokens);
        idle_slot0_.image_digests = ar->req->image_digests;
        idle_slot0_.drafter_synced =
            (drafter_ != nullptr && ar->neural_synced_pos == ar->seq_tokens);
    } else {
        kv_pool_.release_slot(ar->slot_id);
        flush_invalidated_kv_pages();
        reset_slot_and_drafter(ar->slot_id);
    }
    cleanup.committed = true;
    if (fatal_park_ep) std::rethrow_exception(fatal_park_ep);
}

void Loop::fail_active(std::size_t idx, std::exception_ptr ep) {
    if (idx >= active_.size()) return;
    std::unique_ptr<ActiveReq> ar = std::move(active_[idx]);
    active_.erase(active_.begin() + static_cast<std::ptrdiff_t>(idx));
    active_request_count_.store(static_cast<int>(active_.size()), std::memory_order_release);
    ++tick_progress_events_;

    if (ar->slot_id >= 0) {
        invalidate_pending_batch_draft_slot(ar->slot_id);
        spec_gate_.release_slot(ar->slot_id);
        try {
            kv_pool_.release_slot(ar->slot_id);
            flush_invalidated_kv_pages();
        } catch (...) {
        }
        reset_slot_and_drafter(ar->slot_id);
    }
    if (active_.empty()) {
        has_batch_prev_step_end_ = false;
        idle_reclaim_blocked_ = false;
    }
    {
        std::lock_guard dlk(ar->req->done_mu);
        ar->req->error = std::move(ep);
        ar->req->done = true;
    }
    ar->req->done_cv.notify_all();
}

void Loop::worker_tick() {
    const uint64_t tick_id = ++tick_counter_;
    const uint64_t progress_before = tick_progress_events_;
    struct ProgressScope {
        Loop& loop;
        uint64_t before;
        uint64_t tick;
        ~ProgressScope() noexcept {
            const bool has_work = !loop.active_.empty() || loop.waiting_requests() > 0;
            if (!has_work || loop.tick_progress_events_ != before) {
                loop.zero_progress_streak_ = 0;
            } else {
                ++loop.zero_progress_streak_;
                if (loop.zero_progress_streak_ == 3) {
                    try {
                        perf::state().note_engine(
                            "loop_zero_progress_spin",
                            "worker_tick observed consecutive zero-progress ticks");
                    } catch (...) {
                    }
                }
                uint64_t cur = loop.max_zero_progress_streak_.load(std::memory_order_relaxed);
                while (loop.zero_progress_streak_ > cur &&
                       !loop.max_zero_progress_streak_.compare_exchange_weak(
                           cur, loop.zero_progress_streak_, std::memory_order_release,
                           std::memory_order_relaxed)) {
                }
            }
            if (loop.ops_.on_tick_end) {
                try {
                    loop.ops_.on_tick_end(tick);
                } catch (...) {
                }
            }
        }
    } progress_scope{*this, progress_before, tick_id};

    int64_t fatal_code = 0;
    if (fault::should_fail(fault::Point::cuda_device_lost, 0, &fatal_code)) {
        const int code = fatal_code != 0 ? static_cast<int>(fatal_code) : 719;
        throw DeviceError(code, fault::kind_of(fault::Point::cuda_device_lost) == fault::Kind::Fatal,
                          "fault: cuda_device_lost");
    }
    if (fault::should_fail(fault::Point::cuda_watchdog_timeout, 0, &fatal_code)) {
        const int code = fatal_code != 0 ? static_cast<int>(fatal_code) : 702;
        throw DeviceError(
            code, fault::kind_of(fault::Point::cuda_watchdog_timeout) == fault::Kind::Fatal,
            "fault: cuda_watchdog_timeout");
    }

    handle_control_cmds();
    if (!defer_admit_after_preempt_ || active_.empty()) {
        try_admit_waiting();
    }
    defer_admit_after_preempt_ = false;

    int decode_count = 0;
    int prefill_count = 0;
    std::size_t prefill_idx = active_.size();
    int min_prefill_rem = std::numeric_limits<int>::max();
    for (std::size_t i = 0; i < active_.size(); ++i) {
        if (!active_[i]->is_prefilling) {
            ++decode_count;
            continue;
        }
        ++prefill_count;
        const int rem = active_[i]->target_prefill_tokens - active_[i]->prefill_pos;
        if (prefill_idx == active_.size()) {
            prefill_idx = i;
            min_prefill_rem = rem;
        } else if (plan::should_yield(min_prefill_rem, rem, active_[prefill_idx]->yields_so_far)) {
            ++active_[prefill_idx]->yields_so_far;
            prefill_idx = i;
            min_prefill_rem = rem;
        }
    }

    if (prefill_count == 0) clear_live_prefill();
    if (decode_count == 0) {
        clear_live_decode();
        burst_idle_ = true;
    }
    if (decode_count == 0 || prefill_count == 0) decode_credit_ms_ = 0.0;

    const bool drain_prefill_burst =
        burst_idle_ && prefill_count > 0 &&
        (decode_count == 0 || min_prefill_rem <= effective_prefill_chunk_tokens());
    if (prefill_idx < active_.size() &&
        (decode_count == 0 || drain_prefill_burst || decode_credit_ms_ <= 0.0)) {
        const auto t0 = now();
        if (prefill_count >= 2 && batch_spec_.supports_packed_prefill()) {
            step_prefill_batch(prefill_idx, decode_count);
        } else {
            step_prefill(*active_[prefill_idx]);
        }
        if (decode_count > 0) {
            const double dt_ms =
                std::chrono::duration<double, std::milli>(now() - t0).count();
            decode_credit_ms_ = std::min(
                k_max_decode_credit_ms,
                decode_credit_ms_ +
                    std::max(dt_ms, k_min_credit_eps_ms) * k_mixed_decode_to_prefill_ratio);
        }
        return;
    }
    burst_idle_ = false;
    if (decode_count > 0) {
        const auto t0 = now();
        flush_invalidated_kv_pages();
        step_batched_decode();
        if (prefill_count > 0) {
            const double dec_ms =
                std::chrono::duration<double, std::milli>(now() - t0).count();
            decode_credit_ms_ =
                std::max(0.0, decode_credit_ms_ - std::max(dec_ms, k_min_credit_eps_ms));
        }
    }
}

}  // namespace seppia::engine
