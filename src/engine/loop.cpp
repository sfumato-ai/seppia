#include "engine/loop_impl.h"

#include "core/check.h"
#include "core/checked.h"
#include "core/fault.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/scope.h"
#include "mem/admission.h"
#include "moe/isa.h"
#include "seppia/mem.h"
#include "tier/prefix.h"

#include <algorithm>
#include <array>
#include <cmath>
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
    } catch (const mem::Exhausted& e) {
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
    if (!current) return false;
    return current->id == source.id && current->resident == source.resident &&
           current->payload_bytes == source.payload_bytes &&
           tier::same_entry(current->entry, source.entry);
}

KvPoolConfig make_pool_config(const nn::BatchSpec& spec, kv::Format kv_fmt,
                              tier::CacheIsolation isolation) noexcept {
    KvPoolConfig cfg{};
    cfg.page_tokens = spec.page_tokens > 0 ? spec.page_tokens : 16;
    cfg.min_prefix_align_tokens =
        spec.min_prefix_align_tokens >= cfg.page_tokens ? spec.min_prefix_align_tokens : cfg.page_tokens;
    cfg.max_slots = std::clamp(spec.max_slots, 1, nn::k_max_active_slots);
    cfg.reserved_max_pages = std::max(1, spec.max_kv_pages);
    cfg.mapped_pages = std::clamp(spec.mapped_kv_pages, 0, cfg.reserved_max_pages);
    cfg.grow_step_pages = std::max(1, std::min(512, cfg.reserved_max_pages));
    cfg.checkpoint_slots = std::max(0, spec.checkpoint_slots);
    cfg.branch_mode = spec.branch_mode;
    cfg.isolation = isolation;
    cfg.kv_format = kv_fmt;
    return cfg;
}

int preferred_pages(const KvPoolStats& ks, int step) noexcept {
    return ks.mapped_pages + std::min(ks.reserved_max_pages - ks.mapped_pages, std::max(1, step));
}

}  // namespace

Loop::Loop(models::Model& runtime, spec::Drafter* drafter, tier::Store* store,
           const LoopConfig& config, std::unique_ptr<LoopDevice> device,
           spec::SuffixPool* suffix)
    : impl_(std::make_unique<Impl>(runtime, drafter, store, config, std::move(device), suffix)) {}

Loop::~Loop() noexcept = default;
void Loop::stop() noexcept { impl_->stop(); }

GenerateStats Loop::generate(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                             std::span<const int32_t> stop_ids, TokenStream& stream,
                             CancelToken cancel) {
    return impl_->generate(prompt, max_new_tokens, sampling, stop_ids, stream, cancel);
}

WarmStats Loop::warm_prefix(std::span<const int32_t> prefix, uint64_t tenant_ns,
                            CancelToken cancel) {
    return impl_->warm_prefix(prefix, tenant_ns, cancel);
}

void Loop::clear_caches(tier::TierMask mask) { impl_->clear_caches(mask); }
std::size_t Loop::force_park_to_disk() { return impl_->force_park_to_disk(); }
bool Loop::set_max_active_slots(int max_slots) noexcept {
    return impl_->set_max_active_slots(max_slots);
}
int Loop::max_active_slots() const noexcept {
    return impl_->max_active_slots_.load(std::memory_order_acquire);
}
uint64_t Loop::max_zero_progress_streak() const noexcept {
    return impl_->max_zero_progress_streak_.load(std::memory_order_acquire);
}
bool Loop::is_healthy() const noexcept {
    return !impl_->fatal_device_error_.load(std::memory_order_acquire);
}
LoopStats Loop::stats() const { return impl_->stats(); }
std::vector<LayerResidency> Loop::layer_residency() const { return impl_->layer_residency(); }
const KvPool& Loop::kv_pool() const noexcept { return impl_->kv_pool_; }

Loop::Impl::Impl(models::Model& runtime, spec::Drafter* drafter, tier::Store* store,
                 const LoopConfig& config, std::unique_ptr<LoopDevice> device,
                 spec::SuffixPool* suffix)
    : runtime_(runtime),
      drafter_(drafter),
      suffix_(suffix),
      store_(store),
      cfg_(config),
      device_(std::move(device)),
      batch_spec_(runtime.batch_spec()),
      kv_pool_(make_pool_config(batch_spec_, runtime.kv_format(), config.cache_isolation)),
      kv_state_(kv_pool_, runtime_, device_.get()),
      init_mapped_pages_(kv_pool_.stats().mapped_pages),
      max_active_slots_(kv_pool_.config().max_slots) {
    {
        spec::ArchPrior prior = cfg_.arch_prior;
        if (batch_spec_.has_offloaded_experts && prior.offloaded_expert_frac <= 0.0f) {
            prior.offloaded_expert_frac = 1.0f;
        }
        spec_timing_.configure(prior);
        reset_all_slot_budgets();
    }
    reload_tier_index();
    publish_stats_snapshot();
    const auto start = [this](std::thread& worker, WorkerRole role) {
        std::promise<void> startup;
        auto ready = startup.get_future();
        worker = std::thread([this, role, startup = std::move(startup)]() mutable {
            try {
                if (device_) device_->on_worker(role, WorkerEvent::start);
                if (role == WorkerRole::serving) {
                    const nn::BatchSpec refreshed = runtime_.batch_spec();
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
        if (!cfg_.sync_bg_park && store_ != nullptr && device_ != nullptr &&
            device_->supports_transfer(PageTransfer::Kind::snapshot)) {
            start(bg_park_worker_, WorkerRole::parking);
        }
        start(worker_, WorkerRole::serving);
    } catch (...) {
        stop();
        throw;
    }
}

Loop::Impl::~Impl() noexcept { stop(); }

void Loop::Impl::stop() noexcept {
    std::lock_guard stop_lock(stop_mu_);
    {
        std::lock_guard lock(mu_);
        if (stopping_) return;
        stopping_ = true;
        CancelToken::request(stop_cancel_flag_, CancelReason::shutdown);
        for (const auto& weak : live_reqs_) {
            if (auto req = weak.lock()) {
                CancelToken::request(req->caller_cancel, CancelReason::shutdown);
            }
        }
        live_reqs_.clear();
    }
    cancel_bg_park();
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
    stop_bg_park();
    grammar_worker_.reset();
}

std::chrono::steady_clock::time_point Loop::Impl::now() const {
    auto t = device_ ? device_->now() : std::chrono::steady_clock::now();
    int64_t jump_s = 0;
    if (fault::should_fail(fault::Point::clock_jump, 0, &jump_s)) {
        t += std::chrono::seconds(jump_s != 0 ? jump_s : 3600);
    }
    return t;
}

GenerateStats Loop::Impl::generate(const Prompt& prompt, int max_new_tokens,
                                   const Sampling& sampling, std::span<const int32_t> stop_ids,
                                   TokenStream& stream, CancelToken cancel) {
    const vision::GridSpec vision_grid = runtime_.vision_grid();
    const int max_prompt = max_prompt_tokens(
        runtime_.max_ctx_tokens(), kv_pool_.config().reserved_max_pages,
        kv_pool_.config().page_tokens, runtime_.kv_format(), batch_spec_.checkpoint_slots > 0);
    validate_prompt(prompt, max_new_tokens, sampling, max_prompt + 1,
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
    req->tenant_ns = prompt.tenant_ns;
    req->cache_parkable = prompt.cache_parkable;
    req->max_new_tokens = max_new_tokens;
    req->sampling = sampling;
    if (!sampling.forced.empty()) {
        req->forced_owned.assign(sampling.forced.begin(), sampling.forced.end());
        req->sampling.forced = req->forced_owned;
    }
    req->stop_ids.assign(stop_ids.begin(), stop_ids.end());
    req->stream = &stream;
    req->cancel = cancel;
    req->resolved_seed = resolve_seed(sampling.seed);
    req->stats.prompt_tokens = static_cast<int>(req->prompt_ids.size());
    req->submitted_at = now();

    {
        std::lock_guard lock(mu_);
        if (stopping_) throw std::runtime_error("engine::Loop: loop stopped");
        if (fatal_device_error_.load(std::memory_order_acquire)) {
            throw DeviceError(0, true, "engine::Loop: fatal device error");
        }
        req->id = next_req_id_++;
        live_reqs_.erase(std::remove_if(live_reqs_.begin(), live_reqs_.end(),
                                        [](const auto& w) { return w.expired(); }),
                         live_reqs_.end());
        live_reqs_.push_back(req);
        waiting_.push_back(req);
        sync_waiting_gauges_locked();
    }
    // UAF/race fence: wait until worker marks req->done so stream& cannot dangle on unwind.
    auto stream_barrier = core::ScopeExit([&]() noexcept {
        CancelToken::request(req->caller_cancel, CancelReason::client_disconnect);
        cv_.notify_all();
        std::unique_lock lk(req->done_mu);
        req->done_cv.wait(lk, [&] { return req->done; });
    });
    cv_.notify_one();

    std::unique_lock done_lock(req->done_mu);
    req->done_cv.wait(done_lock, [&] { return req->done; });
    stream_barrier.dismiss();
    std::exception_ptr err = std::move(req->error);
    done_lock.unlock();
    if (err) std::rethrow_exception(std::move(err));
    return req->stats;
}

WarmStats Loop::Impl::warm_prefix(std::span<const int32_t> prefix, uint64_t tenant_ns,
                                  CancelToken cancel) {
    if (prefix.empty()) throw std::invalid_argument("engine::Loop::warm_prefix: prefix is empty");
    if (static_cast<int>(prefix.size()) >= runtime_.max_ctx_tokens()) {
        throw std::invalid_argument("engine::Loop::warm_prefix: prefix exceeds max_ctx_tokens");
    }
    auto req = std::make_shared<Request>();
    req->prompt_ids.assign(prefix.begin(), prefix.end());
    req->tenant_ns = tenant_ns;
    req->max_new_tokens = 0;
    req->cancel = cancel;
    req->resolved_seed = resolve_seed(std::nullopt);
    req->is_warm_only = true;
    req->stats.prompt_tokens = static_cast<int>(req->prompt_ids.size());
    req->submitted_at = now();
    {
        std::lock_guard lock(mu_);
        if (stopping_) throw std::runtime_error("engine::Loop: loop stopped");
        if (fatal_device_error_.load(std::memory_order_acquire)) {
            throw DeviceError(0, true, "engine::Loop: fatal device error");
        }
        req->id = next_req_id_++;
        live_reqs_.erase(std::remove_if(live_reqs_.begin(), live_reqs_.end(),
                                        [](const auto& w) { return w.expired(); }),
                         live_reqs_.end());
        live_reqs_.push_back(req);
        waiting_.push_back(req);
        sync_waiting_gauges_locked();
    }
    auto completion_barrier = core::ScopeExit([&]() noexcept {
        CancelToken::request(req->caller_cancel, CancelReason::client_disconnect);
        cv_.notify_all();
        std::unique_lock lk(req->done_mu);
        req->done_cv.wait(lk, [&] { return req->done; });
    });
    cv_.notify_one();
    std::unique_lock done_lock(req->done_mu);
    req->done_cv.wait(done_lock, [&] { return req->done; });
    completion_barrier.dismiss();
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

void Loop::Impl::clear_caches(tier::TierMask mask) {
    auto cmd = std::make_shared<ControlCmd>();
    cmd->kind = ControlCmd::Kind::clear_caches;
    cmd->mask = mask;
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

bool Loop::Impl::set_max_active_slots(int max_slots) noexcept {
    const int cap = kv_pool_.config().max_slots;
    if (max_slots < 1 || max_slots > cap) return false;
    {
        std::lock_guard lock(mu_);
        max_active_slots_.store(max_slots, std::memory_order_release);
        std::lock_guard stats_lock(stats_mu_);
        stats_snapshot_.max_slots = max_slots;
    }
    cv_.notify_one();
    return true;
}

void Loop::Impl::publish_stats_snapshot() noexcept {
    const KvPoolStats ks = kv_pool_.stats();
    const int active_slots = active_request_count_.load(std::memory_order_acquire);
    const int max_slots = max_active_slots_.load(std::memory_order_acquire);
    const int used_ctx = used_ctx_tokens_.load(std::memory_order_relaxed);
    const int parked = parked_request_count_.load(std::memory_order_acquire);
    std::lock_guard lock(stats_mu_);
    stats_snapshot_ = LoopStats{
        active_slots,
        max_slots,
        used_ctx,
        ks.preemptions,
        parked,
        ks,
        cache_state_.live_slots,
        cache_state_.max_slots,
        cache_state_.direct_experts,
        cache_state_.moe_vram_used_bytes,
        active_slots > 0 ? live_prefill_tok_s_ : 0.0,
        active_slots > 0 ? live_decode_tok_s_ : 0.0,
        active_slots > 0 ? live_spec_draft_k_ : 0,
        active_slots > 0 ? live_spec_tokens_per_round_ : 0.0,
        kv_memory_.committed_bytes,
        kv_memory_.reserved_bytes,
        kv_memory_.reservoir_bytes,
    };
}

LoopStats Loop::Impl::stats() const {
    std::lock_guard lock(stats_mu_);
    return stats_snapshot_;
}

std::vector<LayerResidency> Loop::Impl::layer_residency() const {
    std::lock_guard lock(stats_mu_);
    return cache_state_.layer_residency;
}

void Loop::Impl::publish_live_prefill(int64_t now_ns, int tokens, double dur_s) noexcept {
    live_prefill_tok_s_ = prefill_rate_window_.record(now_ns, tokens, dur_s);
    publish_stats_snapshot();
}

void Loop::Impl::publish_live_decode(int64_t now_ns, int tokens, double dur_s) noexcept {
    live_decode_tok_s_ = decode_rate_window_.record(now_ns, tokens, dur_s);
    publish_stats_snapshot();
}

void Loop::Impl::clear_live_prefill() noexcept {
    prefill_rate_window_.clear();
    live_prefill_tok_s_ = 0.0;
}

void Loop::Impl::clear_live_decode() noexcept {
    decode_rate_window_.clear();
    live_decode_tok_s_ = 0.0;
    live_spec_draft_k_ = 0;
    live_spec_tokens_per_round_ = 0.0;
}

void Loop::Impl::refresh_elastic_cache_gauges() noexcept {
    const moe::CacheSummary cache = runtime_.cache_summary();
    const models::KvMemoryStats kv_mem = runtime_.kv_memory_stats();
    {
        std::lock_guard lock(stats_mu_);
        cache_state_ = cache;
        kv_memory_ = kv_mem;
    }
    publish_stats_snapshot();
}

int Loop::Impl::effective_prefill_chunk_tokens() const noexcept {
    const int rt = runtime_.effective_prefill_chunk_tokens();
    return rt > 0 ? std::min(cfg_.prefill_chunk_tokens, rt) : cfg_.prefill_chunk_tokens;
}

Loop::Impl::SlotScope Loop::Impl::make_admit_scope(int32_t slot_id) {
    return SlotScope(*this, slot_id);
}

int Loop::Impl::sync_shrink_kv_pages(int desired_pages, KvShrinkOpts opts) {
    const int floor_pages = std::max(desired_pages, init_mapped_pages_);
    if (opts.park_before_evict && !opts.force_evict_unparked) {
        const auto unparked = kv_pool_.recent_unparked_branches(
            cfg_.min_park_tokens, k_max_sync_park_branches + 1, floor_pages);
        if (!unparked.empty()) {
            if (store_ == nullptr || unparked.size() > k_max_sync_park_branches ||
                !park_cached_branches_above(floor_pages, opts.protected_id)) {
                return kv_pool_.stats().mapped_pages;
            }
        }
    } else if (opts.park_before_evict && store_ != nullptr) {
        (void)park_cached_branches_above(floor_pages, opts.protected_id);
    }
    const int rt_before = kv_pool_.stats().mapped_pages;
    (void)kv_state_.evict_cached_above(floor_pages);
    const int rt_after = kv_state_.kv_shrink(floor_pages, opts.release_to_driver);
    refresh_elastic_cache_gauges();
    if (rt_after < rt_before) os::trim_heap();
    return rt_after;
}

void Loop::Impl::reclaim_kv_for_vision_scratch(std::span<const PromptImage> chunk_imgs) {
    if (chunk_imgs.empty() || device_ == nullptr) return;
    const KvPoolStats ks = kv_pool_.stats();
    if (ks.mapped_pages <= init_mapped_pages_) return;
    const std::size_t vis_need = runtime_.vision_encode_scratch_bytes(chunk_imgs);
    if (vis_need == 0) return;

    const auto headroom = device_->vram_headroom_bytes();
    if (!headroom.has_value() || *headroom >= vis_need) return;
    const std::size_t deficit = vis_need - *headroom;

    int target_pages = init_mapped_pages_;
    if (cfg_.kv_layout.bytes_per_page() > 0) {
        const std::size_t gran =
            std::max(cfg_.kv_layout.granularity_bytes, cfg_.kv_layout.vmm_grow_chunk_bytes);
        auto vram_extent = [&](int pages) noexcept -> std::size_t {
            const auto ext = cfg_.uses_kv_resident ? cfg_.kv_layout.index_plane_extent(pages, gran)
                                                   : cfg_.kv_layout.extent(pages, gran);
            return ext.value_or(0);
        };
        const std::size_t cur_bytes = vram_extent(ks.mapped_pages);
        int lo = init_mapped_pages_;
        int hi = ks.mapped_pages;
        while (lo < hi) {
            const int mid = lo + (hi - lo + 1) / 2;
            if (mem::sat_sub(cur_bytes, vram_extent(mid)) >= deficit) lo = mid;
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
    if (kv_state_.has_idle_warm()) {
        (void)park_idle_warm_to_tier(0, false, &idle_store_id, true);
        release_idle_warm();
    }
    const int after = sync_shrink_kv_pages(target_pages, {.park_before_evict = store_ != nullptr,
                                                          .protected_id = idle_store_id,
                                                          .force_evict_unparked = true,
                                                          .release_to_driver = true});
    if (after < ks.mapped_pages) {
        perf::state().note("kv_shrink_for_vision_scratch",
                           "reclaimed idle elastic KV pages before vision encode");
    }
}

bool Loop::Impl::try_grow_kv_pages(int min_needed_pages, int preferred_target) {
    KvPoolStats ks = kv_pool_.stats();
    const int min_target =
        std::min(ks.reserved_max_pages, std::max(ks.mapped_pages, min_needed_pages));
    const int want = std::min(ks.reserved_max_pages, std::max(min_target, preferred_target));
    auto grow = [&](int target, int min_req) {
        int grown;
        try {
            if (fault::should_fail(fault::Point::vram_oom)) {
                throw mem::Exhausted(mem::Resource{mem::ResourceKind::device, 0},
                                     "fault: vram_oom");
            }
            grown = runtime_.grow_kv_pages(target, min_req);
        } catch (const mem::Exhausted&) {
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

void Loop::Impl::restore_expert_cache(int mapped_pages) {
    kv_state_.restore_expert_cache(mapped_pages);
    refresh_elastic_cache_gauges();
}

void Loop::Impl::maybe_reclaim_idle_vmm(bool force_now) {
    if (!active_.empty() || (!force_now && cfg_.idle_vmm_reclaim_ms <= 0)) {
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
        if (kv_state_.has_idle_warm()) release_idle_warm();
        (void)kv_state_.evict_cached_above(init_mapped_pages_);
        const int target_pages = std::max(init_mapped_pages_, kv_pool_.highest_live_page_id() + 1);
        const int after = sync_shrink_kv_pages(
            target_pages, {.force_evict_unparked = true, .release_to_driver = true});
        if (after >= ks.mapped_pages && runtime_.cache_summary().is_degraded()) {
            idle_reclaim_blocked_ = true;
        }
        has_idle_since_ = false;
        return;
    }
    uint64_t idle_store_id = 0;
    if (kv_state_.has_idle_warm()) {
        const int parked_tokens = park_idle_warm_to_tier(0, false, &idle_store_id, true);
        const int idle_tokens = static_cast<int>(kv_state_.idle_warm().tokens.size());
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
    if (kv_state_.has_idle_warm()) {
        if (idle_store_id == 0 || store_->meta(idle_store_id) == nullptr) {
            idle_reclaim_blocked_ = true;
            has_idle_since_ = false;
            perf::state().note_engine(
                "idle_vmm_reclaim_skipped",
                "warm session evicted from tier before reclaim; preserving L1 VRAM");
            return;
        }
        release_idle_warm();
    }
    (void)sync_shrink_kv_pages(
        init_mapped_pages_,
        {.park_before_evict = true, .protected_id = idle_store_id, .release_to_driver = true});
    has_idle_since_ = false;
}

void Loop::Impl::reset_slot_and_drafter(int32_t slot_id) noexcept {
    if (slot_id < 0) return;
    bump_slot_generation(slot_id);
    kv_state_.fence_park_slot(nn::SlotRef{slot_id, nn::SlotKind::active});
    try {
        runtime_.reset_slot(slot_id);
    } catch (...) {
    }
    if (spec::BatchDrafter* bd = batch_drafter(); bd != nullptr) {
        try {
            bd->reset_slot(slot_id, runtime_.stream());
        } catch (...) {
        }
    }
    if (suffix_ != nullptr) {
        try {
            suffix_->reset_slot(slot_id);
        } catch (...) {
        }
    }
}

void Loop::Impl::sync_slot_pages(int32_t slot_id) {
    const std::vector<int32_t> pages = kv_pool_.slot_pages(slot_id);
    runtime_.set_slot_pages(slot_id, pages);
}

void Loop::Impl::sync_slot_pages_trimmed(int32_t slot_id, int prev_pages) {
    std::vector<int32_t> pages = kv_pool_.slot_pages(slot_id);
    if (prev_pages > static_cast<int>(pages.size())) {
        pages.resize(static_cast<std::size_t>(prev_pages), -1);
    }
    runtime_.set_slot_pages(slot_id, pages);
}

bool Loop::Impl::is_identity_pages(std::span<const int32_t> pages) noexcept {
    for (std::size_t i = 0; i < pages.size(); ++i) {
        if (pages[i] != static_cast<int32_t>(i)) return false;
    }
    return true;
}

void Loop::Impl::seal_and_sync(ActiveReq& ar, bool force_seal_tail) {
    if (!ar.req->cache_parkable || !ar.req->cache_prompt || ar.kv_synced_tokens <= 0) return;
    const int raw_kv = (ar.is_prefilling || ar.req->committed_gen.empty())
                           ? ar.seq_tokens
                           : std::max(0, ar.seq_tokens - 1);
    const int kv_tokens =
        std::clamp(std::min(raw_kv, ar.kv_synced_tokens), 0, static_cast<int>(ar.all_tokens.size()));
    const SealStats sr = kv_pool_.seal_pages(
        ar.slot_id,
        std::span<const int32_t>(ar.all_tokens.data(), static_cast<std::size_t>(kv_tokens)),
        ar.req->image_digests, force_seal_tail);
    if (sr.deduplicated_pages > 0) sync_slot_pages(ar.slot_id);
}

bool Loop::Impl::ensure_sealkv_private_page(ActiveReq& ar, int next_pos_tokens) {
    if (!kv::is_sealed(runtime_.kv_format())) return true;
    const int start_pos = ar.is_prefilling ? ar.prefill_pos : std::max(0, ar.seq_tokens - 1);
    const int next_pos = next_pos_tokens > 0 ? next_pos_tokens : (start_pos + 1);
    if (kv::seal_pack_block_end(next_pos) <= kv::seal_pack_block_begin(start_pos)) return true;
    const int page_tokens = kv_pool_.config().page_tokens;
    const int first_sealed_pos = kv::seal_pack_block_begin(start_pos) * kv::k_seal_block_tokens;
    const int logical_page = first_sealed_pos / page_tokens;
    const std::vector<int32_t> pages = kv_pool_.slot_pages(ar.slot_id);
    if (logical_page < 0 || logical_page >= static_cast<int>(pages.size())) return true;
    CowPlan cow = kv_state_.cow_page(ar.slot_id, logical_page, KvEvictMode::none);
    if (!cow.is_ok) {
        const int need_pages = static_cast<int>(pages.size()) - logical_page;
        const KvEvictMode pol = ensure_kv_capacity(need_pages);
        cow = kv_state_.cow_page(ar.slot_id, logical_page, pol);
        if (!cow.is_ok && pol != KvEvictMode::all) {
            cow = kv_state_.cow_page(ar.slot_id, logical_page, KvEvictMode::all);
        }
    }
    if (!cow.is_ok) return false;
    if (cow.is_copied) {
        if (!cow.copies.empty()) {
            std::vector<int32_t> dst_pids;
            std::vector<int32_t> src_pids;
            dst_pids.reserve(cow.copies.size());
            src_pids.reserve(cow.copies.size());
            for (const CowCopy& cp : cow.copies) {
                src_pids.push_back(cp.old_page_id);
                dst_pids.push_back(cp.new_page_id);
            }
            runtime_.copy_kv_pages(dst_pids, src_pids);
        }
        sync_slot_pages(ar.slot_id);
    }
    return true;
}

nn::SlotSampling Loop::Impl::build_slot_sampling(const ActiveReq& ar,
                                                 bool has_gumbel) const noexcept {
    const Sampling& s = ar.req->sampling;
    nn::SlotSampling out{};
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
    out.logprobs_top_k = nn::wants_logprobs(s) ? s.logprobs_top_k : 0;
    out.has_bitmask = (s.constraint != nullptr && s.constraint->is_active());
    out.has_modifiers = s.has_logit_modifiers();
    out.has_gumbel_coupling = has_gumbel && (s.temperature > 0.0f) && (out.forced_token_id < 0);
    out.want_logprobs = nn::wants_logprobs(s);
    return out;
}

KvEvictMode Loop::Impl::ensure_kv_capacity(int need_pages, uint64_t protected_id) {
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

bool Loop::Impl::ensure_pages_for_step(std::span<const KvStepReserveRequest> reqs,
                                       std::vector<KvStepAllocation>& out_allocs) {
    int need = 0;
    for (const auto& r : reqs) need += std::max(0, r.extra_pages);
    const KvEvictMode pol = ensure_kv_capacity(need);
    if (kv_pool_.try_reserve_step(reqs, out_allocs, pol)) {
        kv_state_.quiesce_reclaim();
        return true;
    }
    if (pol != KvEvictMode::all) {
        if (store_ != nullptr && need > 0 && kv_pool_.needs_eviction_park(need, true)) {
            (void)park_cached_branches_above(0);
        }
        if (kv_pool_.try_reserve_step(reqs, out_allocs, KvEvictMode::all)) {
            kv_state_.quiesce_reclaim();
            return true;
        }
    }
    kv_state_.quiesce_reclaim();
    return false;
}

bool Loop::Impl::check_device_fatal_noexcept() const noexcept {
    if (fault::should_fail(fault::Point::cuda_device_lost) ||
        fault::should_fail(fault::Point::cuda_watchdog_timeout)) {
        return true;
    }
    if (device_ == nullptr) return false;
    try {
        return device_->is_device_fatal();
    } catch (...) {
        return false;
    }
}

void Loop::Impl::sync_waiting_gauges_locked() noexcept {
    waiting_count_.store(static_cast<int>(waiting_.size()), std::memory_order_release);
    int parked = 0;
    for (const auto& req : waiting_) {
        if (req && req->is_resumed) ++parked;
    }
    parked_request_count_.store(parked, std::memory_order_release);
    std::lock_guard stats_lock(stats_mu_);
    stats_snapshot_.parked_requests = parked;
}

void Loop::Impl::handle_worker_exception(std::exception_ptr ep, bool known_fatal) noexcept {
    if (known_fatal || check_device_fatal_noexcept()) {
        fatal_device_error_.store(true, std::memory_order_release);
    }
    try {
        runtime_.recover();
    } catch (...) {
    }
    if (device_ != nullptr) {
        try {
            device_->sync(false);
        } catch (...) {
        }
    }
    has_batch_prev_step_end_ = false;
    discard_pending_batch_draft();
    release_idle_warm();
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
    publish_stats_snapshot();
}

void Loop::Impl::worker_main() noexcept {
    for (;;) {
        bool should_reclaim_now = false;
        std::optional<std::chrono::milliseconds> reclaim_wait;
        try {
            if (cfg_.idle_vmm_reclaim_ms > 0 && !idle_reclaim_blocked_ && active_.empty() &&
                kv_pool_.stats().mapped_pages > init_mapped_pages_) {
                const auto cur = now();
                if (!has_idle_since_) {
                    idle_since_ = cur;
                    has_idle_since_ = true;
                }
                const auto elapsed_ms =
                    std::chrono::duration_cast<std::chrono::milliseconds>(cur - idle_since_)
                        .count();
                if (elapsed_ms >= cfg_.idle_vmm_reclaim_ms) {
                    should_reclaim_now = true;
                } else {
                    reclaim_wait = std::chrono::milliseconds(cfg_.idle_vmm_reclaim_ms - elapsed_ms);
                }
            } else {
                has_idle_since_ = false;
            }
        } catch (...) {
            idle_reclaim_blocked_ = true;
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
                    maybe_reclaim_idle_vmm(true);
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
            if (reclaim_wait.has_value()) cv_.wait_for(lock, *reclaim_wait, wake_pred);
            else cv_.wait(lock, wake_pred);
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
            release_idle_warm();
            publish_stats_snapshot();
            try {
                if (device_ != nullptr) device_->on_worker(WorkerRole::serving, WorkerEvent::stop);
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
        if (caught) handle_worker_exception(std::move(caught), known_fatal);
    }
}

void Loop::Impl::handle_control_cmds() {
    std::shared_ptr<ControlCmd> cmd;
    {
        std::lock_guard lock(mu_);
        if (control_cmds_.empty() || !active_.empty()) return;
        cmd = std::move(control_cmds_.front());
        control_cmds_.pop_front();
    }
    std::exception_ptr cmd_err;
    bool cmd_fatal = false;
    auto run_guarded = [&](auto&& fn) noexcept {
        try {
            fn();
        } catch (const DeviceError& e) {
            if (e.is_fatal() || check_device_fatal_noexcept()) {
                cmd_fatal = true;
                fatal_device_error_.store(true, std::memory_order_release);
            }
            if (!cmd_err) cmd_err = std::make_exception_ptr(e);
        } catch (...) {
            if (check_device_fatal_noexcept()) {
                cmd_fatal = true;
                fatal_device_error_.store(true, std::memory_order_release);
            }
            if (!cmd_err) cmd_err = std::current_exception();
        }
    };
    if (device_ != nullptr) run_guarded([&] { device_->sync(false); });
    if (cmd->kind == ControlCmd::Kind::force_park) {
        if (!cmd_err) run_guarded([&] { cmd->parked_count = run_force_park_on_worker(); });
    } else {
        if (tier::has_tier(cmd->mask, tier::TierMask::l1_vram)) {
            run_guarded([&] {
                discard_pending_batch_draft();
                release_idle_warm();
                reset_all_slot_budgets();
                (void)kv_state_.evict_cached_above(0);
                (void)sync_shrink_kv_pages(
                    init_mapped_pages_, {.force_evict_unparked = true, .release_to_driver = true});
                kv_state_.quiesce_reclaim();
                (void)kv_pool_.take_freed_pages();
                runtime_.reset_state();
                if (drafter_ != nullptr) drafter_->reset(runtime_.stream());
                if (suffix_ != nullptr) suffix_->reset_all();
                refresh_elastic_cache_gauges();
                has_idle_since_ = false;
                idle_reclaim_blocked_ = false;
            });
        }
        const bool clear_l2 = tier::has_tier(cmd->mask, tier::TierMask::l2_ram);
        const bool clear_l3 = tier::has_tier(cmd->mask, tier::TierMask::l3_disk);
        if (clear_l2 || clear_l3) {
            drain_bg_park();
            if (!is_stopping_requested()) {
                if (clear_l2 && store_ != nullptr) {
                    run_guarded([&] { store_->clear(tier::TierMask::l2_ram); });
                }
                if (clear_l3 && store_ != nullptr) {
                    run_guarded([&] { store_->clear(tier::TierMask::l3_disk); });
                }
                run_guarded([&] {
                    kv_pool_.clear_tier_entries();
                    if (!(clear_l2 && clear_l3)) reload_tier_index();
                    os::trim_heap();
                });
            }
        }
    }
    publish_stats_snapshot();
    std::exception_ptr fatal_drain_err = cmd_fatal ? clone_exception(cmd_err) : nullptr;
    {
        std::lock_guard clk(cmd->mu);
        cmd->error = std::move(cmd_err);
        cmd->done = true;
    }
    cmd->cv.notify_all();
    if (fatal_drain_err) handle_worker_exception(std::move(fatal_drain_err), true);
}

void Loop::Impl::compact_cancelled_waiting() {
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

void Loop::Impl::force_release_orphan_slots_and_evict_l1() noexcept {
    discard_pending_batch_draft();
    release_idle_warm();
    if (active_.empty()) {
        const int max_slots = kv_pool_.config().max_slots;
        for (int32_t s = 0; s < max_slots; ++s) {
            if (kv_pool_.is_slot_active(s)) {
                release_slot_budget(s);
                try {
                    kv_state_.release_slot(s);
                } catch (...) {
                }
                reset_slot_and_drafter(s);
            }
        }
    }
    try {
        (void)kv_state_.evict_cached_above(0);
    } catch (...) {
    }
}

Loop::Impl::AdmitHeadroom Loop::Impl::compute_admit_headroom(const Request& req) const noexcept {
    const int remaining_gen_tokens =
        std::max(0, req.max_new_tokens - static_cast<int>(req.committed_gen.size()));
    const int spec_tokens =
        (remaining_gen_tokens > 1 && has_spec_source() && cfg_.use_multi_slot_spec)
            ? std::min(max_spec_draft_tokens(), remaining_gen_tokens - 1)
            : 0;
    const int seal_tail_tokens =
        (kv::is_sealed(runtime_.kv_format()) && batch_spec_.checkpoint_slots > 0 &&
         req.cache_prompt && req.cache_parkable)
            ? kv::k_seal_eff_tail_tokens
            : 0;
    return AdmitHeadroom{remaining_gen_tokens, spec_tokens, seal_tail_tokens};
}

void Loop::Impl::try_admit_waiting() {
    for (;;) {
        compact_cancelled_waiting();
        std::shared_ptr<Request> cand;
        {
            std::lock_guard lock(mu_);
            if (waiting_.empty() || stopping_ || !control_cmds_.empty()) return;
            cand = waiting_.front();
        }
        if (is_request_cancelled(*cand)) continue;
        auto pop_and_fail = [&](std::exception_ptr ep, bool known_fatal) {
            if (known_fatal || check_device_fatal_noexcept()) {
                fatal_device_error_.store(true, std::memory_order_release);
            }
            if (device_) {
                try {
                    device_->sync(false);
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
        if (fatal_device_error_.load(std::memory_order_acquire)) {
            pop_and_fail(
                std::make_exception_ptr(DeviceError(0, true, "engine::Loop: fatal device error")),
                true);
            continue;
        }
        auto try_admit_front = [&](bool& out_admitted) -> bool {
            std::exception_ptr admit_err;
            bool admit_fatal = false;
            try {
                out_admitted = admit_session(cand);
                return true;
            } catch (const DeviceError& e) {
                admit_fatal = e.is_fatal();
                admit_err = std::make_exception_ptr(e);
            } catch (...) {
                admit_err = std::current_exception();
            }
            pop_and_fail(std::move(admit_err), admit_fatal);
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
                pop_and_fail(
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

bool Loop::Impl::admit_session(std::shared_ptr<Request> req) {
    if (static_cast<int>(active_.size()) >= max_active_slots_.load(std::memory_order_acquire)) {
        return false;
    }
    idle_reclaim_blocked_ = false;
    drain_store_evictions();
    std::vector<int32_t> full_tokens = req->prompt_ids;
    if (!req->committed_gen.empty()) {
        full_tokens.insert(full_tokens.end(), req->committed_gen.begin(), req->committed_gen.end());
    }

    const int page_tokens = kv_pool_.config().page_tokens;
    const uint64_t eff_tenant = tier::effective_tenant_ns(cfg_.cache_isolation, req->tenant_ns);
    const AdmitHeadroom headroom = compute_admit_headroom(*req);

    auto commit_admitted_slot = [&](int32_t slot_id, SlotScope& slot_scope, int start_pos,
                                    ReuseMode reuse, tier::Location reuse_location,
                                    int saved_split, bool drafter_synced) {
        bump_slot_generation(slot_id);
        sync_slot_pages(slot_id);
        bind_slot_budget(slot_id, req->id);
        slot_scope.spec_bound = true;
        if (spec::BatchDrafter* bd = batch_drafter(); bd != nullptr) {
            if (drafter_synced) {
                bd->retain_slot_prefix(slot_id, start_pos, runtime_.stream());
            } else {
                bd->reset_slot(slot_id, runtime_.stream());
            }
        }
        if (suffix_ != nullptr) {
            if (drafter_synced) {
                suffix_->retain_slot_prefix(slot_id, start_pos);
            } else {
                suffix_->reset_slot(slot_id);
            }
        }
        const std::vector<int32_t> pen_hist =
            resume_penalties(req->prompt_ids, req->committed_gen, req->sampling.repeat_last_n);
        runtime_.set_slot_modifiers(slot_id, req->sampling, pen_hist);

        auto ar = std::make_unique<ActiveReq>();
        ar->req = req;
        ar->slot_id = slot_id;
        ar->all_tokens = std::move(full_tokens);
        ar->target_prefill_tokens = static_cast<int>(ar->all_tokens.size());
        ar->prefill_pos = start_pos;
        ar->seq_tokens = start_pos;
        ar->kv_synced_tokens = start_pos;
        ar->highest_saved_split = saved_split;
        ar->neural_synced_pos = drafter_synced ? start_pos : -1;
        ar->suffix_synced_pos = drafter_synced ? start_pos : -1;
        ar->is_prefilling = true;

        if (suffix_ != nullptr && !drafter_synced && start_pos > 0) {
            suffix_->observe_slot(
                slot_id, 0,
                std::span<const int32_t>(ar->all_tokens.data(), static_cast<std::size_t>(start_pos)));
            ar->suffix_synced_pos = start_pos;
        }
        active_.reserve(active_.size() + 1);
        if (!req->billing_frozen) {
            req->stats.reused_tokens =
                std::clamp(start_pos, 0, std::max(0, req->stats.prompt_tokens));
            req->stats.reuse = reuse;
            req->stats.reuse_location = reuse_location;
            req->billing_frozen = true;
        }
        active_.push_back(std::move(ar));
        slot_scope.commit();
        active_request_count_.store(static_cast<int>(active_.size()), std::memory_order_release);
        publish_stats_snapshot();
    };

    if (kv_state_.has_idle_warm()) {
        if (!req->cache_prompt || !req->cache_parkable || !active_.empty() ||
            cfg_.cache_isolation == tier::CacheIsolation::off) {
            if (store_ != nullptr && cfg_.cache_isolation != tier::CacheIsolation::off &&
                active_.empty()) {
                (void)park_idle_warm_to_tier();
            }
            release_idle_warm();
        } else {
            const WarmSlot& warm_ref = kv_state_.idle_warm();
            const std::size_t cached_tokens = warm_ref.tokens.size();
            const bool matches =
                (eff_tenant == warm_ref.tenant_ns) && (full_tokens.size() > cached_tokens) &&
                std::equal(warm_ref.tokens.begin(), warm_ref.tokens.end(), full_tokens.begin()) &&
                prefix_images_match(static_cast<int>(cached_tokens), warm_ref.image_digests,
                                    req->image_digests);
            if (!matches) {
                if (store_ != nullptr) {
                    uint64_t protected_id = 0;
                    if (const auto hit = store_->find_prefix(
                            full_tokens, kv_pool_.config().min_prefix_align_tokens, eff_tenant,
                            req->image_digests)) {
                        protected_id = hit->id;
                    }
                    (void)park_idle_warm_to_tier(protected_id, true);
                }
                release_idle_warm();
            } else {
                const int slot0_pages = static_cast<int>(kv_pool_.slot_pages(0).size());
                const int min_gen = (headroom.remaining_gen_tokens > 1) ? 1 : 0;
                const int pref_gen =
                    (headroom.remaining_gen_tokens > 0)
                        ? std::min(256, std::max(page_tokens, headroom.remaining_gen_tokens))
                        : 0;
                const int min_total_pages = checked::narrow<int>(
                    checked::ceil_div(checked::add(full_tokens.size(), min_gen), page_tokens));
                const int pref_total_pages = checked::narrow<int>(checked::ceil_div(
                    checked::add(full_tokens.size(),
                                 pref_gen + headroom.spec_tokens + headroom.seal_tail_tokens),
                    page_tokens));
                const int min_delta = std::max(0, min_total_pages - slot0_pages);
                const int pref_delta = std::max(0, pref_total_pages - slot0_pages);
                KvPoolStats ks = kv_pool_.stats();
                const int avail = ks.free_pages + ks.evictable_unpinned_pages();
                bool warm_ready = true;
                if (avail < pref_delta) {
                    const int max_avail = avail + (ks.reserved_max_pages - ks.mapped_pages);
                    if (max_avail < min_delta) {
                        if (store_ != nullptr) (void)park_idle_warm_to_tier(0, true);
                        release_idle_warm();
                        if (max_avail + ks.active_pinned_checkpoint_pages >= min_delta) {
                            warm_ready = false;
                        } else {
                            throw std::runtime_error(
                                "engine::Loop::admit_session: prompt exceeds KV pool capacity");
                        }
                    } else {
                        const int min_map = ks.mapped_pages + std::max(0, min_delta - avail);
                        const int pref_map = std::min(
                            ks.reserved_max_pages,
                            ks.mapped_pages + std::max(0, pref_delta - avail));
                        (void)try_grow_kv_pages(
                            min_map,
                            std::max(pref_map, preferred_pages(ks, kv_pool_.config().grow_step_pages)));
                        ks = kv_pool_.stats();
                        const int post_avail = ks.free_pages + ks.evictable_unpinned_pages();
                        if (post_avail < min_delta) {
                            if (store_ != nullptr) (void)park_idle_warm_to_tier(0, true);
                            release_idle_warm();
                            if (post_avail + ks.active_pinned_checkpoint_pages >= min_delta) {
                                warm_ready = false;
                            } else {
                                throw std::runtime_error(
                                    "engine::Loop::admit_session: prompt exceeds KV pool capacity "
                                    "after growth refusal");
                            }
                        }
                    }
                }
                if (warm_ready) {
                    const WarmSlot warm = kv_state_.take_idle_warm();
                    auto slot_scope = make_admit_scope(0);
                    if (grammar_worker_ != nullptr) grammar_worker_->cancel_slot(0);
                    kv_pool_.rebind_slot_request(0, req->id);
                    const int mapped = kv_pool_.stats().mapped_pages;
                    if (!is_request_cancelled(*req) && pref_total_pages <= mapped) {
                        restore_expert_cache(mapped);
                    }
                    commit_admitted_slot(0, slot_scope, static_cast<int>(cached_tokens),
                                         ReuseMode::extend, tier::Location::host_ram,
                                         warm.saved_split, warm.drafter_synced);
                    return true;
                }
            }
        }
    }

    const bool allow_cache =
        req->cache_parkable && req->cache_prompt &&
        cfg_.cache_isolation != tier::CacheIsolation::off;
    PrefixMatch match =
        allow_cache ? kv_pool_.match_prefix(full_tokens, req->image_digests, req->tenant_ns)
                    : PrefixMatch{};
    const auto is_tier_match = [&] {
        return match.page_ids.empty() && match.checkpoint_tail_pages.empty() &&
               match.tier_store_id != 0;
    };
    const bool allow_restore = allow_cache && store_ != nullptr && device_ != nullptr &&
                               device_->supports_transfer(PageTransfer::Kind::restore) &&
                               !req->has_restore_miss;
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
        if (hit && bg_park_is_active()) {
            drain_bg_park();
            if (is_stopping_requested()) return false;
            match = kv_pool_.match_prefix(full_tokens, req->image_digests, req->tenant_ns);
            const int post_drain_min =
                std::max(kv_pool_.config().min_prefix_align_tokens,
                         is_tier_match() ? 1 : match.reused_tokens + 1);
            hit = store_->find_prefix(full_tokens, post_drain_min, eff_tenant, req->image_digests);
            if (hit && (hit->matched_tokens >= static_cast<int>(full_tokens.size()) ||
                        hit->matched_tokens % page_tokens != 0)) {
                hit.reset();
            }
            if (!hit && is_tier_match()) {
                hit = tier::PrefixMatch{match.tier_store_id, match.reused_tokens};
            }
        }
        if (hit) {
            source = store_->meta(hit->id);
            if (!source || source->id != hit->id || source->entry.tenant_ns != eff_tenant ||
                !hit->id || hit->matched_tokens <= 0 ||
                source->entry.tokens.size() >= full_tokens.size() ||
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
                                                 req->tenant_ns, source->id,
                                                 tier_level_of(source->resident));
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
    const int decode_headroom_tokens =
        (headroom.remaining_gen_tokens > 0) ? (resumed_with_active ? 512 : 256) : 0;
    const int admit_headroom_tokens =
        decode_headroom_tokens + headroom.spec_tokens + headroom.seal_tail_tokens;

    const int mapped_on_entry = kv_pool_.stats().mapped_pages;
    bool tried_restore = false;
    if (active_.empty() && mapped_on_entry > init_mapped_pages_ &&
        runtime_.cache_summary().is_degraded()) {
        int max_match_page = 0;
        if (!source) {
            for (int32_t pid : match.page_ids) max_match_page = std::max(max_match_page, pid + 1);
            for (int32_t pid : match.checkpoint_tail_pages) {
                max_match_page = std::max(max_match_page, pid + 1);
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
            (void)sync_shrink_kv_pages(desired, {.park_before_evict = store_ != nullptr,
                                                 .protected_id = source ? source->id : 0,
                                                 .force_evict_unparked = true,
                                                 .release_to_driver = true});
            tried_restore = true;
            const KvPoolStats post_shrink = kv_pool_.stats();
            if (l1_reused == 0 && post_shrink.mapped_pages <= desired &&
                post_shrink.free_pages < req_need_pages) {
                if (store_ != nullptr) (void)park_cached_branches_above(0, source ? source->id : 0);
                (void)kv_state_.evict_cached_above(0);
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
            const int rem_gen = std::max(
                0, entry->req->max_new_tokens - static_cast<int>(entry->req->committed_gen.size()));
            if (entry->is_prefilling) {
                const int target_pages =
                    math::ceil_div(entry->target_prefill_tokens + (rem_gen > 0 ? 1 : 0), page_tokens);
                pending_sum += std::max(0, target_pages - current_pages);
                if (seal_tail_pages > 0 && entry->req->cache_prompt &&
                    entry->req->cache_parkable) {
                    pending_sum += seal_tail_pages;
                }
            } else if (rem_gen > 0) {
                const int entry_spec =
                    (has_spec_source() && cfg_.use_multi_slot_spec)
                        ? std::min(max_spec_draft_tokens(), std::max(0, rem_gen - 1))
                        : 0;
                const int step_growth =
                    std::min(rem_gen, std::max(page_tokens, 1 + entry_spec));
                pending_sum += std::max(
                    0, math::ceil_div(entry->seq_tokens + step_growth, page_tokens) - current_pages);
                if (is_sealed_kv && entry->seq_tokens >= kv::k_seal_distance_tokens) {
                    const int logical_page =
                        (entry->seq_tokens - kv::k_seal_distance_tokens) / page_tokens;
                    const std::vector<int32_t> slot_pids = kv_pool_.slot_pages(entry->slot_id);
                    if (logical_page >= 0 && logical_page < static_cast<int>(slot_pids.size()) &&
                        kv_pool_.page_refcount(slot_pids[static_cast<std::size_t>(logical_page)]) >
                            1) {
                        pending_sum += static_cast<int>(slot_pids.size()) - logical_page;
                    }
                }
            }
        }
        active_pending_pages =
            static_cast<int>(std::min<int64_t>(pending_sum, std::numeric_limits<int>::max()));
    }

    KvPoolStats ks = kv_pool_.stats();
    auto min_admit_headroom = [&]() noexcept -> int {
        if (ks.active_slots == 0) return headroom.remaining_gen_tokens > 1 ? 1 : 0;
        if (headroom.remaining_gen_tokens <= 0) return headroom.seal_tail_tokens;
        const int pool_eighth = std::max(page_tokens, (ks.reserved_max_pages / 8) * page_tokens);
        return std::max(page_tokens, std::min(decode_headroom_tokens, pool_eighth)) +
               headroom.spec_tokens + headroom.seal_tail_tokens;
    };
    auto fits = [&](int pages, int lookahead) {
        auto after = ks;
        after.free_pages += pages - after.mapped_pages;
        after.mapped_pages = pages;
        return can_admit(after, page_tokens, admit_need_tokens, lookahead, max_kv_ratio,
                         active_pending_pages, newly_pinned_match_pages);
    };
    auto make_capacity_error = [&](const char* suffix) {
        return std::runtime_error(
            std::string("engine::Loop::admit_session: prompt exceeds KV pool capacity") + suffix +
            " (prompt_tokens=" + std::to_string(full_tokens.size()) +
            " need_tokens=" + std::to_string(admit_need_tokens) +
            " mapped_pages=" + std::to_string(ks.mapped_pages) +
            " reserved_pages=" + std::to_string(ks.reserved_max_pages) +
            " free_pages=" + std::to_string(ks.free_pages) +
            " active_pages=" + std::to_string(ks.active_pages) + ")");
    };
    if (!fits(ks.mapped_pages, admit_headroom_tokens)) {
        const int min_headroom = min_admit_headroom();
        if (!fits(ks.reserved_max_pages, min_headroom) && ks.active_slots == 0 &&
            (source || l1_reused > 0)) {
            drop_reuse_match();
        }
        if (!fits(ks.reserved_max_pages, min_headroom)) {
            if (ks.active_slots) return false;
            throw make_capacity_error("");
        }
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
        discard_pending_batch_draft();
        if (lo_min > ks.mapped_pages || grow_pref > ks.mapped_pages) {
            try {
                (void)try_grow_kv_pages(lo_min, grow_pref);
            } catch (const mem::Exhausted&) {
                grow_err = std::current_exception();
            }
        }
        ks = kv_pool_.stats();
        if (!fits(ks.mapped_pages, min_headroom) && !source && !match.page_ids.empty() &&
            ks.cached_unpinned_pages > 0) {
            (void)kv_state_.evict_unpinned_excluding(match.page_ids);
            ks = kv_pool_.stats();
            if (!fits(ks.mapped_pages, min_headroom) && ks.cached_unpinned_pages > 0) {
                if (store_ != nullptr) (void)park_cached_branches_above(0, 0);
                (void)kv_state_.evict_cached_above(0);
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
            } catch (const mem::Exhausted&) {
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

    std::array<bool, nn::k_max_active_slots> occupied{};
    const int max_slots = kv_pool_.config().max_slots;
    for (int i = 0; i < max_slots; ++i) {
        occupied[static_cast<std::size_t>(i)] = kv_pool_.is_slot_active(i);
    }
    const int32_t pref_slot = pick_slot(
        max_slots, std::span<const bool>(occupied.data(), static_cast<std::size_t>(max_slots)));
    if (pref_slot < 0) return false;

    PrefixMatch admit_match = source ? PrefixMatch{} : match;
    const int admit_extra_need =
        static_cast<int>(admit_match.checkpoint_tail_pages.size()) + initial_extra_pages;
    const KvEvictMode admit_pol = ensure_kv_capacity(admit_extra_need, source ? source->id : 0);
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
            slot_id = kv_pool_.admit_slot(req->id, PrefixMatch{}, 1, req->tenant_ns, pref_slot,
                                          KvEvictMode::all);
        }
        if (slot_id < 0) {
            throw std::runtime_error("engine::Loop::admit_session: prompt exceeds KV pool capacity");
        }
    }
    kv_state_.quiesce_reclaim();

    SlotScope slot_scope = make_admit_scope(slot_id);
    invalidate_pending_batch_draft_slot(slot_id);

    int start_pos = l1_reused;
    tier::Location reuse_location = tier::Location::host_ram;
    if (source) {
        const nn::SlotRef slot{slot_id, nn::SlotKind::active};
        const bool has_slot_state = (batch_spec_.branch_mode == nn::BranchMode::checkpointed);
        const std::optional<nn::SlotRef> restore_slot =
            has_slot_state ? std::optional<nn::SlotRef>(slot) : std::nullopt;
        const auto target = kv_pool_.capture_restore(slot_id);
        slot_scope.admit.restore_order = target.admit_order;
        kv_state_.fence_park_slot(slot);
        bool restored = false;
        bool restore_threw = false;
        bool metadata_corrupt = false;
        if (!is_request_cancelled(*req) && is_current_source(*store_, *source)) {
            try {
                PageTransfer xfer{
                    .kind = PageTransfer::Kind::restore,
                    .page_ids = target.page_ids,
                    .state_slot = restore_slot,
                    .id = source->id,
                    .cancel = effective_cancel_token(*req),
                };
                restored = device_->transfer_pages(xfer);
            } catch (const mem::Exhausted& e) {
                note_reuse_miss(ReuseMissReason::restore_host_pin_oom, e.what());
            } catch (const os::IoError& e) {
                restore_threw = true;
                note_reuse_miss(ReuseMissReason::tier_eio_quarantined, e.what());
            }
        }
        drain_store_evictions();
        bool current = is_current_source(*store_, *source);
        if (!kv_pool_.owns_restore(target)) {
            throw std::logic_error("KV restore destination changed during transfer");
        }
        if (restored && current && !is_request_cancelled(*req)) {
            const bool meta_ok =
                has_slot_state ? runtime_.restore_slot_state(slot, source->entry.runtime_metadata)
                               : source->entry.runtime_metadata.empty();
            if (!meta_ok) {
                restored = false;
                metadata_corrupt = true;
                note_reuse_miss(ReuseMissReason::tier_metadata_mismatch);
            } else {
                current = is_current_source(*store_, *source);
                if (!kv_pool_.owns_restore(target)) {
                    throw std::logic_error("KV restore destination changed during metadata unpack");
                }
            }
        }
        if (is_request_cancelled(*req)) {
            slot_scope.discard();
            {
                std::lock_guard dlk(req->done_mu);
                req->stats.finish = FinishReason::cancelled;
                req->done = true;
            }
            req->done_cv.notify_all();
            ++tick_progress_events_;
            return true;
        }
        slot_scope.admit.restore_order = 0;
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
                                                     promoted->id, TierLevel::l2_ram);
                }
            }
        } else {
            req->has_restore_miss = true;
            if (metadata_corrupt) {
                kv_pool_.detach_tier_entry(source->id);
                store_->remove(source->id);
                drain_store_evictions();
            } else if (!current || restore_threw) {
                kv_pool_.detach_tier_entry(source->id);
            }
            kv_state_.trim_tail_pages(slot_id, 1);
            start_pos = 0;
            reuse = ReuseMode::none;
            runtime_.reset_slot(slot_id);
        }
    } else if (match.checkpoint_slot >= 0) {
        kv_state_.fence_park_slot(nn::SlotRef{slot_id, nn::SlotKind::active});
        runtime_.copy_slot(nn::SlotRef{slot_id, nn::SlotKind::active},
                           nn::SlotRef{match.checkpoint_slot, nn::SlotKind::checkpoint});
        if (!match.checkpoint_tail_pages.empty()) {
            const std::vector<int32_t> slot_pids = kv_pool_.slot_pages(slot_id);
            runtime_.copy_kv_pages(
                std::span<const int32_t>(slot_pids.data() + match.page_ids.size(),
                                         match.checkpoint_tail_pages.size()),
                match.checkpoint_tail_pages);
        }
    } else if (start_pos == 0) {
        kv_state_.fence_park_slot(nn::SlotRef{slot_id, nn::SlotKind::active});
        runtime_.reset_slot(slot_id);
    }

    if (!tried_restore && !is_request_cancelled(*req)) restore_expert_cache(mapped_on_entry);
    commit_admitted_slot(slot_id, slot_scope, start_pos, reuse, reuse_location, 0, false);
    return true;
}

Loop::Impl::SplitPlan Loop::Impl::plan_prefill_split(const ActiveReq& active_req,
                                                     int max_chunk_tokens) const noexcept {
    const int remaining_tokens =
        std::max(0, active_req.target_prefill_tokens - active_req.prefill_pos);
    int chunk = std::max(0, max_chunk_tokens);
    int split_to_save = 0;
    bool split_is_intermediate = false;
    int next_split_idx = active_req.next_checkpoint_split_idx;
    const int page_tokens = kv_pool_.config().page_tokens;
    const vision::GridSpec vision_grid = runtime_.vision_grid();
    const bool allow_sliced_vision = runtime_.supports_sliced_vision();
    const auto snap_split = [&](int pos, int align_tokens) noexcept -> int {
        return snap_split_before_images(pos, align_tokens, active_req.req->images, vision_grid,
                                        allow_sliced_vision);
    };
    constexpr int k_min_implicit_checkpoint_tokens = 64;
    constexpr int k_min_prompt_end_pin_tokens = 1024;
    constexpr int k_mid_prefill_min_stride = 4096;
    constexpr int k_hybrid_stride_pivot = 16384;
    constexpr int k_hybrid_high_stride = 16384;
    constexpr int k_hybrid_high_scale_threshold = 131072;
    const int min_ckpt_tokens = (active_req.req->max_new_tokens == 0)
                                    ? page_tokens
                                    : std::max(page_tokens, k_min_implicit_checkpoint_tokens);
    const int full_aligned = (active_req.target_prefill_tokens / page_tokens) * page_tokens;
    const int replay_aligned =
        (std::max(0, active_req.target_prefill_tokens - 1) / page_tokens) * page_tokens;
    const int aligned_end =
        (active_req.req->max_new_tokens > 0 && replay_aligned >= min_ckpt_tokens) ? replay_aligned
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
            batch_spec_.branch_mode == nn::BranchMode::checkpointed &&
            batch_spec_.checkpoint_slots >= 2) {
            const SpillStats spill = runtime_.spill_stats();
            const int align = std::max(page_tokens, kv_pool_.config().min_prefix_align_tokens);
            int low_stride = math::align_up(k_mid_prefill_min_stride, align);
            if (aligned_end >= low_stride * 2) {
                const int pivot = math::align_up(k_hybrid_stride_pivot, low_stride);
                int high_stride = math::align_up(k_hybrid_high_stride, align);
                if (batch_spec_.checkpoint_slots <= 2) {
                    while (low_stride < (1 << 20) &&
                           static_cast<int64_t>(low_stride) * 2 < aligned_end) {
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
                            ? moe::compute_spilled_prefill_split_tokens(spill.off_gpu_expert_bytes,
                                                                        spill.measured_pcie_gbps)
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
                const bool near_saved =
                    active_req.highest_saved_split > 0 &&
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
            batch_spec_.branch_mode == nn::BranchMode::checkpointed &&
            batch_spec_.checkpoint_slots > 0) {
            const int snapped_end = snap_split(aligned_end, page_tokens);
            const bool not_near_saved =
                active_req.highest_saved_split == 0 ||
                (snapped_end - active_req.highest_saved_split) > page_tokens;
            if (snapped_end >= min_ckpt_tokens && snapped_end > active_req.prefill_pos &&
                not_near_saved) {
                const int end_next = active_req.prefill_pos + std::min(chunk, remaining_tokens);
                if (snapped_end <= end_next) {
                    if (snapped_end < end_next) chunk = snapped_end - active_req.prefill_pos;
                    split_to_save = snapped_end;
                    split_is_prompt_end = (active_req.req->max_new_tokens > 0 &&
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

void Loop::Impl::finish_prefill_slot(ActiveReq& active_req, const SplitPlan& split,
                                     const models::PrefillOut& result, bool allow_solo_spec) {
    auto find_active_idx = [&]() -> std::size_t {
        for (std::size_t i = 0; i < active_.size(); ++i) {
            if (active_[i].get() == &active_req) return i;
        }
        return active_.size();
    };
    if (result.processed_tokens > 0) ++tick_progress_events_;
    if (result.cancelled || is_request_cancelled(*active_req.req)) {
        if (const std::size_t idx = find_active_idx(); idx < active_.size()) {
            finish_active(idx, FinishReason::cancelled, false);
        }
        return;
    }

    if (split.chunk > 0) {
        if (suffix_ != nullptr && active_req.slot_id < suffix_->max_suffix_slots()) {
            suffix_->observe_slot(
                active_req.slot_id, active_req.prefill_pos,
                std::span<const int32_t>(active_req.all_tokens.data() + active_req.prefill_pos,
                                         static_cast<std::size_t>(split.chunk)));
            active_req.suffix_synced_pos = split.next_pos;
        }
        if (spec::BatchDrafter* bd = batch_drafter();
            bd != nullptr && active_req.slot_id < bd->slot_caps().max_neural_slots) {
            active_req.neural_synced_pos = split.next_pos;
        }
    }

    active_req.prefill_pos = split.next_pos;
    active_req.seq_tokens = split.next_pos;
    active_req.kv_synced_tokens = split.next_pos;
    used_ctx_tokens_.store(split.next_pos, std::memory_order_relaxed);
    seal_and_sync(active_req);
    if (active_req.req->stream != nullptr) {
        const int total_to_prefill =
            std::max(0, active_req.target_prefill_tokens - active_req.req->stats.reused_tokens);
        const int done_prefill =
            std::clamp(split.next_pos - active_req.req->stats.reused_tokens, 0, total_to_prefill);
        active_req.req->stream->on_prefill_progress(done_prefill, total_to_prefill);
    }

    if (active_req.req->cache_prompt && active_req.req->cache_parkable && split.split_to_save > 0 &&
        batch_spec_.checkpoint_slots > 0) {
        KvEvictMode ckpt_pol = KvEvictMode::unpinned;
        if (kv::is_sealed(runtime_.kv_format())) {
            const int page_tokens = kv_pool_.config().page_tokens;
            const int total_pages = split.split_to_save / page_tokens;
            const int sealed_pages =
                std::max(0, split.split_to_save - kv::k_seal_eff_tail_tokens) / page_tokens;
            ckpt_pol = ensure_kv_capacity(std::max(0, total_pages - sealed_pages));
        }
        const std::span<const int32_t> split_prefix(
            active_req.all_tokens.data(), static_cast<std::size_t>(split.split_to_save));
        const auto ck = kv_pool_.attach_checkpoint(
            active_req.slot_id, split_prefix, active_req.req->image_digests,
            split.split_is_intermediate, split.split_is_prompt_end, ckpt_pol, true);
        auto ckpt_scope = kv_state_.kv_checkpoint(ck.is_newly_attached ? ck.checkpoint_slot : -1);
        const uint64_t eff_tenant =
            tier::effective_tenant_ns(cfg_.cache_isolation, active_req.req->tenant_ns);
        const auto maybe_park_evicted = [&](const KvEvictedCheckpoint& ev) {
            const bool superseded =
                ev.tenant_ns == eff_tenant && ev.tokens.size() <= split_prefix.size() &&
                std::equal(ev.tokens.begin(), ev.tokens.end(), split_prefix.begin()) &&
                ev.image_digests.size() <= active_req.req->image_digests.size() &&
                std::equal(ev.image_digests.begin(), ev.image_digests.end(),
                           active_req.req->image_digests.begin());
            if (!(ev.is_intermediate && superseded)) park_evicted_checkpoint(ev);
        };
        for (const KvEvictedCheckpoint& extra_ev : ck.extra_evicted) maybe_park_evicted(extra_ev);
        if (ck.is_newly_attached) {
            if (ck.evicted.has_value()) maybe_park_evicted(*ck.evicted);
            if (!ck.tail_dst_pages.empty() || !ck.extra_evicted.empty()) {
                kv_state_.fence_park_reads();
            } else {
                kv_state_.fence_park_slot(nn::SlotRef{ck.checkpoint_slot, nn::SlotKind::checkpoint});
            }
            runtime_.copy_slot(nn::SlotRef{ck.checkpoint_slot, nn::SlotKind::checkpoint},
                               nn::SlotRef{active_req.slot_id, nn::SlotKind::active});
            if (!ck.tail_dst_pages.empty()) {
                runtime_.copy_kv_pages(ck.tail_dst_pages, ck.tail_src_pages);
            }
            ckpt_scope.commit();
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
        if (active_req.req->stream != nullptr) {
            active_req.req->stream->on_prefill(active_req.req->stats.reused_tokens, created);
        }
    }

    int remaining_gen =
        active_req.req->max_new_tokens - static_cast<int>(active_req.req->committed_gen.size());
    if (!active_req.req->forced_owned.empty()) {
        remaining_gen = std::min(
            remaining_gen,
            static_cast<int>(active_req.req->forced_owned.size()) -
                static_cast<int>(active_req.req->committed_gen.size()));
    }
    const int remaining_ctx = runtime_.max_ctx_tokens() - active_req.seq_tokens;
    if (remaining_gen > remaining_ctx) {
        active_req.hit_ctx_cap = true;
        remaining_gen = std::max(0, remaining_ctx);
    }
    if (remaining_gen <= 0) {
        if (const std::size_t idx = find_active_idx(); idx < active_.size()) {
            finish_active(idx, active_req.hit_ctx_cap ? FinishReason::ctx_limit : FinishReason::length,
                          true);
        }
        return;
    }

    const bool solo_verify_ready =
        cfg_.allow_solo_spec && batch_spec_.max_spec_verify_rows != 1 &&
        (runtime_.family_caps().batch.max_spec_verify_rows == 0 ||
         mem::floor_verify_bucket_rows(batch_spec_.max_spec_verify_rows) > 1);
    if (allow_solo_spec && solo_verify_ready && active_.size() == 1 && active_req.slot_id == 0 &&
        has_spec_source() && !active_req.req->sampling.logprobs &&
        !runtime_.kv_resident_active() &&
        (drafter_ == nullptr ||
         runtime_.supports_solo_fastpath(*drafter_, active_req.req->sampling)) &&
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

    const nn::SlotSample sample = runtime_.sample_logits(models::SampleRequest{
        .slot_id = active_req.slot_id,
        .sampling = build_slot_sampling(active_req, false),
        .bitmask_host = bm_ptr,
        .bitmask_stride_words = bm_ptr ? stride : 0,
    });
    if (sample.error == nn::SlotError::invalid_logits) {
        if (const std::size_t idx = find_active_idx(); idx < active_.size()) {
            fail_active(idx, std::make_exception_ptr(
                                 std::runtime_error("invalid_logits during prefill sample")));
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
    if (keep_going && has_spec_source() && active_req.seq_tokens > pre_sample_seq) {
        if (active_req.neural_synced_pos == pre_sample_seq) {
            active_req.neural_synced_pos = active_req.seq_tokens;
        }
        if (suffix_ != nullptr && active_req.slot_id < suffix_->max_suffix_slots()) {
            suffix_->observe_slot(active_req.slot_id, pre_sample_seq, tok_arr);
            active_req.suffix_synced_pos = active_req.seq_tokens;
        }
    }
    if (!keep_going) {
        if (const std::size_t idx = find_active_idx(); idx < active_.size()) {
            finish_active(idx, reason, reason != FinishReason::cancelled);
        }
    }
}

void Loop::Impl::step_prefill_sessions(std::size_t leader_idx, int decode_count,
                                       bool allow_packed) {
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

    struct PrefillItem {
        ActiveReq* ar = nullptr;
        SplitPlan split{};
        int extra_pages = 0;
        std::vector<int32_t> pages;
        std::vector<PromptImage> chunk_imgs;
    };

    const int page_tokens = kv_pool_.config().page_tokens;
    const vision::GridSpec vision_grid = runtime_.vision_grid();
    const bool allow_sliced_vision = runtime_.supports_sliced_vision();
    const int chunk_cap = effective_prefill_chunk_tokens();
    std::vector<PrefillItem> items;

    if (allow_packed && leader->req->images.empty()) {
        const auto regime_caps = batch_spec_.packed_prefill_regime_caps;
        const int leader_rem = std::max(0, leader->target_prefill_tokens - leader->prefill_pos);
        const int leader_regime = packed_prefill_regime(leader_rem, regime_caps);
        std::size_t cur_leader_idx = active_.size();
        std::vector<PackedPrefillCandidate> other_candidates;
        other_candidates.reserve(active_.size());
        int total_rem = leader_rem;
        int max_start = leader->prefill_pos;
        for (std::size_t i = 0; i < active_.size(); ++i) {
            const ActiveReq* entry = active_[i].get();
            if (entry == leader) {
                cur_leader_idx = i;
                continue;
            }
            if (entry->is_prefilling && entry->req->images.empty()) {
                const int rem = std::max(0, entry->target_prefill_tokens - entry->prefill_pos);
                if (rem > 0 && packed_prefill_regime(rem, regime_caps) == leader_regime) {
                    other_candidates.push_back(PackedPrefillCandidate{i, rem});
                    total_rem += rem;
                    max_start = std::max(max_start, entry->prefill_pos);
                }
            }
        }
        if (cur_leader_idx < active_.size() && !other_candidates.empty()) {
            const int budget = std::min(
                pick_chunk_tokens(ChunkInput{
                    .start_pos = max_start,
                    .prompt_tokens = max_start + total_rem,
                    .prefill_chunk_tokens = chunk_cap,
                    .active_decode_slots = decode_count,
                    .itl_target_ms = cfg_.itl_target_ms,
                    .measured_prefill_tok_s = measured_prefill_tok_s_,
                    .vision_grid = vision_grid,
                    .allow_sliced_vision = allow_sliced_vision,
                    .is_wddm = cfg_.is_wddm,
                    .is_sealed_kv = kv::is_sealed(runtime_.kv_format()),
                }),
                batch_spec_.packed_prefill_cap_tokens);
            const std::vector<PackedPrefillPick> picks = plan_packed_prefill(
                PackedPrefillCandidate{cur_leader_idx, leader_rem}, other_candidates, budget,
                regime_caps);
            items.reserve(picks.size());
            for (const PackedPrefillPick& pick : picks) {
                ActiveReq* ar = active_[pick.index].get();
                const SplitPlan split = plan_prefill_split(*ar, pick.max_chunk_tokens);
                if (split.chunk <= 0) {
                    if (ar == leader) {
                        items.clear();
                        break;
                    }
                    continue;
                }
                const int need_pages = math::ceil_div(split.next_pos, page_tokens);
                const int cur_pages = static_cast<int>(kv_pool_.slot_pages(ar->slot_id).size());
                items.push_back(PrefillItem{ar, split, std::max(0, need_pages - cur_pages), {}, {}});
            }
            if (items.size() < 2) items.clear();
        }
    }

    auto build_solo_item = [&](ActiveReq& ar) {
        items.clear();
        const SpillStats spill = runtime_.spill_stats();
        const int prefill_budget =
            (decode_count == 0 && spill.is_active && spill.mode == SpillMode::hybrid)
                ? std::max(chunk_cap, ar.target_prefill_tokens - ar.prefill_pos)
                : chunk_cap;
        const int max_chunk = pick_chunk_tokens(ChunkInput{
            .start_pos = ar.prefill_pos,
            .prompt_tokens = ar.target_prefill_tokens,
            .prefill_chunk_tokens = prefill_budget,
            .active_decode_slots = decode_count,
            .itl_target_ms = cfg_.itl_target_ms,
            .measured_prefill_tok_s = measured_prefill_tok_s_,
            .vision_grid = vision_grid,
            .images = ar.req->images,
            .allow_sliced_vision = allow_sliced_vision,
            .is_wddm = cfg_.is_wddm,
            .is_sealed_kv = kv::is_sealed(runtime_.kv_format()),
        });
        const SplitPlan split = plan_prefill_split(ar, max_chunk);
        const int need_pages = math::ceil_div(split.next_pos, page_tokens);
        const int cur_pages = static_cast<int>(kv_pool_.slot_pages(ar.slot_id).size());
        items.push_back(PrefillItem{&ar, split, std::max(0, need_pages - cur_pages), {}, {}});
    };

    if (items.empty()) build_solo_item(*leader);

    auto reserve_and_prepare = [&]() -> bool {
        std::vector<KvStepReserveRequest> rreqs;
        rreqs.reserve(items.size());
        for (const PrefillItem& item : items) {
            if (item.extra_pages > 0) {
                rreqs.push_back(KvStepReserveRequest{item.ar->slot_id, item.extra_pages});
            }
        }
        if (!rreqs.empty()) {
            std::vector<KvStepAllocation> allocs;
            if (!ensure_pages_for_step(rreqs, allocs)) return false;
        }
        for (PrefillItem& item : items) {
            if (item.extra_pages > 0) sync_slot_pages(item.ar->slot_id);
            item.ar->next_checkpoint_split_idx = item.split.next_split_idx;
            if (item.ar->prefill_pos > 0 &&
                !ensure_sealkv_private_page(*item.ar, item.split.next_pos)) {
                return false;
            }
            item.pages = kv_pool_.slot_pages(item.ar->slot_id);
        }
        return true;
    };

    if (!reserve_and_prepare()) {
        if (items.size() >= 2) {
            build_solo_item(*leader);
            if (!reserve_and_prepare()) {
                if (active_.size() == 1) finish_active(0, FinishReason::ctx_limit, false);
                else preempt_one_victim();
                return;
            }
        } else {
            if (active_.size() == 1) finish_active(0, FinishReason::ctx_limit, false);
            else preempt_one_victim();
            return;
        }
    }

    const bool is_packed = items.size() >= 2;
    const bool record_taps = (drafter_ != nullptr && drafter_->caps().has_taps);
    if (!is_packed) {
        PrefillItem& item = items.front();
        for (const PromptImage& img : item.ar->req->images) {
            const auto end_i = static_cast<int64_t>(img.token_pos) +
                               vision_grid.tokens(img.height_px, img.width_px);
            const bool include = allow_sliced_vision
                                     ? (img.token_pos < item.split.next_pos &&
                                        end_i > item.ar->prefill_pos)
                                     : (img.token_pos >= item.ar->prefill_pos &&
                                        end_i <= item.split.next_pos);
            if (include) item.chunk_imgs.push_back(img);
        }
        if (!item.chunk_imgs.empty()) reclaim_kv_for_vision_scratch(item.chunk_imgs);
    }

    std::vector<models::PrefillRequest> reqs;
    reqs.reserve(items.size());
    for (const PrefillItem& item : items) {
        reqs.push_back(models::PrefillRequest{
            .tokens = std::span<const int32_t>(
                item.ar->all_tokens.data() + item.ar->prefill_pos,
                static_cast<std::size_t>(item.split.chunk)),
            .images = item.chunk_imgs,
            .start_pos = item.ar->prefill_pos,
            .record_taps = record_taps,
            .cancel = effective_cancel_token(*item.ar->req),
            .slot_id = item.ar->slot_id,
            .page_ids = item.pages,
            .total_seq_tokens = item.split.next_pos,
            .wants_logits = item.split.is_final,
        });
    }

    const auto t0 = now();
    std::vector<models::PrefillOut> results;
    std::exception_ptr prefill_err;
    try {
        if (is_packed) {
            results.resize(reqs.size());
            runtime_.prefill(reqs, results, drafter_);
        } else {
            results.push_back(runtime_.prefill(reqs.front(), drafter_));
        }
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
        if (device_) {
            try {
                device_->sync(false);
            } catch (...) {
            }
        }
        std::vector<std::size_t> matched;
        matched.reserve(items.size());
        for (const PrefillItem& item : items) {
            for (std::size_t i = 0; i < active_.size(); ++i) {
                if (active_[i].get() == item.ar) {
                    matched.push_back(i);
                    break;
                }
            }
        }
        std::sort(matched.begin(), matched.end(), std::greater<std::size_t>());
        std::size_t rem = matched.size();
        for (std::size_t idx : matched) fail_active(idx, take_recipient_exception(prefill_err, rem--));
        return;
    }

    const auto t1 = now();
    const double dt_s = std::chrono::duration<double>(t1 - t0).count();
    SEPPIA_CHECK(results.size() == items.size(),
                 "engine::Loop::step_prefill_sessions: result count mismatch");
    int total_processed = 0;
    for (const models::PrefillOut& res : results) total_processed += res.processed_tokens;
    if (dt_s > 0.0 && total_processed > 0) {
        measured_prefill_tok_s_ = static_cast<double>(total_processed) / dt_s;
        const int64_t now_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1.time_since_epoch()).count();
        publish_live_prefill(now_ns, total_processed, dt_s);
    }
    for (std::size_t i = 0; i < items.size(); ++i) {
        finish_prefill_slot(*items[i].ar, items[i].split, results[i], !is_packed);
    }
}

void Loop::Impl::preempt_one_victim() {
    discard_pending_batch_draft();
    const int32_t vid = pick_victim(kv_pool_.active_slot_snapshots());
    if (vid < 0) return;
    std::size_t vidx = active_.size();
    for (std::size_t i = 0; i < active_.size(); ++i) {
        if (active_[i]->slot_id == vid) {
            vidx = i;
            break;
        }
    }
    if (vidx >= active_.size()) return;
    const auto preempted = kv_state_.preempt_slot(vid);
    if (!preempted.has_value()) return;

    std::unique_ptr<ActiveReq> victim_ar = std::move(active_[vidx]);
    active_.erase(active_.begin() + static_cast<std::ptrdiff_t>(vidx));
    active_request_count_.store(static_cast<int>(active_.size()), std::memory_order_release);

    release_slot_budget(vid);
    reset_slot_and_drafter(vid);
    defer_admit_after_preempt_ = true;
    victim_ar->req->is_resumed = true;
    {
        std::lock_guard lock(mu_);
        waiting_.push_front(std::move(victim_ar->req));
        sync_waiting_gauges_locked();
    }
    publish_stats_snapshot();
}

void Loop::Impl::finish_active(std::size_t idx, FinishReason reason, bool allow_seal) {
    if (idx >= active_.size()) return;
    std::unique_ptr<ActiveReq> ar = std::move(active_[idx]);
    active_.erase(active_.begin() + static_cast<std::ptrdiff_t>(idx));
    active_request_count_.store(static_cast<int>(active_.size()), std::memory_order_release);
    ++tick_progress_events_;

    bool slot_released = false;
    bool notify_success = false;
    std::exception_ptr fatal_park_ep;
    std::exception_ptr abort_ep;

    try {
        invalidate_pending_batch_draft_slot(ar->slot_id);
        allow_seal = allow_seal && ar->req->cache_prompt;
        if (allow_seal) {
            seal_and_sync(*ar);
            if (ar->req->is_warm_only) ar->req->warm_stats.parked = park_active_to_tier(*ar, true);
        }

        const auto t_end = now();
        ar->req->stats.generated_tokens = static_cast<int>(ar->req->committed_gen.size());
        if (ar->req->saw_first_token) {
            ar->req->stats.decode_s =
                ar->req->stats.generated_tokens > 1
                    ? std::chrono::duration<double>(t_end - ar->req->decode_t0).count()
                    : 0.0;
        } else {
            ar->req->stats.prefill_s =
                std::chrono::duration<double>(t_end - ar->req->submitted_at).count();
            ar->req->stats.ttft_s = ar->req->stats.prefill_s;
        }
        if (reason == FinishReason::cancelled && ar->req->cancel.is_stop_sequence() &&
            !is_stopping_requested()) {
            reason = FinishReason::stop;
        }
        ar->req->stats.finish = reason;
        notify_success = true;

        bool park_failed = false;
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
                if (check_device_fatal_noexcept()) fatal_park_ep = std::current_exception();
            }
        }
        release_slot_budget(ar->slot_id);
        if (active_.empty()) {
            has_batch_prev_step_end_ = false;
            idle_reclaim_blocked_ = false;
        }
        const int kv_tokens =
            std::min(ar->kv_synced_tokens, static_cast<int>(ar->all_tokens.size()));
        const bool keep_idle_warm = !park_failed && allow_seal && ar->req->cache_parkable &&
                                    ar->req->cache_prompt && ar->slot_id == 0 && active_.empty() &&
                                    cfg_.cache_isolation != tier::CacheIsolation::off &&
                                    ar->req->max_new_tokens > 0 && kv_tokens > 0;
        if (keep_idle_warm) {
            bump_slot_generation(0);
            WarmSlot warm{};
            warm.tenant_ns = tier::effective_tenant_ns(cfg_.cache_isolation, ar->req->tenant_ns);
            warm.prompt_tokens = static_cast<int>(ar->req->prompt_ids.size());
            warm.saved_split = ar->highest_saved_split;
            warm.tokens.assign(ar->all_tokens.begin(), ar->all_tokens.begin() + kv_tokens);
            warm.image_digests = ar->req->image_digests;
            warm.drafter_synced =
                (drafter_ != nullptr && ar->neural_synced_pos == ar->seq_tokens);
            kv_state_.enter_idle_warm(std::move(warm));
        } else {
            kv_state_.release_slot(ar->slot_id);
            reset_slot_and_drafter(ar->slot_id);
        }
        slot_released = true;
    } catch (...) {
        abort_ep = std::current_exception();
    }

    if (!slot_released && ar->slot_id >= 0) {
        release_slot_budget(ar->slot_id);
        try {
            kv_state_.release_slot(ar->slot_id);
        } catch (...) {
        }
        try {
            reset_slot_and_drafter(ar->slot_id);
        } catch (...) {
        }
    }
    if (active_.empty()) {
        has_batch_prev_step_end_ = false;
        idle_reclaim_blocked_ = false;
    }
    publish_stats_snapshot();
    {
        std::lock_guard dlk(ar->req->done_mu);
        if (!ar->req->done) {
            if (!notify_success && abort_ep) ar->req->error = clone_exception(abort_ep);
            ar->req->done = true;
        }
    }
    ar->req->done_cv.notify_all();
    if (abort_ep) std::rethrow_exception(abort_ep);
    if (fatal_park_ep) std::rethrow_exception(fatal_park_ep);
}

void Loop::Impl::fail_active(std::size_t idx, std::exception_ptr ep) {
    if (idx >= active_.size()) return;
    std::unique_ptr<ActiveReq> ar = std::move(active_[idx]);
    active_.erase(active_.begin() + static_cast<std::ptrdiff_t>(idx));
    active_request_count_.store(static_cast<int>(active_.size()), std::memory_order_release);
    ++tick_progress_events_;

    if (ar->slot_id >= 0) {
        invalidate_pending_batch_draft_slot(ar->slot_id);
        release_slot_budget(ar->slot_id);
        try {
            kv_state_.release_slot(ar->slot_id);
        } catch (...) {
        }
        reset_slot_and_drafter(ar->slot_id);
    }
    if (active_.empty()) {
        has_batch_prev_step_end_ = false;
        idle_reclaim_blocked_ = false;
    }
    publish_stats_snapshot();
    {
        std::lock_guard dlk(ar->req->done_mu);
        ar->req->error = std::move(ep);
        ar->req->done = true;
    }
    ar->req->done_cv.notify_all();
}

void Loop::Impl::worker_tick() {
    const uint64_t tick_id = ++tick_counter_;
    const uint64_t progress_before = tick_progress_events_;
    auto progress_scope = core::ScopeExit([&]() noexcept {
        const bool has_work = !active_.empty() || waiting_count_.load(std::memory_order_acquire) > 0;
        if (!has_work || tick_progress_events_ != progress_before) {
            zero_progress_streak_ = 0;
        } else {
            ++zero_progress_streak_;
            if (zero_progress_streak_ == 3) {
                try {
                    perf::state().note_engine(
                        "loop_zero_progress_spin",
                        "worker_tick observed consecutive zero-progress ticks");
                } catch (...) {
                }
            }
            uint64_t cur = max_zero_progress_streak_.load(std::memory_order_relaxed);
            while (zero_progress_streak_ > cur &&
                   !max_zero_progress_streak_.compare_exchange_weak(
                       cur, zero_progress_streak_, std::memory_order_release,
                       std::memory_order_relaxed)) {
            }
        }
        publish_stats_snapshot();
        if (device_ != nullptr) {
            try {
                device_->on_worker(WorkerRole::serving, WorkerEvent::tick_end, tick_id);
            } catch (...) {
            }
        }
    });

    int64_t fatal_code = 0;
    if (fault::should_fail(fault::Point::cuda_device_lost, 0, &fatal_code)) {
        const int code = fatal_code != 0 ? static_cast<int>(fatal_code) : 719;
        throw DeviceError(
            code, fault::kind_of(fault::Point::cuda_device_lost) == fault::Kind::fatal,
            "fault: cuda_device_lost");
    }
    if (fault::should_fail(fault::Point::cuda_watchdog_timeout, 0, &fatal_code)) {
        const int code = fatal_code != 0 ? static_cast<int>(fatal_code) : 702;
        throw DeviceError(
            code, fault::kind_of(fault::Point::cuda_watchdog_timeout) == fault::Kind::fatal,
            "fault: cuda_watchdog_timeout");
    }

    handle_control_cmds();
    if (!defer_admit_after_preempt_ || active_.empty()) try_admit_waiting();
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
        } else if (should_yield(min_prefill_rem, rem, active_[prefill_idx]->yields_so_far)) {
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
        step_prefill_sessions(prefill_idx, decode_count,
                              prefill_count >= 2 && batch_spec_.supports_packed_prefill());
        if (decode_count > 0) {
            const double dt_ms = std::chrono::duration<double, std::milli>(now() - t0).count();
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
        kv_state_.quiesce_reclaim();
        step_batched_decode();
        if (prefill_count > 0) {
            const double dec_ms = std::chrono::duration<double, std::milli>(now() - t0).count();
            decode_credit_ms_ =
                std::max(0.0, decode_credit_ms_ - std::max(dec_ms, k_min_credit_eps_ms));
        }
    }
}

}  // namespace seppia::engine
