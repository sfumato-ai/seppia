#include "engine/loop_impl.h"

#include "core/fault.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "mem/admission.h"
#include "tier/budget.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace seppia::engine {
namespace {

constexpr std::size_t k_force_park_max_branches = 8;

uint64_t park_entry_key_hash(const tier::Entry& entry) noexcept {
    uint64_t h = math::fnv1a64(entry.tokens.data(), entry.tokens.size() * sizeof(int32_t));
    h = math::hash_combine(h, entry.tenant_ns);
    h = math::hash_combine(h, entry.warmed_prefix ? 1ULL : 0ULL);
    for (const tier::ImageDigest& img : entry.image_digests) {
        h = math::hash_combine(h, static_cast<uint64_t>(static_cast<uint32_t>(img.start_token)));
        h = math::hash_combine(h, static_cast<uint64_t>(static_cast<uint32_t>(img.token_count)));
        for (uint64_t w : img.sha256) h = math::hash_combine(h, w);
    }
    return h;
}

TierLevel tier_level_for_store(const tier::Store& store, uint64_t id) noexcept {
    if (const auto m = store.meta(id); m != nullptr) {
        return tier_level_of(m->resident);
    }
    return store.kind() == tier::Kind::disk ? TierLevel::l3_disk : TierLevel::l2_ram;
}

}  // namespace

void Loop::Impl::reload_tier_index() {
    if (store_ == nullptr || cfg_.cache_isolation == tier::CacheIsolation::off) return;
    const auto entries = store_->list_entries();
    for (auto it = entries.rbegin(); it != entries.rend(); ++it) {
        const auto& m = *it;
        if (!m || m->id == 0 || m->entry.tokens.empty()) continue;
        (void)kv_pool_.attach_tier_entry(m->entry.tokens, m->entry.image_digests,
                                         m->entry.tenant_ns, m->id, tier_level_of(m->resident));
    }
}

void Loop::Impl::drain_store_evictions() {
    if (store_ == nullptr) return;
    std::vector<uint64_t> evicted_ids;
    store_->drain_evicted_ids(evicted_ids);
    for (uint64_t id : evicted_ids) {
        kv_pool_.detach_tier_entry(id);
    }
}

std::size_t Loop::Impl::force_park_to_disk() {
    if (store_ == nullptr) return 0;
    auto cmd = std::make_shared<ControlCmd>();
    cmd->kind = ControlCmd::Kind::force_park;
    {
        std::lock_guard lock(mu_);
        if (stopping_) return 0;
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
    return cmd->parked_count;
}

bool Loop::Impl::park_snapshot_to_tier(tier::Entry entry, std::span<const int32_t> page_ids,
                                 std::optional<nn::SlotRef> state_slot, bool sync_disk,
                                 uint64_t protected_id, uint64_t* out_store_id) {
    if (store_ == nullptr || cfg_.cache_isolation == tier::CacheIsolation::off) return false;
    if (page_ids.empty() || entry.tokens.empty()) return false;

    if (sync_disk && bg_park_worker_.joinable()) {
        drain_bg_park();
        if (is_stopping_requested()) return false;
    }

    if (!entry.warmed_prefix) {
        const uint64_t existing_id =
            kv_pool_.find_tier_entry_id(entry.tokens, entry.image_digests, entry.tenant_ns);
        if (existing_id != 0) {
            if (store_->meta(existing_id) != nullptr) {
                if (out_store_id != nullptr) *out_store_id = existing_id;
                return true;
            }
            kv_pool_.detach_tier_entry(existing_id);
        }
        const int exact_len = static_cast<int>(entry.tokens.size());
        if (const auto exact_hit =
                store_->find_prefix(entry.tokens, exact_len, entry.tenant_ns, entry.image_digests);
            exact_hit.has_value() && exact_hit->matched_tokens == exact_len) {
            (void)kv_pool_.attach_tier_entry(entry.tokens, entry.image_digests, entry.tenant_ns,
                                             exact_hit->id,
                                             tier_level_for_store(*store_, exact_hit->id));
            if (out_store_id != nullptr) *out_store_id = exact_hit->id;
            return true;
        }
        if (!sync_disk && out_store_id == nullptr &&
            bg_park_has_matching_prefix(entry.tokens, entry.image_digests, entry.tenant_ns,
                                        exact_len, true)) {
            return true;
        }
    }

    if (state_slot.has_value()) {
        models::StateBundle bundle{};
        (void)runtime_.describe_state_bundle(page_ids, state_slot, bundle);
        entry.runtime_metadata = std::move(bundle.slot_metadata);
    }
    auto transfer = [&](auto&& submit) {
        bool ok = false;
        try {
            if (fault::should_fail(fault::Point::dma_stream_throw)) {
                throw std::runtime_error("fault: dma_stream_throw");
            }
            ok = submit();
        } catch (const mem::Exhausted& e) {
            perf::state().note("tier_park_pressure", e.what());
        } catch (const std::bad_alloc&) {
            perf::state().note("tier_bg_park_oversize",
                               "KV park host snapshot allocation exceeded available RAM");
            kv_state_.force_fence_park_reads();
            drain_store_evictions();
            return false;
        } catch (...) {
            kv_state_.force_fence_park_reads();
            drain_store_evictions();
            throw;
        }
        if (ok) kv_state_.record_park_read(state_slot);
        else kv_state_.force_fence_park_reads();
        drain_store_evictions();
        return ok;
    };
    const bool can_bg_park =
        !sync_disk && out_store_id == nullptr && device_ != nullptr &&
        store_->kind() != tier::Kind::host_ram &&
        device_->supports_transfer(PageTransfer::Kind::snapshot) && bg_park_worker_.joinable();
    if (can_bg_park) {
        if (bg_park_has_matching_prefix(entry.tokens, entry.image_digests, entry.tenant_ns,
                                        static_cast<int>(entry.tokens.size()), true)) {
            return true;
        }
        const std::size_t est_bytes =
            page_ids.size() * batch_spec_.kv_page_bytes +
            (state_slot.has_value() ? batch_spec_.checkpoint_bytes : std::size_t{0});
        const std::size_t max_bg_park_bytes = tier::detail::pick_bg_park_budget_bytes(
            os::host_mem_info().effective_available_bytes());
        if (est_bytes > max_bg_park_bytes) {
            if (store_->kind() == tier::Kind::disk) {
                perf::state().note("tier_bg_park_oversize",
                                   "background KV disk park entry exceeds single-entry RAM cap");
                return false;
            }
        } else {
            bool over_inflight_cap = false;
            {
                std::lock_guard lock(bg_park_mu_);
                over_inflight_cap =
                    est_bytes > 0 && bg_park_inflight_bytes_ + est_bytes > max_bg_park_bytes;
            }
            if (over_inflight_cap) {
                perf::state().note("tier_bg_park_inflight_cap",
                                   "skipped background KV park under in-flight RAM cap");
                return false;
            }
            const uint64_t submit_gen = kv_pool_.next_tier_generation();
            std::vector<std::byte> blob;
            PageTransfer req{
                .kind = PageTransfer::Kind::snapshot,
                .page_ids = page_ids,
                .state_slot = state_slot,
                .out_blob = &blob,
            };
            if (!transfer([&] { return device_->transfer_pages(req); })) {
                return false;
            }
            if (enqueue_bg_park(entry, std::move(blob), protected_id, submit_gen)) {
                return true;
            }
            if (store_->kind() == tier::Kind::disk) return false;
        }
    }

    if (device_ == nullptr || !device_->supports_transfer(PageTransfer::Kind::park)) return false;
    const uint64_t submit_gen = kv_pool_.next_tier_generation();
    PageTransfer req{
        .kind = PageTransfer::Kind::park,
        .entry = &entry,
        .page_ids = page_ids,
        .state_slot = state_slot,
        .id = protected_id,
    };
    const bool ok = transfer([&] { return device_->transfer_pages(req); });
    const uint64_t store_id = req.id;
    if (!ok || store_id == 0) return false;
    (void)kv_pool_.attach_tier_entry(entry.tokens, entry.image_digests, entry.tenant_ns, store_id,
                                     tier_level_for_store(*store_, store_id), submit_gen);
    if (out_store_id != nullptr) *out_store_id = store_id;
    return true;
}

void Loop::Impl::park_evicted_checkpoint(const KvEvictedCheckpoint& evicted) {
    if (store_ == nullptr || cfg_.cache_isolation == tier::CacheIsolation::off) return;
    if (evicted.checkpoint_slot < 0 || evicted.matched_tokens < cfg_.min_park_tokens) return;
    if (evicted.page_ids.empty() || evicted.tokens.empty()) return;

    tier::Entry entry{};
    entry.tokens = evicted.tokens;
    entry.tenant_ns = tier::effective_tenant_ns(cfg_.cache_isolation, evicted.tenant_ns);
    entry.image_digests = evicted.image_digests;
    (void)park_snapshot_to_tier(
        std::move(entry), evicted.page_ids,
        nn::SlotRef{evicted.checkpoint_slot, nn::SlotKind::checkpoint}, false);
}

int Loop::Impl::park_prefix_for_slot(int32_t slot_id, std::span<const int32_t> tokens,
                                     std::span<const tier::ImageDigest> image_digests,
                                     uint64_t eff_tenant, int highest_saved_split,
                                     int prompt_tokens, ParkPrefixOpts opts) {
    if (store_ == nullptr || cfg_.cache_isolation == tier::CacheIsolation::off) return 0;
    const int page_tokens = kv_pool_.config().page_tokens;
    const int align = std::max(page_tokens, kv_pool_.config().min_prefix_align_tokens);
    const int min_tokens = opts.warmed_prefix ? align : std::max(align, cfg_.min_park_tokens);
    const int kv_tokens = static_cast<int>(tokens.size());
    if (kv_tokens < min_tokens) return 0;

    const bool parks_slot_state = batch_spec_.branch_mode == nn::BranchMode::checkpointed;
    const std::vector<int32_t> slot_pids = kv_pool_.slot_pages(slot_id);

    auto try_park_at = [&](int prefix_tokens, bool use_active_state,
                           uint64_t* id_out = nullptr) -> int {
        if (prefix_tokens < min_tokens || prefix_tokens > kv_tokens ||
            (prefix_tokens % align) != 0) {
            return 0;
        }
        const int need_pages = prefix_tokens / page_tokens;
        tier::Entry entry{};
        entry.tokens.assign(tokens.begin(),
                            tokens.begin() + static_cast<std::ptrdiff_t>(prefix_tokens));
        entry.warmed_prefix = opts.warmed_prefix;
        entry.tenant_ns = eff_tenant;
        for (const tier::ImageDigest& img : image_digests) {
            if (img.start_token >= prefix_tokens) break;
            if (img.start_token + img.token_count > prefix_tokens) return 0;
            entry.image_digests.push_back(img);
        }

        std::optional<nn::SlotRef> state_slot;
        std::vector<int32_t> ckpt_pids;
        std::span<const int32_t> park_pids;
        if (parks_slot_state && use_active_state && prefix_tokens == kv_tokens) {
            if (static_cast<int>(slot_pids.size()) < need_pages) return 0;
            state_slot = nn::SlotRef{slot_id, nn::SlotKind::active};
            park_pids = std::span<const int32_t>(slot_pids.data(),
                                                 static_cast<std::size_t>(need_pages));
        } else if (parks_slot_state) {
            const int32_t ckpt_slot =
                kv_pool_.find_checkpoint_slot(entry.tokens, entry.image_digests, entry.tenant_ns);
            if (ckpt_slot < 0) return 0;
            ckpt_pids = kv_pool_.checkpoint_pages(ckpt_slot);
            if (static_cast<int>(ckpt_pids.size()) != need_pages) return 0;
            state_slot = nn::SlotRef{ckpt_slot, nn::SlotKind::checkpoint};
            park_pids = ckpt_pids;
        } else {
            if (static_cast<int>(slot_pids.size()) < need_pages) return 0;
            park_pids = std::span<const int32_t>(slot_pids.data(),
                                                 static_cast<std::size_t>(need_pages));
        }

        uint64_t sid = 0;
        const bool ok = park_snapshot_to_tier(std::move(entry), park_pids, state_slot,
                                              opts.warmed_prefix || opts.force_sync,
                                              opts.protected_id,
                                              id_out != nullptr ? &sid : nullptr);
        if (ok && opts.warmed_prefix) {
            drain_bg_park();
            if (!is_stopping_requested()) {
                (void)store_->flush_to_disk();
                drain_store_evictions();
            }
        }
        if (ok && id_out != nullptr) *id_out = sid;
        return ok ? prefix_tokens : 0;
    };

    const int aligned_tokens = (kv_tokens / align) * align;
    if (parks_slot_state) {
        if ((kv_tokens % align) == 0) {
            if (opts.skip_live_checkpoint &&
                kv_pool_.find_checkpoint_slot(tokens, image_digests, eff_tenant) >= 0) {
                return kv_tokens;
            }
            const int parked = try_park_at(kv_tokens, opts.allow_active_state, opts.out_store_id);
            if (parked > 0) return parked;
        }
        if (opts.skip_live_checkpoint) return 0;
        if (highest_saved_split > 0) {
            const int parked =
                try_park_at((highest_saved_split / align) * align, false, opts.out_store_id);
            if (parked > 0) return parked;
        }
        if (aligned_tokens != (highest_saved_split / align) * align) {
            return try_park_at(aligned_tokens, false, opts.out_store_id);
        }
        return 0;
    }

    if (prompt_tokens > 0) {
        const int aligned_prompt = (std::min(prompt_tokens, kv_tokens) / align) * align;
        if (aligned_prompt >= min_tokens && aligned_prompt < aligned_tokens) {
            uint64_t prompt_id = 0;
            const int parked_prompt = try_park_at(
                aligned_prompt, false, opts.out_store_id != nullptr ? &prompt_id : nullptr);
            if (aligned_tokens - aligned_prompt >= min_tokens) {
                uint64_t full_id = 0;
                const int parked_full = try_park_at(
                    aligned_tokens, false, opts.out_store_id != nullptr ? &full_id : nullptr);
                if (parked_full > 0) {
                    if (opts.out_store_id != nullptr) *opts.out_store_id = full_id;
                    return parked_full;
                }
            }
            if (parked_prompt > 0 && opts.out_store_id != nullptr) *opts.out_store_id = prompt_id;
            return parked_prompt;
        }
    }
    return try_park_at(aligned_tokens, false, opts.out_store_id);
}

bool Loop::Impl::park_active_to_tier(const ActiveReq& ar, bool warmed_prefix) {
    if (!ar.req->cache_parkable || !ar.req->cache_prompt) return false;
    const int raw_kv = (ar.is_prefilling || ar.req->committed_gen.empty())
                           ? ar.seq_tokens
                           : std::max(0, ar.seq_tokens - 1);
    const bool active_kv_valid = ar.kv_synced_tokens >= 0;
    const bool parks_slot_state = batch_spec_.branch_mode == nn::BranchMode::checkpointed;
    if (!active_kv_valid && (!parks_slot_state || ar.highest_saved_split <= 0)) return false;
    const int kv_tokens =
        active_kv_valid
            ? std::clamp(std::min(raw_kv, ar.kv_synced_tokens), 0,
                         static_cast<int>(ar.all_tokens.size()))
            : std::clamp(ar.highest_saved_split, 0, static_cast<int>(ar.all_tokens.size()));
    const bool allow_active_state = active_kv_valid && kv_tokens == ar.kv_synced_tokens;
    const uint64_t eff_tenant = tier::effective_tenant_ns(cfg_.cache_isolation, ar.req->tenant_ns);
    return park_prefix_for_slot(
               ar.slot_id,
               std::span<const int32_t>(ar.all_tokens.data(), static_cast<std::size_t>(kv_tokens)),
               ar.req->image_digests, eff_tenant, ar.highest_saved_split, 0,
               {.warmed_prefix = warmed_prefix, .allow_active_state = allow_active_state}) > 0;
}

int Loop::Impl::park_idle_warm_to_tier(uint64_t protected_id, bool skip_live_checkpoint,
                                  uint64_t* out_store_id, bool force_sync) {
    if (!kv_state_.has_idle_warm()) return 0;
    const WarmSlot& warm = kv_state_.idle_warm();
    return park_prefix_for_slot(0, warm.tokens, warm.image_digests, warm.tenant_ns,
                                warm.saved_split, warm.prompt_tokens,
                                {.protected_id = protected_id,
                                 .skip_live_checkpoint = skip_live_checkpoint,
                                 .out_store_id = out_store_id,
                                 .force_sync = force_sync});
}

bool Loop::Impl::park_cached_branches_above(int page_limit, uint64_t protected_id) {
    if (cfg_.cache_isolation == tier::CacheIsolation::off) return true;
    auto branches =
        kv_pool_.recent_unparked_branches(cfg_.min_park_tokens, k_force_park_max_branches, page_limit);
    if (branches.empty()) return true;
    if (store_ == nullptr) return false;

    std::stable_sort(branches.begin(), branches.end(),
                     [](const KvCachedBranch& a, const KvCachedBranch& b) noexcept {
                         if (a.is_intermediate != b.is_intermediate) return !a.is_intermediate;
                         if (a.tokens.size() != b.tokens.size()) {
                             return a.tokens.size() > b.tokens.size();
                         }
                         return a.last_used_tick > b.last_used_tick;
                     });

    std::vector<const KvCachedBranch*> parked_branches;
    parked_branches.reserve(branches.size());
    const std::shared_ptr<const tier::Meta> protected_meta =
        (protected_id != 0) ? store_->meta(protected_id) : nullptr;
    bool all_parked = true;
    for (const KvCachedBranch& br : branches) {
        const uint64_t eff_tenant = tier::effective_tenant_ns(cfg_.cache_isolation, br.tenant_ns);
        if (protected_meta != nullptr) {
            const tier::Entry& pe = protected_meta->entry;
            if (eff_tenant == pe.tenant_ns && br.tokens.size() <= pe.tokens.size() &&
                std::equal(br.tokens.begin(), br.tokens.end(), pe.tokens.begin()) &&
                prefix_images_match(static_cast<int>(br.tokens.size()), br.image_digests,
                                    pe.image_digests)) {
                parked_branches.push_back(&br);
                continue;
            }
        }
        bool covered = false;
        if (br.is_intermediate) {
            for (const KvCachedBranch* kept : parked_branches) {
                if (kept->tenant_ns == br.tenant_ns && kept->tokens.size() >= br.tokens.size() &&
                    std::equal(br.tokens.begin(), br.tokens.end(), kept->tokens.begin()) &&
                    prefix_images_match(static_cast<int>(br.tokens.size()), br.image_digests,
                                        kept->image_digests)) {
                    covered = true;
                    break;
                }
            }
        }
        if (covered) continue;

        if (br.checkpoint_slot < 0) {
            const int near_floor =
                std::max(1, static_cast<int>(br.tokens.size()) - cfg_.min_park_tokens + 1);
            if (bg_park_has_matching_prefix(br.tokens, br.image_digests, eff_tenant, near_floor,
                                            true) ||
                store_->find_prefix(br.tokens, near_floor, eff_tenant, br.image_digests)
                    .has_value()) {
                parked_branches.push_back(&br);
                continue;
            }
        } else {
            const int exact_len = static_cast<int>(br.tokens.size());
            if (bg_park_has_matching_prefix(br.tokens, br.image_digests, eff_tenant, exact_len,
                                            true)) {
                parked_branches.push_back(&br);
                continue;
            }
            if (const auto hit =
                    store_->find_prefix(br.tokens, exact_len, eff_tenant, br.image_digests);
                hit.has_value()) {
                (void)kv_pool_.attach_tier_entry(br.tokens, br.image_digests, eff_tenant, hit->id,
                                                 tier_level_for_store(*store_, hit->id));
                parked_branches.push_back(&br);
                continue;
            }
        }

        tier::Entry entry{};
        entry.tokens = br.tokens;
        entry.tenant_ns = eff_tenant;
        entry.image_digests = br.image_digests;
        const std::optional<nn::SlotRef> state_slot =
            br.checkpoint_slot >= 0
                ? std::optional<nn::SlotRef>(
                      nn::SlotRef{br.checkpoint_slot, nn::SlotKind::checkpoint})
                : std::nullopt;
        if (park_snapshot_to_tier(std::move(entry), br.page_ids, state_slot, false, protected_id)) {
            parked_branches.push_back(&br);
        } else {
            all_parked = false;
        }
    }
    return all_parked;
}

std::size_t Loop::Impl::run_force_park_on_worker() {
    if (store_ == nullptr || cfg_.cache_isolation == tier::CacheIsolation::off) return 0;
    drain_bg_park();
    if (is_stopping_requested()) return 0;
    std::size_t parked = 0;
    const auto branches =
        kv_pool_.recent_unparked_branches(cfg_.min_park_tokens, k_force_park_max_branches);
    for (const KvCachedBranch& br : branches) {
        if (is_stopping_requested()) return parked;
        tier::Entry entry{};
        entry.tokens = br.tokens;
        entry.tenant_ns = tier::effective_tenant_ns(cfg_.cache_isolation, br.tenant_ns);
        entry.image_digests = br.image_digests;
        const std::optional<nn::SlotRef> state_slot =
            br.checkpoint_slot >= 0
                ? std::optional<nn::SlotRef>(
                      nn::SlotRef{br.checkpoint_slot, nn::SlotKind::checkpoint})
                : std::nullopt;
        if (park_snapshot_to_tier(std::move(entry), br.page_ids, state_slot, true)) {
            ++parked;
        }
    }
    drain_bg_park();
    if (is_stopping_requested()) return parked;
    const std::size_t flushed = store_->flush_to_disk();
    drain_store_evictions();
    return std::max(parked, flushed);
}

bool Loop::Impl::enqueue_bg_park(tier::Entry& entry, std::vector<std::byte> blob,
                                 uint64_t protected_id, uint64_t submit_generation) {
    const uint64_t key = park_entry_key_hash(entry);
    std::unique_lock lock(bg_park_mu_);
    if (bg_park_stopping_) return false;
    const std::size_t max_bg_park_bytes = tier::detail::pick_bg_park_budget_after_alloc_bytes(
        os::host_mem_info().effective_available_bytes(), blob.size());
    if (blob.size() > max_bg_park_bytes) {
        if (store_->kind() == tier::Kind::disk) {
            perf::state().note("tier_bg_park_oversize",
                               "dropped background KV disk park entry exceeding single-entry cap");
        }
        return false;
    }
    for (auto it = bg_park_queue_.begin(); it != bg_park_queue_.end(); ++it) {
        if (it->key_hash == key && it->entry.tenant_ns == entry.tenant_ns &&
            it->entry.tokens == entry.tokens && it->entry.image_digests == entry.image_digests) {
            bg_park_queued_bytes_ -= it->blob.size();
            bg_park_queue_.erase(it);
            break;
        }
    }
    while (!bg_park_queue_.empty() &&
           bg_park_queued_bytes_ + bg_park_inflight_bytes_ + blob.size() > max_bg_park_bytes) {
        bg_park_queued_bytes_ -= bg_park_queue_.front().blob.size();
        bg_park_queue_.pop_front();
        perf::state().note("tier_bg_park_coalesce",
                           "background KV disk park queue dropped stale entry under budget cap");
    }
    if (bg_park_inflight_bytes_ + blob.size() > max_bg_park_bytes) {
        if (store_->kind() == tier::Kind::disk) {
            perf::state().note("tier_bg_park_inflight_cap",
                               "dropped background KV disk park entry under in-flight RAM cap");
        }
        return false;
    }
    const std::size_t blob_bytes = blob.size();
    try {
        bg_park_queue_.push_back(
            BgParkJob{std::move(entry), std::move(blob), key, protected_id, submit_generation});
    } catch (const std::bad_alloc&) {
        if (store_->kind() == tier::Kind::disk) {
            perf::state().note("tier_bg_park_oversize",
                               "dropped background KV disk park job on host allocation failure");
        }
        return false;
    }
    bg_park_queued_bytes_ += blob_bytes;
    lock.unlock();
    bg_park_cv_.notify_one();
    return true;
}

bool Loop::Impl::bg_park_is_active() const noexcept {
    if (!bg_park_worker_.joinable()) return false;
    std::lock_guard lock(bg_park_mu_);
    return bg_park_busy_ || !bg_park_queue_.empty();
}

bool Loop::Impl::bg_park_has_matching_prefix(std::span<const int32_t> tokens,
                                       std::span<const tier::ImageDigest> image_digests,
                                       uint64_t eff_tenant, int min_tokens,
                                       bool allow_equal) const noexcept {
    if (!bg_park_worker_.joinable() || (!allow_equal && tokens.size() <= 1) || tokens.empty()) {
        return false;
    }
    const int floor_toks = std::max(1, min_tokens);
    auto entry_matches = [&](const tier::Entry& entry) noexcept {
        const bool len_ok = allow_equal ? (entry.tokens.size() <= tokens.size())
                                        : (entry.tokens.size() < tokens.size());
        return entry.tenant_ns == eff_tenant &&
               static_cast<int>(entry.tokens.size()) >= floor_toks && len_ok &&
               std::equal(entry.tokens.begin(), entry.tokens.end(), tokens.begin()) &&
               prefix_images_match(static_cast<int>(entry.tokens.size()), entry.image_digests,
                                   image_digests);
    };
    std::lock_guard lock(bg_park_mu_);
    if (bg_park_busy_ && entry_matches(bg_park_active_entry_)) return true;
    for (const BgParkJob& job : bg_park_queue_) {
        if (entry_matches(job.entry)) return true;
    }
    return false;
}

void Loop::Impl::cancel_bg_park() noexcept {
    {
        std::lock_guard lock(bg_park_mu_);
        bg_park_stopping_ = true;
        bg_park_queue_.clear();
        bg_park_queued_bytes_ = 0;
    }
    bg_park_cv_.notify_all();
    bg_park_idle_cv_.notify_all();
}

void Loop::Impl::drain_bg_park() noexcept {
    if (!bg_park_worker_.joinable()) return;
    std::unique_lock lock(bg_park_mu_);
    bg_park_idle_cv_.wait(
        lock, [&] { return bg_park_stopping_ || (bg_park_queue_.empty() && !bg_park_busy_); });
}

void Loop::Impl::stop_bg_park() noexcept {
    cancel_bg_park();
    if (bg_park_worker_.joinable()) bg_park_worker_.join();
}

void Loop::Impl::bg_park_main() noexcept {
    for (;;) {
        BgParkJob job{};
        {
            std::unique_lock lock(bg_park_mu_);
            bg_park_cv_.wait(lock, [&] { return bg_park_stopping_ || !bg_park_queue_.empty(); });
            if (bg_park_stopping_) {
                bg_park_queue_.clear();
                bg_park_queued_bytes_ = 0;
                bg_park_idle_cv_.notify_all();
                return;
            }
            if (bg_park_queue_.empty()) {
                bg_park_idle_cv_.notify_all();
                continue;
            }
            job = std::move(bg_park_queue_.front());
            bg_park_queue_.pop_front();
            const std::size_t job_bytes = job.blob.size();
            bg_park_queued_bytes_ -= job_bytes;
            bg_park_inflight_bytes_ += job_bytes;
            bg_park_active_entry_ = job.entry;
            bg_park_busy_ = true;
        }
        const std::size_t inflight_bytes = job.blob.size();
        try {
            if (store_ != nullptr) {
                const auto id = store_->park_bytes(job.entry, job.blob, job.protected_id);
                drain_store_evictions();
                if (id.has_value() && *id != 0) {
                    (void)kv_pool_.attach_tier_entry(job.entry.tokens, job.entry.image_digests,
                                                     job.entry.tenant_ns, *id,
                                                     tier_level_for_store(*store_, *id),
                                                     job.submit_generation);
                }
            }
        } catch (const std::exception& e) {
            perf::state().note("tier_bg_park_failed", e.what());
        } catch (...) {
            perf::state().note("tier_bg_park_failed",
                               "background KV tier park threw an unknown exception");
        }
        job.blob = {};
        bool should_trim = false;
        {
            std::lock_guard lock(bg_park_mu_);
            bg_park_inflight_bytes_ -= inflight_bytes;
            bg_park_busy_ = false;
            bg_park_active_entry_ = {};
            if (bg_park_stopping_) {
                bg_park_queue_.clear();
                bg_park_queued_bytes_ = 0;
                bg_park_idle_cv_.notify_all();
                return;
            }
            if (bg_park_queue_.empty()) {
                should_trim = true;
                bg_park_idle_cv_.notify_all();
            }
        }
        if (should_trim) os::trim_heap();
    }
}

}  // namespace seppia::engine
