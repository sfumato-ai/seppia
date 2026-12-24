#include "seppia/tier.h"

#include "core/cuda_check.h"
#include "core/memory.h"
#include "core/os.h"
#include "core/stream.h"
#include "core/perf.h"
#include "tier/internal.h"
#include "tier/slab.h"

#include <cuda_runtime.h>

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace seppia::tier {
namespace {

constexpr uint64_t k_spill_id_bit = uint64_t{1} << 63;
constexpr std::size_t k_restore_chunk_bytes = std::size_t{16} << 20;

constexpr bool is_spill_id(uint64_t id) noexcept { return (id & k_spill_id_bit) != 0; }
constexpr uint64_t wrap_spill_id(uint64_t id) noexcept { return id | k_spill_id_bit; }
constexpr uint64_t unwrap_spill_id(uint64_t id) noexcept { return id & ~k_spill_id_bit; }

class HostRam final : public Store {
  public:
    HostRam(cuda::PinnedHost pinned, std::unique_ptr<Store> spill_tier)
        : pinned_(std::move(pinned)),
          slab_(pinned_.bytes()),
          spill_tier_(std::move(spill_tier)) {}

    ~HostRam() noexcept override {
        std::lock_guard lock(mu_);
        for (auto& [id, evs] : events_) {
            for (auto& ev : evs) cuda::drain_teardown(ev);
        }
        events_.clear();
    }

    Kind kind() const noexcept override {
        return spill_tier_ ? Kind::host_and_disk : Kind::host_ram;
    }

    std::optional<PrefixMatch> find_prefix(std::span<const int32_t> prompt, int min_tokens,
                                           uint64_t tenant_ns = 0,
                                           std::span<const ImageDigest> images = {}) const override {
        std::lock_guard lock(mu_);
        std::optional<PrefixMatch> best = slab_.find_prefix(prompt, min_tokens, tenant_ns, images);
        if (spill_tier_) {
            if (auto disk = spill_tier_->find_prefix(prompt, min_tokens, tenant_ns, images)) {
                disk->id = wrap_spill_id(disk->id);
                if (!best || disk->matched_tokens > best->matched_tokens) {
                    best = disk;
                }
            }
        }
        return best;
    }

    std::shared_ptr<const Meta> meta(uint64_t id) const override {
        std::lock_guard lock(mu_);
        if (is_spill_id(id)) {
            if (!spill_tier_) return nullptr;
            auto m = spill_tier_->meta(unwrap_spill_id(id));
            if (!m) return nullptr;
            auto tagged = std::make_shared<Meta>(*m);
            tagged->id = id;
            return tagged;
        }
        return slab_.meta(id);
    }

    std::optional<uint64_t> park(Entry entry, std::span<const ConstDeviceSpan> src,
                                 Stream stream, uint64_t protected_id = 0) override {
        const std::size_t total_bytes = validate_spans(src, "HostRam", "park");
        return park_chunked(
            std::move(entry), total_bytes,
            [&src](std::size_t, std::size_t, std::byte* host_dst, bool host_is_pinned, Stream s) {
                copy_spans_d2h(host_dst, src, s);
                if (!host_is_pinned) cuda::sync_download(s);
                return true;
            },
            stream, protected_id);
    }

    bool restore(uint64_t id, std::span<const DeviceSpan> dst, Stream stream) override {
        const std::size_t dst_bytes = validate_spans(dst, "HostRam", "restore");
        return restore_chunked(
            id, dst_bytes,
            [&dst](std::size_t offset_bytes, std::size_t chunk_bytes, const std::byte* host_src,
                   bool host_is_pinned, Stream s) {
                copy_spans_h2d_slice(host_src, offset_bytes, chunk_bytes, dst, s);
                if (!host_is_pinned) cuda::sync_setup(s);
                return true;
            },
            stream);
    }

    std::optional<uint64_t> park_bytes(Entry entry, std::span<const std::byte> blob,
                                       uint64_t protected_id = 0) override {
        std::lock_guard lock(mu_);
        const uint64_t host_protected = is_spill_id(protected_id) ? 0 : protected_id;
        const uint64_t disk_protected = is_spill_id(protected_id) ? unwrap_spill_id(protected_id) : 0;
        std::vector<SlabEvicted> evicted;
        auto alloc = slab_.alloc(entry, blob.size(), &evicted, host_protected);
        drain_and_spill_locked(evicted, disk_protected);
        if (!alloc) {
            if (spill_tier_) {
                if (auto disk_id =
                        spill_tier_->park_bytes(std::move(entry), blob, disk_protected)) {
                    return wrap_spill_id(*disk_id);
                }
            }
            return std::nullopt;
        }
        if (!blob.empty()) {
            std::memcpy(pinned_.data() + alloc->offset_bytes, blob.data(), blob.size());
        }
        return alloc->id;
    }

    bool restore_bytes(uint64_t id, std::span<std::byte> out_blob) override {
        std::lock_guard lock(mu_);
        if (is_spill_id(id)) {
            return spill_tier_ ? spill_tier_->restore_bytes(unwrap_spill_id(id), out_blob) : false;
        }
        const auto alloc = slab_.lookup(id);
        if (!alloc) return false;
        if (out_blob.size() != alloc->payload_bytes) {
            throw std::invalid_argument(
                "tier::HostRam::restore_bytes: out_blob size mismatch payload_bytes");
        }
        if (auto it = events_.find(id); it != events_.end()) {
            for (auto& ev : it->second) cuda::sync_download(ev);
            it->second.clear();
        }
        if (alloc->payload_bytes > 0) {
            std::memcpy(out_blob.data(), pinned_.data() + alloc->offset_bytes,
                        alloc->payload_bytes);
        }
        slab_.touch(id);
        return true;
    }

    std::optional<uint64_t> park_chunked(Entry entry, std::size_t total_bytes,
                                         const ChunkWriter& write_chunk, Stream stream,
                                         uint64_t protected_id = 0) override {
        std::lock_guard lock(mu_);
        const uint64_t host_protected = is_spill_id(protected_id) ? 0 : protected_id;
        const uint64_t disk_protected = is_spill_id(protected_id) ? unwrap_spill_id(protected_id) : 0;
        std::vector<SlabEvicted> evicted;
        auto alloc = slab_.alloc(entry, total_bytes, &evicted, host_protected);
        drain_and_spill_locked(evicted, disk_protected);
        if (!alloc) {
            if (spill_tier_) {
                if (auto disk_id = spill_tier_->park_chunked(
                        std::move(entry), total_bytes, write_chunk, stream, disk_protected)) {
                    return wrap_spill_id(*disk_id);
                }
            }
            return std::nullopt;
        }
        SlabSlotGuard guard{slab_, alloc->id, stream, false};
        if (total_bytes > 0) {
            guard.dma_started = true;
            if (!write_chunk(0, total_bytes, pinned_.data() + alloc->offset_bytes, true, stream)) {
                return std::nullopt;
            }
        }
        record_event_locked(alloc->id, stream);
        guard.slot_id = 0;
        return alloc->id;
    }

    bool restore_chunked(uint64_t id, std::size_t total_bytes, const ChunkReader& read_chunk,
                         Stream stream, CancelToken cancel = {}) override {
        if (cancel.is_requested()) return false;
        std::unique_lock lock(mu_);
        if (is_spill_id(id)) {
            if (!spill_tier_) return false;
            const uint64_t disk_id = unwrap_spill_id(id);
            const auto disk_meta = spill_tier_->meta(disk_id);
            if (!disk_meta) return false;
            if (total_bytes != disk_meta->payload_bytes) {
                throw std::invalid_argument(
                    "tier::HostRam::restore: dst bytes mismatch payload_bytes");
            }
            Entry promoted = disk_meta->entry;
            std::vector<SlabEvicted> evicted;
            auto alloc = slab_.alloc(promoted, total_bytes, &evicted, 0, false);
            drain_and_spill_locked(evicted, disk_id);
            if (alloc) {
                SlabPinGuard pin_guard(slab_, alloc->id);
                if (!pin_guard) {
                    (void)slab_.free(alloc->id);
                    return false;
                }
                std::byte* const slot_ptr = pinned_.data() + alloc->offset_bytes;
                lock.unlock();

                struct PromoteRollbackGuard {
                    std::unique_lock<std::mutex>& lock;
                    std::condition_variable& cv;
                    Slab& slab;
                    SlabPinGuard& pin;
                    uint64_t slot_id = 0;
                    Stream stream = nullptr;
                    bool committed = false;
                    bool dma_started = false;
                    ~PromoteRollbackGuard() noexcept {
                        if (!committed) {
                            if (lock.owns_lock()) lock.unlock();
                            if (dma_started) cuda::drain_teardown(stream);
                            lock.lock();
                            pin.reset();
                            if (slot_id != 0) (void)slab.free(slot_id);
                            cv.notify_all();
                        }
                    }
                } promote_guard{lock, pin_cv_, slab_, pin_guard, alloc->id, stream, false, false};

                std::size_t copied = 0;
                const bool ok = spill_tier_->restore_chunked(
                    disk_id, total_bytes,
                    [&](std::size_t offset_bytes, std::size_t chunk_bytes,
                        const std::byte* host_src, bool, Stream s) {
                        if (cancel.is_requested()) return false;
                        if (s != stream || !host_src || offset_bytes != copied || chunk_bytes == 0 ||
                            chunk_bytes > total_bytes - copied) {
                            throw std::invalid_argument("tier::HostRam: invalid promotion chunk");
                        }
                        std::memcpy(slot_ptr + offset_bytes, host_src, chunk_bytes);
                        promote_guard.dma_started = true;
                        if (!read_chunk(offset_bytes, chunk_bytes, slot_ptr + offset_bytes, true, s)) {
                            return false;
                        }
                        copied += chunk_bytes;
                        return !cancel.is_requested();
                    },
                    stream, cancel);
                if (!ok || cancel.is_requested()) return false;
                if (copied != total_bytes) {
                    throw std::invalid_argument("tier::HostRam: incomplete promotion");
                }

                lock.lock();
                if (spill_tier_->meta(disk_id) != disk_meta || cancel.is_requested()) return false;
                record_event_locked(alloc->id, stream);
                slab_.mark_restorable(alloc->id);
                pin_guard.reset();
                promote_guard.committed = true;
                pin_cv_.notify_all();
                return true;
            }
            Store* const spill = spill_tier_.get();
            lock.unlock();
            return spill->restore_chunked(disk_id, total_bytes, read_chunk, stream, cancel) &&
                   spill->meta(disk_id) == disk_meta && !cancel.is_requested();
        }
        const auto alloc = slab_.lookup(id);
        if (!alloc) return false;
        if (total_bytes != alloc->payload_bytes) {
            throw std::invalid_argument("tier::HostRam::restore: dst bytes mismatch payload_bytes");
        }
        SlabPinGuard pin_guard(slab_, id);
        if (!pin_guard) return false;
        if (auto ev_it = events_.find(id); ev_it != events_.end()) {
            for (auto& ev : ev_it->second) ev.wait(stream);
        }
        const std::byte* const slot_ptr = pinned_.data() + alloc->offset_bytes;
        lock.unlock();

        struct UnlockPinGuard {
            std::unique_lock<std::mutex>& lock;
            std::condition_variable& cv;
            SlabPinGuard& pin;
            Stream stream;
            bool committed = false;
            bool dma_started = false;
            ~UnlockPinGuard() noexcept {
                if (!committed) {
                    if (lock.owns_lock()) lock.unlock();
                    if (dma_started) cuda::drain_teardown(stream);
                    lock.lock();
                    pin.reset();
                    cv.notify_all();
                }
            }
        } unpin_guard{lock, pin_cv_, pin_guard, stream, false, false};

        for (std::size_t off = 0; off < total_bytes;) {
            if (cancel.is_requested()) return false;
            const std::size_t take = std::min(k_restore_chunk_bytes, total_bytes - off);
            unpin_guard.dma_started = true;
            if (!read_chunk(off, take, slot_ptr + off, true, stream)) {
                return false;
            }
            off += take;
        }
        if (cancel.is_requested()) return false;

        lock.lock();
        if (cancel.is_requested()) return false;
        record_event_locked(id, stream);
        slab_.touch(id);
        pin_guard.reset();
        unpin_guard.committed = true;
        pin_cv_.notify_all();
        return true;
    }

    void remove(uint64_t id) override {
        std::unique_lock lock(mu_);
        if (is_spill_id(id)) {
            if (spill_tier_) spill_tier_->remove(unwrap_spill_id(id));
            return;
        }
        pin_cv_.wait(lock, [&] { return slab_.pin_count(id) == 0; });
        if (auto it = events_.find(id); it != events_.end()) {
            for (auto& ev : it->second) cuda::drain_teardown(ev);
            events_.erase(it);
        }
        if (slab_.free(id).has_value()) evicted_ids_.push_back(id);
    }

    void clear(TierMask mask = TierMask::all) override {
        std::unique_lock lock(mu_);
        if (has_tier(mask, TierMask::l2_ram)) {
            pin_cv_.wait(lock, [&] { return !slab_.has_pinned_slots(); });
            for (auto& [id, evs] : events_) {
                for (auto& ev : evs) cuda::drain_teardown(ev);
            }
            events_.clear();
            for (const SlabEvicted& ev : slab_.clear()) evicted_ids_.push_back(ev.id);
        }
        if (spill_tier_ && has_tier(mask, TierMask::l3_disk)) spill_tier_->clear(mask);
    }

    Stats stats() const override {
        std::lock_guard lock(mu_);
        Stats s{};
        s.host = slab_.usage();
        if (spill_tier_) s.disk = spill_tier_->stats().disk;
        return s;
    }

    std::vector<std::shared_ptr<const Meta>> list_entries() const override {
        std::lock_guard lock(mu_);
        std::vector<std::shared_ptr<const Meta>> out;
        for (const SlabAllocation& a : slab_.list_mru()) {
            if (a.meta) out.push_back(a.meta);
        }
        if (spill_tier_) {
            for (const auto& m : spill_tier_->list_entries()) {
                if (!m) continue;
                auto tagged = std::make_shared<Meta>(*m);
                tagged->id = wrap_spill_id(m->id);
                out.push_back(std::move(tagged));
            }
        }
        return out;
    }

    std::size_t flush_to_disk() override {
        std::lock_guard lock(mu_);
        if (!spill_tier_) return 0;
        std::size_t persisted = 0;
        for (const SlabAllocation& a : slab_.list_mru()) {
            if (!a.meta) continue;
            if (auto it = events_.find(a.id); it != events_.end()) {
                for (auto& ev : it->second) cuda::sync_download(ev);
                it->second.clear();
            }
            const std::span<const std::byte> slice(pinned_.data() + a.offset_bytes,
                                                   a.payload_bytes);
            if (spill_tier_->park_bytes(a.meta->entry, slice).has_value()) {
                ++persisted;
            }
        }
        return persisted;
    }

    void drain_evicted_ids(std::vector<uint64_t>& out) override {
        std::vector<uint64_t> disk_evicted;
        {
            std::lock_guard lock(mu_);
            if (!evicted_ids_.empty()) {
                out.insert(out.end(), evicted_ids_.begin(), evicted_ids_.end());
                evicted_ids_.clear();
            }
            if (spill_tier_) spill_tier_->drain_evicted_ids(disk_evicted);
        }
        for (uint64_t did : disk_evicted) out.push_back(wrap_spill_id(did));
    }

  private:
    struct SlabSlotGuard {
        Slab& slab;
        uint64_t slot_id = 0;
        Stream stream = nullptr;
        bool dma_started = false;
        ~SlabSlotGuard() noexcept {
            if (slot_id != 0) {
                if (dma_started) cuda::drain_teardown(stream);
                (void)slab.free(slot_id);
            }
        }
    };

    void record_event_locked(uint64_t id, Stream stream) {
        auto& evs = events_[id];
        std::erase_if(evs, [](const cuda::Event& ev) noexcept {
            const cudaError_t q = cudaEventQuery(ev.get());
            if (q == cudaSuccess) return true;
            if (q != cudaErrorNotReady) (void)cudaGetLastError();
            return false;
        });
        cuda::Event ev = cuda::Event::create(cudaEventDisableTiming);
        ev.record(stream);
        evs.push_back(std::move(ev));
    }

    void drain_and_spill_locked(const std::vector<SlabEvicted>& evicted,
                                uint64_t disk_protected = 0) {
        for (const SlabEvicted& ev : evicted) {
            evicted_ids_.push_back(ev.id);
            if (auto it = events_.find(ev.id); it != events_.end()) {
                for (auto& e : it->second) cuda::drain_teardown(e);
                events_.erase(it);
            }
            if (!ev.superseded) {
                perf::state().note("tier_lru_evict", "host KV parking evicted LRU conversation",
                                   perf::NoteSeverity::info);
                if (spill_tier_ && ev.meta) {
                    const std::span<const std::byte> slice(pinned_.data() + ev.offset_bytes,
                                                           ev.payload_bytes);
                    (void)spill_tier_->park_bytes(ev.meta->entry, slice, disk_protected);
                }
            }
        }
    }

    mutable std::mutex mu_;
    std::condition_variable pin_cv_;
    cuda::PinnedHost pinned_;
    Slab slab_;
    std::unordered_map<uint64_t, std::vector<cuda::Event>> events_;
    std::unique_ptr<Store> spill_tier_;
    std::vector<uint64_t> evicted_ids_;
};

}  // namespace

cuda::PinnedHost pin_host(std::size_t budget_bytes) {
    std::string pin_err;
    auto pinned = cuda::try_pin(budget_bytes, os::host_pin_headroom_bytes(), &pin_err, nullptr);
    if (!pinned) {
        std::string msg = "tier::HostRam: failed to allocate " + std::to_string(budget_bytes) +
                          " bytes within RAM budget";
        if (!pin_err.empty()) msg += ": " + pin_err;
        throw std::runtime_error(msg);
    }
    return std::move(*pinned);
}

std::unique_ptr<Store> open_host(cuda::PinnedHost pinned, std::unique_ptr<Store> spill_tier) {
    return std::make_unique<HostRam>(std::move(pinned), std::move(spill_tier));
}

}  // namespace seppia::tier
