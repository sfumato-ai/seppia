#include "tier/chunked_slab.h"

#include "mem/admission.h"
#include "core/check.h"
#include "core/perf.h"
#include "tier/prefix.h"

#include <cstring>
#include <stdexcept>
#include <utility>

namespace seppia::tier {
namespace {

constexpr std::size_t k_restore_subchunk_bytes = std::size_t{16} << 20;
constexpr std::size_t k_max_pending_evicted_ids = 65536;

void push_evicted_id_bounded(std::vector<uint64_t>& out, uint64_t id) {
    if (out.size() >= k_max_pending_evicted_ids) {
        out.erase(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(out.size() / 2));
    }
    out.push_back(id);
}

struct SlotFreeGuard {
    Slab& slab;
    uint64_t slot_id = 0;
    ~SlotFreeGuard() noexcept {
        if (slot_id != 0) (void)slab.free(slot_id);
    }
};

}  // namespace

ChunkedSlab::ChunkedSlab(std::size_t budget_bytes, std::size_t chunk_bytes,
                         AllocChunkFn alloc_chunk, std::size_t align_bytes,
                         std::chrono::milliseconds pin_clamp_cooldown)
    : slab_(budget_bytes, align_bytes),
      initial_budget_bytes_(budget_bytes),
      chunk_bytes_(budget_bytes == 0
                       ? 0
                       : std::min(budget_bytes, chunk_bytes > 0 ? chunk_bytes : budget_bytes)),
      pin_clamp_cooldown_(pin_clamp_cooldown),
      alloc_chunk_(std::move(alloc_chunk)) {
    if (budget_bytes > 0) {
        SEPPIA_CHECK(chunk_bytes_ > 0, "tier::ChunkedSlab: chunk_bytes must be nonzero");
        SEPPIA_CHECK(static_cast<bool>(alloc_chunk_),
                     "tier::ChunkedSlab: alloc_chunk callback must be set");
        chunks_.resize(math::ceil_div(budget_bytes, chunk_bytes_));
    }
}

std::size_t ChunkedSlab::chunk_size_for(std::size_t chunk_index) const noexcept {
    const std::size_t start_bytes = chunk_index * chunk_bytes_;
    if (start_bytes >= initial_budget_bytes_) return 0;
    return std::min(chunk_bytes_, initial_budget_bytes_ - start_bytes);
}

bool ChunkedSlab::maybe_clear_pin_clamp_locked() noexcept {
    if (!pin_clamped_) return false;
    if (std::chrono::steady_clock::now() < pin_clamped_until_) return false;
    pin_clamped_ = false;
    slab_.restore_budget(initial_budget_bytes_);
    return true;
}

bool ChunkedSlab::try_grow_backing_locked(std::unique_lock<std::mutex>& lock,
                                          std::size_t need_end) {
    if (need_end <= allocated_bytes_) return true;
    (void)maybe_clear_pin_clamp_locked();
    if (pin_clamped_) return false;

    const std::size_t target_chunks =
        std::min(chunks_.size(), math::ceil_div(need_end, chunk_bytes_));
    const std::size_t start_idx = allocated_chunks_;
    pin_in_flight_ = true;
    struct PinFlightGuard {
        std::unique_lock<std::mutex>& lock;
        std::condition_variable& cv;
        bool& flag;
        ~PinFlightGuard() noexcept {
            if (!lock.owns_lock()) lock.lock();
            flag = false;
            cv.notify_all();
        }
    } flight_guard{lock, pin_cv_, pin_in_flight_};

    lock.unlock();
    std::vector<ChunkBuffer> fresh;
    fresh.reserve(target_chunks > start_idx ? target_chunks - start_idx : 0);
    bool failed = false;
    std::string fail_err;
    for (std::size_t idx = start_idx; idx < target_chunks; ++idx) {
        const std::size_t want_bytes = chunk_size_for(idx);
        std::optional<ChunkBuffer> got;
        try {
            got = alloc_chunk_(want_bytes, &fail_err);
        } catch (const admission::Exhausted& e) {
            fail_err = e.what();
        }
        if (!got.has_value() || !(*got) || got->bytes < want_bytes) {
            failed = true;
            break;
        }
        fresh.push_back(std::move(*got));
    }
    lock.lock();

    for (ChunkBuffer& chunk : fresh) {
        SEPPIA_CHECK(allocated_chunks_ < chunks_.size(),
                     "tier::ChunkedSlab: chunk index out of range");
        const std::size_t committed_bytes = chunk_size_for(allocated_chunks_);
        chunks_[allocated_chunks_] = std::move(chunk);
        allocated_bytes_ += committed_bytes;
        ++allocated_chunks_;
    }
    if (failed) {
        pin_clamped_ = true;
        pin_clamped_until_ = std::chrono::steady_clock::now() + pin_clamp_cooldown_;
        const std::string msg =
            fail_err.empty()
                ? "host KV chunk pinning reached host memory limit; ceiling clamped"
                : "host KV chunk pinning clamped (" + fail_err + ")";
        perf::state().note_engine("tier_host_pin_clamped", msg.c_str());
        const bool shrunk = slab_.shrink_budget(allocated_bytes_);
        SEPPIA_CHECK(shrunk,
                     "tier::ChunkedSlab: live slot exceeded allocated chunk backing");
    }
    return need_end <= allocated_bytes_;
}

void ChunkedSlab::release_all_chunks_locked() noexcept {
    for (ChunkBuffer& chunk : chunks_) chunk = {};
    allocated_chunks_ = 0;
    allocated_bytes_ = 0;
    pin_clamped_ = false;
    pin_clamped_until_ = {};
    slab_.restore_budget(initial_budget_bytes_);
}

std::optional<SlabAllocation> ChunkedSlab::ensure_backing_and_alloc_locked(
    std::unique_lock<std::mutex>& lock, Entry& entry, std::size_t total_bytes,
    std::vector<SlabEvicted>* evicted_out, uint64_t protected_id, bool restorable) {
    for (;;) {
        pin_cv_.wait(lock, [&] { return !pin_in_flight_; });
        (void)maybe_clear_pin_clamp_locked();
        const auto need_end =
            slab_.plan_alloc_end_bytes(entry, total_bytes, protected_id, restorable);
        if (!need_end.has_value()) return std::nullopt;
        if (*need_end <= allocated_bytes_) {
            auto alloc = slab_.alloc(entry, total_bytes, evicted_out, protected_id, restorable);
            if (alloc.has_value()) {
                SEPPIA_CHECK(alloc->offset_bytes + alloc->aligned_bytes <= allocated_bytes_,
                             "tier::ChunkedSlab: allocation exceeded backed chunks");
            }
            return alloc;
        }
        if (pin_clamped_) return std::nullopt;
        (void)try_grow_backing_locked(lock, *need_end);
    }
}

void ChunkedSlab::slices_locked(std::size_t offset_bytes, std::size_t len_bytes,
                                std::vector<ByteSlice>& out) const {
    out.clear();
    if (len_bytes == 0) return;
    SEPPIA_CHECK(chunk_bytes_ > 0 && offset_bytes <= allocated_bytes_ &&
                     len_bytes <= allocated_bytes_ - offset_bytes,
                 "tier::ChunkedSlab: slice range exceeds backed chunks");
    std::size_t cursor = offset_bytes;
    std::size_t remaining = len_bytes;
    while (remaining > 0) {
        const std::size_t idx = cursor / chunk_bytes_;
        const std::size_t in_chunk = cursor % chunk_bytes_;
        SEPPIA_CHECK(idx < allocated_chunks_ && chunks_[idx].data != nullptr,
                     "tier::ChunkedSlab: unallocated chunk access");
        const std::size_t avail = chunk_size_for(idx) - in_chunk;
        const std::size_t take = std::min(remaining, avail);
        out.push_back(ByteSlice{chunks_[idx].data + in_chunk, take, chunks_[idx].is_pinned});
        cursor += take;
        remaining -= take;
    }
}

void ChunkedSlab::slices_const_locked(std::size_t offset_bytes, std::size_t len_bytes,
                                      std::vector<std::span<const std::byte>>& out) const {
    out.clear();
    if (len_bytes == 0) return;
    SEPPIA_CHECK(chunk_bytes_ > 0 && offset_bytes <= allocated_bytes_ &&
                     len_bytes <= allocated_bytes_ - offset_bytes,
                 "tier::ChunkedSlab: const slice range exceeds backed chunks");
    std::size_t cursor = offset_bytes;
    std::size_t remaining = len_bytes;
    while (remaining > 0) {
        const std::size_t idx = cursor / chunk_bytes_;
        const std::size_t in_chunk = cursor % chunk_bytes_;
        SEPPIA_CHECK(idx < allocated_chunks_ && chunks_[idx].data != nullptr,
                     "tier::ChunkedSlab: unallocated const chunk access");
        const std::size_t avail = chunk_size_for(idx) - in_chunk;
        const std::size_t take = std::min(remaining, avail);
        out.emplace_back(chunks_[idx].data + in_chunk, take);
        cursor += take;
        remaining -= take;
    }
}

void ChunkedSlab::copy_from_bytes_locked(std::size_t offset_bytes,
                                         std::span<const std::byte> src) const {
    if (src.empty()) return;
    std::vector<ByteSlice> slices;
    slices_locked(offset_bytes, src.size(), slices);
    std::size_t copied = 0;
    for (const ByteSlice& slice : slices) {
        std::memcpy(slice.ptr, src.data() + copied, slice.bytes);
        copied += slice.bytes;
    }
}

void ChunkedSlab::copy_to_bytes_locked(std::size_t offset_bytes,
                                       std::span<std::byte> dst) const {
    if (dst.empty()) return;
    std::vector<ByteSlice> slices;
    slices_locked(offset_bytes, dst.size(), slices);
    std::size_t copied = 0;
    for (const ByteSlice& slice : slices) {
        std::memcpy(dst.data() + copied, slice.ptr, slice.bytes);
        copied += slice.bytes;
    }
}

ChunkedHostStore::ChunkedHostStore(std::size_t budget_bytes, std::size_t chunk_bytes,
                                   AllocChunkFn alloc_chunk, std::unique_ptr<Store> spill_tier,
                                   std::size_t align_bytes,
                                   std::chrono::milliseconds pin_clamp_cooldown)
    : chunks_(budget_bytes, chunk_bytes, std::move(alloc_chunk), align_bytes, pin_clamp_cooldown),
      spill_tier_(std::move(spill_tier)) {}

uint64_t ChunkedHostStore::handle_for_host_locked(uint64_t inner_id) const {
    if (inner_id == 0) return 0;
    if (const auto it = host_handles_.find(inner_id); it != host_handles_.end()) {
        return it->second;
    }
    const uint64_t ext_id = next_handle_id_++;
    host_handles_.emplace(inner_id, ext_id);
    handles_.emplace(ext_id, HandleTarget{Location::host_ram, inner_id});
    return ext_id;
}

uint64_t ChunkedHostStore::handle_for_disk_locked(uint64_t inner_id) const {
    if (inner_id == 0) return 0;
    if (const auto it = disk_handles_.find(inner_id); it != disk_handles_.end()) {
        return it->second;
    }
    const uint64_t ext_id = next_handle_id_++;
    disk_handles_.emplace(inner_id, ext_id);
    handles_.emplace(ext_id, HandleTarget{Location::disk, inner_id});
    return ext_id;
}

std::optional<ChunkedHostStore::HandleTarget> ChunkedHostStore::resolve_handle_locked(
    uint64_t ext_id) const noexcept {
    if (ext_id == 0) return std::nullopt;
    const auto it = handles_.find(ext_id);
    if (it == handles_.end()) return std::nullopt;
    return it->second;
}

void ChunkedHostStore::forget_host_slot_locked(uint64_t inner_id, bool push_evicted) {
    const auto it = host_handles_.find(inner_id);
    if (it == host_handles_.end()) return;
    const uint64_t ext_id = it->second;
    host_handles_.erase(it);
    handles_.erase(ext_id);
    if (push_evicted) push_evicted_id_bounded(evicted_ids_, ext_id);
}

void ChunkedHostStore::forget_disk_slot_locked(uint64_t inner_id, bool push_evicted) {
    const auto it = disk_handles_.find(inner_id);
    if (it == disk_handles_.end()) return;
    const uint64_t ext_id = it->second;
    disk_handles_.erase(it);
    handles_.erase(ext_id);
    if (push_evicted) push_evicted_id_bounded(evicted_ids_, ext_id);
}

void ChunkedHostStore::evict_superseded_host_locked(uint64_t keep_inner_id,
                                                    const Entry& committed_entry,
                                                    uint64_t host_protected) {
    std::vector<uint64_t> superseded_ids;
    for (const SlabAllocation& a : chunks_.slab().list_mru()) {
        if (a.id == keep_inner_id || a.id == host_protected || !a.meta) continue;
        if (chunks_.slab().pin_count(a.id) > 0) continue;
        if (is_superseded_by(a.meta->entry, committed_entry)) {
            superseded_ids.push_back(a.id);
        }
    }
    for (uint64_t sid : superseded_ids) {
        drain_slot_locked(sid);
        if (chunks_.slab().free(sid).has_value()) {
            forget_host_slot_locked(sid, true);
        }
    }
}

Kind ChunkedHostStore::kind() const noexcept {
    return spill_tier_ ? Kind::host_and_disk : Kind::host_ram;
}

std::optional<PrefixMatch> ChunkedHostStore::find_prefix(
    std::span<const int32_t> prompt, int min_tokens, uint64_t tenant_ns,
    std::span<const ImageDigest> images) const {
    std::lock_guard lock(chunks_.mutex());
    std::optional<PrefixMatch> best =
        chunks_.slab().find_prefix(prompt, min_tokens, tenant_ns, images);
    if (best.has_value()) {
        best->id = handle_for_host_locked(best->id);
    }
    if (spill_tier_) {
        if (auto disk = spill_tier_->find_prefix(prompt, min_tokens, tenant_ns, images)) {
            disk->id = handle_for_disk_locked(disk->id);
            if (!best || disk->matched_tokens > best->matched_tokens) best = disk;
        }
    }
    return best;
}

std::shared_ptr<const Meta> ChunkedHostStore::meta(uint64_t id) const {
    std::lock_guard lock(chunks_.mutex());
    const auto it = handles_.find(id);
    if (it == handles_.end()) return nullptr;
    HandleTarget& target = it->second;
    std::shared_ptr<const Meta> inner;
    if (target.location == Location::disk) {
        if (!spill_tier_) {
            target.inner_meta.reset();
            target.cached_meta.reset();
            return nullptr;
        }
        inner = spill_tier_->meta(target.inner_id);
    } else {
        inner = chunks_.slab().meta(target.inner_id);
    }
    if (!inner) {
        target.inner_meta.reset();
        target.cached_meta.reset();
        return nullptr;
    }
    if (target.inner_meta.get() == inner.get() && target.cached_meta != nullptr) {
        return target.cached_meta;
    }
    auto tagged = std::make_shared<Meta>(*inner);
    tagged->id = id;
    target.inner_meta = std::move(inner);
    target.cached_meta = tagged;
    return tagged;
}

std::optional<uint64_t> ChunkedHostStore::park(Entry, std::span<const ConstDeviceSpan>, Stream,
                                               uint64_t) {
    throw std::runtime_error(
        "tier::ChunkedHostStore::park: CUDA device transfer requires CUDA host tier");
}

bool ChunkedHostStore::restore(uint64_t, std::span<const DeviceSpan>, Stream) {
    throw std::runtime_error(
        "tier::ChunkedHostStore::restore: CUDA device transfer requires CUDA host tier");
}

std::optional<uint64_t> ChunkedHostStore::park_bytes(Entry entry, std::span<const std::byte> blob,
                                                     uint64_t protected_id) {
    std::unique_lock lock(chunks_.mutex());
    const auto prot = resolve_handle_locked(protected_id);
    const uint64_t host_protected =
        (prot.has_value() && prot->location == Location::host_ram) ? prot->inner_id : 0;
    const uint64_t disk_protected =
        (prot.has_value() && prot->location == Location::disk) ? prot->inner_id : 0;

    auto spill_direct_to_disk = [&]() -> std::optional<uint64_t> {
        if (!spill_tier_) return std::nullopt;
        Store* const spill = spill_tier_.get();
        lock.unlock();
        auto disk_id = spill->park_bytes(std::move(entry), blob, disk_protected);
        lock.lock();
        if (!disk_id.has_value()) return std::nullopt;
        return handle_for_disk_locked(*disk_id);
    };

    if (blob.size() > chunks_.max_budget_bytes()) {
        return spill_direct_to_disk();
    }

    auto alloc =
        alloc_with_spill_locked(lock, entry, blob.size(), host_protected, disk_protected, false);
    if (!alloc) {
        return spill_direct_to_disk();
    }
    SlotFreeGuard rollback{chunks_.slab(), alloc->id};
    if (!blob.empty()) chunks_.copy_from_bytes_locked(alloc->offset_bytes, blob);
    chunks_.slab().commit_resident(alloc->id);
    rollback.slot_id = 0;
    if (alloc->meta) {
        evict_superseded_host_locked(alloc->id, alloc->meta->entry, host_protected);
    }
    return handle_for_host_locked(alloc->id);
}

bool ChunkedHostStore::restore_bytes(uint64_t id, std::span<std::byte> out_blob) {
    std::lock_guard lock(chunks_.mutex());
    const auto target = resolve_handle_locked(id);
    if (!target.has_value()) return false;
    if (target->location == Location::disk) {
        return spill_tier_ ? spill_tier_->restore_bytes(target->inner_id, out_blob) : false;
    }
    const auto alloc = chunks_.slab().lookup(target->inner_id);
    if (!alloc) return false;
    if (out_blob.size() != alloc->payload_bytes) {
        throw std::invalid_argument(
            "tier::ChunkedHostStore::restore_bytes: out_blob size mismatch payload_bytes");
    }
    sync_slot_locked(target->inner_id);
    if (alloc->payload_bytes > 0) chunks_.copy_to_bytes_locked(alloc->offset_bytes, out_blob);
    chunks_.slab().touch(target->inner_id);
    return true;
}

std::optional<uint64_t> ChunkedHostStore::park_chunked(Entry entry, std::size_t total_bytes,
                                                       const ChunkWriter& write_chunk,
                                                       Stream stream, uint64_t protected_id) {
    std::unique_lock lock(chunks_.mutex());
    const auto prot = resolve_handle_locked(protected_id);
    const uint64_t host_protected =
        (prot.has_value() && prot->location == Location::host_ram) ? prot->inner_id : 0;
    const uint64_t disk_protected =
        (prot.has_value() && prot->location == Location::disk) ? prot->inner_id : 0;

    auto spill_direct_to_disk = [&]() -> std::optional<uint64_t> {
        if (!spill_tier_) return std::nullopt;
        Store* const spill = spill_tier_.get();
        lock.unlock();
        auto disk_id =
            spill->park_chunked(std::move(entry), total_bytes, write_chunk, stream, disk_protected);
        lock.lock();
        if (!disk_id.has_value()) return std::nullopt;
        return handle_for_disk_locked(*disk_id);
    };

    if (total_bytes > chunks_.max_budget_bytes()) {
        return spill_direct_to_disk();
    }

    auto alloc =
        alloc_with_spill_locked(lock, entry, total_bytes, host_protected, disk_protected, false);
    if (!alloc) {
        return spill_direct_to_disk();
    }
    struct SlabSlotGuard {
        ChunkedHostStore& store;
        Slab& slab;
        uint64_t slot_id = 0;
        Stream stream = nullptr;
        bool dma_started = false;
        ~SlabSlotGuard() noexcept {
            if (slot_id != 0) {
                if (dma_started) store.drain_stream_noexcept(stream);
                store.drain_slot_locked(slot_id);
                (void)slab.free(slot_id);
            }
        }
    } guard{*this, chunks_.slab(), alloc->id, stream, false};

    std::vector<ByteSlice> slices;
    chunks_.slices_locked(alloc->offset_bytes, total_bytes, slices);

    std::size_t offset_bytes = 0;
    for (const ByteSlice& slice : slices) {
        guard.dma_started = true;
        if (!write_chunk(offset_bytes, slice.bytes, slice.ptr, slice.is_pinned, stream)) {
            return std::nullopt;
        }
        offset_bytes += slice.bytes;
    }
    record_slot_locked(alloc->id, stream);
    chunks_.slab().commit_resident(alloc->id);
    guard.slot_id = 0;
    if (alloc->meta) {
        evict_superseded_host_locked(alloc->id, alloc->meta->entry, host_protected);
    }
    return handle_for_host_locked(alloc->id);
}

bool ChunkedHostStore::restore_chunked(uint64_t id, std::size_t total_bytes,
                                       const ChunkReader& read_chunk, Stream stream,
                                       CancelToken cancel, bool requires_host_visible_sync) {
    if (cancel.is_requested()) return false;
    std::unique_lock lock(chunks_.mutex());
    const auto target = resolve_handle_locked(id);
    if (!target.has_value()) return false;
    if (target->location == Location::disk) {
        if (!spill_tier_) return false;
        const uint64_t disk_id = target->inner_id;
        const auto disk_meta = spill_tier_->meta(disk_id);
        if (!disk_meta) return false;
        if (total_bytes != disk_meta->payload_bytes) {
            throw std::invalid_argument(
                "tier::ChunkedHostStore::restore: dst bytes mismatch payload_bytes");
        }
        Entry promoted = disk_meta->entry;
        auto alloc =
            (total_bytes <= chunks_.max_budget_bytes())
                ? alloc_with_spill_locked(lock, promoted, total_bytes, 0, disk_id, false)
                : std::nullopt;
        if (alloc) {
            SlotFreeGuard pre_pin_rollback{chunks_.slab(), alloc->id};
            SlabPinGuard pin_guard(chunks_.slab(), alloc->id);
            if (!pin_guard) return false;
            std::vector<ByteSlice> slices;
            chunks_.slices_locked(alloc->offset_bytes, total_bytes, slices);
            pre_pin_rollback.slot_id = 0;
            lock.unlock();

            struct PromoteRollbackGuard {
                ChunkedHostStore& store;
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
                        if (dma_started) store.drain_stream_noexcept(stream);
                        lock.lock();
                        store.drain_slot_locked(slot_id);
                        pin.reset();
                        if (slot_id != 0) (void)slab.free(slot_id);
                        cv.notify_all();
                    }
                }
            } promote_guard{*this,     lock,      chunks_.pin_cv(), chunks_.slab(),
                            pin_guard, alloc->id, stream,           false,
                            false};

            std::size_t slice_idx = 0;
            std::size_t slice_off = 0;
            std::size_t copied = 0;
            const bool ok = spill_tier_->restore_chunked(
                disk_id, total_bytes,
                [&](std::size_t offset_bytes, std::size_t chunk_bytes, const std::byte* host_src,
                    bool, Stream s) {
                    if (cancel.is_requested()) return false;
                    if (s != stream || !host_src || offset_bytes != copied || chunk_bytes == 0 ||
                        chunk_bytes > total_bytes - copied) {
                        throw std::invalid_argument(
                            "tier::ChunkedHostStore: invalid promotion chunk");
                    }
                    std::size_t rem = chunk_bytes;
                    std::size_t src_off = 0;
                    while (rem > 0) {
                        SEPPIA_CHECK(slice_idx < slices.size(),
                                     "tier::ChunkedHostStore: promotion slice overrun");
                        ByteSlice& dst = slices[slice_idx];
                        const std::size_t take = std::min(rem, dst.bytes - slice_off);
                        std::memcpy(dst.ptr + slice_off, host_src + src_off, take);
                        copied += take;
                        src_off += take;
                        slice_off += take;
                        rem -= take;
                        if (slice_off == dst.bytes) {
                            ++slice_idx;
                            slice_off = 0;
                        }
                    }
                    return !cancel.is_requested();
                },
                stream, cancel, requires_host_visible_sync);
            if (!ok || cancel.is_requested()) return false;
            if (copied != total_bytes) {
                throw std::invalid_argument("tier::ChunkedHostStore: incomplete promotion");
            }

            std::size_t global_off = 0;
            for (const ByteSlice& slice : slices) {
                for (std::size_t in_slice = 0; in_slice < slice.bytes;) {
                    if (cancel.is_requested()) return false;
                    const std::size_t take =
                        std::min(k_restore_subchunk_bytes, slice.bytes - in_slice);
                    promote_guard.dma_started = true;
                    if (!read_chunk(global_off, take, slice.ptr + in_slice, slice.is_pinned,
                                    stream)) {
                        return false;
                    }
                    in_slice += take;
                    global_off += take;
                }
            }
            if (cancel.is_requested()) return false;

            lock.lock();
            const auto after_meta = spill_tier_->meta(disk_id);
            if ((after_meta && after_meta != disk_meta) || cancel.is_requested()) return false;
            record_slot_locked(alloc->id, stream);
            chunks_.slab().commit_resident(alloc->id);
            (void)handle_for_host_locked(alloc->id);
            pin_guard.reset();
            promote_guard.committed = true;
            chunks_.pin_cv().notify_all();
            return true;
        }
        Store* const spill = spill_tier_.get();
        lock.unlock();
        if (!spill->restore_chunked(disk_id, total_bytes, read_chunk, stream, cancel,
                                    requires_host_visible_sync) ||
            cancel.is_requested()) {
            return false;
        }
        const auto after_meta = spill->meta(disk_id);
        return !after_meta || after_meta == disk_meta;
    }

    const uint64_t host_id = target->inner_id;
    const auto alloc = chunks_.slab().lookup(host_id);
    if (!alloc) return false;
    if (total_bytes != alloc->payload_bytes) {
        throw std::invalid_argument(
            "tier::ChunkedHostStore::restore: dst bytes mismatch payload_bytes");
    }
    SlabPinGuard pin_guard(chunks_.slab(), host_id);
    if (!pin_guard) return false;
    if (requires_host_visible_sync) {
        sync_slot_locked(host_id);
    } else {
        wait_slot_locked(host_id, stream);
    }
    std::vector<ByteSlice> slices;
    chunks_.slices_locked(alloc->offset_bytes, total_bytes, slices);
    lock.unlock();

    struct UnlockPinGuard {
        ChunkedHostStore& store;
        std::unique_lock<std::mutex>& lock;
        std::condition_variable& cv;
        SlabPinGuard& pin;
        Stream stream;
        bool committed = false;
        bool dma_started = false;
        ~UnlockPinGuard() noexcept {
            if (!committed) {
                if (lock.owns_lock()) lock.unlock();
                if (dma_started) store.drain_stream_noexcept(stream);
                lock.lock();
                pin.reset();
                cv.notify_all();
            }
        }
    } unpin_guard{*this, lock, chunks_.pin_cv(), pin_guard, stream, false, false};

    std::size_t global_off = 0;
    for (const ByteSlice& slice : slices) {
        for (std::size_t in_slice = 0; in_slice < slice.bytes;) {
            if (cancel.is_requested()) return false;
            const std::size_t take = std::min(k_restore_subchunk_bytes, slice.bytes - in_slice);
            unpin_guard.dma_started = true;
            if (!read_chunk(global_off, take, slice.ptr + in_slice, slice.is_pinned, stream)) {
                return false;
            }
            in_slice += take;
            global_off += take;
        }
    }
    if (cancel.is_requested()) return false;

    lock.lock();
    if (cancel.is_requested()) return false;
    record_slot_locked(host_id, stream);
    chunks_.slab().touch(host_id);
    pin_guard.reset();
    unpin_guard.committed = true;
    chunks_.pin_cv().notify_all();
    return true;
}

void ChunkedHostStore::remove(uint64_t id) {
    std::unique_lock lock(chunks_.mutex());
    const auto target = resolve_handle_locked(id);
    if (!target.has_value()) return;
    if (target->location == Location::disk) {
        const uint64_t disk_id = target->inner_id;
        forget_disk_slot_locked(disk_id, false);
        if (spill_tier_) spill_tier_->remove(disk_id);
        return;
    }
    const uint64_t host_id = target->inner_id;
    chunks_.pin_cv().wait(lock, [&] { return chunks_.slab().pin_count(host_id) == 0; });
    drain_slot_locked(host_id);
    if (chunks_.slab().free(host_id).has_value()) {
        forget_host_slot_locked(host_id, true);
    }
}

void ChunkedHostStore::clear(TierMask mask) {
    std::unique_lock lock(chunks_.mutex());
    if (has_tier(mask, TierMask::l2_ram)) {
        chunks_.pin_cv().wait(lock, [&] {
            return !chunks_.has_pin_in_flight_locked() && !chunks_.slab().has_pinned_slots();
        });
        drain_all_slots_locked();
        for (const SlabEvicted& ev : chunks_.slab().clear()) {
            forget_host_slot_locked(ev.id, true);
        }
        chunks_.release_all_chunks_locked();
    }
    if (spill_tier_ && has_tier(mask, TierMask::l3_disk)) {
        spill_tier_->clear(mask);
        std::vector<uint64_t> stale_disk_ids;
        stale_disk_ids.reserve(disk_handles_.size());
        for (const auto& [inner, _] : disk_handles_) stale_disk_ids.push_back(inner);
        for (uint64_t inner : stale_disk_ids) forget_disk_slot_locked(inner, true);
    }
}

Stats ChunkedHostStore::stats() const {
    std::lock_guard lock(chunks_.mutex());
    Stats s{};
    s.host = chunks_.slab().usage();
    s.host->allocated_bytes = chunks_.allocated_bytes_locked();
    if (spill_tier_) s.disk = spill_tier_->stats().disk;
    return s;
}

std::vector<std::shared_ptr<const Meta>> ChunkedHostStore::list_entries() const {
    std::lock_guard lock(chunks_.mutex());
    std::vector<std::shared_ptr<const Meta>> out;
    for (const SlabAllocation& a : chunks_.slab().list_mru()) {
        if (!a.meta) continue;
        auto tagged = std::make_shared<Meta>(*a.meta);
        tagged->id = handle_for_host_locked(a.id);
        out.push_back(std::move(tagged));
    }
    if (spill_tier_) {
        for (const auto& m : spill_tier_->list_entries()) {
            if (!m) continue;
            auto tagged = std::make_shared<Meta>(*m);
            tagged->id = handle_for_disk_locked(m->id);
            out.push_back(std::move(tagged));
        }
    }
    return out;
}

std::size_t ChunkedHostStore::flush_to_disk() {
    std::lock_guard lock(chunks_.mutex());
    if (!spill_tier_) return 0;
    std::size_t persisted = 0;
    std::vector<std::span<const std::byte>> spans;
    for (const SlabAllocation& a : chunks_.slab().list_mru()) {
        if (!a.meta) continue;
        sync_slot_locked(a.id);
        chunks_.slices_const_locked(a.offset_bytes, a.payload_bytes, spans);
        if (auto disk_id = spill_tier_->park_chunks(a.meta->entry, spans)) {
            (void)handle_for_disk_locked(*disk_id);
            ++persisted;
        }
    }
    return persisted;
}

void ChunkedHostStore::drain_evicted_ids(std::vector<uint64_t>& out) {
    std::vector<uint64_t> disk_evicted;
    {
        std::lock_guard lock(chunks_.mutex());
        if (spill_tier_) spill_tier_->drain_evicted_ids(disk_evicted);
        for (uint64_t did : disk_evicted) {
            forget_disk_slot_locked(did, true);
        }
        if (!evicted_ids_.empty()) {
            out.insert(out.end(), evicted_ids_.begin(), evicted_ids_.end());
            evicted_ids_.clear();
        }
    }
}

std::optional<SlabAllocation> ChunkedHostStore::alloc_with_spill_locked(
    std::unique_lock<std::mutex>& lock, Entry& entry, std::size_t total_bytes,
    uint64_t host_protected, uint64_t disk_protected, bool restorable) {
    for (;;) {
        chunks_.pin_cv().wait(lock, [&] { return !chunks_.has_pin_in_flight_locked(); });
        (void)chunks_.maybe_clear_pin_clamp_locked();
        const auto need_end =
            chunks_.slab().plan_alloc_end_bytes(entry, total_bytes, host_protected, restorable);
        if (!need_end.has_value()) return std::nullopt;
        if (*need_end > chunks_.allocated_bytes_locked()) {
            if (!chunks_.try_grow_backing_locked(lock, *need_end)) {
                const auto clamped_end = chunks_.slab().plan_alloc_end_bytes(
                    entry, total_bytes, host_protected, restorable);
                if (!clamped_end.has_value() || *clamped_end > chunks_.allocated_bytes_locked()) {
                    return std::nullopt;
                }
            }
            continue;
        }
        if (spill_tier_ && !chunks_.slab().has_gap_without_eviction(total_bytes)) {
            uint64_t superseded_id = 0;
            for (const SlabAllocation& a : chunks_.slab().list_mru()) {
                if (a.id == host_protected || chunks_.slab().pin_count(a.id) > 0 || !a.meta) {
                    continue;
                }
                if (is_superseded_by(a.meta->entry, entry)) {
                    superseded_id = a.id;
                    break;
                }
            }
            if (superseded_id != 0) {
                drain_slot_locked(superseded_id);
                if (chunks_.slab().free(superseded_id).has_value()) {
                    forget_host_slot_locked(superseded_id, true);
                }
                continue;
            }
            if (const auto victim = chunks_.slab().pick_lru_victim(host_protected)) {
                const bool superseded =
                    victim->meta && is_superseded_by(victim->meta->entry, entry);
                if (superseded) {
                    drain_slot_locked(victim->id);
                    if (chunks_.slab().free(victim->id).has_value()) {
                        forget_host_slot_locked(victim->id, true);
                    }
                    continue;
                }
                {
                    SlabPinGuard pin(chunks_.slab(), victim->id);
                    if (pin) {
                        sync_slot_locked(victim->id);
                        std::vector<std::span<const std::byte>> spans;
                        chunks_.slices_const_locked(victim->offset_bytes, victim->payload_bytes,
                                                    spans);
                        const Entry victim_entry = victim->meta->entry;
                        Store* const spill = spill_tier_.get();
                        std::optional<uint64_t> spilled_id;
                        {
                            struct SpillRelockGuard {
                                std::unique_lock<std::mutex>& lock;
                                SlabPinGuard& pin;
                                std::condition_variable& cv;
                                ~SpillRelockGuard() noexcept {
                                    if (!lock.owns_lock()) lock.lock();
                                    pin.reset();
                                    cv.notify_all();
                                }
                            } relock{lock, pin, chunks_.pin_cv()};
                            lock.unlock();
                            spilled_id = spill->park_chunks(victim_entry, spans, disk_protected);
                        }
                        if (spilled_id.has_value()) {
                            (void)handle_for_disk_locked(*spilled_id);
                        }
                        drain_slot_locked(victim->id);
                        if (chunks_.slab().free(victim->id).has_value()) {
                            forget_host_slot_locked(victim->id, true);
                            perf::state().note("tier_lru_evict",
                                               "host KV parking evicted LRU conversation",
                                               perf::NoteSeverity::info);
                        }
                        continue;
                    }
                }
            }
        }
        std::vector<SlabEvicted> evicted;
        auto alloc =
            chunks_.slab().alloc(entry, total_bytes, &evicted, host_protected, restorable);
        if (alloc.has_value()) {
            SEPPIA_CHECK(alloc->offset_bytes + alloc->aligned_bytes <=
                             chunks_.allocated_bytes_locked(),
                         "tier::ChunkedHostStore: allocation exceeded backed chunks");
        }
        drain_evicted_locked(evicted);
        return alloc;
    }
}

void ChunkedHostStore::drain_evicted_locked(const std::vector<SlabEvicted>& evicted) {
    for (const SlabEvicted& ev : evicted) {
        forget_host_slot_locked(ev.id, true);
        drain_slot_locked(ev.id);
        if (!ev.superseded) {
            perf::state().note("tier_lru_evict", "host KV parking evicted LRU conversation",
                               perf::NoteSeverity::info);
        }
    }
}

}  // namespace seppia::tier
