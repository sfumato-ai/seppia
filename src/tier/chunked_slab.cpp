#include "tier/chunked_slab.h"

#include "core/admission.h"
#include "core/check.h"
#include "core/perf.h"
#include "tier/prefix.h"

#include <cstring>
#include <stdexcept>
#include <utility>

namespace seppia::tier {
namespace {

constexpr uint64_t k_spill_id_bit = uint64_t{1} << 63;
constexpr std::size_t k_restore_subchunk_bytes = std::size_t{16} << 20;
constexpr std::size_t k_max_pending_evicted_ids = 65536;

constexpr bool is_spill_id(uint64_t id) noexcept { return (id & k_spill_id_bit) != 0; }
constexpr uint64_t wrap_spill_id(uint64_t id) noexcept { return id | k_spill_id_bit; }
constexpr uint64_t unwrap_spill_id(uint64_t id) noexcept { return id & ~k_spill_id_bit; }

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

Kind ChunkedHostStore::kind() const noexcept {
    return spill_tier_ ? Kind::host_and_disk : Kind::host_ram;
}

std::optional<PrefixMatch> ChunkedHostStore::find_prefix(
    std::span<const int32_t> prompt, int min_tokens, uint64_t tenant_ns,
    std::span<const ImageDigest> images) const {
    std::lock_guard lock(chunks_.mutex());
    std::optional<PrefixMatch> best =
        chunks_.slab().find_prefix(prompt, min_tokens, tenant_ns, images);
    if (spill_tier_) {
        if (auto disk = spill_tier_->find_prefix(prompt, min_tokens, tenant_ns, images)) {
            disk->id = wrap_spill_id(disk->id);
            if (!best || disk->matched_tokens > best->matched_tokens) best = disk;
        }
    }
    return best;
}

std::shared_ptr<const Meta> ChunkedHostStore::meta(uint64_t id) const {
    std::lock_guard lock(chunks_.mutex());
    if (is_spill_id(id)) {
        if (!spill_tier_) return nullptr;
        auto m = spill_tier_->meta(unwrap_spill_id(id));
        if (!m) return nullptr;
        auto tagged = std::make_shared<Meta>(*m);
        tagged->id = id;
        return tagged;
    }
    return chunks_.slab().meta(id);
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
    const uint64_t host_protected = is_spill_id(protected_id) ? 0 : protected_id;
    const uint64_t disk_protected = is_spill_id(protected_id) ? unwrap_spill_id(protected_id) : 0;
    auto alloc = alloc_with_spill_locked(lock, entry, blob.size(), host_protected, disk_protected);
    if (!alloc) {
        if (spill_tier_) {
            Store* const spill = spill_tier_.get();
            lock.unlock();
            if (auto disk_id = spill->park_bytes(std::move(entry), blob, disk_protected)) {
                return wrap_spill_id(*disk_id);
            }
        }
        return std::nullopt;
    }
    SlotFreeGuard rollback{chunks_.slab(), alloc->id};
    if (!blob.empty()) chunks_.copy_from_bytes_locked(alloc->offset_bytes, blob);
    rollback.slot_id = 0;
    return alloc->id;
}

bool ChunkedHostStore::restore_bytes(uint64_t id, std::span<std::byte> out_blob) {
    std::lock_guard lock(chunks_.mutex());
    if (is_spill_id(id)) {
        return spill_tier_ ? spill_tier_->restore_bytes(unwrap_spill_id(id), out_blob) : false;
    }
    const auto alloc = chunks_.slab().lookup(id);
    if (!alloc) return false;
    if (out_blob.size() != alloc->payload_bytes) {
        throw std::invalid_argument(
            "tier::ChunkedHostStore::restore_bytes: out_blob size mismatch payload_bytes");
    }
    sync_slot_locked(id);
    if (alloc->payload_bytes > 0) chunks_.copy_to_bytes_locked(alloc->offset_bytes, out_blob);
    chunks_.slab().touch(id);
    return true;
}

std::optional<uint64_t> ChunkedHostStore::park_chunked(Entry entry, std::size_t total_bytes,
                                                       const ChunkWriter& write_chunk,
                                                       Stream stream, uint64_t protected_id) {
    std::unique_lock lock(chunks_.mutex());
    const uint64_t host_protected = is_spill_id(protected_id) ? 0 : protected_id;
    const uint64_t disk_protected = is_spill_id(protected_id) ? unwrap_spill_id(protected_id) : 0;
    auto alloc = alloc_with_spill_locked(lock, entry, total_bytes, host_protected, disk_protected);
    if (!alloc) {
        if (spill_tier_) {
            Store* const spill = spill_tier_.get();
            lock.unlock();
            if (auto disk_id = spill->park_chunked(std::move(entry), total_bytes, write_chunk,
                                                   stream, disk_protected)) {
                return wrap_spill_id(*disk_id);
            }
        }
        return std::nullopt;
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
    guard.slot_id = 0;
    return alloc->id;
}

bool ChunkedHostStore::restore_chunked(uint64_t id, std::size_t total_bytes,
                                       const ChunkReader& read_chunk, Stream stream,
                                       CancelToken cancel) {
    if (cancel.is_requested()) return false;
    std::unique_lock lock(chunks_.mutex());
    if (is_spill_id(id)) {
        if (!spill_tier_) return false;
        const uint64_t disk_id = unwrap_spill_id(id);
        const auto disk_meta = spill_tier_->meta(disk_id);
        if (!disk_meta) return false;
        if (total_bytes != disk_meta->payload_bytes) {
            throw std::invalid_argument(
                "tier::ChunkedHostStore::restore: dst bytes mismatch payload_bytes");
        }
        Entry promoted = disk_meta->entry;
        auto alloc = alloc_with_spill_locked(lock, promoted, total_bytes, 0, disk_id, false);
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
                        pin.reset();
                        if (slot_id != 0) (void)slab.free(slot_id);
                        cv.notify_all();
                    }
                }
            } promote_guard{*this,     lock,   chunks_.pin_cv(), chunks_.slab(),
                            pin_guard, alloc->id, stream,        false,          false};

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
                        promote_guard.dma_started = true;
                        if (!read_chunk(copied, take, dst.ptr + slice_off, dst.is_pinned, s)) {
                            return false;
                        }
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
                stream, cancel);
            if (!ok || cancel.is_requested()) return false;
            if (copied != total_bytes) {
                throw std::invalid_argument("tier::ChunkedHostStore: incomplete promotion");
            }

            lock.lock();
            const auto after_meta = spill_tier_->meta(disk_id);
            if ((after_meta && after_meta != disk_meta) || cancel.is_requested()) return false;
            record_slot_locked(alloc->id, stream);
            chunks_.slab().mark_restorable(alloc->id);
            pin_guard.reset();
            promote_guard.committed = true;
            chunks_.pin_cv().notify_all();
            return true;
        }
        Store* const spill = spill_tier_.get();
        lock.unlock();
        if (!spill->restore_chunked(disk_id, total_bytes, read_chunk, stream, cancel) ||
            cancel.is_requested()) {
            return false;
        }
        const auto after_meta = spill->meta(disk_id);
        return !after_meta || after_meta == disk_meta;
    }

    const auto alloc = chunks_.slab().lookup(id);
    if (!alloc) return false;
    if (total_bytes != alloc->payload_bytes) {
        throw std::invalid_argument(
            "tier::ChunkedHostStore::restore: dst bytes mismatch payload_bytes");
    }
    SlabPinGuard pin_guard(chunks_.slab(), id);
    if (!pin_guard) return false;
    wait_slot_locked(id, stream);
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
    record_slot_locked(id, stream);
    chunks_.slab().touch(id);
    pin_guard.reset();
    unpin_guard.committed = true;
    chunks_.pin_cv().notify_all();
    return true;
}

void ChunkedHostStore::remove(uint64_t id) {
    std::unique_lock lock(chunks_.mutex());
    if (is_spill_id(id)) {
        if (spill_tier_) spill_tier_->remove(unwrap_spill_id(id));
        return;
    }
    chunks_.pin_cv().wait(lock, [&] { return chunks_.slab().pin_count(id) == 0; });
    drain_slot_locked(id);
    if (chunks_.slab().free(id).has_value()) push_evicted_id_bounded(evicted_ids_, id);
}

void ChunkedHostStore::clear(TierMask mask) {
    std::unique_lock lock(chunks_.mutex());
    if (has_tier(mask, TierMask::l2_ram)) {
        chunks_.pin_cv().wait(lock, [&] {
            return !chunks_.has_pin_in_flight_locked() && !chunks_.slab().has_pinned_slots();
        });
        drain_all_slots_locked();
        for (const SlabEvicted& ev : chunks_.slab().clear()) {
            push_evicted_id_bounded(evicted_ids_, ev.id);
        }
        chunks_.release_all_chunks_locked();
    }
    if (spill_tier_ && has_tier(mask, TierMask::l3_disk)) spill_tier_->clear(mask);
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

std::size_t ChunkedHostStore::flush_to_disk() {
    std::lock_guard lock(chunks_.mutex());
    if (!spill_tier_) return 0;
    std::size_t persisted = 0;
    std::vector<std::span<const std::byte>> spans;
    for (const SlabAllocation& a : chunks_.slab().list_mru()) {
        if (!a.meta) continue;
        sync_slot_locked(a.id);
        chunks_.slices_const_locked(a.offset_bytes, a.payload_bytes, spans);
        if (spill_tier_->park_chunks(a.meta->entry, spans).has_value()) ++persisted;
    }
    return persisted;
}

void ChunkedHostStore::drain_evicted_ids(std::vector<uint64_t>& out) {
    std::vector<uint64_t> disk_evicted;
    {
        std::lock_guard lock(chunks_.mutex());
        if (!evicted_ids_.empty()) {
            out.insert(out.end(), evicted_ids_.begin(), evicted_ids_.end());
            evicted_ids_.clear();
        }
        if (spill_tier_) spill_tier_->drain_evicted_ids(disk_evicted);
    }
    for (uint64_t did : disk_evicted) out.push_back(wrap_spill_id(did));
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
            if (const auto victim = chunks_.slab().pick_lru_victim(host_protected)) {
                const bool superseded =
                    restorable && victim->meta && is_superseded_by(victim->meta->entry, entry);
                if (superseded) {
                    drain_slot_locked(victim->id);
                    if (chunks_.slab().free(victim->id).has_value()) {
                        push_evicted_id_bounded(evicted_ids_, victim->id);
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
                            (void)spill->park_chunks(victim_entry, spans, disk_protected);
                        }
                        drain_slot_locked(victim->id);
                        if (chunks_.slab().free(victim->id).has_value()) {
                            push_evicted_id_bounded(evicted_ids_, victim->id);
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
        push_evicted_id_bounded(evicted_ids_, ev.id);
        drain_slot_locked(ev.id);
        if (!ev.superseded) {
            perf::state().note("tier_lru_evict", "host KV parking evicted LRU conversation",
                               perf::NoteSeverity::info);
        }
    }
}

}  // namespace seppia::tier
