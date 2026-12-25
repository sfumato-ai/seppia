#include "core/vmm.h"

#include "core/capacity.h"
#include "core/checked.h"
#include "core/cuda_check.h"
#include "core/math.h"

#include <algorithm>
#include <utility>

namespace seppia::cuda {

void VmmReservoir::set_max_bytes(std::size_t max_bytes) noexcept {
    std::lock_guard lock(mu_);
    max_bytes_ = max_bytes;
    if (max_bytes_ > 0 && cached_bytes_ > max_bytes_) {
        trim_locked(max_bytes_);
    }
}

void VmmReservoir::deposit(std::vector<VmmChunk> chunks) noexcept {
    std::lock_guard lock(mu_);
    for (VmmChunk& chunk : chunks) {
        if (!chunk || chunk.bytes == 0) continue;
        if (max_bytes_ > 0 && chunk.bytes > max_bytes_) {
            chunk.reset();
            continue;
        }
        cached_bytes_ += chunk.bytes;
        pool_.push_back(std::move(chunk));
        ++deposits_;
    }
    if (max_bytes_ > 0 && cached_bytes_ > max_bytes_) {
        trim_locked(max_bytes_);
    }
}

std::vector<VmmChunk> VmmReservoir::acquire(int device, std::size_t target_bytes,
                                            std::size_t granularity_bytes) {
    std::vector<VmmChunk> out;
    if (target_bytes == 0 || granularity_bytes == 0) return out;

    std::lock_guard lock(mu_);
    out.reserve(std::min(pool_.size(), target_bytes / granularity_bytes));
    take_compatible(std::span(pool_), device, target_bytes, granularity_bytes, [&](std::size_t i) {
        cached_bytes_ -= pool_[i].bytes;
        out.push_back(std::move(pool_[i]));
        ++hits_;
    });
    std::erase_if(pool_, [](const auto& chunk) { return !chunk; });
    if (out.empty()) ++misses_;
    return out;
}

std::vector<VmmChunk> VmmReservoir::take_all() {
    std::lock_guard lock(mu_);
    cached_bytes_ = 0;
    return std::exchange(pool_, {});
}

void VmmReservoir::trim_locked(std::size_t target_bytes) noexcept {
    std::size_t erase_n = 0;
    while (erase_n < pool_.size() && cached_bytes_ > target_bytes) {
        cached_bytes_ -= pool_[erase_n].bytes;
        pool_[erase_n].reset();
        ++erase_n;
    }
    if (erase_n > 0) {
        pool_.erase(pool_.begin(), pool_.begin() + static_cast<std::ptrdiff_t>(erase_n));
    }
}

std::size_t VmmReservoir::trim(std::size_t target_bytes) noexcept {
    std::lock_guard lock(mu_);
    const std::size_t before = cached_bytes_;
    trim_locked(target_bytes);
    return before - cached_bytes_;
}

void VmmReservoir::clear() noexcept { (void)trim(0); }

std::size_t VmmReservoir::cached_bytes() const noexcept {
    std::lock_guard lock(mu_);
    return cached_bytes_;
}

std::size_t VmmReservoir::chunk_count() const noexcept {
    std::lock_guard lock(mu_);
    return pool_.size();
}

std::size_t VmmReservoir::max_bytes() const noexcept {
    std::lock_guard lock(mu_);
    return max_bytes_;
}

VmmReservoirStats VmmReservoir::stats() const noexcept {
    std::lock_guard lock(mu_);
    return VmmReservoirStats{cached_bytes_, pool_.size(), hits_, misses_, deposits_};
}

void transfer_vmm(std::span<Heap* const> heaps, std::span<const VmmTarget> targets,
                  std::vector<VmmChunk>& pool) {
    if (heaps.size() != targets.size()) throw std::logic_error("incomplete VMM plan");
    const auto n = heaps.size();
    std::vector<std::vector<VmmChunk>> chunks(n);
    std::vector<std::size_t> before(n);
    std::size_t capacity = pool.size();
    for (std::size_t i = 0; i < n; ++i) {
        auto* heap = heaps[i];
        const auto& t = targets[i];
        if (!heap || heap->is_fallback()) {
            if (t.donated || t.cold || !t.borrowed.empty()) {
                throw std::logic_error("unbacked VMM transfer");
            }
            continue;
        }
        before[i] = heap->mapped_bytes();
        capacity = checked::add(capacity, t.donated);
        const auto gran = heap->granularity_bytes();
        if (t.bytes > heap->reserved_bytes() || t.bytes < heap->used_bytes() ||
            !gran || t.cold % gran || t.bytes % gran ||
            (t.bytes < before[i]) != (t.donated != 0) ||
            (t.bytes > before[i]) != (t.cold != 0 || !t.borrowed.empty())) {
            throw std::logic_error("invalid VMM transfer extent");
        }
        chunks[i].reserve(std::max(t.donated, checked::add(t.borrowed.size(), t.cold / gran)));
        chunks[i].resize(t.borrowed.size());
        for (auto bytes = t.cold; bytes; bytes -= gran) {
            chunks[i].emplace_back(gran, heap->device());
        }
    }
    pool.reserve(capacity);
    std::vector<admission::Resource> cold_resources;
    for (std::size_t i = 0; i < n; ++i) {
        if (targets[i].cold == 0 || !heaps[i]) continue;
        const admission::Resource res{admission::ResourceKind::device, heaps[i]->device()};
        if (std::ranges::find(cold_resources, res) == cold_resources.end()) {
            cold_resources.push_back(res);
        }
    }
    if (!cold_resources.empty()) {
        memory_ledger().verify(cold_resources);
    }
    const auto cached = pool.size();
    std::size_t bound = 0;
    std::vector<int> synced_devices;
    auto record_wddm_device = [&](int dev) {
        if (!detail::is_wddm_device(dev)) return;
        if (std::ranges::find(synced_devices, dev) == synced_devices.end()) {
            synced_devices.push_back(dev);
        }
    };
    try {
        for (std::size_t i = 0; i < n; ++i) {
            if (!targets[i].donated) continue;
            const auto keep = targets[i].bytes;
            auto tail = heaps[i]->detach_tail_chunks(keep, before[i] - keep);
            if (tail.size() != targets[i].donated || heaps[i]->mapped_bytes() != keep) {
                heaps[i]->attach_tail_chunks(std::move(tail));
                throw std::logic_error("VMM donor changed after planning");
            }
            for (auto& chunk : tail) pool.push_back(std::move(chunk));
        }
        for (; bound < n; ++bound) {
            const auto& t = targets[bound];
            auto& stage = chunks[bound];
            if (stage.empty()) continue;
            for (std::size_t j = 0; j < t.borrowed.size(); ++j) {
                stage[j] = std::move(pool.at(t.borrowed[j]));
            }
            heaps[bound]->attach_tail_chunks(stage, false);
            record_wddm_device(heaps[bound]->device());
        }
        for (int dev : synced_devices) detail::sync_wddm_device(dev);
        for (std::size_t i = 0; i < n; ++i) {
            if (heaps[i] && !heaps[i]->is_fallback() && heaps[i]->mapped_bytes() != targets[i].bytes) {
                throw std::logic_error("VMM transfer extent mismatch");
            }
        }
    } catch (...) {
        std::exception_ptr rollback_err;
        try {
            synced_devices.clear();
            for (std::size_t i = 0; i < n; ++i) {
                auto& stage = chunks[i];
                if (i < bound && heaps[i] && !heaps[i]->is_fallback() &&
                    heaps[i]->mapped_bytes() > before[i]) {
                    try {
                        stage = heaps[i]->detach_tail_chunks(before[i],
                                                             heaps[i]->mapped_bytes() - before[i]);
                    } catch (...) {
                        if (!rollback_err) rollback_err = std::current_exception();
                    }
                }
                if (stage.empty()) continue;
                const auto& borrowed = targets[i].borrowed;
                for (std::size_t j = 0; j < borrowed.size() && j < stage.size(); ++j) {
                    if (stage[j]) pool.at(borrowed[j]) = std::move(stage[j]);
                }
                stage.clear();
            }
            std::size_t cursor = cached;
            for (std::size_t i = 0; i < n; ++i) {
                if (!heaps[i] || heaps[i]->is_fallback()) continue;
                if (heaps[i]->mapped_bytes() < before[i]) {
                    for (std::size_t j = 0; j < targets[i].donated && cursor < pool.size(); ++j) {
                        if (pool[cursor]) chunks[i].push_back(std::move(pool[cursor]));
                        ++cursor;
                    }
                    try {
                        heaps[i]->attach_tail_chunks(std::move(chunks[i]), false);
                        record_wddm_device(heaps[i]->device());
                    } catch (...) {
                        if (!rollback_err) rollback_err = std::current_exception();
                    }
                }
                if (!rollback_err && heaps[i]->mapped_bytes() != before[i]) {
                    rollback_err = std::make_exception_ptr(
                        std::logic_error("VMM transfer rollback failed"));
                }
            }
            for (int dev : synced_devices) {
                try {
                    detail::sync_wddm_device(dev);
                } catch (...) {
                    if (!rollback_err) rollback_err = std::current_exception();
                }
            }
            pool.resize(std::min(pool.size(), cached));
            std::erase_if(pool, [](const VmmChunk& c) { return !c; });
        } catch (const admission::Exhausted&) {
            pool.resize(std::min(pool.size(), cached));
            std::erase_if(pool, [](const VmmChunk& c) { return !c; });
            throw std::logic_error("could not restore VMM donor backing");
        }
        if (rollback_err) {
            try {
                std::rethrow_exception(rollback_err);
            } catch (const admission::Exhausted&) {
                throw std::logic_error("could not restore VMM donor backing");
            }
        }
        throw;
    }
}

void vmm_grow_elastic(Heap& heap, std::size_t target_bytes, VmmReservoir* reservoir,
                      std::size_t chunk_bytes) {
    const std::size_t prev_mapped = heap.mapped_bytes();
    if (target_bytes <= prev_mapped) return;
    if (reservoir != nullptr && !heap.is_fallback() && heap.base() != nullptr &&
        heap.granularity_bytes() > 0 && target_bytes <= heap.reserved_bytes()) {
        const std::size_t gran = heap.granularity_bytes();
        const std::size_t aligned_target = math::align_up(target_bytes, gran);
        if (aligned_target > heap.mapped_bytes()) {
            const std::size_t need = aligned_target - heap.mapped_bytes();
            std::vector<VmmChunk> warm = reservoir->acquire(heap.device(), need, gran);
            if (!warm.empty()) {
                try {
                    heap.attach_tail_chunks(warm);
                } catch (...) {
                    reservoir->deposit(std::move(warm));
                    throw;
                }
            }
        }
    }
    if (target_bytes > heap.mapped_bytes()) {
        try {
            try {
                heap.grow(target_bytes, chunk_bytes);
            } catch (const admission::Exhausted&) {
                if (reservoir == nullptr || reservoir->cached_bytes() == 0) throw;
                reservoir->clear();
                heap.grow(target_bytes, chunk_bytes);
            }
        } catch (...) {
            if (!heap.is_fallback() && heap.mapped_bytes() > prev_mapped) {
                try {
                    if (reservoir) {
                        reservoir->deposit(heap.detach_tail_chunks(
                            prev_mapped, heap.mapped_bytes() - prev_mapped));
                    } else {
                        heap.shrink(prev_mapped);
                    }
                } catch (...) {
                    try {
                        if (heap.mapped_bytes() > prev_mapped) heap.shrink(prev_mapped);
                    } catch (...) {
                    }
                }
            }
            throw;
        }
    }
}

std::size_t vmm_shrink_elastic(Heap& heap, std::size_t target_bytes, Stream drain_stream,
                               VmmReservoir* reservoir) {
    const std::size_t before = heap.mapped_bytes();
    const std::size_t floor_bytes = std::max(target_bytes, heap.used_bytes());
    if (heap.is_fallback() || before <= floor_bytes) return 0;

    if (drain_stream != nullptr) cuda::sync_setup(drain_stream);
    if (reservoir != nullptr && heap.base() != nullptr) {
        std::vector<VmmChunk> detached = heap.detach_tail_chunks(floor_bytes, before - floor_bytes);
        if (!detached.empty()) {
            reservoir->deposit(std::move(detached));
            return before - heap.mapped_bytes();
        }
    }
    heap.shrink(floor_bytes);
    return before - heap.mapped_bytes();
}

std::size_t grow_vmm_plane(Heap& heap, std::size_t total_bytes, std::size_t floor_bytes,
                           bool is_elastic, std::size_t elastic_chunk_bytes) {
    if (total_bytes == 0) return 0;
    heap.reserve(total_bytes);
    if (heap.is_fallback()) {
        heap.grow(total_bytes, total_bytes);
        return std::size_t{2} << 20;
    }
    const std::size_t gran = heap.granularity_bytes();
    const std::size_t aligned_total = math::align_up(total_bytes, gran);
    if (!is_elastic || floor_bytes >= aligned_total) {
        heap.grow(aligned_total, aligned_total, false);
        return gran;
    }
    const std::size_t want_tail =
        elastic_chunk_bytes > 0
            ? math::align_up(std::min(elastic_chunk_bytes, aligned_total), gran)
            : (aligned_total / 4u >= gran ? 4u * gran : aligned_total);
    const std::size_t tail_chunk = std::clamp(want_tail, gran, aligned_total);
    const std::size_t floor_handle_bytes = (floor_bytes / tail_chunk) * tail_chunk;
    const std::size_t prev_mapped = heap.mapped_bytes();
    try {
        if (floor_handle_bytes > 0) {
            heap.grow(floor_handle_bytes, floor_handle_bytes, false);
        }
        if (aligned_total > heap.mapped_bytes()) {
            heap.grow(aligned_total, tail_chunk, true);
        }
    } catch (...) {
        if (heap.mapped_bytes() > prev_mapped) {
            (void)cudaGetLastError();
            try {
                heap.shrink(prev_mapped);
            } catch (...) {
                memory_ledger().fail_cleanup("grow_vmm_plane rollback");
            }
        }
        throw;
    }
    return tail_chunk;
}

}  // namespace seppia::cuda
