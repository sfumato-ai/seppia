#pragma once

#include "seppia/tier.h"
#include "tier/state.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace seppia::tier {

struct SlabAllocation {
    uint64_t id = 0;
    std::size_t offset_bytes = 0;
    std::size_t payload_bytes = 0;
    std::size_t aligned_bytes = 0;
    std::shared_ptr<const Meta> meta;
};

struct SlabEvicted {
    uint64_t id = 0;
    std::size_t offset_bytes = 0;
    std::size_t payload_bytes = 0;
    std::size_t aligned_bytes = 0;
    std::shared_ptr<const Meta> meta;
    bool superseded = false;
};

class Slab {
  public:
    explicit Slab(std::size_t budget_bytes, std::size_t align_bytes = 256);

    std::optional<SlabAllocation> alloc(Entry& entry, std::size_t payload_bytes,
                                        std::vector<SlabEvicted>* evicted_out = nullptr,
                                        uint64_t protected_id = 0, bool restorable = true);
    std::optional<SlabAllocation> alloc(Entry&& entry, std::size_t payload_bytes,
                                        std::vector<SlabEvicted>* evicted_out = nullptr,
                                        uint64_t protected_id = 0, bool restorable = true) {
        return alloc(entry, payload_bytes, evicted_out, protected_id, restorable);
    }
    void commit_resident(uint64_t id) noexcept;
    bool contains_slot(uint64_t id) const noexcept;
    std::optional<SlabEvicted> free(uint64_t id);
    std::optional<SlabEvicted> evict_lru(uint64_t protected_id = 0);
    std::optional<SlabAllocation> pick_lru_victim(uint64_t protected_id = 0) const;
    bool has_gap_without_eviction(std::size_t payload_bytes) const;
    std::vector<SlabEvicted> clear();

    bool pin(uint64_t id) noexcept;
    void unpin(uint64_t id) noexcept;
    uint32_t pin_count(uint64_t id) const noexcept;
    bool has_pinned_slots() const noexcept;

    std::optional<PrefixMatch> find_prefix(std::span<const int32_t> prompt, int min_tokens,
                                           uint64_t tenant_ns = 0,
                                           std::span<const ImageDigest> images = {}) const;
    std::optional<SlabAllocation> lookup(uint64_t id) const;
    std::vector<SlabAllocation> list_mru() const;
    std::shared_ptr<const Meta> meta(uint64_t id) const;
    void touch(uint64_t id);

    Usage usage() const noexcept;
    std::size_t highest_live_end_bytes() const noexcept;
    bool shrink_budget(std::size_t new_budget_bytes) noexcept;
    void restore_budget(std::size_t new_budget_bytes) noexcept;
    std::optional<std::size_t> plan_alloc_end_bytes(const Entry& entry, std::size_t payload_bytes,
                                                    uint64_t protected_id = 0,
                                                    bool restorable = true) const;
    std::size_t budget_bytes() const noexcept { return budget_bytes_; }
    std::size_t align_bytes() const noexcept { return align_bytes_; }

  private:
    struct Slot {
        uint64_t id = 0;
        std::size_t offset_bytes = 0;
        std::size_t aligned_bytes = 0;
        uint64_t last_used_tick = 0;
        uint32_t in_flight_pins = 0;
        BlockState state = BlockState::staging;
        std::shared_ptr<const Meta> meta;
    };

    std::size_t align_size(std::size_t bytes) const noexcept;
    std::optional<std::size_t> find_gap(std::size_t need_bytes) const;
    bool can_fit_around_immobile(std::size_t need_bytes, uint64_t protected_id) const;
    SlabEvicted erase_at(std::size_t index, bool superseded);

    std::size_t budget_bytes_ = 0;
    std::size_t align_bytes_ = 256;
    std::size_t used_bytes_ = 0;
    uint64_t next_id_ = 1;
    uint64_t clock_ = 0;
    std::vector<Slot> slots_;
};

class SlabPin {
  public:
    SlabPin() noexcept = default;
    SlabPin(Slab& slab, uint64_t id) noexcept : slab_(&slab), id_(id) {
        if (!slab_->pin(id_)) {
            slab_ = nullptr;
            id_ = 0;
        }
    }
    ~SlabPin() noexcept { reset(); }

    SlabPin(const SlabPin&) = delete;
    SlabPin& operator=(const SlabPin&) = delete;
    SlabPin(SlabPin&& other) noexcept
        : slab_(other.slab_), id_(other.id_) {
        other.slab_ = nullptr;
        other.id_ = 0;
    }
    SlabPin& operator=(SlabPin&& other) noexcept {
        if (this != &other) {
            reset();
            slab_ = other.slab_;
            id_ = other.id_;
            other.slab_ = nullptr;
            other.id_ = 0;
        }
        return *this;
    }

    explicit operator bool() const noexcept { return slab_ != nullptr; }
    uint64_t id() const noexcept { return id_; }

    void reset() noexcept {
        if (slab_ != nullptr) {
            slab_->unpin(id_);
            slab_ = nullptr;
            id_ = 0;
        }
    }

  private:
    Slab* slab_ = nullptr;
    uint64_t id_ = 0;
};

}  // namespace seppia::tier
