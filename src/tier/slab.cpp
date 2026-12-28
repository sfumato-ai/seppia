#include "tier/slab.h"

#include "core/fault.h"
#include "core/math.h"
#include "tier/prefix.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace seppia::tier {
namespace {

std::optional<std::size_t> find_gap_in_spans(
    std::vector<std::pair<std::size_t, std::size_t>>& spans, std::size_t need_bytes,
    std::size_t budget_bytes) noexcept {
    if (need_bytes == 0) return std::size_t{0};
    if (need_bytes > budget_bytes) return std::nullopt;
    std::sort(spans.begin(), spans.end());
    std::size_t cursor = 0;
    for (const auto& [off, len] : spans) {
        if (off >= cursor && off - cursor >= need_bytes) return cursor;
        cursor = std::max(cursor, off + len);
    }
    if (budget_bytes >= cursor && budget_bytes - cursor >= need_bytes) return cursor;
    return std::nullopt;
}

}  // namespace

Slab::Slab(std::size_t budget_bytes, std::size_t align_bytes)
    : budget_bytes_(budget_bytes), align_bytes_(align_bytes) {
    if (!math::is_pow2(align_bytes)) {
        throw std::invalid_argument("tier::Slab: alignment must be a power of two");
    }
}

std::size_t Slab::align_size(std::size_t bytes) const noexcept {
    if (bytes == 0) return 0;
    if (bytes > std::size_t(-1) - (align_bytes_ - 1)) return std::size_t(-1);
    return math::align_up(bytes, align_bytes_);
}

std::optional<std::size_t> Slab::find_gap(std::size_t need_bytes) const {
    if (need_bytes == 0) return std::size_t{0};
    if (need_bytes > budget_bytes_) return std::nullopt;

    std::vector<std::pair<std::size_t, std::size_t>> spans;
    spans.reserve(slots_.size());
    for (const Slot& s : slots_) {
        if (s.aligned_bytes > 0) spans.emplace_back(s.offset_bytes, s.aligned_bytes);
    }
    return find_gap_in_spans(spans, need_bytes, budget_bytes_);
}

bool Slab::can_fit_around_immobile(std::size_t need_bytes, uint64_t protected_id) const {
    if (need_bytes == 0) return true;
    if (need_bytes > budget_bytes_) return false;
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    spans.reserve(slots_.size());
    for (const Slot& s : slots_) {
        if (s.aligned_bytes > 0 && (s.id == protected_id || s.in_flight_pins > 0)) {
            spans.emplace_back(s.offset_bytes, s.aligned_bytes);
        }
    }
    return find_gap_in_spans(spans, need_bytes, budget_bytes_).has_value();
}

SlabEvicted Slab::erase_at(std::size_t index, bool superseded) {
    Slot s = std::move(slots_[index]);
    slots_.erase(slots_.begin() + static_cast<std::ptrdiff_t>(index));
    used_bytes_ -= s.aligned_bytes;
    return SlabEvicted{
        s.id,
        s.offset_bytes,
        s.meta ? s.meta->payload_bytes : 0,
        s.aligned_bytes,
        std::move(s.meta),
        superseded,
    };
}

std::optional<SlabAllocation> Slab::alloc(Entry& entry, std::size_t payload_bytes,
                                          std::vector<SlabEvicted>* evicted_out,
                                          uint64_t protected_id, bool restorable) {
    if (fault::should_fail(fault::Point::host_pin_oom, payload_bytes)) return std::nullopt;
    const std::size_t need_bytes = align_size(payload_bytes);
    if (!can_fit_around_immobile(need_bytes, protected_id)) return std::nullopt;

    if (restorable) {
        for (std::size_t i = slots_.size(); i > 0; --i) {
            const std::size_t idx = i - 1;
            if (slots_[idx].id == protected_id || slots_[idx].in_flight_pins > 0 ||
                slots_[idx].state != BlockState::resident_l2) {
                continue;
            }
            if (is_superseded_by(slots_[idx].meta->entry, entry)) {
                SlabEvicted ev = erase_at(idx, true);
                if (evicted_out) evicted_out->push_back(std::move(ev));
            }
        }
    }

    std::optional<std::size_t> gap = find_gap(need_bytes);
    if (!gap && !restorable) {
        for (std::size_t i = slots_.size(); i > 0 && !gap; --i) {
            const std::size_t idx = i - 1;
            if (slots_[idx].id == protected_id || slots_[idx].in_flight_pins > 0 ||
                slots_[idx].state != BlockState::resident_l2) {
                continue;
            }
            if (is_superseded_by(slots_[idx].meta->entry, entry)) {
                SlabEvicted ev = erase_at(idx, true);
                if (evicted_out) evicted_out->push_back(std::move(ev));
                gap = find_gap(need_bytes);
            }
        }
    }
    while (!gap) {
        auto ev = evict_lru(protected_id);
        if (!ev) return std::nullopt;
        if (evicted_out) evicted_out->push_back(std::move(*ev));
        gap = find_gap(need_bytes);
    }

    const uint64_t id = next_id_++;
    auto meta = std::make_shared<const Meta>(Meta{
        id,
        std::move(entry),
        payload_bytes,
        Location::host_ram,
    });
    const BlockState init_state = restorable ? BlockState::resident_l2 : BlockState::staging;
    slots_.push_back(Slot{id, *gap, need_bytes, ++clock_, 0, init_state, meta});
    used_bytes_ += need_bytes;
    return SlabAllocation{id, *gap, payload_bytes, need_bytes, std::move(meta)};
}

void Slab::commit_resident(uint64_t id) noexcept {
    for (Slot& s : slots_) {
        if (s.id == id) {
            s.state = BlockState::resident_l2;
            s.last_used_tick = ++clock_;
            return;
        }
    }
}

bool Slab::contains_slot(uint64_t id) const noexcept {
    for (const Slot& s : slots_) {
        if (s.id == id) return true;
    }
    return false;
}

std::optional<SlabEvicted> Slab::free(uint64_t id) {
    for (std::size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].id == id) {
            if (slots_[i].in_flight_pins > 0) return std::nullopt;
            return erase_at(i, false);
        }
    }
    return std::nullopt;
}

std::optional<SlabEvicted> Slab::evict_lru(uint64_t protected_id) {
    std::size_t best = slots_.size();
    for (std::size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].id == protected_id || slots_[i].in_flight_pins > 0) continue;
        if (best == slots_.size() || slots_[i].last_used_tick < slots_[best].last_used_tick) {
            best = i;
        }
    }
    if (best == slots_.size()) return std::nullopt;
    return erase_at(best, false);
}

std::optional<SlabAllocation> Slab::pick_lru_victim(uint64_t protected_id) const {
    std::size_t best = slots_.size();
    for (std::size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].id == protected_id || slots_[i].in_flight_pins > 0 ||
            slots_[i].state != BlockState::resident_l2) {
            continue;
        }
        if (best == slots_.size() || slots_[i].last_used_tick < slots_[best].last_used_tick) {
            best = i;
        }
    }
    if (best == slots_.size()) return std::nullopt;
    const Slot& s = slots_[best];
    return SlabAllocation{
        s.id,
        s.offset_bytes,
        s.meta ? s.meta->payload_bytes : 0,
        s.aligned_bytes,
        s.meta,
    };
}

bool Slab::has_gap_without_eviction(std::size_t payload_bytes) const {
    return find_gap(align_size(payload_bytes)).has_value();
}

std::vector<SlabEvicted> Slab::clear() {
    std::vector<SlabEvicted> out;
    out.reserve(slots_.size());
    std::vector<Slot> kept;
    std::size_t kept_bytes = 0;
    for (Slot& s : slots_) {
        if (s.in_flight_pins > 0) {
            kept_bytes += s.aligned_bytes;
            kept.push_back(std::move(s));
            continue;
        }
        out.push_back(SlabEvicted{
            s.id,
            s.offset_bytes,
            s.meta ? s.meta->payload_bytes : 0,
            s.aligned_bytes,
            std::move(s.meta),
            false,
        });
    }
    slots_ = std::move(kept);
    used_bytes_ = kept_bytes;
    return out;
}

bool Slab::pin(uint64_t id) noexcept {
    for (Slot& s : slots_) {
        if (s.id == id) {
            ++s.in_flight_pins;
            return true;
        }
    }
    return false;
}

void Slab::unpin(uint64_t id) noexcept {
    for (Slot& s : slots_) {
        if (s.id == id) {
            if (s.in_flight_pins > 0) --s.in_flight_pins;
            return;
        }
    }
}

uint32_t Slab::pin_count(uint64_t id) const noexcept {
    for (const Slot& s : slots_) {
        if (s.id == id) return s.in_flight_pins;
    }
    return 0;
}

bool Slab::has_pinned_slots() const noexcept {
    for (const Slot& s : slots_) {
        if (s.in_flight_pins > 0) return true;
    }
    return false;
}

std::optional<PrefixMatch> Slab::find_prefix(std::span<const int32_t> prompt, int min_tokens,
                                             uint64_t tenant_ns,
                                             std::span<const ImageDigest> images) const {
    return find_longest_prefix(slots_, prompt, min_tokens, Location::host_ram, true, tenant_ns,
                               images);
}

std::optional<SlabAllocation> Slab::lookup(uint64_t id) const {
    for (const Slot& s : slots_) {
        if (s.id == id && s.state == BlockState::resident_l2) {
            return SlabAllocation{
                s.id,
                s.offset_bytes,
                s.meta ? s.meta->payload_bytes : 0,
                s.aligned_bytes,
                s.meta,
            };
        }
    }
    return std::nullopt;
}

std::vector<SlabAllocation> Slab::list_mru() const {
    std::vector<const Slot*> ordered;
    ordered.reserve(slots_.size());
    for (const Slot& s : slots_) {
        if (s.state == BlockState::resident_l2) ordered.push_back(&s);
    }
    std::sort(ordered.begin(), ordered.end(), [](const Slot* a, const Slot* b) noexcept {
        return a->last_used_tick > b->last_used_tick;
    });
    std::vector<SlabAllocation> out;
    out.reserve(ordered.size());
    for (const Slot* s : ordered) {
        out.push_back(SlabAllocation{
            s->id,
            s->offset_bytes,
            s->meta ? s->meta->payload_bytes : 0,
            s->aligned_bytes,
            s->meta,
        });
    }
    return out;
}

std::shared_ptr<const Meta> Slab::meta(uint64_t id) const {
    for (const Slot& s : slots_) {
        if (s.id == id && s.state == BlockState::resident_l2) return s.meta;
    }
    return nullptr;
}

void Slab::touch(uint64_t id) {
    for (Slot& s : slots_) {
        if (s.id == id) {
            s.last_used_tick = ++clock_;
            return;
        }
    }
}

Usage Slab::usage() const noexcept {
    return Usage{static_cast<int>(slots_.size()), used_bytes_, budget_bytes_};
}

std::size_t Slab::highest_live_end_bytes() const noexcept {
    std::size_t end_bytes = 0;
    for (const Slot& s : slots_) {
        if (s.aligned_bytes > 0) {
            end_bytes = std::max(end_bytes, s.offset_bytes + s.aligned_bytes);
        }
    }
    return end_bytes;
}

bool Slab::shrink_budget(std::size_t new_budget_bytes) noexcept {
    if (new_budget_bytes < highest_live_end_bytes()) return false;
    if (new_budget_bytes < budget_bytes_) budget_bytes_ = new_budget_bytes;
    return true;
}

void Slab::restore_budget(std::size_t new_budget_bytes) noexcept {
    if (new_budget_bytes > budget_bytes_) budget_bytes_ = new_budget_bytes;
}

std::optional<std::size_t> Slab::plan_alloc_end_bytes(const Entry& entry, std::size_t payload_bytes,
                                                      uint64_t protected_id,
                                                      bool restorable) const {
    const std::size_t need_bytes = align_size(payload_bytes);
    if (!can_fit_around_immobile(need_bytes, protected_id)) return std::nullopt;
    if (need_bytes == 0) return std::size_t{0};

    struct SimSlot {
        std::size_t offset_bytes = 0;
        std::size_t aligned_bytes = 0;
        uint64_t last_used_tick = 0;
        bool immobile = false;
        bool superseded = false;
    };
    std::vector<SimSlot> sim;
    sim.reserve(slots_.size());
    for (const Slot& s : slots_) {
        const bool immobile = (s.id == protected_id || s.in_flight_pins > 0);
        const bool superseded = !immobile && s.state == BlockState::resident_l2 && s.meta &&
                                is_superseded_by(s.meta->entry, entry);
        if (restorable && superseded) {
            continue;
        }
        sim.push_back(
            SimSlot{s.offset_bytes, s.aligned_bytes, s.last_used_tick, immobile, superseded});
    }

    std::vector<std::pair<std::size_t, std::size_t>> spans;
    spans.reserve(sim.size());
    for (;;) {
        spans.clear();
        for (const SimSlot& s : sim) {
            if (s.aligned_bytes > 0) spans.emplace_back(s.offset_bytes, s.aligned_bytes);
        }
        if (const auto gap = find_gap_in_spans(spans, need_bytes, budget_bytes_)) {
            return *gap + need_bytes;
        }
        std::size_t best = sim.size();
        for (std::size_t i = 0; i < sim.size(); ++i) {
            if (sim[i].immobile) continue;
            if (best == sim.size() || (sim[i].superseded != sim[best].superseded
                                           ? sim[i].superseded
                                           : sim[i].last_used_tick < sim[best].last_used_tick)) {
                best = i;
            }
        }
        if (best == sim.size()) return std::nullopt;
        sim.erase(sim.begin() + static_cast<std::ptrdiff_t>(best));
    }
}

}  // namespace seppia::tier
