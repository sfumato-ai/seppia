#include "core/layout.h"

#include "core/bump.h"
#include "core/math.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace seppia::layout {
namespace {

bool is_overlapping(const Slot& a, const Slot& b) noexcept {
    return a.birth <= b.death && b.birth <= a.death;
}

}  // namespace

Placement pack_slots(std::span<const Slot> slots, std::size_t align_bytes) {
    if (!math::is_pow2(align_bytes)) {
        throw std::invalid_argument("layout::pack_slots: align_bytes must be a power of two");
    }
    for (const Slot& slot : slots) {
        if (slot.birth > slot.death) {
            throw std::invalid_argument("layout::pack_slots: slot birth exceeds death");
        }
        if (slot.align_bytes != 0 && !math::is_pow2(slot.align_bytes)) {
            throw std::invalid_argument("layout::pack_slots: slot align_bytes must be a power of two");
        }
    }

    std::vector<std::size_t> order(slots.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        if (slots[a].bytes != slots[b].bytes) return slots[a].bytes > slots[b].bytes;
        return slots[a].birth < slots[b].birth;
    });

    Placement result;
    result.offsets.assign(slots.size(), 0);
    std::vector<std::size_t> placed;
    placed.reserve(slots.size());
    std::vector<std::size_t> rivals;

    for (std::size_t i : order) {
        if (slots[i].bytes == 0) continue;
        const std::size_t eff_align = slots[i].align_bytes != 0 ? slots[i].align_bytes : align_bytes;

        rivals.clear();
        for (std::size_t j : placed) {
            if (is_overlapping(slots[i], slots[j])) rivals.push_back(j);
        }
        std::sort(rivals.begin(), rivals.end(), [&](std::size_t a, std::size_t b) {
            return result.offsets[a] < result.offsets[b];
        });

        Bump cursor = Bump::measure();
        for (std::size_t j : rivals) {
            const std::size_t aligned = cursor.used_bytes(eff_align);
            if (aligned <= result.offsets[j] && slots[i].bytes <= result.offsets[j] - aligned) {
                break;
            }
            cursor.offset = std::max(cursor.offset, result.offsets[j] + slots[j].bytes);
        }
        cursor.alloc(slots[i].bytes, eff_align);
        result.offsets[i] = cursor.offset - slots[i].bytes;
        result.total_bytes = std::max(result.total_bytes, cursor.offset);
        placed.push_back(i);
    }

    return result;
}

}  // namespace seppia::layout
