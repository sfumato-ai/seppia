#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace seppia::layout {

struct Slot {
    std::size_t bytes = 0;
    int birth = 0;
    int death = 0;
    std::size_t align_bytes = 0;
};

struct Placement {
    std::vector<std::size_t> offsets;
    std::size_t total_bytes = 0;
};

Placement pack_slots(std::span<const Slot> slots, std::size_t align_bytes = 256);

}  // namespace seppia::layout
