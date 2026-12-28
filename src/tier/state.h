#pragma once

#include <cstddef>
#include <cstdint>

namespace seppia::tier {

enum class BlockState : uint8_t {
    empty = 0,
    staging = 1,
    resident_l1 = 2,
    spilling_l2 = 3,
    resident_l2 = 4,
    spilling_l3 = 5,
    resident_l3 = 6,
    restoring = 7,
    tombstoned = 8,
    poisoned = 9,
};

inline constexpr std::size_t k_block_state_count = 10;
static_assert(static_cast<uint8_t>(BlockState::empty) == 0);
static_assert(static_cast<uint8_t>(BlockState::poisoned) + 1 == k_block_state_count);

constexpr bool is_restorable_block(BlockState state) noexcept {
    switch (state) {
        case BlockState::resident_l1:
        case BlockState::resident_l2:
        case BlockState::resident_l3:
            return true;
        case BlockState::empty:
        case BlockState::staging:
        case BlockState::spilling_l2:
        case BlockState::spilling_l3:
        case BlockState::restoring:
        case BlockState::tombstoned:
        case BlockState::poisoned:
            return false;
    }
    return false;
}

}  // namespace seppia::tier
