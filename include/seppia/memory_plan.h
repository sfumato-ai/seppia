#pragma once

#include "seppia/admission.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace seppia::gpu {
inline namespace v084 {

using admission::Limit;
using admission::Resource;
using admission::ResourceKind;

enum class Phase : uint8_t {
    load, prepare, fill, prefill, decode, grow, shrink, restore, release,
};

struct Snapshot {
    std::vector<Limit> limits;
    uint64_t id = 0;
};

struct PhaseCost {
    Phase phase = Phase::load;
    uint64_t step = 0;
    Resource resource{};
    std::size_t acquire_bytes = 0;
    std::size_t return_bytes = 0;
};

enum class FitStatus : uint8_t { fits, exhausted, unresolved, invalid, overflow };

struct Fit {
    FitStatus status = FitStatus::unresolved;
    Phase phase = Phase::load;
    uint64_t step = 0;
    Resource resource{};
    std::size_t shortfall_bytes = 0;
    bool is_ownership = false;
    Snapshot projection{};

    explicit operator bool() const noexcept { return status == FitStatus::fits; }
};

[[nodiscard]] Fit plan_memory(const Snapshot& snapshot, std::span<const PhaseCost> costs);

}  // namespace v084
}  // namespace seppia::gpu
