#pragma once

#include "core/checked.h"

#include <algorithm>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace seppia::cuda {

struct VmmExtent {
    std::size_t bytes;
    int device;
};

struct VmmTarget {
    std::size_t bytes = 0;
    std::size_t cold = 0;
    std::size_t donated = 0;
    std::vector<std::size_t> borrowed;

    template <class Plane>
    static VmmTarget for_plane(const Plane& plane, std::size_t target) {
        VmmTarget out{.bytes = target};
        if (plane.is_fallback || target >= plane.mapped_bytes) return out;
        auto remaining = plane.mapped_bytes - target;
        auto chunks = plane.chunks;
        while (remaining && !chunks.empty()) {
            const auto size = chunks.back();
            if (!size || size > remaining || !plane.granularity_bytes ||
                size % plane.granularity_bytes) {
                throw std::logic_error("invalid retained VMM tail");
            }
            remaining -= size;
            ++out.donated;
            chunks = chunks.first(chunks.size() - 1);
        }
        return out;
    }
};

template <class Plane>
std::size_t mapped_target_bytes(const Plane& plane, std::size_t count, std::size_t stride) {
    if (stride == 0) return plane.mapped_bytes;
    const std::size_t bytes = std::max(checked::mul(count, stride), plane.used_bytes);
    const std::size_t target =
        checked::round_up(bytes, plane.is_fallback ? std::size_t{1} : plane.granularity_bytes);
    if (target > plane.reserved_bytes) throw std::length_error("VMM: plane exceeds reservation");
    if (target >= plane.mapped_bytes || plane.chunks.empty()) return target;
    std::size_t retained = plane.mapped_bytes;
    for (auto it = plane.chunks.rbegin(); it != plane.chunks.rend(); ++it) {
        if (*it > retained - target) break;
        retained -= *it;
    }
    return retained;
}

template <class Chunk, class Take>
std::size_t take_compatible(std::span<Chunk> pool, int device, std::size_t remaining,
                            std::size_t granularity, Take take) {
    if (!granularity) throw std::invalid_argument("zero VMM granularity");
    for (std::size_t i = pool.size(); i > 0 && remaining; --i) {
        const auto& chunk = pool[i - 1];
        if (chunk.device != device || !chunk.bytes || chunk.bytes > remaining ||
            chunk.bytes % granularity) {
            continue;
        }
        remaining -= chunk.bytes;
        take(i - 1);
    }
    return remaining;
}

}  // namespace seppia::cuda
