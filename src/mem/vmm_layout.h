#pragma once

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
