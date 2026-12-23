#pragma once

#include "core/math.h"

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace seppia {

struct Bump {
    std::byte* base = nullptr;
    std::size_t offset = 0;
    std::size_t limit = 0;

    static constexpr Bump measure() noexcept { return {}; }

    static Bump over(void* data, std::size_t bytes) {
        if (!data) throw std::invalid_argument("bump: null buffer");
        return {static_cast<std::byte*>(data), 0, bytes};
    }

    template <class T = std::byte>
    T* alloc(std::size_t count, std::size_t align_bytes = 256) {
        using Elem = std::conditional_t<std::is_void_v<T>, std::byte, T>;
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(Elem)) {
            throw std::overflow_error("bump: allocation size overflow");
        }
        const std::size_t nbytes = count * sizeof(Elem);
        const std::size_t at = used_bytes(align_bytes);
        if (nbytes > std::numeric_limits<std::size_t>::max() - at) {
            throw std::overflow_error("bump: offset overflow");
        }
        const std::size_t end = at + nbytes;
        if (base != nullptr && end > limit) {
            throw std::runtime_error("bump: overflow (need " + std::to_string(end) +
                                     " bytes, limit " + std::to_string(limit) + ")");
        }
        offset = end;
        return base != nullptr ? reinterpret_cast<T*>(base + at) : nullptr;
    }

    Bump fork() const noexcept { return {base, offset, limit}; }

    void take_max(const Bump& branch) noexcept {
        if (branch.offset > offset) offset = branch.offset;
    }

    std::size_t used_bytes(std::size_t align_bytes = 256) const {
        if (!math::is_pow2(align_bytes)) {
            throw std::invalid_argument("bump: alignment must be a power of two");
        }
        const std::size_t aligned = math::align_up(offset, align_bytes);
        if (aligned < offset) throw std::overflow_error("bump: alignment overflow");
        return aligned;
    }

    std::size_t limit_bytes() const noexcept { return limit; }
};

}  // namespace seppia
