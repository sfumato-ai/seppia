#pragma once

#include "core/checked.h"

#include <cstddef>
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
        const std::size_t nbytes = checked::mul(count, sizeof(Elem));
        const std::size_t at = used_bytes(align_bytes);
        const std::size_t end = checked::add(at, nbytes);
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
        return checked::align_up(offset, align_bytes);
    }

    std::size_t limit_bytes() const noexcept { return limit; }
};

}  // namespace seppia
