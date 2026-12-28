#pragma once

#include "core/bump.h"
#include "nn/tensor.h"
#include "seppia/types.h"
#include "weights/tile_layout.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace seppia::nn {

namespace detail {
[[noreturn]] inline void throw_bad_scope(std::size_t off, std::size_t cur) {
    throw std::logic_error("Ctx::rewind_to: LIFO violation (target=" + std::to_string(off) +
                           " > current=" + std::to_string(cur) + ")");
}
}  // namespace detail

using TapScalar = Bf16;

struct Tap {
    using Fn = void (*)(void* ctx, int slot, const TapScalar* x, int rows, int row_begin,
                        Stream stream);
    Fn fn = nullptr;
    void* ctx = nullptr;
    int slot_base = 0;

    constexpr bool active() const noexcept { return fn != nullptr; }
    constexpr Tap shift(int delta) const noexcept { return {fn, ctx, slot_base + delta}; }
    void emit(int slot_offset, Tensor<const TapScalar> x, int row_begin, Stream stream) const {
        if (fn) fn(ctx, slot_base + slot_offset, x.data, x.rows, row_begin, stream);
    }
};

struct Workspace {
    void* data = nullptr;
    std::size_t bytes = 0;
};

struct Ctx {
    Bump scratch{};
    std::size_t peak_bytes = 0;
    Stream stream = nullptr;
    Tap tap{};
    weights::Q8WorkspaceView q8_ws{};

    Ctx() = default;
    Ctx(Bump b, std::size_t peak, Stream s, Tap t, weights::Q8WorkspaceView q8 = {}) noexcept
        : scratch(b), peak_bytes(peak), stream(s), tap(t), q8_ws(q8) {}
    Ctx(const Ctx&) = delete;
    Ctx& operator=(const Ctx&) = delete;
    Ctx(Ctx&&) noexcept = default;
    Ctx& operator=(Ctx&&) noexcept = default;

    static Ctx measure(Tap tap = {}) noexcept { return {Bump::measure(), 0, nullptr, tap}; }
    static Ctx over(void* mem, std::size_t bytes, Stream s, Tap t = {},
                    weights::Q8WorkspaceView q8 = {}) {
        return {Bump::over(mem, bytes), 0, s, t, q8};
    }

    constexpr bool is_measuring() const noexcept { return scratch.base == nullptr; }

    template <class T>
    Tensor<T> alloc(int rows, int cols, std::size_t align_bytes = 256) {
        if (rows <= 0 || cols <= 0) return {};
        T* ptr = scratch.alloc<T>(std::size_t(rows) * std::size_t(cols), align_bytes);
        if (scratch.offset > peak_bytes) peak_bytes = scratch.offset;
        return {ptr, rows, cols};
    }

    Workspace alloc_ws(std::size_t bytes, std::size_t align_bytes = 256) {
        if (bytes == 0) return {};
        void* ptr = scratch.alloc<std::byte>(bytes, align_bytes);
        if (scratch.offset > peak_bytes) peak_bytes = scratch.offset;
        return {ptr, bytes};
    }

    struct Scope {
        Ctx* ctx = nullptr;
        std::size_t saved = 0;

        Scope() = default;
        Scope(Ctx* c, std::size_t off) noexcept : ctx(c), saved(off) {}
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;
        Scope(Scope&& o) noexcept : ctx(std::exchange(o.ctx, nullptr)), saved(o.saved) {}
        Scope& operator=(Scope&& o) noexcept {
            if (this != &o) {
                reset_nothrow();
                ctx = std::exchange(o.ctx, nullptr);
                saved = o.saved;
            }
            return *this;
        }
        void rewind() {
            if (Ctx* c = std::exchange(ctx, nullptr)) c->rewind_to(saved);
        }
        ~Scope() noexcept { reset_nothrow(); }

      private:
        void reset_nothrow() noexcept {
            if (Ctx* c = std::exchange(ctx, nullptr); c && saved <= c->scratch.offset) {
                c->rewind_to(saved);
            }
        }
    };

    [[nodiscard]] Scope scope() noexcept { return {this, scratch.offset}; }
    void rewind_to(std::size_t off) {
        if (off > scratch.offset) [[unlikely]] detail::throw_bad_scope(off, scratch.offset);
        if (scratch.offset > peak_bytes) peak_bytes = scratch.offset;
        scratch.offset = off;
    }
    std::size_t total_bytes(std::size_t align_bytes = 256) const noexcept {
        return math::align_up(scratch.offset > peak_bytes ? scratch.offset : peak_bytes,
                              align_bytes);
    }
};

struct PrefillMeasureGrid {
    static constexpr int k_max_points = 32;
    std::array<int, k_max_points> values{};
    int count = 0;

    constexpr const int* begin() const noexcept { return values.data(); }
    constexpr const int* end() const noexcept { return values.data() + count; }
};
static_assert(std::is_trivially_copyable_v<PrefillMeasureGrid>);

constexpr PrefillMeasureGrid prefill_measure_grid(int cap) noexcept {
    PrefillMeasureGrid out{};
    if (cap <= 0) return out;
    const std::array<int, 30> candidates = {
        cap,  cap - 1, cap - 15,
        1024, 1023,    512, 511, 256, 255,
        129,  128,     127, 97,  96,  95,
        65,   64,      63,  49,  48,  47,
        33,   32,      31,  17,  16,  15,
        9,    8,       1,
    };
    for (int m : candidates) {
        if (m < 1 || m > cap) continue;
        bool dup = false;
        for (int i = 0; i < out.count; ++i) {
            if (out.values[static_cast<std::size_t>(i)] == m) {
                dup = true;
                break;
            }
        }
        if (!dup && out.count < PrefillMeasureGrid::k_max_points) {
            out.values[static_cast<std::size_t>(out.count++)] = m;
        }
    }
    return out;
}

}  // namespace seppia::nn
