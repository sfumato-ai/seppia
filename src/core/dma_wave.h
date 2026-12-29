#pragma once

#include "core/math.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace seppia::dma {

inline constexpr std::size_t k_max_wave_ops = 128;

struct Copy {
    void* dst = nullptr;
    const void* src = nullptr;
    std::size_t bytes = 0;
};

struct Segment {
    void* ptr = nullptr;
    std::size_t bytes = 0;
};

struct PackPlan {
    std::vector<Segment> segments;
    std::size_t total_bytes = 0;

    void clear() noexcept {
        segments.clear();
        total_bytes = 0;
    }

    void push(void* ptr, std::size_t bytes) {
        if (bytes == 0) return;
        if (ptr == nullptr) {
            throw std::invalid_argument("dma::PackPlan::push: null segment pointer");
        }
        segments.push_back(Segment{ptr, bytes});
        total_bytes += bytes;
    }
};

void append_coalesced_plane_segments(PackPlan& plan, void* base_ptr, std::size_t page_stride_bytes,
                                     std::span<const int32_t> page_ids, int mapped_kv_pages,
                                     std::size_t copy_bytes = 0);

std::size_t total_segment_bytes(std::span<const Segment> segments) noexcept;

enum class PtrKind : uint8_t {
    unregistered = 0,
    host_registered = 1,
    device = 2,
    managed = 3,
    unknown = 4,
};

struct PtrAttrs {
    PtrKind kind = PtrKind::unknown;
    void* device_ptr = nullptr;
};

struct CopyAttrs {
    PtrAttrs dst{};
    PtrAttrs src{};
};

struct Wave {
    std::array<void*, k_max_wave_ops> dsts{};
    std::array<const void*, k_max_wave_ops> srcs{};
    std::array<std::size_t, k_max_wave_ops> sizes{};
    std::size_t count = 0;
    std::size_t next_offset = 0;
    bool saw_pageable_src = false;
    bool saw_pageable_dst = false;
};

void* resolve_operand(void* ptr, bool needs_alias, const PtrAttrs& attrs,
                      bool* is_pageable_out = nullptr) noexcept;
const void* resolve_operand(const void* ptr, bool needs_alias, const PtrAttrs& attrs,
                            bool* is_pageable_out = nullptr) noexcept;

namespace detail {

template <class FetchAttrsFn>
Wave plan_wave_impl(std::span<const Copy> ops, std::size_t start_offset, bool needs_alias,
                    FetchAttrsFn&& fetch_attrs) noexcept {
    Wave wave{};
    std::size_t offset = start_offset;
    while (offset < ops.size() && wave.count < k_max_wave_ops) {
        const Copy& op = ops[offset];
        if (op.bytes == 0) {
            ++offset;
            continue;
        }
        const CopyAttrs op_attrs = fetch_attrs(offset, op);
        bool dst_pageable = false;
        bool src_pageable = false;
        void* const dst = resolve_operand(op.dst, needs_alias, op_attrs.dst, &dst_pageable);
        const void* const src = resolve_operand(op.src, needs_alias, op_attrs.src, &src_pageable);
        bool has_hazard = false;
        for (std::size_t i = 0; i < wave.count; ++i) {
            if (math::overlaps(wave.srcs[i], wave.sizes[i], src, op.bytes) ||
                math::overlaps(wave.dsts[i], wave.sizes[i], src, op.bytes) ||
                math::overlaps(wave.srcs[i], wave.sizes[i], dst, op.bytes) ||
                math::overlaps(wave.dsts[i], wave.sizes[i], dst, op.bytes)) {
                has_hazard = true;
                break;
            }
        }
        if (has_hazard) break;
        ++offset;
        wave.dsts[wave.count] = dst;
        wave.srcs[wave.count] = src;
        wave.sizes[wave.count] = op.bytes;
        wave.saw_pageable_dst = wave.saw_pageable_dst || dst_pageable;
        wave.saw_pageable_src = wave.saw_pageable_src || src_pageable;
        ++wave.count;
    }
    wave.next_offset = offset;
    return wave;
}

}  // namespace detail

Wave plan_wave(std::span<const Copy> ops, std::span<const CopyAttrs> attrs,
               std::size_t start_offset, bool needs_alias) noexcept;

template <class QueryPtrFn>
Wave plan_wave(std::span<const Copy> ops, std::size_t start_offset, bool needs_alias,
               QueryPtrFn&& query_ptr) noexcept {
    return detail::plan_wave_impl(
        ops, start_offset, needs_alias, [&](std::size_t, const Copy& op) noexcept {
            CopyAttrs attrs{};
            if (needs_alias && op.dst != nullptr) attrs.dst = query_ptr(op.dst);
            if (needs_alias && op.src != nullptr) attrs.src = query_ptr(op.src);
            return attrs;
        });
}

}  // namespace seppia::dma
