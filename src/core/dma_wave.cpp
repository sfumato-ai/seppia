#include "core/dma_wave.h"

namespace seppia::dma {

void append_coalesced_plane_segments(PackPlan& plan, void* base_ptr, std::size_t page_stride_bytes,
                                     std::span<const int32_t> page_ids, int mapped_kv_pages,
                                     std::size_t copy_bytes) {
    if (page_ids.empty() || page_stride_bytes == 0) return;
    const std::size_t page_copy_bytes = copy_bytes > 0 ? copy_bytes : page_stride_bytes;
    if (base_ptr == nullptr) {
        throw std::invalid_argument("dma::append_coalesced_plane_segments: null base_ptr");
    }
    if (page_copy_bytes > page_stride_bytes) {
        throw std::invalid_argument(
            "dma::append_coalesced_plane_segments: copy_bytes exceeds page_stride_bytes");
    }
    auto* const base = static_cast<std::byte*>(base_ptr);
    const bool can_coalesce = (page_copy_bytes == page_stride_bytes);
    std::size_t idx = 0;
    while (idx < page_ids.size()) {
        const int32_t run_start = page_ids[idx];
        if (run_start < 0 || run_start >= mapped_kv_pages) {
            throw std::out_of_range("dma::append_coalesced_plane_segments: page_id out of range");
        }
        std::size_t run_len = 1;
        if (can_coalesce) {
            while (idx + run_len < page_ids.size()) {
                const int32_t next_pid = page_ids[idx + run_len];
                if (next_pid < 0 || next_pid >= mapped_kv_pages) {
                    throw std::out_of_range(
                        "dma::append_coalesced_plane_segments: page_id out of range");
                }
                if (static_cast<int64_t>(next_pid) !=
                    static_cast<int64_t>(run_start) + static_cast<int64_t>(run_len)) {
                    break;
                }
                ++run_len;
            }
        }
        const std::size_t byte_off = static_cast<std::size_t>(run_start) * page_stride_bytes;
        const std::size_t run_bytes = run_len * page_copy_bytes;
        plan.push(base + byte_off, run_bytes);
        idx += run_len;
    }
}

std::size_t total_segment_bytes(std::span<const Segment> segments) noexcept {
    std::size_t total = 0;
    for (const Segment& seg : segments) total += seg.bytes;
    return total;
}

namespace {

template <class Ptr>
Ptr resolve_operand_impl(Ptr ptr, bool needs_alias, const PtrAttrs& attrs,
                         bool* is_pageable_out) noexcept {
    if (is_pageable_out != nullptr) *is_pageable_out = false;
    if (!needs_alias || ptr == nullptr) return ptr;

    if (attrs.kind == PtrKind::host_registered && attrs.device_ptr != nullptr) {
        return attrs.device_ptr;
    }
    if (attrs.kind == PtrKind::unregistered && is_pageable_out != nullptr) {
        *is_pageable_out = true;
    }
    return ptr;
}

}  // namespace

const void* resolve_operand(const void* ptr, bool needs_alias, const PtrAttrs& attrs,
                            bool* is_pageable_out) noexcept {
    return resolve_operand_impl(ptr, needs_alias, attrs, is_pageable_out);
}

void* resolve_operand(void* ptr, bool needs_alias, const PtrAttrs& attrs,
                      bool* is_pageable_out) noexcept {
    return resolve_operand_impl(ptr, needs_alias, attrs, is_pageable_out);
}

Wave plan_wave(std::span<const Copy> ops, std::span<const CopyAttrs> attrs,
               std::size_t start_offset, bool needs_alias) noexcept {
    return detail::plan_wave_impl(
        ops, start_offset, needs_alias, [&](std::size_t offset, const Copy&) noexcept {
            return offset < attrs.size() ? attrs[offset] : CopyAttrs{};
        });
}

}  // namespace seppia::dma
