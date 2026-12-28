#include "core/dma_wave.h"

#include <limits>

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

std::size_t total_segment_bytes(std::span<const DeviceSegment> segments) noexcept {
    std::size_t total = 0;
    for (const DeviceSegment& seg : segments) total += seg.bytes;
    return total;
}

void SegmentCursor::seek(std::size_t byte_offset) noexcept {
    seg_idx_ = 0;
    seg_off_ = 0;
    cur_pos_ = 0;
    while (seg_idx_ < segments_.size()) {
        const std::size_t len = segments_[seg_idx_].bytes;
        if (byte_offset < cur_pos_ + len) {
            seg_off_ = byte_offset - cur_pos_;
            cur_pos_ = byte_offset;
            return;
        }
        cur_pos_ += len;
        ++seg_idx_;
    }
    cur_pos_ = byte_offset;
}

template <bool k_pack, class StagePtr>
std::size_t SegmentCursor::advance_ops(StagePtr stage_dev, std::size_t limit_bytes,
                                       std::vector<DmaCopy>& out_ops) {
    out_ops.clear();
    if (limit_bytes == 0) return 0;
    if (stage_dev == nullptr) {
        if constexpr (k_pack) return 0;
        throw std::invalid_argument("dma::SegmentCursor: null stage pointer");
    }
    using StageBytePtr = std::conditional_t<k_pack, std::byte*, const std::byte*>;
    auto* const stage = static_cast<StageBytePtr>(stage_dev);
    std::size_t copied = 0;
    while (copied < limit_bytes && seg_idx_ < segments_.size()) {
        const DeviceSegment& seg = segments_[seg_idx_];
        if (seg.bytes == 0 || seg_off_ >= seg.bytes) {
            ++seg_idx_;
            seg_off_ = 0;
            continue;
        }
        if (seg.ptr == nullptr) {
            throw std::invalid_argument("dma::SegmentCursor: null segment pointer");
        }
        const std::size_t take = std::min(limit_bytes - copied, seg.bytes - seg_off_);
        if constexpr (k_pack) {
            out_ops.push_back(DmaCopy{
                stage + copied,
                static_cast<const std::byte*>(seg.ptr) + seg_off_,
                take,
            });
        } else {
            out_ops.push_back(DmaCopy{
                static_cast<std::byte*>(seg.ptr) + seg_off_,
                stage + copied,
                take,
            });
        }
        copied += take;
        seg_off_ += take;
        cur_pos_ += take;
        if (seg_off_ == seg.bytes) {
            ++seg_idx_;
            seg_off_ = 0;
        }
    }
    return copied;
}

std::size_t SegmentCursor::next_pack_ops(void* stage_dev, std::size_t max_bytes,
                                         std::vector<DmaCopy>& out_ops) {
    return advance_ops<true>(stage_dev, max_bytes, out_ops);
}

std::size_t SegmentCursor::next_unpack_ops(const void* stage_dev, std::size_t chunk_bytes,
                                           std::vector<DmaCopy>& out_ops) {
    return advance_ops<false>(stage_dev, chunk_bytes, out_ops);
}

void DmaDeviceAliasCache::reset() noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& slot : state_) {
        slot.store(-1, std::memory_order_release);
    }
}

namespace {

template <class Ptr>
Ptr resolve_dma_operand_impl(Ptr ptr, bool needs_alias, const DmaPtrAttrs& attrs,
                             bool* is_pageable_out) noexcept {
    if (is_pageable_out != nullptr) *is_pageable_out = false;
    if (!needs_alias || ptr == nullptr) return ptr;

    if (attrs.kind == DmaPtrKind::host_registered && attrs.device_ptr != nullptr) {
        return attrs.device_ptr;
    }
    if (attrs.kind == DmaPtrKind::unregistered && is_pageable_out != nullptr) {
        *is_pageable_out = true;
    }
    return ptr;
}

}  // namespace

const void* resolve_dma_operand(const void* ptr, bool needs_alias, const DmaPtrAttrs& attrs,
                                bool* is_pageable_out) noexcept {
    return resolve_dma_operand_impl(ptr, needs_alias, attrs, is_pageable_out);
}

void* resolve_dma_operand(void* ptr, bool needs_alias, const DmaPtrAttrs& attrs,
                          bool* is_pageable_out) noexcept {
    return resolve_dma_operand_impl(ptr, needs_alias, attrs, is_pageable_out);
}

bool ranges_overlap(const void* a, std::size_t a_bytes, const void* b,
                    std::size_t b_bytes) noexcept {
    if (a == nullptr || b == nullptr || a_bytes == 0 || b_bytes == 0) return false;
    const auto a0 = reinterpret_cast<std::uintptr_t>(a);
    const auto b0 = reinterpret_cast<std::uintptr_t>(b);
    const std::uintptr_t a1 =
        a_bytes <= std::numeric_limits<std::uintptr_t>::max() - a0
            ? a0 + a_bytes
            : std::numeric_limits<std::uintptr_t>::max();
    const std::uintptr_t b1 =
        b_bytes <= std::numeric_limits<std::uintptr_t>::max() - b0
            ? b0 + b_bytes
            : std::numeric_limits<std::uintptr_t>::max();
    return a0 < b1 && b0 < a1;
}

DmaResolvedWave plan_dma_wave(std::span<const DmaCopy> ops, std::span<const DmaCopyAttrs> attrs,
                              std::size_t start_offset, bool needs_alias) noexcept {
    DmaResolvedWave wave{};
    std::size_t offset = start_offset;
    while (offset < ops.size() && wave.count < k_max_wave_ops) {
        const DmaCopy& op = ops[offset];
        if (op.bytes == 0) {
            ++offset;
            continue;
        }
        const DmaCopyAttrs op_attrs = offset < attrs.size() ? attrs[offset] : DmaCopyAttrs{};
        bool dst_pageable = false;
        bool src_pageable = false;
        void* const dst = resolve_dma_operand(op.dst, needs_alias, op_attrs.dst, &dst_pageable);
        const void* const src =
            resolve_dma_operand(op.src, needs_alias, op_attrs.src, &src_pageable);
        bool src_overlaps = false;
        for (std::size_t i = 0; i < wave.count; ++i) {
            if (ranges_overlap(wave.srcs[i], wave.sizes[i], src, op.bytes)) {
                src_overlaps = true;
                break;
            }
        }
        if (src_overlaps) break;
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

}  // namespace seppia::dma
