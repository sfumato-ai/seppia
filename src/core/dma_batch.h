#pragma once

#include "seppia/types.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace seppia::cuda {

struct DmaCopy {
    void* dst = nullptr;
    const void* src = nullptr;
    std::size_t bytes = 0;
};

struct DeviceSegment {
    void* ptr = nullptr;
    std::size_t bytes = 0;
};

struct PackPlan {
    std::vector<DeviceSegment> segments;
    std::size_t total_bytes = 0;

    void clear() noexcept {
        segments.clear();
        total_bytes = 0;
    }

    void push(void* ptr, std::size_t bytes) {
        if (bytes == 0) return;
        if (ptr == nullptr) {
            throw std::invalid_argument("cuda::PackPlan::push: null segment pointer");
        }
        segments.push_back(DeviceSegment{ptr, bytes});
        total_bytes += bytes;
    }
};

inline void append_coalesced_plane_segments(PackPlan& plan, void* base_ptr,
                                            std::size_t page_stride_bytes,
                                            std::span<const int32_t> page_ids,
                                            int mapped_kv_pages, std::size_t copy_bytes = 0) {
    if (page_ids.empty() || page_stride_bytes == 0) return;
    const std::size_t page_copy_bytes = copy_bytes > 0 ? copy_bytes : page_stride_bytes;
    if (base_ptr == nullptr) {
        throw std::invalid_argument("cuda::append_coalesced_plane_segments: null base_ptr");
    }
    if (page_copy_bytes > page_stride_bytes) {
        throw std::invalid_argument(
            "cuda::append_coalesced_plane_segments: copy_bytes exceeds page_stride_bytes");
    }
    auto* const base = static_cast<std::byte*>(base_ptr);
    const bool can_coalesce = (page_copy_bytes == page_stride_bytes);
    std::size_t idx = 0;
    while (idx < page_ids.size()) {
        const int32_t run_start = page_ids[idx];
        if (run_start < 0 || run_start >= mapped_kv_pages) {
            throw std::out_of_range("cuda::append_coalesced_plane_segments: page_id out of range");
        }
        std::size_t run_len = 1;
        if (can_coalesce) {
            while (idx + run_len < page_ids.size()) {
                const int32_t next_pid = page_ids[idx + run_len];
                if (next_pid < 0 || next_pid >= mapped_kv_pages) {
                    throw std::out_of_range(
                        "cuda::append_coalesced_plane_segments: page_id out of range");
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

class SegmentCursor {
  public:
    explicit SegmentCursor(std::span<const DeviceSegment> segments) noexcept
        : segments_(segments) {}

    void seek(std::size_t byte_offset) noexcept {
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

    std::size_t next_pack_ops(void* stage_dev, std::size_t max_bytes,
                              std::vector<DmaCopy>& out_ops) {
        return advance_ops<true>(stage_dev, max_bytes, out_ops);
    }

    std::size_t next_unpack_ops(const void* stage_dev, std::size_t chunk_bytes,
                                std::vector<DmaCopy>& out_ops) {
        return advance_ops<false>(stage_dev, chunk_bytes, out_ops);
    }

    std::size_t position() const noexcept { return cur_pos_; }
    bool done() const noexcept { return seg_idx_ >= segments_.size(); }

  private:
    template <bool k_pack, class StagePtr>
    std::size_t advance_ops(StagePtr stage_dev, std::size_t limit_bytes,
                            std::vector<DmaCopy>& out_ops) {
        out_ops.clear();
        if (limit_bytes == 0) return 0;
        if (stage_dev == nullptr) {
            if constexpr (k_pack) return 0;
            throw std::invalid_argument("cuda::SegmentCursor: null stage pointer");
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
                throw std::invalid_argument("cuda::SegmentCursor: null segment pointer");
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

    std::span<const DeviceSegment> segments_;
    std::size_t seg_idx_ = 0;
    std::size_t seg_off_ = 0;
    std::size_t cur_pos_ = 0;
};

class DmaBatch {
  public:
    static constexpr std::size_t k_max_wave_ops = 128;

    DmaBatch() noexcept = default;
    ~DmaBatch() noexcept = default;

    DmaBatch(const DmaBatch&) = delete;
    DmaBatch& operator=(const DmaBatch&) = delete;
    DmaBatch(DmaBatch&& other) noexcept = default;
    DmaBatch& operator=(DmaBatch&& other) noexcept = default;

    void copy_async(std::span<const DmaCopy> ops, Stream stream);

    bool is_batch_disabled() const noexcept { return batch_disabled_; }
    void force_batch_failure_for_test(bool enable) noexcept { force_fail_ = enable; }
    void force_device_alias_for_test(bool enable) noexcept {  // dead-wiring-ok: test-hook
        force_alias_ = enable;
    }

  private:
    void copy_per_op_async(std::span<const DmaCopy> ops, Stream stream);

    bool batch_disabled_ = false;
    bool force_fail_ = false;
    bool force_alias_ = false;
};

std::size_t total_segment_bytes(std::span<const DeviceSegment> segments) noexcept;

std::size_t pack_segments_window(DmaBatch& batch, std::span<const DeviceSegment> segments,
                                 void* stage_dev, std::size_t stage_bytes, std::size_t byte_offset,
                                 Stream stream);

void unpack_segments_window(DmaBatch& batch, std::span<const DeviceSegment> segments,
                            const void* stage_dev, std::size_t chunk_bytes, std::size_t byte_offset,
                            Stream stream);

}  // namespace seppia::cuda
