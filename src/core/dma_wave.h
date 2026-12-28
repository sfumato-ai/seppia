#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace seppia::dma {

inline constexpr std::size_t k_max_wave_ops = 128;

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
            throw std::invalid_argument("dma::PackPlan::push: null segment pointer");
        }
        segments.push_back(DeviceSegment{ptr, bytes});
        total_bytes += bytes;
    }
};

void append_coalesced_plane_segments(PackPlan& plan, void* base_ptr, std::size_t page_stride_bytes,
                                     std::span<const int32_t> page_ids, int mapped_kv_pages,
                                     std::size_t copy_bytes = 0);

std::size_t total_segment_bytes(std::span<const DeviceSegment> segments) noexcept;

class SegmentCursor {
  public:
    explicit SegmentCursor(std::span<const DeviceSegment> segments) noexcept
        : segments_(segments) {}

    void seek(std::size_t byte_offset) noexcept;

    std::size_t next_pack_ops(void* stage_dev, std::size_t max_bytes,
                              std::vector<DmaCopy>& out_ops);
    std::size_t next_unpack_ops(const void* stage_dev, std::size_t chunk_bytes,
                                std::vector<DmaCopy>& out_ops);

    std::size_t position() const noexcept { return cur_pos_; }
    bool done() const noexcept { return seg_idx_ >= segments_.size(); }

  private:
    template <bool k_pack, class StagePtr>
    std::size_t advance_ops(StagePtr stage_dev, std::size_t limit_bytes,
                            std::vector<DmaCopy>& out_ops);

    std::span<const DeviceSegment> segments_;
    std::size_t seg_idx_ = 0;
    std::size_t seg_off_ = 0;
    std::size_t cur_pos_ = 0;
};

enum class DmaPtrKind : uint8_t {
    unregistered = 0,
    host_registered = 1,
    device = 2,
    managed = 3,
    unknown = 4,
};

struct DmaPtrAttrs {
    DmaPtrKind kind = DmaPtrKind::unknown;
    void* device_ptr = nullptr;
};

struct DmaCopyAttrs {
    DmaPtrAttrs dst{};
    DmaPtrAttrs src{};
};

struct DmaResolvedWave {
    std::array<void*, k_max_wave_ops> dsts{};
    std::array<const void*, k_max_wave_ops> srcs{};
    std::array<std::size_t, k_max_wave_ops> sizes{};
    std::size_t count = 0;
    std::size_t next_offset = 0;
    bool saw_pageable_src = false;
    bool saw_pageable_dst = false;
};

class DmaDeviceAliasCache {
  public:
    static constexpr int k_max_devices = 64;

    DmaDeviceAliasCache() noexcept { reset(); }

    DmaDeviceAliasCache(const DmaDeviceAliasCache&) = delete;
    DmaDeviceAliasCache& operator=(const DmaDeviceAliasCache&) = delete;

    void reset() noexcept;

    template <class CanUseHostPtrFn>
    bool needs_device_alias(int device, CanUseHostPtrFn&& query_can_use_host_ptr) noexcept {
        if (device < 0) return true;
        if (device >= k_max_devices) {
            return query_can_use_host_ptr(device) <= 0;
        }
        const auto idx = static_cast<std::size_t>(device);
        int8_t cached = state_[idx].load(std::memory_order_acquire);
        if (cached >= 0) return cached == 0;

        std::lock_guard<std::mutex> lock(mu_);
        cached = state_[idx].load(std::memory_order_relaxed);
        if (cached >= 0) return cached == 0;

        const int can_use = query_can_use_host_ptr(device);
        if (can_use < 0) return true;
        const int8_t stored = (can_use == 0) ? int8_t{0} : int8_t{1};
        state_[idx].store(stored, std::memory_order_release);
        return stored == 0;
    }

  private:
    std::mutex mu_;
    std::array<std::atomic<int8_t>, k_max_devices> state_{};
};

void* resolve_dma_operand(void* ptr, bool needs_alias, const DmaPtrAttrs& attrs,
                          bool* is_pageable_out = nullptr) noexcept;
const void* resolve_dma_operand(const void* ptr, bool needs_alias, const DmaPtrAttrs& attrs,
                                bool* is_pageable_out = nullptr) noexcept;

bool ranges_overlap(const void* a, std::size_t a_bytes, const void* b,
                    std::size_t b_bytes) noexcept;

namespace detail {

template <class FetchAttrsFn>
DmaResolvedWave plan_dma_wave_impl(std::span<const DmaCopy> ops, std::size_t start_offset,
                                   bool needs_alias, FetchAttrsFn&& fetch_attrs) noexcept {
    DmaResolvedWave wave{};
    std::size_t offset = start_offset;
    while (offset < ops.size() && wave.count < k_max_wave_ops) {
        const DmaCopy& op = ops[offset];
        if (op.bytes == 0) {
            ++offset;
            continue;
        }
        const DmaCopyAttrs op_attrs = fetch_attrs(offset, op);
        bool dst_pageable = false;
        bool src_pageable = false;
        void* const dst = resolve_dma_operand(op.dst, needs_alias, op_attrs.dst, &dst_pageable);
        const void* const src =
            resolve_dma_operand(op.src, needs_alias, op_attrs.src, &src_pageable);
        bool has_hazard = false;
        for (std::size_t i = 0; i < wave.count; ++i) {
            if (ranges_overlap(wave.srcs[i], wave.sizes[i], src, op.bytes) ||
                ranges_overlap(wave.dsts[i], wave.sizes[i], src, op.bytes) ||
                ranges_overlap(wave.srcs[i], wave.sizes[i], dst, op.bytes) ||
                ranges_overlap(wave.dsts[i], wave.sizes[i], dst, op.bytes)) {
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

DmaResolvedWave plan_dma_wave(std::span<const DmaCopy> ops, std::span<const DmaCopyAttrs> attrs,
                              std::size_t start_offset, bool needs_alias) noexcept;

template <class QueryPtrFn>
DmaResolvedWave plan_dma_wave(std::span<const DmaCopy> ops, std::size_t start_offset,
                              bool needs_alias, QueryPtrFn&& query_ptr) noexcept {
    return detail::plan_dma_wave_impl(
        ops, start_offset, needs_alias, [&](std::size_t, const DmaCopy& op) noexcept {
            DmaCopyAttrs attrs{};
            if (needs_alias && op.dst != nullptr) attrs.dst = query_ptr(op.dst);
            if (needs_alias && op.src != nullptr) attrs.src = query_ptr(op.src);
            return attrs;
        });
}

}  // namespace seppia::dma
