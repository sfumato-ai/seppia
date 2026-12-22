#pragma once

#include "image/image.h"
#include "seppia/engine.h"
#include "seppia/types.h"
#include "seppia/vram.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <type_traits>

namespace seppia::cuda {
class VmmReservoir;
}

namespace seppia::models {

class SpillMoe;

struct VisionVramDeficit {
    std::size_t deficit_bytes = 0;
    std::size_t target_spill_lent_bytes = 0;
    bool should_clear_reservoir = false;
    bool should_release_scratch = false;
    bool should_borrow_spill = false;
};

constexpr VisionVramDeficit plan_vision_vram_reclaim(std::size_t free_vram_bytes,
                                                     std::size_t need_bytes,
                                                     std::size_t reservoir_bytes,
                                                     bool has_release_scratch,
                                                     bool can_borrow_spill,
                                                     std::size_t prev_spill_lent_bytes) noexcept {
    VisionVramDeficit out{};
    if (need_bytes == 0 || free_vram_bytes >= need_bytes) return out;
    out.deficit_bytes = need_bytes - free_vram_bytes;
    out.should_clear_reservoir = reservoir_bytes > 0;
    const std::size_t after_reservoir = vram::sat_add(free_vram_bytes, reservoir_bytes);
    if (after_reservoir >= need_bytes) return out;
    out.should_release_scratch = has_release_scratch;
    if (can_borrow_spill) {
        out.should_borrow_spill = true;
        out.target_spill_lent_bytes =
            vram::sat_add(prev_spill_lent_bytes, need_bytes - after_reservoir);
    }
    return out;
}

template <class MeasureFn>
std::size_t estimate_vision_encode_scratch_bytes(std::span<const PromptImage> images,
                                                 int hidden_dim, const image::GridSpec& grid,
                                                 MeasureFn&& measure_work_bytes) noexcept {
    if (images.empty() || hidden_dim <= 0) return 0;
    std::size_t out_bytes = 0;
    std::size_t max_work_bytes = 0;
    for (const PromptImage& img : images) {
        if (img.height_px <= 0 || img.width_px <= 0) continue;
        const int toks = grid.tokens(img.height_px, img.width_px);
        out_bytes = vram::sat_add(out_bytes, static_cast<std::size_t>(std::max(0, toks)) *
                                                 static_cast<std::size_t>(hidden_dim) *
                                                 sizeof(uint16_t));
        try {
            max_work_bytes = std::max(
                max_work_bytes,
                static_cast<std::size_t>(measure_work_bytes(img.height_px, img.width_px)));
        } catch (...) {
            max_work_bytes = std::max(max_work_bytes, std::size_t{256} << 20);
        }
    }
    constexpr std::size_t k_margin_bytes = std::size_t{32} << 20;
    return vram::sat_add(vram::sat_add(out_bytes, max_work_bytes), k_margin_bytes);
}

struct VisionVramReclaimContext {
    Stream stream = nullptr;
    cuda::VmmReservoir* reservoir = nullptr;
    SpillMoe* spill_moe = nullptr;
    int* pending_spill_settle_rows = nullptr;
    std::function<void()> release_prefill_scratch;
    std::function<std::optional<std::size_t>()> query_free_vram_bytes;
};

class VisionVramGuard {
  public:
    VisionVramGuard() noexcept = default;
    ~VisionVramGuard() noexcept;
    VisionVramGuard(const VisionVramGuard&) = delete;
    VisionVramGuard& operator=(const VisionVramGuard&) = delete;
    VisionVramGuard(VisionVramGuard&& other) noexcept;
    VisionVramGuard& operator=(VisionVramGuard&& other) noexcept;

    static VisionVramGuard acquire(const VisionVramReclaimContext& ctx, std::size_t need_bytes);

    bool borrowed_spill() const noexcept { return armed_; }
    std::size_t borrowed_bytes() const noexcept {
        return armed_ && lent_bytes_ > prev_lent_bytes_ ? (lent_bytes_ - prev_lent_bytes_) : 0;
    }
    void release() noexcept;

  private:
    SpillMoe* spill_moe_ = nullptr;
    Stream stream_ = nullptr;
    std::size_t prev_lent_bytes_ = 0;
    std::size_t lent_bytes_ = 0;
    bool armed_ = false;
};

static_assert(!std::is_polymorphic_v<VisionVramGuard>);

}  // namespace seppia::models
