#pragma once

#include "image/image.h"
#include "models/common/vision/layout.h"
#include "seppia/engine.h"
#include "seppia/types.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace seppia::cuda {
class VmmReservoir;
}

namespace seppia::model {
struct MoeCacheBank;
}

namespace seppia::models {

class SpillMoe;

enum class VisionReclaimAction : uint8_t {
    none = 0,
    clear_reservoir,
    release_scratch,
    borrow_spill,
};

struct VisionVramStep {
    VisionReclaimAction action = VisionReclaimAction::none;
    std::size_t deficit_bytes = 0;
    std::size_t target_spill_lent_bytes = 0;
};

constexpr VisionVramStep next_vision_vram_step(
    std::optional<std::size_t> free_vram_bytes, std::size_t need_bytes,
    std::size_t reservoir_bytes, bool can_release_scratch, bool can_borrow_spill,
    std::size_t prev_spill_lent_bytes, std::optional<std::size_t> required_floor = std::nullopt,
    std::optional<std::size_t> ownership_headroom_bytes = std::nullopt) {
    if (need_bytes == 0) return {};
    if (!free_vram_bytes) {
        if (required_floor) throw std::runtime_error("vision: cannot verify configured VRAM limit");
        return {};
    }
    const auto required = vision_host::sum(need_bytes, required_floor.value_or(0));
    const std::size_t physical_deficit =
        required > *free_vram_bytes ? (required - *free_vram_bytes) : std::size_t{0};
    const std::size_t ownership_deficit =
        (ownership_headroom_bytes && need_bytes > *ownership_headroom_bytes)
            ? (need_bytes - *ownership_headroom_bytes)
            : std::size_t{0};
    const std::size_t deficit = std::max(physical_deficit, ownership_deficit);
    if (deficit == 0) return {};
    if (reservoir_bytes > 0) return {VisionReclaimAction::clear_reservoir, deficit, 0};
    if (can_release_scratch) return {VisionReclaimAction::release_scratch, deficit, 0};
    if (can_borrow_spill) {
        return {VisionReclaimAction::borrow_spill, deficit,
                vision_host::sum(prev_spill_lent_bytes, deficit)};
    }
    if (required_floor || ownership_deficit > 0) {
        throw std::runtime_error("vision: image exceeds configured VRAM limit");
    }
    return {VisionReclaimAction::none, deficit, 0};
}

inline std::vector<PromptImage> filter_active_prompt_images(std::span<const PromptImage> images,
                                                            const image::GridSpec& grid,
                                                            int start_pos, int end_pos) {
    std::vector<PromptImage> out;
    for (const PromptImage& img : images) {
        (void)vision_host::area(img.height_px, img.width_px, 3);
        const int64_t n_tokens = grid.tokens(img.height_px, img.width_px);
        if (img.token_pos + n_tokens > start_pos && img.token_pos < end_pos) {
            out.push_back(img);
        }
    }
    return out;
}

template <class Encoder>
std::size_t measure_vision_request(std::span<const PromptImage> images, Encoder* encoder) {
    if (encoder == nullptr) return 0;
    std::size_t outputs = 0;
    std::size_t scratch = 0;
    std::size_t stage = 0;
    std::size_t peak = 0;
    for (const PromptImage& img : images) {
        const auto m = encoder->measure_image(img.height_px, img.width_px);
        outputs = vision_host::sum(outputs, m.output_bytes);
        scratch = std::max(scratch, m.scratch_growth_bytes);
        stage = std::max(stage, m.stage_growth_bytes);
        const auto retained = vision_host::sum(outputs, vision_host::sum(scratch, stage));
        peak = std::max(peak, vision_host::sum(retained, m.temporary_bytes));
    }
    return peak;
}

struct VisionVramReclaimContext {
    Stream stream = nullptr;
    std::optional<std::size_t> required_floor;
    cuda::VmmReservoir* reservoir = nullptr;
    SpillMoe* spill_moe = nullptr;
    model::MoeCacheBank* moe_bank = nullptr;
    int* pending_spill_settle_rows = nullptr;
    std::function<void()> before_moe_remap;
    std::function<void()> release_prefill_scratch;
    std::function<std::optional<std::size_t>()> query_free_vram_bytes;
    std::function<std::optional<std::size_t>()> query_ownership_headroom_bytes;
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

    bool borrowed_spill() const noexcept { return armed_; }  // dead-wiring-ok: test-hook
    std::size_t borrowed_bytes() const noexcept {  // dead-wiring-ok: test-hook
        return armed_ && lent_bytes_ > prev_lent_bytes_ ? (lent_bytes_ - prev_lent_bytes_) : 0;
    }
    void release() noexcept;

  private:
    SpillMoe* spill_moe_ = nullptr;
    model::MoeCacheBank* moe_bank_ = nullptr;
    std::vector<int> prev_moe_counts_;
    Stream stream_ = nullptr;
    std::size_t prev_lent_bytes_ = 0;
    std::size_t lent_bytes_ = 0;
    bool armed_ = false;
};

static_assert(!std::is_polymorphic_v<VisionVramGuard>);

}  // namespace seppia::models
