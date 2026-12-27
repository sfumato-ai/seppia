#pragma once

#include "core/arena.h"
#include "core/cuda_check.h"
#include "models/common/vram_reclaim_host.h"
#include "seppia/types.h"

#include <cstddef>
#include <functional>
#include <optional>
#include <type_traits>

namespace seppia::cuda {
class VmmReservoir;
}

namespace seppia::model {
struct MoeCache;
}

namespace seppia::models {

class SpillMoe;

struct ReclaimTargets {
    Stream stream = nullptr;
    std::size_t vram_floor_bytes = 0;
    std::optional<std::size_t> required_floor = std::nullopt;
    cuda::VmmReservoir* reservoir = nullptr;
    model::MoeCache* moe_bank = nullptr;
    SpillMoe* spill_moe = nullptr;
    int* pending_spill_settle_rows = nullptr;
    std::function<void()> release_scratch{};
    std::function<void()> clear_caches{};
    std::function<std::optional<std::size_t>()> query_free_vram_bytes{};
};

class [[nodiscard]] VramLoan {
  public:
    VramLoan() noexcept = default;
    ~VramLoan() noexcept;
    VramLoan(const VramLoan&) = delete;
    VramLoan& operator=(const VramLoan&) = delete;
    VramLoan(VramLoan&& other) noexcept;
    VramLoan& operator=(VramLoan&& other) noexcept;

    bool is_armed() const noexcept { return armed_; }
    bool did_reclaim() const noexcept { return did_reclaim_; }
    std::size_t borrowed_bytes() const noexcept {  // dead-wiring-ok: test-hook
        return armed_ && lent_bytes_ > prev_lent_bytes_ ? (lent_bytes_ - prev_lent_bytes_) : 0;
    }
    void release() noexcept;

  private:
    friend VramLoan reclaim_vram(const ReclaimTargets& targets, std::size_t need_bytes);

    model::MoeCache* moe_bank_ = nullptr;
    SpillMoe* spill_moe_ = nullptr;
    Stream stream_ = nullptr;
    std::size_t prev_lent_bytes_ = 0;
    std::size_t lent_bytes_ = 0;
    bool armed_ = false;
    bool did_reclaim_ = false;
};

static_assert(!std::is_polymorphic_v<VramLoan>);

[[nodiscard]] VramLoan reclaim_vram(const ReclaimTargets& targets, std::size_t need_bytes);

[[nodiscard]] inline VramLoan grow_arena(cuda::Arena& arena, std::size_t need_bytes,
                                         const ReclaimTargets& targets) {
    if (need_bytes <= arena.capacity_bytes()) return {};
    const std::size_t delta = need_bytes - arena.capacity_bytes();
    VramLoan loan = reclaim_vram(targets, delta);
    arena.resize(need_bytes, targets.stream);
    return loan;
}

template <class Encoder>
class VisionScratchGuard {
  public:
    VisionScratchGuard(Encoder* encoder, Stream stream, bool release_on_exit = true) noexcept
        : encoder_(encoder), stream_(stream), release_on_exit_(release_on_exit) {}
    ~VisionScratchGuard() noexcept {
        if (release_on_exit_) release();
    }
    VisionScratchGuard(const VisionScratchGuard&) = delete;
    VisionScratchGuard& operator=(const VisionScratchGuard&) = delete;

    void release() noexcept {
        if (encoder_ == nullptr) return;
        if (stream_ != nullptr) cuda::drain_teardown(stream_);
        if constexpr (requires(Encoder& e) { e.release_scratch(); }) {
            encoder_->release_scratch();
        }
        encoder_ = nullptr;
    }

  private:
    Encoder* encoder_ = nullptr;
    Stream stream_ = nullptr;
    bool release_on_exit_ = true;
};

}  // namespace seppia::models
