#pragma once

#include "core/checked.h"
#include "seppia/gpu_facts.h"
#include "seppia/memory_cost.h"
#include "seppia/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <type_traits>

namespace seppia::cuda {
class Arena;
class VmmReservoir;
}

namespace seppia::draft {
class Drafter;
}

namespace seppia::model {
struct MoeCache;
}

namespace seppia::models {

class Model;
class SpillMoe;

enum class ReclaimMode : uint8_t {
    advisory = 0,
    strict_floor = 1,
};

enum class ReclaimAction : uint8_t {
    none = 0,
    clear_reservoir,
    release_scratch,
    lend_moe,
    clear_caches,
};

struct ReclaimStep {
    ReclaimAction action = ReclaimAction::none;
    std::size_t deficit_bytes = 0;
    std::size_t target_lent_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<ReclaimStep>);

struct ReclaimState {
    std::optional<std::size_t> free_vram_bytes{};
    std::size_t need_bytes = 0;
    std::size_t reservoir_bytes = 0;
    bool can_release_scratch = false;
    bool can_clear_caches = false;
    bool can_lend_moe = false;
    std::size_t prev_lent_bytes = 0;
    ReclaimMode mode = ReclaimMode::advisory;
    std::size_t floor_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<ReclaimState>);

constexpr ReclaimStep next_reclaim_step(const ReclaimState& state) {
    if (state.need_bytes == 0) return {};
    if (!state.free_vram_bytes) {
        if (state.mode == ReclaimMode::strict_floor) {
            throw std::runtime_error("reclaim: cannot verify configured VRAM limit");
        }
        return {};
    }
    const std::size_t required = vram::sat_add(state.need_bytes, state.floor_bytes);
    const std::size_t deficit =
        vram::vram_reclaim_deficit_bytes(required, *state.free_vram_bytes);
    if (deficit == 0) return {};
    if (state.reservoir_bytes > 0) return {ReclaimAction::clear_reservoir, deficit, 0};
    if (state.can_release_scratch) return {ReclaimAction::release_scratch, deficit, 0};
    if (state.can_lend_moe) {
        return {ReclaimAction::lend_moe, deficit, vram::sat_add(state.prev_lent_bytes, deficit)};
    }
    if (state.can_clear_caches) return {ReclaimAction::clear_caches, deficit, 0};
    if (state.mode == ReclaimMode::strict_floor) {
        throw std::runtime_error("reclaim: request exceeds configured VRAM limit");
    }
    return {ReclaimAction::none, deficit, 0};
}

constexpr bool should_release_vision_scratch(gpu::VisionMode mode, bool loan_armed,
                                             bool did_reclaim) noexcept {
    return mode == gpu::VisionMode::dynamic || loan_armed || did_reclaim;
}

struct ReclaimTargets {
    Stream stream = nullptr;
    std::size_t vram_floor_bytes = 0;
    ReclaimMode mode = ReclaimMode::advisory;
    cuda::VmmReservoir* reservoir = nullptr;
    std::array<cuda::Arena*, 4> scratch_arenas{};
    model::MoeCache* moe_bank = nullptr;
    SpillMoe* spill_moe = nullptr;
    int* pending_spill_settle_rows = nullptr;
    Model* model = nullptr;
    draft::Drafter* drafter = nullptr;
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

[[nodiscard]] VramLoan reclaim_vram(const ReclaimTargets& targets, std::size_t need_bytes);

[[nodiscard]] VramLoan grow_arena(cuda::Arena& arena, std::size_t need_bytes,
                                  const ReclaimTargets& targets);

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

    void release() noexcept;

  private:
    Encoder* encoder_ = nullptr;
    Stream stream_ = nullptr;
    bool release_on_exit_ = true;
};

void drain_reclaim_teardown(Stream stream) noexcept;

template <class Encoder>
void VisionScratchGuard<Encoder>::release() noexcept {
    if (encoder_ == nullptr) return;
    if (stream_ != nullptr) drain_reclaim_teardown(stream_);
    if constexpr (requires(Encoder& e) { e.release_scratch(); }) {
        encoder_->release_scratch();
    }
    encoder_ = nullptr;
}

}  // namespace seppia::models
