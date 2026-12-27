#pragma once

#include "core/checked.h"
#include "seppia/gpu_facts.h"
#include "seppia/memory_cost.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <type_traits>

namespace seppia::models {

enum class ReclaimAction : uint8_t {
    none = 0,
    clear_reservoir,
    release_scratch,
    clear_caches,
    lend_moe,
};

struct ReclaimStep {
    ReclaimAction action = ReclaimAction::none;
    std::size_t deficit_bytes = 0;
    std::size_t target_lent_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<ReclaimStep>);
static_assert(!std::is_polymorphic_v<ReclaimStep>);

struct ReclaimState {
    std::optional<std::size_t> free_vram_bytes{};
    std::size_t need_bytes = 0;
    std::size_t reservoir_bytes = 0;
    bool can_release_scratch = false;
    bool can_clear_caches = false;
    bool can_lend_moe = false;
    std::size_t prev_lent_bytes = 0;
    std::optional<std::size_t> required_floor = std::nullopt;
};
static_assert(std::is_trivially_copyable_v<ReclaimState>);
static_assert(!std::is_polymorphic_v<ReclaimState>);

constexpr ReclaimStep next_reclaim_step(const ReclaimState& state) {
    if (state.need_bytes == 0) return {};
    if (!state.free_vram_bytes) {
        if (state.required_floor) {
            throw std::runtime_error("vram_reclaim: cannot verify configured VRAM limit");
        }
        return {};
    }
    const std::size_t required =
        checked::add(state.need_bytes, state.required_floor.value_or(0));
    const std::size_t deficit =
        vram::vram_reclaim_deficit_bytes(required, *state.free_vram_bytes);
    if (deficit == 0) return {};
    if (state.reservoir_bytes > 0) return {ReclaimAction::clear_reservoir, deficit, 0};
    if (state.can_release_scratch) return {ReclaimAction::release_scratch, deficit, 0};
    if (state.can_lend_moe) {
        return {ReclaimAction::lend_moe, deficit,
                checked::add(state.prev_lent_bytes, deficit)};
    }
    if (state.can_clear_caches) return {ReclaimAction::clear_caches, deficit, 0};
    if (state.required_floor) {
        throw std::runtime_error("vram_reclaim: request exceeds configured VRAM limit");
    }
    return {ReclaimAction::none, deficit, 0};
}

struct ReclaimHostOps {
    std::function<std::optional<std::size_t>()> query_free_vram_bytes;
    std::function<std::size_t()> reservoir_bytes;
    std::function<void()> clear_reservoir;
    std::function<void()> release_scratch;
    std::function<void()> clear_caches;
    std::function<bool()> can_lend_moe;
    std::function<std::size_t()> current_lent_bytes;
    std::function<std::size_t(std::size_t target_lent_bytes)> lend_moe;
    std::function<void(std::size_t deficit_bytes)> on_tight;
};

struct ReclaimHostResult {
    bool did_reclaim = false;
    bool lent_moe = false;
    std::size_t prev_lent_bytes = 0;
    std::size_t actual_lent_bytes = 0;
    std::size_t remaining_deficit_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<ReclaimHostResult>);
static_assert(!std::is_polymorphic_v<ReclaimHostResult>);

constexpr bool should_release_vision_scratch(gpu::VisionMode mode, bool loan_armed,
                                             bool did_reclaim) noexcept {
    return mode == gpu::VisionMode::dynamic || loan_armed || did_reclaim;
}

inline ReclaimHostResult reclaim_vram_host(const ReclaimHostOps& ops, std::size_t need_bytes,
                                           std::optional<std::size_t> required_floor = std::nullopt) {
    ReclaimHostResult out{};
    if (need_bytes == 0) return out;
    bool reservoir_cleared = false;
    bool scratch_released = false;
    bool caches_cleared = false;
    bool moe_lent = false;
    for (;;) {
        const std::optional<std::size_t> free_now =
            ops.query_free_vram_bytes ? ops.query_free_vram_bytes() : std::nullopt;
        const std::size_t res_bytes =
            (!reservoir_cleared && ops.reservoir_bytes && ops.clear_reservoir)
                ? ops.reservoir_bytes()
                : 0;
        const bool can_scratch = !scratch_released && static_cast<bool>(ops.release_scratch);
        const bool can_caches = !caches_cleared && static_cast<bool>(ops.clear_caches);
        const bool can_moe =
            !moe_lent && static_cast<bool>(ops.lend_moe) &&
            (!ops.can_lend_moe || ops.can_lend_moe());
        const std::size_t prev_lent =
            (can_moe && ops.current_lent_bytes) ? ops.current_lent_bytes() : 0;

        const ReclaimStep step = next_reclaim_step(ReclaimState{
            .free_vram_bytes = free_now,
            .need_bytes = need_bytes,
            .reservoir_bytes = res_bytes,
            .can_release_scratch = can_scratch,
            .can_clear_caches = can_caches,
            .can_lend_moe = can_moe,
            .prev_lent_bytes = prev_lent,
            .required_floor = required_floor,
        });
        switch (step.action) {
            case ReclaimAction::none:
                out.remaining_deficit_bytes = step.deficit_bytes;
                if (step.deficit_bytes > 0) {
                    if (ops.on_tight) ops.on_tight(step.deficit_bytes);
                }
                return out;
            case ReclaimAction::clear_reservoir:
                ops.clear_reservoir();
                reservoir_cleared = true;
                out.did_reclaim = true;
                break;
            case ReclaimAction::release_scratch:
                ops.release_scratch();
                scratch_released = true;
                out.did_reclaim = true;
                break;
            case ReclaimAction::clear_caches:
                ops.clear_caches();
                caches_cleared = true;
                out.did_reclaim = true;
                break;
            case ReclaimAction::lend_moe: {
                moe_lent = true;
                const std::size_t actual_lent = ops.lend_moe(step.target_lent_bytes);
                if (actual_lent > prev_lent) {
                    out.did_reclaim = true;
                    out.lent_moe = true;
                    out.prev_lent_bytes = prev_lent;
                    out.actual_lent_bytes = actual_lent;
                }
                if (ops.reservoir_bytes && ops.clear_reservoir && ops.reservoir_bytes() > 0) {
                    ops.clear_reservoir();
                    reservoir_cleared = true;
                    out.did_reclaim = true;
                }
                break;
            }
        }
    }
}

}  // namespace seppia::models
