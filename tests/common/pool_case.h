#pragma once

#include "core/checked.h"
#include "engine/plan.h"
#include "seppia/memory_cost.h"

#include <algorithm>
#include <array>
#include <optional>

namespace seppia::testing {

struct PoolCase {
    models::BatchSpec spec{};
    draft::SlotCaps draft_caps{};
    int requested_max_batch_slots = 0;
    int target_ctx_tokens = 0;
    std::size_t free_vram_bytes = 0;
    std::size_t vram_reserve_bytes = std::size_t{320} << 20;
    std::size_t host_ram_available_bytes = 0;
    std::size_t host_ram_headroom_bytes = std::size_t{512} << 20;
    bool kv_grow = true;
    bool use_multi_slot_spec = true;
    int kv_initial_mapped_pages = 0;
    std::optional<int> requested_checkpoint_slots{};
    std::size_t returned_at_growth = 0;
    gpu::KvFormatFootprint kv_layout{};
};

inline models::PoolConfig resolve(const PoolCase& in) {
    const auto& spec = in.spec;
    if (in.target_ctx_tokens <= 0) return {.max_slots = 0};
    gpu::MemoryPlan plan{};
    plan.fitted_ctx_tokens = in.target_ctx_tokens;
    plan.kv_reserved_pages = checked::narrow<int>(
        checked::ceil_div(in.target_ctx_tokens, spec.page_tokens));
    if (spec.max_kv_pages > 0) {
        plan.kv_reserved_pages = std::min(plan.kv_reserved_pages, spec.max_kv_pages);
    }
    const int first = in.kv_initial_mapped_pages > 0 ? in.kv_initial_mapped_pages :
        (in.returned_at_growth > 0 ? gpu::k_kv_grow_steady_tokens / spec.page_tokens
                                   : plan.kv_reserved_pages);
    plan.kv_initial_mapped_pages = in.kv_grow ? std::min(first, plan.kv_reserved_pages)
                                              : plan.kv_reserved_pages;
    Options options{};
    options.max_batch_slots = in.requested_max_batch_slots;
    options.checkpoint_slots = in.requested_checkpoint_slots.value_or(spec.checkpoint_slots);
    options.use_multi_slot_spec = in.use_multi_slot_spec;

    using enum gpu::Phase;
    constexpr gpu::Resource device{gpu::ResourceKind::device};
    constexpr gpu::Resource ram{gpu::ResourceKind::ram};
    const gpu::Snapshot observed{{{device, {in.free_vram_bytes, in.vram_reserve_bytes,
                                            in.returned_at_growth}},
                                  {ram, {in.host_ram_available_bytes, in.host_ram_headroom_bytes}}}};
    const auto kv = in.kv_layout.page_tokens ? in.kv_layout :
        gpu::KvFormatFootprint{spec.page_tokens, spec.kv_page_bytes};
    const auto initial = kv.mapped_bytes(plan.kv_initial_mapped_pages);
    const auto reserved = kv.mapped_bytes(plan.kv_reserved_pages);
    const auto accepts = [&](const models::PoolConfig& c) {
        const bool extra = c.checkpoint_slots > 1 || (!options.max_batch_slots && c.max_slots > 2);
        const auto returns = extra ? 0 : std::min(reserved - initial, in.returned_at_growth);
        const std::array costs{
            gpu::PhaseCost{prepare, 1, device, initial},
            gpu::PhaseCost{prepare, 2, device, checked::mul(c.max_slots - 1, spec.slot_state_bytes)},
            gpu::PhaseCost{prepare, 3, device, checked::mul(c.checkpoint_slots, spec.checkpoint_bytes)},
            gpu::PhaseCost{prepare, 4, device, checked::mul(c.max_spec_verify_rows, spec.spec_verify_row_bytes)},
            gpu::PhaseCost{prepare, 5, device, checked::mul(std::max(0, c.neural_slots - 1),
                                                            in.draft_caps.neural_slot_bytes)},
            gpu::PhaseCost{prepare, 6, c.suffix_slots ? ram : device, checked::mul(c.suffix_slots, 4096)},
            gpu::PhaseCost{grow, 7, device, 0, returns},
            gpu::PhaseCost{grow, 8, device, reserved - initial},
        };
        return static_cast<bool>(gpu::plan_memory(observed, costs));
    };
    return plan::target_pool(spec, in.draft_caps, plan, options, spec.page_tokens, accepts);
}

}  // namespace seppia::testing
