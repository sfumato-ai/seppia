#include "models/common/elastic_vmm_host.h"

#include "seppia/vram.h"

#include <algorithm>
#include <cstddef>

namespace seppia::model {
namespace {

std::size_t kv_plane_grow_delta(const KvPlaneSpec& plane, int target_pages) noexcept {
    if (plane.is_fallback || target_pages <= 0 || plane.page_stride_bytes == 0) return 0;
    const std::size_t target_bytes =
        vram::mul_div_floor(static_cast<std::size_t>(target_pages), plane.page_stride_bytes, 1);
    if (target_bytes <= plane.mapped_bytes) return 0;
    const std::size_t aligned = plane.granularity_bytes > 0
                                    ? math::align_up(target_bytes, plane.granularity_bytes)
                                    : target_bytes;
    return aligned > plane.mapped_bytes ? (aligned - plane.mapped_bytes) : 0;
}

std::size_t kv_plane_shrink_release(const KvPlaneSpec& plane, int target_pages) noexcept {
    if (plane.is_fallback || target_pages < 0 || plane.page_stride_bytes == 0) return 0;
    const std::size_t keep_bytes =
        vram::mul_div_floor(static_cast<std::size_t>(target_pages), plane.page_stride_bytes, 1);
    const std::size_t aligned = plane.granularity_bytes > 0
                                    ? math::align_up(keep_bytes, plane.granularity_bytes)
                                    : keep_bytes;
    return plane.mapped_bytes > aligned ? (plane.mapped_bytes - aligned) : 0;
}

}  // namespace

ElasticStepPlan plan_elastic_grow_step(const ElasticStepInput& in,
                                       std::span<const KvPlaneSpec> kv_planes,
                                       std::span<const MoePlaneSpec> moe_planes) noexcept {
    ElasticStepPlan out{};
    const int cur_pages = std::max(0, in.current_mapped_pages);
    const int clamped_max = std::max(cur_pages, in.max_pages);
    const int target = std::clamp(in.target_pages, cur_pages, clamped_max);
    out.clamped_target_pages = target;
    out.next_spill_lent_bytes = in.spill_lent_bytes;
    out.next_moe_slots = in.moe_live_slots;
    if (target <= cur_pages) {
        out.is_noop = true;
        return out;
    }
    out.is_noop = false;

    std::size_t need_bytes = 0;
    for (const KvPlaneSpec& p : kv_planes) {
        need_bytes = vram::sat_add(need_bytes, kv_plane_grow_delta(p, target));
    }
    out.kv_delta_bytes = need_bytes;

    if (!in.is_initial_map && need_bytes > 0) {
        const std::size_t want_total = vram::sat_add(need_bytes, in.grow_headroom_bytes);
        const std::size_t usable =
            vram::sat_add(in.usable_vram_above_floor_bytes, in.reservoir_cached_bytes);
        if (usable < want_total) {
            const std::size_t deficit = want_total - usable;
            if (in.has_spill_moe) {
                out.next_spill_lent_bytes = vram::sat_add(in.spill_lent_bytes, deficit);
            }
            if (!moe_planes.empty() && in.moe_live_slots > in.moe_floor_slots) {
                out.next_moe_slots = plan_moe_shrink_slots(moe_planes, in.moe_live_slots,
                                                           in.moe_floor_slots, deficit);
            }
        }
    }
    return out;
}

ElasticStepPlan plan_elastic_shrink_step(const ElasticStepInput& in,
                                         std::span<const KvPlaneSpec> kv_planes,
                                         std::span<const MoePlaneSpec> moe_planes) noexcept {
    ElasticStepPlan out{};
    const int cur_pages = std::max(0, in.current_mapped_pages);
    const int min_pages = std::clamp(std::max(1, in.init_mapped_pages), 1, std::max(1, cur_pages));
    const int target = std::clamp(in.target_pages, min_pages, cur_pages);
    out.clamped_target_pages = target;
    out.next_spill_lent_bytes = in.spill_lent_bytes;
    out.next_moe_slots = in.moe_live_slots;
    if (target >= cur_pages) {
        out.is_noop = true;
        return out;
    }
    out.is_noop = false;

    const bool moe_degraded =
        !moe_planes.empty() && in.moe_max_slots > 0 && in.moe_live_slots < in.moe_max_slots;
    out.keep_reservoir_for_moe = moe_degraded || (in.has_spill_moe && in.spill_lent_bytes > 0);

    std::size_t released_bytes = 0;
    for (const KvPlaneSpec& p : kv_planes) {
        released_bytes = vram::sat_add(released_bytes, kv_plane_shrink_release(p, target));
    }
    out.kv_delta_bytes = released_bytes;

    if (in.has_spill_moe && in.spill_lent_bytes > 0) {
        out.next_spill_lent_bytes =
            target <= min_pages ? std::size_t{0} : vram::sat_sub(in.spill_lent_bytes, released_bytes);
    }
    if (moe_degraded) {
        const std::size_t avail = vram::sat_add(
            in.usable_vram_above_floor_bytes,
            vram::sat_add(in.reservoir_cached_bytes,
                          out.keep_reservoir_for_moe ? released_bytes : std::size_t{0}));
        int next_slots =
            plan_moe_regrow_slots(moe_planes, in.moe_live_slots, in.moe_max_slots, avail);
        if (target <= min_pages && next_slots < in.moe_max_slots && in.raw_free_vram_bytes > 0) {
            constexpr std::size_t k_restore_guard_bytes = std::size_t{256} << 20;
            const std::size_t restore_avail = vram::sat_add(
                vram::sat_sub(in.raw_free_vram_bytes, k_restore_guard_bytes),
                vram::sat_add(in.reservoir_cached_bytes,
                              out.keep_reservoir_for_moe ? released_bytes : std::size_t{0}));
            next_slots = std::max(
                next_slots,
                plan_moe_regrow_slots(moe_planes, in.moe_live_slots, in.moe_max_slots,
                                      restore_avail));
        }
        out.next_moe_slots = next_slots;
    }
    return out;
}

SpillStats summarize_spill_stats_host(const MoeCacheBankSnapshot& bank,
                                      const SpillStats* spill_moe_stats,
                                      const gpu::MemoryPlan& plan) noexcept {
    int elastic = 0;
    int planned_spilled = 0;
    for (const gpu::LayerExpertPlan& lp : plan.expert_layers) {
        if (lp.is_elastic) {
            ++elastic;
        } else if (lp.peer_vram_slots == 0 && (lp.ram_slots > 0 || lp.nvme_slots > 0)) {
            ++planned_spilled;
        }
    }
    if (spill_moe_stats != nullptr) {
        SpillStats s = *spill_moe_stats;
        s.elastic_layers = elastic;
        return s;
    }
    SpillStats s{};
    const bool bank_spilled = plan.has_spilled_experts || bank.is_degraded;
    s.is_active = bank_spilled;
    s.mode = SpillMode::gpu;
    s.elastic_layers = elastic;
    if (bank.is_degraded) {
        s.spilled_layers = std::max(planned_spilled, bank.table_count);
    } else if (plan.has_spilled_experts) {
        s.spilled_layers = planned_spilled > 0 ? planned_spilled : bank.table_count;
    }
    if (bank.has_planes || bank.table_count > 0) {
        s.min_layer_live_slots = bank.live_slots;
        s.max_layer_slots = bank.max_slots;
    }
    return s;
}

}  // namespace seppia::model
