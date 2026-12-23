#include "models/common/elastic_vmm_host.h"

#include "core/checked.h"

#include "core/math.h"
#include "seppia/vram.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace seppia::model {
namespace {

std::size_t add_bytes(std::size_t a, std::size_t b) {
    if (b > std::numeric_limits<std::size_t>::max() - a) {
        throw std::overflow_error("VMM: byte total overflow");
    }
    return a + b;
}

template <class Plane>
std::size_t mapped_target_bytes(const Plane& plane, std::size_t count, std::size_t stride) {
    if (stride == 0) return plane.mapped_bytes;
    if (count > std::numeric_limits<std::size_t>::max() / stride) {
        throw std::overflow_error("VMM: plane size overflow");
    }
    const std::size_t bytes = std::max(count * stride, plane.used_bytes);
    const std::size_t gran = plane.is_fallback ? 1 : plane.granularity_bytes;
    if (gran == 0) throw std::invalid_argument("VMM: zero granularity");
    const std::size_t target = math::align_up(bytes, gran);
    if (target < bytes) throw std::overflow_error("VMM: alignment overflow");
    if (target > plane.reserved_bytes) throw std::length_error("VMM: plane exceeds reservation");
    if (target >= plane.mapped_bytes || plane.chunks.empty()) return target;
    std::size_t retained = plane.mapped_bytes;
    for (auto it = plane.chunks.rbegin(); it != plane.chunks.rend(); ++it) {
        if (*it > retained - target) break;
        retained -= *it;
    }
    return retained;
}

template <class Predicate>
int largest_slot_count(int lo, int hi, Predicate fits) {
    while (lo < hi) {
        const int mid = std::midpoint(hi, lo);
        if (fits(mid)) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

}  // namespace

std::size_t kv_plane_target_bytes(const KvPlaneSpec& plane, int pages) {
    if (pages < 0) throw std::invalid_argument("VMM: negative page count");
    return mapped_target_bytes(plane, static_cast<std::size_t>(pages), plane.page_stride_bytes);
}

std::size_t moe_plane_target_bytes(const MoePlaneSpec& plane, int slots) {
    if (plane.is_fallback) return plane.mapped_bytes;
    if (slots < 0 || plane.fetch_scratch_slots < 0 || plane.max_slots < 0) {
        throw std::invalid_argument("VMM: negative slot count");
    }
    const int capped = plane.max_slots > 0 ? std::min(slots, plane.max_slots) : slots;
    const auto count = static_cast<std::size_t>(capped) +
                       static_cast<std::size_t>(plane.fetch_scratch_slots);
    return mapped_target_bytes(plane, count, plane.stride_bytes);
}

std::vector<int> fit_cache_prefix(const gpu::Snapshot& snapshot, int device,
                                  std::span<const gpu::CacheLayer> layers,
                                  std::span<const MoePlaneSpec> planes) {
    const gpu::CacheSchedule schedule(layers);
    const gpu::Interval range{0, checked::narrow<int>(schedule.extra_slots()), true};
    const auto best = gpu::largest_fitting(std::span(&range, 1), [&](int n) {
        const auto counts = schedule.prefix(static_cast<std::size_t>(n));
        gpu::PhaseCost cost{gpu::Phase::fill, 1, {gpu::ResourceKind::device, device}};
        for (const auto& plane : planes) {
            const auto idx = plane.layer_index;
            if (idx >= layers.size() || plane.max_slots != layers[idx].max_slots ||
                moe_plane_target_bytes(plane, layers[idx].floor_slots) > plane.mapped_bytes) {
                throw std::logic_error("unbacked expert cache floor");
            }
            const auto target = moe_plane_target_bytes(plane, counts[idx]);
            if (target > plane.mapped_bytes) {
                cost.acquire_bytes = checked::add(cost.acquire_bytes, target - plane.mapped_bytes);
            }
        }
        const auto fit = gpu::plan_memory(snapshot, std::span(&cost, 1));
        if (fit.status == gpu::FitStatus::exhausted) return false;
        if (!fit) throw std::runtime_error("invalid expert cache constraints");
        return true;
    });
    if (!best) throw std::runtime_error("base cache exceeds the observed device budget");
    return schedule.prefix(static_cast<std::size_t>(*best));
}

std::size_t moe_planes_regrow_delta_bytes(std::span<const MoePlaneSpec> planes, int next_slots) {
    std::size_t sum = 0;
    for (const auto& p : planes) {
        sum = add_bytes(sum, vram::sat_sub(moe_plane_target_bytes(p, next_slots), p.mapped_bytes));
    }
    return sum;
}

std::size_t moe_planes_shrink_release_bytes(std::span<const MoePlaneSpec> planes, int next_slots) {
    std::size_t sum = 0;
    for (const auto& p : planes) {
        sum = add_bytes(sum, vram::sat_sub(p.mapped_bytes, moe_plane_target_bytes(p, next_slots)));
    }
    return sum;
}

int plan_moe_regrow_slots(std::span<const MoePlaneSpec> planes, int live_slots, int max_slots,
                          std::size_t avail_bytes) {
    const int hi = std::max(0, max_slots);
    return largest_slot_count(std::clamp(live_slots, 0, hi), hi, [&](int slots) {
        return moe_planes_regrow_delta_bytes(planes, slots) <= avail_bytes;
    });
}

int plan_moe_shrink_slots(std::span<const MoePlaneSpec> planes, int live_slots, int floor_slots,
                          std::size_t deficit_bytes) {
    const int hi = std::max(0, live_slots);
    if (deficit_bytes == 0) return hi;
    return largest_slot_count(std::clamp(floor_slots, 0, hi), hi - 1, [&](int slots) {
        return moe_planes_shrink_release_bytes(planes, slots) >= deficit_bytes;
    });
}

ElasticStepPlan plan_elastic_grow_step(const ElasticStepInput& in,
                                       std::span<const KvPlaneSpec> kv_planes,
                                       std::span<const MoePlaneSpec> moe_planes) {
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
        const std::size_t bytes = kv_plane_target_bytes(p, target);
        if (!p.is_fallback) need_bytes = add_bytes(need_bytes, vram::sat_sub(bytes, p.mapped_bytes));
    }
    out.kv_delta_bytes = need_bytes;

    if (!in.is_initial_map && need_bytes > 0) {
        const std::size_t usable =
            vram::sat_add(in.usable_vram_above_floor_bytes, in.reservoir_cached_bytes);
        if (usable < need_bytes) {
            const std::size_t deficit = need_bytes - usable;
            if (in.has_spill_moe) {
                out.next_spill_lent_bytes = add_bytes(in.spill_lent_bytes, deficit);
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
                                         std::span<const MoePlaneSpec> moe_planes) {
    ElasticStepPlan out{};
    const int cur_pages = std::max(0, in.current_mapped_pages);
    const int min_pages = std::min(cur_pages, std::max(1, in.init_mapped_pages));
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
        if (p.is_fallback) continue;
        const std::size_t keep = kv_plane_target_bytes(p, target);
        released_bytes = add_bytes(released_bytes, vram::sat_sub(p.mapped_bytes, keep));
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
