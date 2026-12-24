#include "models/common/elastic_vmm_host.h"

#include "core/admission.h"
#include "core/checked.h"

#include "seppia/vram.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace seppia::model {
namespace {

template <class Plane>
std::size_t mapped_target_bytes(const Plane& plane, std::size_t count, std::size_t stride) {
    if (stride == 0) return plane.mapped_bytes;
    const std::size_t bytes = std::max(checked::mul(count, stride), plane.used_bytes);
    const std::size_t target = checked::round_up(bytes, plane.is_fallback ? 1 : plane.granularity_bytes);
    if (target > plane.reserved_bytes) throw std::length_error("VMM: plane exceeds reservation");
    if (target >= plane.mapped_bytes || plane.chunks.empty()) return target;
    std::size_t retained = plane.mapped_bytes;
    for (auto it = plane.chunks.rbegin(); it != plane.chunks.rend(); ++it) {
        if (*it > retained - target) break;
        retained -= *it;
    }
    return retained;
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
    if (!best) {
        throw admission::Exhausted({gpu::ResourceKind::device, device}, "expert cache floor");
    }
    return schedule.prefix(static_cast<std::size_t>(*best));
}

std::size_t moe_planes_regrow_delta_bytes(std::span<const MoePlaneSpec> planes, int next_slots) {
    std::size_t sum = 0;
    for (const auto& p : planes) {
        sum = checked::add(sum, vram::sat_sub(moe_plane_target_bytes(p, next_slots), p.mapped_bytes));
    }
    return sum;
}

std::size_t moe_planes_shrink_release_bytes(std::span<const MoePlaneSpec> planes, int next_slots) {
    std::size_t sum = 0;
    for (const auto& p : planes) {
        sum = checked::add(sum, vram::sat_sub(p.mapped_bytes, moe_plane_target_bytes(p, next_slots)));
    }
    return sum;
}

int plan_moe_regrow_slots(std::span<const MoePlaneSpec> planes, int live_slots, int max_slots,
                          std::size_t avail_bytes) {
    const int hi = std::max(0, max_slots);
    const int lo = std::clamp(live_slots, 0, hi);
    const gpu::Interval range{lo, hi, true};
    return gpu::largest_fitting(std::span(&range, 1), [&](int slots) {
               return moe_planes_regrow_delta_bytes(planes, slots) <= avail_bytes;
           })
        .value_or(lo);
}

int plan_moe_shrink_slots(std::span<const MoePlaneSpec> planes, int live_slots, int floor_slots,
                          std::size_t deficit_bytes) {
    const int hi = std::max(0, live_slots);
    if (deficit_bytes == 0) return hi;
    const int lo = std::clamp(floor_slots, 0, hi);
    if (lo > hi - 1) return lo;
    const gpu::Interval range{lo, hi - 1, true};
    return gpu::largest_fitting(std::span(&range, 1), [&](int slots) {
               return moe_planes_shrink_release_bytes(planes, slots) >= deficit_bytes;
           })
        .value_or(lo);
}

ElasticStepPlan plan_elastic_step(const ElasticStepInput& in,
                                  std::span<const KvPlaneSpec> kv_planes,
                                  std::span<const MoePlaneSpec> moe_planes) {
    ElasticStepPlan out;
    const auto cur = std::max(0, in.current_mapped_pages);
    const auto floor = std::min(cur, std::max(1, in.init_mapped_pages));
    const auto pages = in.shrink ? std::clamp(in.target_pages, floor, cur)
                                 : std::clamp(in.target_pages, cur, std::max(cur, in.max_pages));
    out.clamped_target_pages = pages;
    if (in.layers.size() != in.live.size()) throw std::logic_error("incomplete cache counts");
    std::size_t live_prefix = 0;
    bool degraded = false;
    for (std::size_t i = 0; i < in.layers.size(); ++i) {
        const auto& layer = in.layers[i];
        if (in.live[i] < layer.floor_slots || in.live[i] > layer.max_slots) {
            throw std::logic_error("cache occupancy outside admitted bounds");
        }
        live_prefix = checked::add(live_prefix, in.live[i] - layer.floor_slots);
        degraded |= in.live[i] < layer.max_slots;
    }
    if (pages == cur && !degraded) return out;
    out.is_noop = false;
    std::vector<std::size_t> kv_targets;
    for (const auto& plane : kv_planes) {
        const auto target = kv_plane_target_bytes(plane, pages);
        kv_targets.push_back(target);
        if (!plane.is_fallback) {
            const auto prior = plane.mapped_bytes;
            out.kv_delta_bytes = checked::add(out.kv_delta_bytes,
                                             target > prior ? target - prior : prior - target);
        }
    }

    std::size_t unit = 0;
    bool monotone = true;
    const auto inspect = [&](std::size_t bytes) {
        if (!unit) unit = bytes;
        monotone &= unit == bytes;
    };
    for (const auto& chunk : in.reservoir) {
        if (!chunk.bytes || chunk.device < 0) throw std::logic_error("invalid cached handle");
        if (chunk.device == in.device) inspect(chunk.bytes);
    }
    for (const auto& plane : kv_planes) {
        if (plane.is_fallback) continue;
        inspect(plane.granularity_bytes);
        if (in.shrink) {
            for (auto bytes : plane.chunks) inspect(bytes);
        }
    }
    for (const auto& plane : moe_planes) {
        if (plane.layer_index >= in.layers.size()) throw std::logic_error("unplanned cache plane");
        if (plane.is_fallback) continue;
        inspect(plane.granularity_bytes);
        auto tail = plane.mapped_bytes;
        const auto base = moe_plane_target_bytes(plane, in.layers[plane.layer_index].floor_slots);
        if (base > tail) throw std::logic_error("unbacked cache floor");
        for (auto it = plane.chunks.rbegin(); it != plane.chunks.rend() && tail > base; ++it) {
            if (!*it || *it > tail - base) throw std::logic_error("invalid cache tail extent");
            inspect(*it);
            tail -= *it;
        }
    }

    const gpu::CacheSchedule schedule(in.layers);
    const gpu::Interval range{in.shrink || pages == cur ? checked::narrow<int>(live_prefix) : 0,
                              checked::narrow<int>(schedule.extra_slots()), monotone};
    std::vector<cuda::VmmExtent> pool;
    const auto price = [&](int prefix) {
        out.counts = schedule.prefix(static_cast<std::size_t>(prefix));
        out.targets.clear();
        pool.assign(in.reservoir.begin(), in.reservoir.end());
        const auto append = [&](const auto& plane, std::size_t bytes) {
            const auto& target = out.targets.emplace_back(cuda::VmmTarget::for_plane(plane, bytes));
            for (auto size : plane.chunks.last(target.donated)) pool.push_back({size, in.device});
        };
        for (std::size_t i = 0; i < kv_planes.size(); ++i) append(kv_planes[i], kv_targets[i]);
        for (const auto& plane : moe_planes) {
            append(plane, moe_plane_target_bytes(plane, out.counts.at(plane.layer_index)));
        }

        out.cold_bytes = 0;
        std::size_t i = 0;
        const auto acquire = [&](const auto& plane) {
            auto& target = out.targets[i++];
            if (plane.is_fallback || target.bytes <= plane.mapped_bytes) return;
            target.cold = cuda::take_compatible(
                std::span(pool), in.device, target.bytes - plane.mapped_bytes, plane.granularity_bytes,
                [&](std::size_t index) {
                    target.borrowed.push_back(index);
                    pool[index].bytes = 0;
                });
            while (!pool.empty() && !pool.back().bytes) pool.pop_back();
            out.cold_bytes = checked::add(out.cold_bytes, target.cold);
        };
        for (const auto& plane : kv_planes) acquire(plane);
        for (const auto& plane : moe_planes) acquire(plane);
        const gpu::PhaseCost cost{in.shrink ? gpu::Phase::restore : gpu::Phase::grow, 1,
                                  {gpu::ResourceKind::device, in.device}, out.cold_bytes};
        out.fit = gpu::plan_memory(in.budget, std::span(&cost, 1));
        if (out.fit.status == gpu::FitStatus::overflow) throw std::overflow_error("VMM budget overflow");
        if (out.fit.status == gpu::FitStatus::exhausted) return false;
        if (!out.fit) throw std::runtime_error("unresolved or invalid VMM budget");
        return true;
    };
    const auto best = gpu::largest_fitting(std::span(&range, 1), price);
    if (best && !out.fit) price(*best);
    out.is_noop = pages == cur && (!best || std::ranges::equal(out.counts, in.live));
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
