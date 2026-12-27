#include "models/common/elastic_vmm_host.h"

#include "core/admission.h"
#include "core/checked.h"
#include "seppia/vram.h"

#include <algorithm>
#include <array>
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
    const std::size_t target =
        checked::round_up(bytes, plane.is_fallback ? 1 : plane.granularity_bytes);
    if (target > plane.reserved_bytes) throw std::length_error("VMM: plane exceeds reservation");
    if (target >= plane.mapped_bytes || plane.chunks.empty()) return target;
    std::size_t retained = plane.mapped_bytes;
    for (auto it = plane.chunks.rbegin(); it != plane.chunks.rend(); ++it) {
        if (*it > retained - target) break;
        retained -= *it;
    }
    return retained;
}

std::vector<cuda::VmmTarget> build_kv_only_shrink_targets(
    int target_pages, std::span<const KvPlaneSpec> kv_planes,
    std::span<const MoePlaneSpec> moe_planes) {
    std::vector<cuda::VmmTarget> targets;
    targets.reserve(kv_planes.size() + moe_planes.size());
    for (const auto& plane : kv_planes) {
        const std::size_t bytes = kv_plane_target_bytes(plane, target_pages);
        targets.push_back(cuda::VmmTarget::for_plane(plane, bytes));
    }
    for (const auto& plane : moe_planes) {
        targets.push_back(cuda::VmmTarget::for_plane(plane, plane.mapped_bytes));
    }
    return targets;
}

std::vector<std::size_t> collect_unborrowed_pool_indices(
    std::size_t pool_count, std::span<const cuda::VmmTarget> targets) {
    std::vector<uint8_t> borrowed(pool_count, 0);
    for (const auto& target : targets) {
        for (const std::size_t idx : target.borrowed) {
            if (idx < pool_count) borrowed[idx] = 1;
        }
    }
    std::vector<std::size_t> drop;
    for (std::size_t i = 0; i < pool_count; ++i) {
        if (!borrowed[i]) drop.push_back(i);
    }
    return drop;
}

}  // namespace

ElasticFillCeilings compute_elastic_fill_ceilings(std::size_t vram_floor_bytes,
                                                  std::size_t budget_cap_bytes,
                                                  std::size_t cur_free_bytes,
                                                  std::size_t cur_owned_bytes,
                                                  std::size_t headroom_bytes) noexcept {
    ElasticFillCeilings out{};
    const std::size_t desired_floor = vram::sat_add(vram_floor_bytes, headroom_bytes);
    out.floor_bytes =
        cur_free_bytes > vram_floor_bytes ? std::min(cur_free_bytes, desired_floor) : vram_floor_bytes;
    if (budget_cap_bytes > 0) {
        const std::size_t desired_cap = vram::sat_sub(budget_cap_bytes, headroom_bytes);
        out.cap_bytes = cur_owned_bytes < budget_cap_bytes
                            ? std::max(cur_owned_bytes, desired_cap)
                            : budget_cap_bytes;
    }
    return out;
}

StartupElasticFillPlan plan_startup_elastic_fill(const StartupElasticFillInput& in) noexcept {
    StartupElasticFillPlan out{};
    out.second_graph_est_bytes =
        (in.use_cuda_graphs && in.can_become_direct)
            ? gpu::estimate_second_graph_set_bytes(
                  in.num_layers, true, in.has_drafter, in.pool, in.expected_warm_graph_count,
                  in.graph_pool_bytes, in.extra_resident_verify_pairs)
            : std::size_t{0};
    const std::size_t second_fill_headroom =
        std::max(vram::k_min_safety_bytes, out.second_graph_est_bytes);
    const std::size_t second_cap_headroom =
        in.budget_cap_bytes.has_value()
            ? vram::sat_add(second_fill_headroom, vram::k_min_safety_bytes / 2u)
            : second_fill_headroom;
    std::size_t direct_fill_avail = vram::sat_sub(
        in.cur_free_bytes, vram::sat_add(in.steady_primary_floor_bytes, second_fill_headroom));
    if (in.budget_cap_bytes.has_value()) {
        direct_fill_avail = std::min(
            direct_fill_avail,
            vram::sat_sub(*in.budget_cap_bytes, vram::sat_add(in.cur_owned_bytes,
                                                              second_cap_headroom)));
    }
    out.allow_direct = !in.use_cuda_graphs || !in.can_become_direct ||
                       in.bytes_to_full_direct <= direct_fill_avail;
    out.expects_dual_dispatch =
        in.use_cuda_graphs && in.can_become_direct && out.allow_direct;
    out.planned_graph_bytes = gpu::prepare_graph_bytes(
        in.num_layers, in.use_cuda_graphs, in.has_drafter, in.pool, in.expected_warm_graph_count,
        out.expects_dual_dispatch);
    const std::size_t second_graph_reserve =
        out.expects_dual_dispatch ? out.second_graph_est_bytes : std::size_t{0};
    out.fill_headroom_bytes = gpu::compute_elastic_fill_headroom_bytes(
        out.planned_graph_bytes, in.spent_graph_bytes, in.use_cuda_graphs, true,
        second_graph_reserve);
    out.cap_headroom_bytes =
        out.expects_dual_dispatch
            ? vram::sat_add(out.fill_headroom_bytes, vram::k_min_safety_bytes / 2u)
            : out.fill_headroom_bytes;
    const std::size_t budget_cap = in.budget_cap_bytes.value_or(0);
    out.should_fill = !in.budget_cap_bytes.has_value() || in.cur_owned_bytes < *in.budget_cap_bytes;
    out.fill_ceilings = compute_elastic_fill_ceilings(in.steady_primary_floor_bytes, budget_cap,
                                                      in.cur_free_bytes, in.cur_owned_bytes,
                                                      out.fill_headroom_bytes);
    if (in.budget_cap_bytes.has_value() && out.cap_headroom_bytes > out.fill_headroom_bytes) {
        out.fill_ceilings.cap_bytes =
            compute_elastic_fill_ceilings(in.steady_primary_floor_bytes, budget_cap,
                                          in.cur_free_bytes, in.cur_owned_bytes,
                                          out.cap_headroom_bytes)
                .cap_bytes;
    }
    return out;
}

void finalize_startup_fill_max_slots(std::span<gpu::CacheLayer> layers,
                                     std::span<const int> committed_counts) {
    if (layers.size() != committed_counts.size()) {
        throw std::invalid_argument("VMM: startup fill layer count mismatch");
    }
    for (std::size_t i = 0; i < layers.size(); ++i) {
        if (committed_counts[i] < layers[i].floor_slots ||
            committed_counts[i] > layers[i].max_slots) {
            throw std::invalid_argument("VMM: committed startup slots outside bounds");
        }
        layers[i].max_slots = committed_counts[i];
    }
}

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
    const auto count =
        static_cast<std::size_t>(capped) + static_cast<std::size_t>(plane.fetch_scratch_slots);
    return mapped_target_bytes(plane, count, plane.stride_bytes);
}

std::size_t moe_bytes_to_full_direct(std::span<const MoePlaneSpec> planes) {
    std::size_t total = 0;
    for (const auto& plane : planes) {
        const std::size_t target = moe_plane_target_bytes(plane, plane.max_slots);
        if (target > plane.mapped_bytes) {
            total = vram::sat_add(total, target - plane.mapped_bytes);
        }
    }
    return total;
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

MoeBorrowPlan plan_moe_borrow_counts(std::span<const gpu::CacheLayer> layers,
                                     std::span<const int> live,
                                     std::span<const MoePlaneSpec> planes,
                                     std::size_t need_bytes) {
    MoeBorrowPlan out{};
    out.counts.assign(live.begin(), live.end());
    if (need_bytes == 0 || layers.empty() || planes.empty()) return out;
    if (layers.size() != live.size()) throw std::logic_error("incomplete cache counts");

    std::size_t live_prefix = 0;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        if (live[i] < layers[i].floor_slots || live[i] > layers[i].max_slots) {
            throw std::logic_error("cache occupancy outside admitted bounds");
        }
        live_prefix = checked::add(live_prefix, live[i] - layers[i].floor_slots);
    }
    if (live_prefix == 0) return out;

    const gpu::CacheSchedule schedule(layers);
    const auto freed_for_counts = [&](std::span<const int> counts) {
        std::size_t freed = 0;
        for (const auto& plane : planes) {
            if (plane.is_fallback) continue;
            const std::size_t target = moe_plane_target_bytes(plane, counts[plane.layer_index]);
            if (target < plane.mapped_bytes) {
                freed = checked::add(freed, plane.mapped_bytes - target);
            }
        }
        return freed;
    };

    const gpu::Interval range{0, checked::narrow<int>(live_prefix), true};
    const auto best = gpu::largest_fitting(std::span(&range, 1), [&](int prefix) {
        const auto counts = schedule.prefix(static_cast<std::size_t>(prefix));
        return freed_for_counts(counts) >= need_bytes;
    });
    const std::size_t chosen = best ? static_cast<std::size_t>(*best) : std::size_t{0};
    out.counts = schedule.prefix(chosen);
    out.freed_bytes = freed_for_counts(out.counts);
    return out;
}

std::vector<int> plan_moe_restore_counts(std::span<const gpu::CacheLayer> layers,
                                         std::span<const int> live,
                                         std::span<const int> desired,
                                         std::span<const MoePlaneSpec> planes,
                                         std::size_t initial_vmm_bytes,
                                         std::size_t target_lent_bytes) {
    if (layers.size() != live.size() || layers.size() != desired.size()) {
        throw std::logic_error("incomplete restore cache counts");
    }
    std::vector<gpu::CacheLayer> capped(layers.begin(), layers.end());
    std::vector<int> out(live.begin(), live.end());
    if (layers.empty()) return out;
    for (std::size_t i = 0; i < capped.size(); ++i) {
        capped[i].max_slots = std::min(capped[i].max_slots, desired[i]);
        if (capped[i].max_slots < capped[i].floor_slots) {
            capped[i].max_slots = capped[i].floor_slots;
        }
        out[i] = std::min(out[i], capped[i].max_slots);
    }
    if (target_lent_bytes == 0) {
        for (std::size_t i = 0; i < capped.size(); ++i) out[i] = capped[i].max_slots;
        return out;
    }
    const gpu::CacheSchedule schedule(capped);
    const std::size_t max_bytes = vram::sat_sub(initial_vmm_bytes, target_lent_bytes);
    const auto mapped_for = [&](std::span<const int> counts) {
        std::size_t total = 0;
        for (const auto& plane : planes) {
            if (plane.is_fallback) continue;
            total = checked::add(total, moe_plane_target_bytes(plane, counts[plane.layer_index]));
        }
        return total;
    };
    const gpu::Interval range{0, checked::narrow<int>(schedule.extra_slots()), true};
    const auto best = gpu::largest_fitting(std::span(&range, 1), [&](int prefix) {
        return mapped_for(schedule.prefix(static_cast<std::size_t>(prefix))) <= max_bytes;
    });
    const auto target = schedule.prefix(static_cast<std::size_t>(best.value_or(0)));
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = std::max(out[i], target[i]);
    }
    return out;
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
    kv_targets.reserve(kv_planes.size());
    for (const auto& plane : kv_planes) {
        const auto target = kv_plane_target_bytes(plane, pages);
        kv_targets.push_back(target);
        if (!plane.is_fallback) {
            const auto prior = plane.mapped_bytes;
            out.kv_delta_bytes = checked::add(
                out.kv_delta_bytes, target > prior ? target - prior : prior - target);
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
    for (std::size_t i = 0; i < kv_planes.size(); ++i) {
        const auto& plane = kv_planes[i];
        if (plane.is_fallback) continue;
        inspect(plane.granularity_bytes);
        if (in.shrink) {
            auto tail = plane.mapped_bytes;
            const auto target = kv_targets[i];
            for (auto it = plane.chunks.rbegin(); it != plane.chunks.rend() && tail > target; ++it) {
                inspect(*it);
                tail -= *it;
            }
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
    const auto price = [&](int prefix, bool allow_zero_cold_below_floor,
                           const gpu::Snapshot& active_budget, bool enforce_projected_balance) {
        out.counts = schedule.prefix(static_cast<std::size_t>(prefix));
        out.targets.clear();
        pool.assign(in.reservoir.begin(), in.reservoir.end());
        const std::size_t reservoir_count = pool.size();
        std::size_t donated_bytes = 0;
        const auto append = [&](const auto& plane, std::size_t bytes) {
            const auto& target = out.targets.emplace_back(cuda::VmmTarget::for_plane(plane, bytes));
            for (auto size : plane.chunks.last(target.donated)) {
                pool.push_back({size, in.device});
                donated_bytes = checked::add(donated_bytes, size);
            }
        };
        for (std::size_t i = 0; i < kv_planes.size(); ++i) append(kv_planes[i], kv_targets[i]);
        for (const auto& plane : moe_planes) {
            append(plane, moe_plane_target_bytes(plane, out.counts.at(plane.layer_index)));
        }

        out.cold_bytes = 0;
        std::size_t borrowed_donated_bytes = 0;
        std::size_t i = 0;
        const auto acquire = [&](const auto& plane) {
            auto& target = out.targets[i++];
            if (plane.is_fallback || target.bytes <= plane.mapped_bytes) return;
            target.cold = cuda::take_compatible(
                std::span(pool), in.device, target.bytes - plane.mapped_bytes,
                plane.granularity_bytes, [&](std::size_t index) {
                    target.borrowed.push_back(index);
                    if (index >= reservoir_count) {
                        borrowed_donated_bytes =
                            checked::add(borrowed_donated_bytes, pool[index].bytes);
                    }
                    pool[index].bytes = 0;
                });
            while (!pool.empty() && !pool.back().bytes) pool.pop_back();
            out.cold_bytes = checked::add(out.cold_bytes, target.cold);
        };
        for (const auto& plane : kv_planes) acquire(plane);
        for (const auto& plane : moe_planes) acquire(plane);
        const std::size_t unborrowed_donated = donated_bytes - borrowed_donated_bytes;
        std::size_t return_bytes = 0;
        if (unborrowed_donated > 0) {
            const auto lim = std::ranges::find(
                active_budget.limits, gpu::Resource{gpu::ResourceKind::device, in.device},
                &gpu::Limit::resource);
            if (lim != active_budget.limits.end() && lim->is_resolved) {
                return_bytes = std::min(unborrowed_donated, lim->account.owned_bytes);
            }
        }
        const gpu::Phase phase = in.shrink ? gpu::Phase::restore : gpu::Phase::grow;
        const gpu::Resource dev_res{gpu::ResourceKind::device, in.device};
        if (out.cold_bytes > 0 && return_bytes > 0) {
            const std::array<gpu::PhaseCost, 2> phases{{
                {phase, 1, dev_res, out.cold_bytes, 0},
                {phase, 2, dev_res, 0, return_bytes},
            }};
            out.fit = gpu::plan_memory(active_budget, phases);
        } else {
            const gpu::PhaseCost cost{phase, 1, dev_res, out.cold_bytes, return_bytes};
            out.fit = gpu::plan_memory(active_budget, std::span(&cost, 1));
        }
        if (out.fit.status == gpu::FitStatus::overflow) {
            throw std::overflow_error("VMM budget overflow");
        }
        if (out.fit && enforce_projected_balance) {
            const auto proj = std::ranges::find(
                out.fit.projection.limits, dev_res, &gpu::Limit::resource);
            if (proj != out.fit.projection.limits.end() && proj->is_resolved) {
                const auto gap = proj->account.check(0, 0);
                if (gap.physical_shortfall_bytes || gap.ownership_shortfall_bytes) {
                    out.fit.status = gpu::FitStatus::exhausted;
                    out.fit.is_ownership =
                        gap.ownership_shortfall_bytes > gap.physical_shortfall_bytes;
                    out.fit.shortfall_bytes =
                        std::max(gap.physical_shortfall_bytes, gap.ownership_shortfall_bytes);
                }
            }
        }
        if (out.fit.status == gpu::FitStatus::exhausted) {
            if (allow_zero_cold_below_floor && out.cold_bytes == 0) {
                out.fit.status = gpu::FitStatus::fits;
                out.fit.shortfall_bytes = 0;
                return true;
            }
            return false;
        }
        if (!out.fit) throw std::runtime_error("unresolved or invalid VMM budget");
        return true;
    };

    std::optional<int> best;
    const gpu::Snapshot* chosen_budget = &in.budget;
    bool chosen_enforce_balance = false;
    bool used_zero_cold = false;
    gpu::Snapshot headroom_budget;
    if (in.elastic_headroom_bytes > 0 && !in.layers.empty()) {
        headroom_budget = in.budget;
        const auto lim = std::ranges::find(
            headroom_budget.limits, gpu::Resource{gpu::ResourceKind::device, in.device},
            &gpu::Limit::resource);
        if (lim != headroom_budget.limits.end() && lim->is_resolved) {
            lim->account.floor_bytes =
                vram::sat_add(lim->account.floor_bytes, in.elastic_headroom_bytes);
            if (lim->account.cap_bytes) {
                *lim->account.cap_bytes =
                    vram::sat_sub(*lim->account.cap_bytes, in.elastic_headroom_bytes);
            }
            best = gpu::largest_fitting(std::span(&range, 1), [&](int prefix) {
                return price(prefix, false, headroom_budget, true);
            });
            if (best) {
                chosen_budget = &headroom_budget;
                chosen_enforce_balance = true;
            }
        }
    }
    if (!best) {
        best = gpu::largest_fitting(std::span(&range, 1), [&](int prefix) {
            return price(prefix, false, in.budget, false);
        });
    }
    if (!best) {
        best = gpu::largest_fitting(std::span(&range, 1), [&](int prefix) {
            return price(prefix, true, in.budget, false);
        });
        used_zero_cold = best.has_value();
    }
    if (best && !out.fit) price(*best, used_zero_cold, *chosen_budget, chosen_enforce_balance);
    out.is_noop = pages == cur && (!best || std::ranges::equal(out.counts, in.live));
    return out;
}

std::optional<ElasticStepPlan> plan_largest_fitting_grow(
    const ElasticStepInput& base, int min_pages, int max_pages,
    std::span<const KvPlaneSpec> kv_planes, std::span<const MoePlaneSpec> moe_planes) {
    if (min_pages > max_pages) return std::nullopt;
    std::optional<ElasticStepPlan> best;
    int lo = min_pages;
    int hi = max_pages;
    while (lo <= hi) {
        const int mid = lo + (hi - lo) / 2;
        ElasticStepInput probe = base;
        probe.target_pages = mid;
        ElasticStepPlan cand = plan_elastic_step(probe, kv_planes, moe_planes);
        if (cand.fit && !cand.is_noop) {
            best = std::move(cand);
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return best;
}

ElasticApplyResult apply_elastic_step(ElasticStepInput input,
                                      std::span<const KvPlaneSpec> kv_planes,
                                      std::span<const MoePlaneSpec> moe_planes,
                                      const ElasticStepHostOps& ops) {
    ElasticApplyResult out{};
    const int cur = std::max(0, input.current_mapped_pages);
    std::vector<cuda::VmmExtent> pool_extents =
        ops.take_pool ? ops.take_pool() : std::vector<cuda::VmmExtent>{};
    std::size_t pre_pool_size = pool_extents.size();
    bool pool_returned = false;
    bool pools_trimmed = false;

    auto return_pool_once = [&](bool release_donated) {
        if (pool_returned) return;
        pool_returned = true;
        const bool release_all =
            release_donated &&
            (input.release_to_driver ||
             (input.shrink &&
              out.plan.clamped_target_pages <= std::max(1, input.init_mapped_pages)));
        if (ops.return_pool) {
            ops.return_pool(release_all ? std::size_t{0} : pre_pool_size, release_donated);
        }
        if (release_all && !pools_trimmed && ops.trim_pools) {
            ops.trim_pools();
            pools_trimmed = true;
        }
    };

    try {
        auto refresh_and_plan = [&]() {
            input.budget = ops.refresh_budget();
            input.reservoir = pool_extents;
            out.plan = plan_elastic_step(input, kv_planes, moe_planes);
        };

        refresh_and_plan();
        if (out.plan.is_noop) {
            const bool full_shrink_release =
                input.release_to_driver ||
                (input.shrink &&
                 out.plan.clamped_target_pages <= std::max(1, input.init_mapped_pages));
            return_pool_once(full_shrink_release);
            return out;
        }

        const auto is_partial_full_restore = [&]() noexcept {
            if (!input.shrink || input.layers.empty() || !out.plan.fit) return false;
            if (!kv_planes.empty() &&
                out.plan.clamped_target_pages > std::max(1, input.init_mapped_pages)) {
                return false;
            }
            for (std::size_t i = 0; i < input.layers.size(); ++i) {
                const int planned =
                    i < out.plan.counts.size() ? out.plan.counts[i] : input.live[i];
                if (planned < input.layers[i].max_slots) return true;
            }
            return false;
        };

        if (!input.is_initial_map && is_partial_full_restore()) {
            bool retried = false;
            if (ops.trim_pools) {
                ops.trim_pools();
                pools_trimmed = true;
                retried = true;
            }
            if (!pool_extents.empty() && ops.drop_pool_indices) {
                const auto unborrowed =
                    collect_unborrowed_pool_indices(pool_extents.size(), out.plan.targets);
                if (!unborrowed.empty()) {
                    pool_extents = ops.drop_pool_indices(unborrowed);
                    pre_pool_size = pool_extents.size();
                    retried = true;
                }
            }
            if (input.retry_vram_floor_bytes && ops.lower_floor) {
                ops.lower_floor(*input.retry_vram_floor_bytes);
                retried = true;
            }
            if (retried) refresh_and_plan();
        }

        if (!out.plan.fit && !pool_extents.empty() && ops.drop_pool_indices) {
            const auto unborrowed =
                collect_unborrowed_pool_indices(pool_extents.size(), out.plan.targets);
            if (!unborrowed.empty()) {
                pool_extents = ops.drop_pool_indices(unborrowed);
                pre_pool_size = pool_extents.size();
                refresh_and_plan();
                if (out.plan.is_noop) {
                    return_pool_once(false);
                    return out;
                }
            }
        }

        bool remap_prepared = false;
        const bool is_noop_shrink =
            !out.plan.fit && input.shrink && out.plan.clamped_target_pages == cur;
        if (!input.is_initial_map && !out.plan.fit && !is_noop_shrink) {
            if (ops.before_remap) {
                ops.before_remap();
                remap_prepared = true;
                out.graphs_invalidated = true;
                refresh_and_plan();
            }
            if (!out.plan.fit && !input.shrink) {
                bool retried_soft = false;
                if (ops.trim_pools && !pools_trimmed) {
                    ops.trim_pools();
                    pools_trimmed = true;
                    retried_soft = true;
                }
                if (!pool_extents.empty() && ops.drop_pool_indices) {
                    std::vector<std::size_t> all_idx(pool_extents.size());
                    std::iota(all_idx.begin(), all_idx.end(), std::size_t{0});
                    pool_extents = ops.drop_pool_indices(all_idx);
                    pre_pool_size = pool_extents.size();
                    retried_soft = true;
                }
                if (input.retry_vram_floor_bytes && ops.lower_floor) {
                    ops.lower_floor(*input.retry_vram_floor_bytes);
                    retried_soft = true;
                }
                if (retried_soft) refresh_and_plan();
                if (!out.plan.fit && ops.reclaim_caches) {
                    ops.reclaim_caches();
                    out.caches_reclaimed = true;
                    refresh_and_plan();
                }
            }
            if (!out.plan.fit && input.is_wddm && ops.settle_wddm_retry) {
                ops.settle_wddm_retry();
                out.wddm_settled = true;
                refresh_and_plan();
            }
        }

        if (!input.shrink && !out.plan.fit) {
            const int target_clamped = out.plan.clamped_target_pages;
            const int min_pages =
                input.min_target_pages > 0
                    ? std::clamp(input.min_target_pages, cur, std::max(cur, input.max_pages))
                    : target_clamped;
            if (min_pages > cur && min_pages < target_clamped) {
                if (auto partial = plan_largest_fitting_grow(
                        input, min_pages, target_clamped - 1, kv_planes, moe_planes)) {
                    out.plan = std::move(*partial);
                    out.oom_clamped = true;
                }
            }
        }

        auto bisect_moe_restore = [&](int mapped_pages_now) {
            if (moe_planes.empty() || input.layers.empty()) return;
            const std::vector<KvPlaneSpec> kv_now =
                ops.snapshot_kv ? ops.snapshot_kv()
                                : std::vector<KvPlaneSpec>(kv_planes.begin(), kv_planes.end());
            const std::vector<MoePlaneSpec> moe_now =
                ops.snapshot_moe ? ops.snapshot_moe()
                                 : std::vector<MoePlaneSpec>(moe_planes.begin(), moe_planes.end());
            const gpu::CacheSchedule schedule(input.layers);
            std::size_t live_prefix = 0;
            for (std::size_t i = 0; i < input.layers.size(); ++i) {
                live_prefix = checked::add(live_prefix, input.live[i] - input.layers[i].floor_slots);
            }
            int lo = checked::narrow<int>(live_prefix);
            int hi = checked::narrow<int>(schedule.extra_slots());
            std::vector<int> committed_counts(input.live.begin(), input.live.end());
            while (hi > lo) {
                const int mid = lo + (hi - lo + 1) / 2;
                std::vector<gpu::CacheLayer> capped_layers(input.layers.begin(),
                                                           input.layers.end());
                const auto cand_counts = schedule.prefix(static_cast<std::size_t>(mid));
                for (std::size_t i = 0; i < capped_layers.size(); ++i) {
                    capped_layers[i].max_slots = cand_counts[i];
                }
                ElasticStepInput retry_in = input;
                retry_in.current_mapped_pages = mapped_pages_now;
                retry_in.target_pages = mapped_pages_now;
                retry_in.layers = capped_layers;
                retry_in.budget = ops.refresh_budget();
                if (ops.current_pool_extents) pool_extents = ops.current_pool_extents();
                retry_in.reservoir = pool_extents;
                std::vector<MoePlaneSpec> capped_moe = moe_now;
                for (auto& mp : capped_moe) {
                    mp.max_slots = capped_layers[mp.layer_index].max_slots;
                }
                ElasticStepPlan retry_plan = plan_elastic_step(retry_in, kv_now, capped_moe);
                if (!retry_plan.fit || retry_plan.is_noop) {
                    hi = mid - 1;
                    continue;
                }
                try {
                    ops.transfer_vmm(retry_plan.targets);
                    committed_counts = retry_plan.counts;
                    out.plan.counts = committed_counts;
                    out.applied = true;
                    out.graphs_invalidated = true;
                    return;
                } catch (const admission::Exhausted&) {
                    if (ops.is_ledger_healthy && !ops.is_ledger_healthy()) {
                        throw std::logic_error("failed VMM backing cleanup");
                    }
                    hi = mid - 1;
                }
            }
            out.plan.counts = std::move(committed_counts);
        };

        if (!out.plan.fit) {
            if (input.is_initial_map) {
                if (out.plan.fit.shortfall_bytes > 0) {
                    out.shortfall_bytes = out.plan.fit.shortfall_bytes;
                }
                return_pool_once(false);
                return out;
            }
            if (input.shrink) {
                int mapped_now = cur;
                if (out.plan.clamped_target_pages < cur) {
                    if (!remap_prepared && ops.before_remap) {
                        ops.before_remap();
                        remap_prepared = true;
                        out.graphs_invalidated = true;
                    }
                    pre_pool_size = ops.pool_size ? ops.pool_size() : pre_pool_size;
                    const auto kv_only_targets = build_kv_only_shrink_targets(
                        out.plan.clamped_target_pages, kv_planes, moe_planes);
                    ops.transfer_vmm(kv_only_targets);
                    mapped_now = out.plan.clamped_target_pages;
                    out.applied = true;
                    out.graphs_invalidated = true;
                    out.plan.counts.assign(input.live.begin(), input.live.end());
                    out.plan.targets = kv_only_targets;
                }
                bisect_moe_restore(mapped_now);
                return_pool_once(true);
                return out;
            }
            out.oom_clamped = true;
            if (out.plan.fit.shortfall_bytes > 0) {
                out.shortfall_bytes = out.plan.fit.shortfall_bytes;
            }
            return_pool_once(false);
            return out;
        }

        if (!remap_prepared && ops.before_remap) {
            ops.before_remap();
            remap_prepared = true;
            out.graphs_invalidated = true;
        }
        pre_pool_size = ops.pool_size ? ops.pool_size() : pre_pool_size;
        try {
            ops.transfer_vmm(out.plan.targets);
            out.applied = true;
            out.graphs_invalidated = true;
        } catch (const admission::Exhausted& e) {
            if (ops.is_ledger_healthy && !ops.is_ledger_healthy()) {
                throw std::logic_error("failed VMM backing cleanup");
            }
            out.shortfall_bytes = e.shortfall_bytes;
            out.plan.fit = {.status = gpu::FitStatus::exhausted,
                            .resource = e.resource,
                            .shortfall_bytes = e.shortfall_bytes.value_or(1)};
            if (input.shrink) {
                int mapped_now = cur;
                if (out.plan.clamped_target_pages < cur) {
                    const auto kv_only_targets = build_kv_only_shrink_targets(
                        out.plan.clamped_target_pages, kv_planes, moe_planes);
                    ops.transfer_vmm(kv_only_targets);
                    mapped_now = out.plan.clamped_target_pages;
                    out.applied = true;
                    out.graphs_invalidated = true;
                    out.plan.counts.assign(input.live.begin(), input.live.end());
                    out.plan.targets = kv_only_targets;
                }
                bisect_moe_restore(mapped_now);
                return_pool_once(true);
                return out;
            }
            out.oom_clamped = !input.is_initial_map;
            return_pool_once(false);
            return out;
        }

        return_pool_once(input.shrink || input.release_to_driver);
        return out;
    } catch (...) {
        return_pool_once(false);
        throw;
    }
}

SpillStats summarize_spill_stats_host(const MoeCacheSnapshot& bank,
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
        s.direct_experts = bank.direct_experts;
    }
    if (s.is_active) {
        s.off_gpu_expert_bytes = bank.off_gpu_expert_bytes > 0 ? bank.off_gpu_expert_bytes
                                                               : plan.expert_disjoint_host_bytes;
    }
    return s;
}

}  // namespace seppia::model
