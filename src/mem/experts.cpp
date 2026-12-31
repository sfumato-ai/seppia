#include "mem/experts.h"

#include "core/checked.h"
#include "mem/graph_cost.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>

namespace seppia::mem {
namespace {

using checked::add;
using checked::mul;

constexpr Resource k_pin{ResourceKind::pin};

std::size_t layer_plane_bytes(const LayerExpertFootprint& layer, int slots,
                              std::size_t granularity_bytes) {
    if (!granularity_bytes) return mul(slots, layer.expert_slab_bytes);
    std::size_t total_bytes = 0;
    for (const std::size_t stride_bytes : layer.plane_strides) {
        if (stride_bytes) {
            total_bytes =
                add(total_bytes, checked::round_up(mul(stride_bytes, slots), granularity_bytes));
        }
    }
    return total_bytes ? total_bytes
                       : checked::round_up(mul(slots, layer.expert_slab_bytes), granularity_bytes);
}

std::uint32_t integer_slot_weight(float weight) {
    if (!(weight > 0.0f) || !std::isfinite(weight)) {
        throw std::invalid_argument("invalid expert weight");
    }
    const double scaled = std::round(static_cast<double>(weight) * 65536.0);
    if (scaled < 1.0 || scaled > static_cast<double>(std::numeric_limits<std::uint32_t>::max())) {
        throw std::invalid_argument("invalid expert weight range");
    }
    return static_cast<std::uint32_t>(scaled);
}

std::size_t estimate_balanced_slots(const Snapshot& snapshot,
                                    std::span<const DeviceSnapshot> devices,
                                    const ModelFootprint& footprint, const PlanRequest& request,
                                    const ExpertPlacement& placement) noexcept {
    if (devices.empty() || placement.cache_indices.empty() ||
        placement.fixed.resident_bytes.empty()) {
        return 0;
    }
    const auto found = std::ranges::find(
        snapshot.limits, Resource{ResourceKind::device, devices.front().device_id},
        &Limit::resource);
    if (found == snapshot.limits.end()) return 0;
    const Account& primary = found->account;
    std::size_t usable_vram = sat_sub(primary.free_bytes, primary.floor_bytes);
    if (primary.cap_bytes) {
        usable_vram = std::min(
            usable_vram, sat_sub(sat_sub(*primary.cap_bytes, primary.owned_bytes),
                                 primary.floor_bytes));
    }
    const std::size_t scratch_bytes =
        footprint.aliases_prefill_decode_scratch
            ? std::max(footprint.prefill.minimum_bytes, footprint.decode_scratch_bytes)
            : sat_add(footprint.prefill.minimum_bytes, footprint.decode_scratch_bytes);
    std::size_t drafter_bytes = 0;
    if (request.has_drafter) {
        if (!footprint.drafter.choices.empty()) {
            drafter_bytes = footprint.drafter.choices.front().device_bytes;
            for (const spec::Placement& c : footprint.drafter.choices) {
                drafter_bytes = std::min(drafter_bytes, c.device_bytes);
            }
        } else {
            drafter_bytes = footprint.drafter.storage.minimum_bytes;
        }
    }
    PoolConfig min_pool{};
    min_pool.max_slots = 1;
    min_pool.max_spec_verify_rows = request.pool_limits ? request.pool_limits->max_spec_verify_rows
                                                        : std::max(1, request.max_decode_m);
    const bool embed_on_gpu =
        !footprint.supports_embed_host || (request.is_embed_host && !*request.is_embed_host);
    const kv::Format est_kv_fmt =
        request.is_kv_format_explicit ? request.kv_format : footprint.default_kv_format;
    const std::size_t graph_bytes = prepare_graph_bytes(
        footprint.num_layers, request.use_cuda_graphs, request.has_drafter, min_pool,
        footprint.warm_graphs,
        {.embed_on_host = !embed_on_gpu,
         .kv_is_sealed = kv::is_sealed(est_kv_fmt),
         .solo_wide = request.solo_wide});
    const std::size_t non_expert = sat_add(
        sat_add(sat_add(footprint.static_dense_bytes, footprint.lm_head_bytes),
                sat_add(embed_on_gpu ? footprint.embed_bytes : std::size_t{0}, drafter_bytes)),
        sat_add(scratch_bytes, graph_bytes));
    std::size_t total_slab_bytes = 0;
    std::size_t floor_vram = 0;
    std::size_t min_floor = std::numeric_limits<std::size_t>::max();
    std::size_t max_cap = std::numeric_limits<std::size_t>::max();
    for (std::size_t idx = 0; idx < placement.cache_indices.size(); ++idx) {
        const LayerExpertFootprint& layer = footprint.moe_layers[placement.cache_indices[idx]];
        const std::size_t floor_slots =
            static_cast<std::size_t>(std::max(0, placement.cache_layers[idx].floor_slots));
        total_slab_bytes = sat_add(total_slab_bytes, layer.expert_slab_bytes);
        floor_vram = sat_add(floor_vram, floor_slots * layer.expert_slab_bytes);
        min_floor = std::min(min_floor, floor_slots);
        max_cap =
            std::min(max_cap, static_cast<std::size_t>(placement.cache_layers[idx].max_slots));
    }
    if (total_slab_bytes == 0 || min_floor == std::numeric_limits<std::size_t>::max()) return 0;
    const std::size_t fixed_vram =
        sat_add(sat_add(non_expert, placement.fixed.resident_bytes.front()), floor_vram);
    const std::size_t spare_vram = sat_sub(usable_vram, fixed_vram);
    return std::min(max_cap, sat_add(min_floor, spare_vram / total_slab_bytes));
}

bool collapses_unpromoted_slots(const Snapshot& snapshot, std::span<const DeviceSnapshot> devices,
                                const ModelFootprint& footprint, const PlanRequest& request,
                                const ExpertPlacement& base,
                                const ExpertPlacement& cand) noexcept {
    if (base.uses_tier || !base.is_elastic || base.cache_indices.empty() ||
        cand.cache_indices.empty()) {
        return false;
    }
    const std::size_t base_slots =
        estimate_balanced_slots(snapshot, devices, footprint, request, base);
    const std::size_t cand_slots =
        estimate_balanced_slots(snapshot, devices, footprint, request, cand);
    return base_slots > 0 && cand_slots * 4u < base_slots * 3u;
}

}  // namespace

const Account& find_account(const Snapshot& snapshot, Resource resource) {
    const auto found = std::ranges::find(snapshot.limits, resource, &Limit::resource);
    if (found == snapshot.limits.end()) throw std::invalid_argument("missing resource account");
    return found->account;
}

ExpertPlacement place_experts(const Snapshot& snapshot, std::span<const DeviceSnapshot> devices,
                              const HostSnapshot& host, const ModelFootprint& footprint,
                              const PlanRequest& request, SpillMode mode, ExpertBacking backing,
                              bool use_peers, std::size_t promoted_layers,
                              std::size_t reserved_pin_bytes) {
    ExpertPlacement placement;
    placement.mode = mode;
    placement.backing = backing;
    placement.uses_tier = footprint.supports_nvme_experts && mode == SpillMode::gpu;
    placement.is_elastic = backing != ExpertBacking::none && request.kv_grow &&
                           footprint.supports_kv_grow() && !placement.uses_tier &&
                           devices.front().vmm_granularity_bytes > 0;
    placement.granularity_bytes =
        placement.is_elastic || placement.uses_tier ? devices.front().vmm_granularity_bytes : 0;
    Inventory& fixed = placement.fixed;
    fixed.resident_bytes.resize(devices.size());
    fixed.device_slots.resize(devices.size());
    const std::size_t pin_headroom_bytes =
        sat_sub(find_account(snapshot, k_pin).free_bytes, reserved_pin_bytes);
    std::size_t available_pin_bytes = std::min(
        request.moe_host_bytes.value_or(std::numeric_limits<std::size_t>::max()),
        pin_headroom_bytes);

    if (backing == ExpertBacking::pinned_ram && placement.uses_tier) {
        std::size_t full_ram_need_bytes = 0;
        std::size_t nvme_stage_bytes = 0;
        for (std::size_t idx = 0; idx < footprint.moe_layers.size(); ++idx) {
            const LayerExpertFootprint& layer = footprint.moe_layers[idx];
            if (layer.resident_only || layer.experts == 1 || idx < promoted_layers ||
                !layer.measure_tier) {
                continue;
            }
            const auto full_tier = layer.measure_tier(
                layer, 0, layer.experts, placement.granularity_bytes, host.page_bytes);
            full_ram_need_bytes = add(full_ram_need_bytes, full_tier.pinned_bytes);
            const auto stage_tier =
                layer.measure_tier(layer, 0, 0, placement.granularity_bytes, host.page_bytes);
            nvme_stage_bytes = std::max(nvme_stage_bytes, stage_tier.shared_pinned_stage_bytes);
        }
        if (full_ram_need_bytes > available_pin_bytes) {
            if (nvme_stage_bytes > available_pin_bytes) {
                placement.moe_host_budget_exceeded =
                    request.moe_host_bytes && nvme_stage_bytes > *request.moe_host_bytes;
                placement.host_pin_deficit_bytes = nvme_stage_bytes - available_pin_bytes;
                placement.is_valid = false;
                return placement;
            }
            fixed.pinned_stage_bytes = nvme_stage_bytes;
            available_pin_bytes -= nvme_stage_bytes;
        }
    }

    for (std::size_t idx = 0; idx < footprint.moe_layers.size(); ++idx) {
        const LayerExpertFootprint& layer = footprint.moe_layers[idx];
        const std::size_t all_experts_bytes = mul(layer.experts, layer.expert_slab_bytes);
        LayerExpertPlan& layer_plan = fixed.layers.emplace_back();
        layer_plan.layer = layer.layer;

        const auto assign_resident = [&](std::size_t card_index) {
            if (card_index > 0) {
                layer_plan.peer_device_id = devices[card_index].device_id;
                layer_plan.peer_vram_slots = layer.experts;
            } else {
                layer_plan.primary_vram_slots = layer.experts;
            }
            fixed.resident_bytes[card_index] =
                add(fixed.resident_bytes[card_index], all_experts_bytes);
            fixed.device_slots[card_index] =
                checked::narrow<int>(add(fixed.device_slots[card_index], layer.experts));
            fixed.capacity.resident_experts = add(fixed.capacity.resident_experts, layer.experts);
        };

        if (use_peers && layer.supports_peer_vram && !layer.measure_tier) {
            for (std::size_t card_index = 1; card_index < devices.size(); ++card_index) {
                const DeviceSnapshot& peer = devices[card_index];
                if (!peer.supports_p2p_to_primary ||
                    (!request.peer_gpu_ids.empty() &&
                     std::ranges::find(request.peer_gpu_ids, peer.device_id) ==
                         request.peer_gpu_ids.end())) {
                    continue;
                }
                const std::size_t total_bytes =
                    add(fixed.resident_bytes[card_index], all_experts_bytes);
                const auto gap =
                    snapshot.limits[card_index].account.check(total_bytes, total_bytes);
                if (!gap.ownership_shortfall_bytes && !gap.physical_shortfall_bytes) {
                    assign_resident(card_index);
                    break;
                }
            }
        }
        if (layer_plan.peer_vram_slots > 0) continue;

        if (backing == ExpertBacking::none || layer.resident_only || layer.experts == 1 ||
            idx < promoted_layers) {
            assign_resident(0);
            continue;
        }

        layer_plan.fetch_scratch_slots = placement.uses_tier ? layer.fetch_slots : 0;
        const bool is_hybrid = mode == SpillMode::hybrid;
        const bool is_direct_elastic = placement.is_elastic && !is_hybrid && !placement.uses_tier;
        const int max_slots =
            layer.experts - (is_direct_elastic ? 0 : 1) - layer_plan.fetch_scratch_slots;
        const std::size_t decode_issue = mul(layer.top_k, request.max_decode_m);
        const int floor_slots =
            layer_plan.fetch_scratch_slots > 0
                ? 0
                : is_hybrid ? std::max(1, std::min(max_slots, layer.top_k))
                            : checked::narrow<int>(std::min<std::size_t>(
                                  std::max<std::size_t>(1, decode_issue), layer.experts - 1));
        if (max_slots < floor_slots || max_slots < 0 || !layer.expert_slab_bytes) {
            placement.is_valid = false;
            return placement;
        }

        layer_plan.primary_vram_slots = floor_slots;
        layer_plan.is_elastic = placement.is_elastic && !placement.uses_tier;
        layer_plan.ram_slots = layer.experts;
        if (backing == ExpertBacking::file_mmap) {
            fixed.mapped_bytes = add(fixed.mapped_bytes, all_experts_bytes);
        } else {
            const auto ram_need_bytes = [&](int slot_count) {
                return layer.measure_tier
                           ? layer.measure_tier(layer, floor_slots, slot_count,
                                                placement.granularity_bytes, host.page_bytes)
                                 .pinned_bytes
                           : checked::round_up(mul(slot_count, layer.expert_slab_bytes),
                                               host.page_bytes);
            };
            if (ram_need_bytes(layer_plan.ram_slots) > available_pin_bytes && placement.uses_tier) {
                const Interval span{0, layer.experts, true};
                const auto fits_ram = [&](int count) {
                    return ram_need_bytes(count) <= available_pin_bytes;
                };
                layer_plan.ram_slots = largest_fitting({&span, 1}, fits_ram).value_or(0);
                layer_plan.nvme_slots = layer.experts - layer_plan.ram_slots;
            }
            const std::size_t pin_charge_bytes = ram_need_bytes(layer_plan.ram_slots);
            if (pin_charge_bytes > available_pin_bytes) {
                placement.moe_host_budget_exceeded =
                    request.moe_host_bytes &&
                    add(fixed.host_bytes, add(fixed.pinned_stage_bytes, pin_charge_bytes)) >
                        *request.moe_host_bytes;
                placement.host_pin_deficit_bytes = pin_charge_bytes - available_pin_bytes;
                placement.is_valid = false;
                return placement;
            }
            fixed.host_bytes = add(fixed.host_bytes, pin_charge_bytes);
            available_pin_bytes -= pin_charge_bytes;
        }
        placement.cache_indices.push_back(idx);
        placement.cache_layers.push_back(
            {layer.layer, floor_slots, max_slots, integer_slot_weight(layer.slot_weight)});
    }
    if (placement.cache_layers.empty()) placement.is_elastic = false;
    return placement;
}

Inventory measure_inventory(const ExpertPlacement& placement, const ModelFootprint& footprint,
                            std::span<const int> prefix_counts, std::size_t page_bytes) {
    Inventory inventory = placement.fixed;
    std::vector<int> offloaded_slots;
    if (placement.mode == SpillMode::hybrid && footprint.measure_hybrid_stage_bytes) {
        offloaded_slots.assign(footprint.moe_layers.size(), 0);
    }

    for (std::size_t idx = 0; idx < placement.cache_indices.size(); ++idx) {
        const std::size_t layer_index = placement.cache_indices[idx];
        const LayerExpertFootprint& layer = footprint.moe_layers[layer_index];
        LayerExpertPlan& layer_plan = inventory.layers[layer_index];
        const int floor_slots = layer_plan.primary_vram_slots;
        const int live_slots = prefix_counts[idx];
        layer_plan.primary_vram_slots = live_slots;
        const int fetch_slots = layer_plan.fetch_scratch_slots;

        const auto device_bytes_for = [&](int slot_count) {
            if (layer.measure_tier) {
                const TierBytes tier = layer.measure_tier(
                    layer, slot_count, layer_plan.ram_slots, placement.granularity_bytes,
                    page_bytes);
                inventory.stage_bytes = std::max(inventory.stage_bytes, tier.shared_stage_bytes);
                inventory.pinned_stage_bytes =
                    std::max(inventory.pinned_stage_bytes, tier.shared_pinned_stage_bytes);
                return tier.device_bytes;
            }
            return layer_plane_bytes(layer, slot_count + fetch_slots, placement.granularity_bytes);
        };

        const std::size_t live_bytes = device_bytes_for(live_slots);
        const std::size_t base_bytes =
            layer_plan.is_elastic ? device_bytes_for(floor_slots) : live_bytes;
        inventory.reserve_bytes = add(inventory.reserve_bytes, live_bytes - base_bytes);
        inventory.resident_bytes.front() = add(inventory.resident_bytes.front(), base_bytes);
        inventory.device_slots.front() =
            checked::narrow<int>(add(inventory.device_slots.front(), live_slots + fetch_slots));
        inventory.capacity.resident_experts = add(inventory.capacity.resident_experts, live_slots);
        if (live_slots < layer.experts) inventory.capacity.is_fully_resident = false;
        inventory.capacity.min_cached_slots =
            idx > 0 ? std::min(live_slots, inventory.capacity.min_cached_slots) : live_slots;
        inventory.disjoint_bytes = add(inventory.disjoint_bytes,
                                       mul(layer.experts - live_slots, layer.expert_slab_bytes));

        if (!offloaded_slots.empty()) {
            offloaded_slots[layer_index] =
                layer.experts - (layer_plan.is_elastic ? floor_slots : live_slots);
        }
    }

    if (!offloaded_slots.empty()) {
        const std::size_t hybrid_stage_bytes =
            footprint.measure_hybrid_stage_bytes(footprint.moe_layers, offloaded_slots);
        inventory.stage_bytes = add(inventory.stage_bytes, hybrid_stage_bytes);
    }
    return inventory;
}

AdjustedExperts fit_spilled_experts_with_pin_reserve(
    const Snapshot& snapshot, std::span<const DeviceSnapshot> devices, const HostSnapshot& host,
    const ModelFootprint& footprint, const PlanRequest& request,
    const ExpertPlacement& base_placement, bool use_peers, std::size_t promoted_layers,
    std::size_t reserved_pin_bytes) {
    if (base_placement.uses_tier) {
        ExpertPlacement adj = place_experts(
            snapshot, devices, host, footprint, request, base_placement.mode,
            base_placement.backing, use_peers, promoted_layers, reserved_pin_bytes);
        const bool valid = adj.is_valid;
        return {std::move(adj), promoted_layers, valid};
    }
    const std::size_t n_layers = footprint.moe_layers.size();
    if (promoted_layers + 1 >= n_layers) return {};
    std::size_t lo = promoted_layers + 1;
    std::size_t hi = n_layers - 1;
    std::optional<std::size_t> best_promoted;
    ExpertPlacement best_layout{};
    while (lo <= hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        ExpertPlacement cand =
            place_experts(snapshot, devices, host, footprint, request, base_placement.mode,
                          base_placement.backing, use_peers, mid, reserved_pin_bytes);
        if (cand.is_valid) {
            best_promoted = mid;
            best_layout = std::move(cand);
            if (mid == lo) break;
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }
    if (!best_promoted) return {};
    if (request.ple_io == PleIoPreference::auto_pick &&
        collapses_unpromoted_slots(snapshot, devices, footprint, request, base_placement,
                                   best_layout)) {
        return {};
    }
    return {std::move(best_layout), *best_promoted, true};
}

std::size_t choose_pin_headroom_promoted(
    const Snapshot& snapshot, std::span<const DeviceSnapshot> devices, const HostSnapshot& host,
    const ModelFootprint& footprint, const PlanRequest& request, const ExpertPlacement& base,
    SpillMode mode, bool use_peers, std::size_t reserved_pin_bytes, std::size_t pin_free_bytes) {
    if (!base.is_valid || !base.is_elastic || base.uses_tier || base.cache_layers.size() <= 1 ||
        footprint.aux_mmap_bytes == 0 || !footprint.supports_ple_ram ||
        devices.front().is_unified_memory || request.ple_io == PleIoPreference::mmap ||
        request.ple_io == PleIoPreference::direct) {
        return 0;
    }
    const std::size_t base_expert_pin_bytes =
        add(base.fixed.host_bytes, base.fixed.pinned_stage_bytes);
    if (reserved_pin_bytes == 0 || reserved_pin_bytes >= pin_free_bytes ||
        base_expert_pin_bytes <= pin_free_bytes - reserved_pin_bytes) {
        return 0;
    }
    const std::size_t n_layers = footprint.moe_layers.size();
    std::size_t lo = 1;
    std::size_t hi = n_layers - 1;
    std::size_t best_promoted = 0;
    ExpertPlacement best_cand{};
    while (lo <= hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        ExpertPlacement cand =
            place_experts(snapshot, devices, host, footprint, request, mode,
                          ExpertBacking::pinned_ram, use_peers, mid, reserved_pin_bytes);
        if (cand.is_valid) {
            best_promoted = mid;
            best_cand = std::move(cand);
            if (mid == lo) break;
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }
    if (best_promoted > 0 &&
        collapses_unpromoted_slots(snapshot, devices, footprint, request, base, best_cand)) {
        return 0;
    }
    return best_promoted;
}

int recommended_batch_slots(const ModelFootprint& footprint,
                            std::span<const LayerExpertPlan> layers,
                            int max_batch_slots) noexcept {
    const int cap = std::max(1, max_batch_slots);
    if (footprint.moe_layers.empty()) return cap;
    int best_slots = cap;
    for (std::size_t idx = 0; idx < footprint.moe_layers.size(); ++idx) {
        const LayerExpertFootprint& layer = footprint.moe_layers[idx];
        const LayerExpertPlan& layer_plan = layers[idx];
        if (layer_plan.primary_vram_slots >= layer.experts || layer.experts <= 0) continue;
        if (layer_plan.primary_vram_slots <= 0) return 1;
        int layer_best = 1;
        for (const int slots : k_slot_buckets) {
            if (slots > cap) break;
            const double miss_prob =
                1.0 - static_cast<double>(layer.top_k) / static_cast<double>(layer.experts);
            const double expected_unique =
                static_cast<double>(layer.experts) *
                (1.0 - std::pow(miss_prob, static_cast<double>(slots)));
            if (expected_unique <= 0.75 * static_cast<double>(layer_plan.primary_vram_slots)) {
                layer_best = slots;
            }
        }
        best_slots = std::min(best_slots, layer_best);
    }
    return std::max(1, best_slots);
}

void apply_residency(MemoryPlan& plan, const ModelFootprint& footprint) noexcept {
    if (plan.expert_layers.empty()) {
        const int total_layers = std::max(0, footprint.num_layers);
        plan.total_layers = total_layers;
        plan.resident_layers = total_layers;
        plan.resident_ratio = 1.0;
        plan.has_spilled_experts = false;
        return;
    }

    const int moe_layers = static_cast<int>(plan.expert_layers.size());
    plan.total_layers = moe_layers;

    std::size_t vram_slots = 0;
    std::size_t total_slots = 0;
    for (std::size_t idx = 0; idx < plan.expert_layers.size(); ++idx) {
        const LayerExpertPlan& layer_plan = plan.expert_layers[idx];
        const std::size_t on_gpu_slots =
            static_cast<std::size_t>(std::max(0, layer_plan.primary_vram_slots)) +
            static_cast<std::size_t>(std::max(0, layer_plan.peer_vram_slots));
        const std::size_t off_gpu_slots =
            static_cast<std::size_t>(std::max(0, layer_plan.ram_slots)) +
            static_cast<std::size_t>(std::max(0, layer_plan.nvme_slots));
        int layer_experts = 0;
        if (idx < footprint.moe_layers.size() &&
            footprint.moe_layers[idx].layer == layer_plan.layer) {
            layer_experts = footprint.moe_layers[idx].experts;
        } else {
            const auto found =
                std::ranges::find(footprint.moe_layers, layer_plan.layer,
                                  &LayerExpertFootprint::layer);
            if (found != footprint.moe_layers.end()) layer_experts = found->experts;
        }
        const std::size_t layer_total_slots =
            layer_experts > 0 ? static_cast<std::size_t>(layer_experts)
                              : std::max(on_gpu_slots, off_gpu_slots);
        vram_slots += std::min(on_gpu_slots, layer_total_slots);
        total_slots += std::max(on_gpu_slots, layer_total_slots);
    }

    const bool spilled = (vram_slots < total_slots);
    plan.has_spilled_experts = spilled;
    if (!spilled) {
        plan.resident_ratio = 1.0;
        plan.resident_layers = moe_layers;
        return;
    }

    plan.resident_ratio =
        total_slots > 0
            ? std::clamp(static_cast<double>(vram_slots) / static_cast<double>(total_slots), 0.0,
                         1.0)
            : 0.0;
    const int rounded_layers =
        static_cast<int>(std::lround(plan.resident_ratio * static_cast<double>(moe_layers)));
    plan.resident_layers =
        moe_layers > 0 ? std::clamp(rounded_layers, 0, moe_layers - 1) : 0;
}

}  // namespace seppia::mem
