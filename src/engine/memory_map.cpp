#include "engine/memory_map.h"

#include "seppia/mem.h"

#include <algorithm>
#include <string>

namespace seppia::engine {
namespace {

uint64_t non_neg(int v) noexcept { return static_cast<uint64_t>(std::max(0, v)); }

void append_tiers(MemoryMap& map, const MemoryMapInput& in, const LiveStats& stats,
                  const mem::CardAllocation* card) {
    const uint64_t vram_cap =
        in.plan ? in.plan->vram_budget_bytes.value_or(0) : uint64_t{0};
    const uint64_t vram_floor = card ? card->vram_floor_bytes : uint64_t{0};
    map.tiers.push_back(MemoryTierBudget{
        .tier = MemoryTier::vram,
        .label = "GPU " + std::to_string(in.device_index) +
                 (stats.gpu_name.empty() ? std::string{} : " · " + stats.gpu_name),
        .total_bytes = stats.vram_total_bytes,
        .used_bytes = stats.vram_used_bytes,
        .budget_cap_bytes = vram_cap,
        .floor_bytes = vram_floor,
        .pinned_bytes = 0,
    });
    map.tiers.push_back(MemoryTierBudget{
        .tier = MemoryTier::pinned_ram,
        .label = "Host RAM",
        .total_bytes = in.host_total_bytes,
        .used_bytes = in.host_used_bytes,
        .budget_cap_bytes = in.host_pin_cap_bytes,
        .floor_bytes = 0,
        .pinned_bytes = in.host_pinned_bytes,
    });
    if (stats.parking.disk &&
        (stats.parking.disk->budget_bytes > 0 || stats.parking.disk->used_bytes > 0)) {
        map.tiers.push_back(MemoryTierBudget{
            .tier = MemoryTier::disk,
            .label = "NVMe L3",
            .total_bytes = stats.parking.disk->budget_bytes,
            .used_bytes = stats.parking.disk->used_bytes,
            .budget_cap_bytes = stats.parking.disk->budget_bytes,
            .floor_bytes = 0,
            .pinned_bytes = 0,
        });
    }
}

void append_segments(MemoryMap& map, const MemoryMapInput& in, const LiveStats& stats,
                     const mem::CardAllocation* card) {
    auto add_seg = [&](MemoryTier tier, std::string kind, std::string owner, std::string label,
                       uint64_t used, uint64_t reserved, uint64_t slots_used, uint64_t slots_max) {
        map.segments.push_back(MemorySegment{
            .tier = tier,
            .kind = std::move(kind),
            .owner = std::move(owner),
            .label = std::move(label),
            .used_bytes = used,
            .reserved_bytes = reserved,
            .slots_used = slots_used,
            .slots_max = slots_max,
        });
    };

    if (card != nullptr) {
        if (card->static_weights_bytes > 0) {
            add_seg(MemoryTier::vram, "weights", "core.weights", "Dense + Attention Weights",
                    card->static_weights_bytes, card->static_weights_bytes,
                    non_neg(stats.resident_layers), non_neg(stats.total_layers));
        }
        if (card->expert_vram_bytes > 0 || stats.moe_cache_max_slots > 0 ||
            stats.moe_vram_used_bytes > 0) {
            uint64_t moe_used = card->expert_vram_bytes;
            if (stats.moe_vram_used_bytes > 0) {
                moe_used = stats.moe_vram_used_bytes;
            } else if (stats.moe_cache_max_slots > 0 &&
                       stats.moe_cache_live_slots < stats.moe_cache_max_slots) {
                moe_used = mem::mul_div_floor(card->expert_vram_bytes,
                                              non_neg(stats.moe_cache_live_slots),
                                              non_neg(stats.moe_cache_max_slots));
            }
            const uint64_t moe_reserved = std::max<uint64_t>(moe_used, card->expert_vram_bytes);
            add_seg(MemoryTier::vram, "moe_cache", "moe.cache", "MoE Hot Expert Cache",
                    moe_used, moe_reserved,
                    non_neg(stats.moe_cache_live_slots), non_neg(stats.moe_cache_max_slots));
        }
        if (card->scratch_and_graph_bytes > 0) {
            add_seg(MemoryTier::vram, "scratch", "cuda.arena", "Scratch Arenas & Graphs",
                    card->scratch_and_graph_bytes, card->scratch_and_graph_bytes,
                    non_neg(stats.batch_size_current),
                    static_cast<uint64_t>(std::max(1, stats.batch_size_max)));
        }
    }

    const uint64_t kv_committed =
        stats.kv_vmm_committed_bytes > 0 ? stats.kv_vmm_committed_bytes : stats.kv_bytes;
    const uint64_t kv_reserved = std::max<uint64_t>(kv_committed, stats.kv_vmm_reserved_bytes);
    if (kv_committed > 0 || kv_reserved > 0) {
        add_seg(MemoryTier::vram, "kv", "kv.vmm",
                std::string("KV Cache L1 (") + std::string(kv::name_of(stats.kv_format)) + ")",
                kv_committed, kv_reserved, non_neg(stats.kv_mapped_pages),
                non_neg(stats.kv_reserved_pages));
    }
    if (stats.drafter_workspace_bytes > 0) {
        add_seg(MemoryTier::vram, "drafter", "draft." + std::string(draft::name_of(stats.drafter)),
                stats.drafter_label.empty() ? "Speculative Drafter" : stats.drafter_label,
                stats.drafter_workspace_bytes, stats.drafter_workspace_bytes, 0, 0);
    }

    const uint64_t plan_ram_experts = in.plan ? in.plan->expert_ram_bytes : uint64_t{0};
    const uint64_t host_moe_bytes =
        plan_ram_experts > 0
            ? std::max<uint64_t>(plan_ram_experts, stats.spill.off_gpu_expert_bytes)
            : stats.spill.off_gpu_expert_bytes;
    if (host_moe_bytes > 0) {
        add_seg(MemoryTier::pinned_ram, "moe_spill", "moe.spill", "Spilled MoE Experts",
                host_moe_bytes, host_moe_bytes, non_neg(stats.spill.spilled_layers),
                non_neg(stats.total_layers));
    }
    if (stats.parking.host &&
        (stats.parking.host->used_bytes > 0 || stats.parking.host->budget_bytes > 0)) {
        add_seg(MemoryTier::pinned_ram, "kv", "tier.l2", "Parked KV L2 (Host)",
                stats.parking.host->used_bytes,
                std::max(stats.parking.host->used_bytes, stats.parking.host->budget_bytes),
                non_neg(stats.parking.host->slots_used), 0);
    }
    if (in.plan && in.plan->ple_host_ram_bytes > 0) {
        add_seg(MemoryTier::pinned_ram, "ple", "io.stage", "PLE + Pinned Staging",
                in.plan->ple_host_ram_bytes, in.plan->ple_host_ram_bytes, 0, 0);
    }
    if (stats.parking.disk &&
        (stats.parking.disk->used_bytes > 0 || stats.parking.disk->budget_bytes > 0)) {
        add_seg(MemoryTier::disk, "kv", "tier.l3", "Parked KV L3 (NVMe)",
                stats.parking.disk->used_bytes,
                std::max(stats.parking.disk->used_bytes, stats.parking.disk->budget_bytes),
                non_neg(stats.parking.disk->slots_used), 0);
    }
}

}  // namespace

MemoryMap make_memory_map(const MemoryMapInput& in) {
    MemoryMap map{};
    if (in.stats == nullptr) return map;
    const mem::CardAllocation* card =
        (in.plan != nullptr && !in.plan->cards.empty()) ? &in.plan->cards.front() : nullptr;
    append_tiers(map, in, *in.stats, card);
    append_segments(map, in, *in.stats, card);
    map.layers.assign(in.layer_residency.begin(), in.layer_residency.end());
    return map;
}

}  // namespace seppia::engine
