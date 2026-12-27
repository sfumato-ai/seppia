#include "core/checked.h"
#include "core/os.h"
#include "core/parse.h"
#include "gpu/layout.h"
#include "seppia/memory_cost.h"
#include "seppia/vram.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace seppia::gpu {

namespace {

constexpr int k_min_ctx_tokens = 16;
constexpr int k_kv_resident_slab_pages = vram::k_kv_resident_slab_pages;
constexpr std::size_t k_kv_resident_plane_align_bytes = vram::k_kv_resident_plane_align_bytes;
constexpr std::size_t k_kv_resident_transient_prefill_stage_budget_bytes = std::size_t{64} << 20;
constexpr std::size_t k_prepare_blas_workspace_bytes = std::size_t{32} << 20;
constexpr std::size_t k_prepare_graph_context_baseline_bytes = std::size_t{16} << 20;
constexpr std::size_t k_prepare_graph_per_layer_per_graph_bytes = std::size_t{512} << 10;
constexpr int k_prepare_verify_base_rows = 32;
constexpr int k_prepare_verify_bucket_step_rows = 16;
constexpr int k_initial_auto_expand_verify_rows = 48;
constexpr std::size_t k_prepare_drafter_graph_bytes = std::size_t{32} << 20;
constexpr std::size_t k_prepare_drafter_batch8_graph_bytes = std::size_t{12} << 20;

using checked::add;
using checked::mul;
using parse::format_gib;
using parse::format_mib;

constexpr Resource k_ram{ResourceKind::ram};
constexpr Resource k_commit{ResourceKind::commit};
constexpr Resource k_pin{ResourceKind::pin};
constexpr Resource k_file{ResourceKind::file};

std::size_t sum_bytes(std::initializer_list<std::size_t> terms) {
    std::size_t total_bytes = 0;
    for (const std::size_t term_bytes : terms) total_bytes = add(total_bytes, term_bytes);
    return total_bytes;
}

std::size_t find_reclaim_bytes(const PlanRequest& request, int device_id) noexcept {
    for (const auto& [dev_id, bytes] : request.reclaim_bytes) {
        if (dev_id == device_id) return bytes;
    }
    return 0;
}

std::string validate_inputs(std::span<const DeviceSnapshot> devices,
                            const ModelFootprint& footprint, const PlanRequest& request) {
    if (devices.empty()) return "no CUDA devices provided";
    if (static_cast<std::size_t>(request.kv_format) >= kv::k_format_count ||
        static_cast<std::size_t>(footprint.default_kv_format) >= kv::k_format_count) {
        return "invalid KV format";
    }
    if (footprint.drafter.max_neural_slots < 0 ||
        footprint.drafter.storage.minimum_bytes > footprint.drafter.storage.preferred_bytes ||
        footprint.prefill.minimum_bytes > footprint.prefill.preferred_bytes) {
        return "invalid working set";
    }
    if (footprint.min_prefill_chunk_tokens < 0) {
        return "min_prefill_chunk_tokens must be non-negative";
    }
    if (footprint.min_prefill_chunk_tokens > 0 && footprint.max_prefill_chunk_tokens > 0 &&
        footprint.min_prefill_chunk_tokens > footprint.max_prefill_chunk_tokens) {
        return "min_prefill_chunk_tokens exceeds max_prefill_chunk_tokens";
    }
    if (footprint.min_verify_rows < 0) {
        return "min_verify_rows must be non-negative";
    }
    std::unordered_set<int> device_ids;
    for (const DeviceSnapshot& device : devices) {
        if (device.device_id < 0) return "negative device_id";
        if (!device_ids.insert(device.device_id).second) {
            return "duplicate device_id " + std::to_string(device.device_id);
        }
        if (device.cuda_free_bytes > device.total_vram_bytes) {
            return "device " + std::to_string(device.device_id) +
                   ": cuda_free_bytes exceeds total_vram_bytes";
        }
    }
    std::unordered_set<int> peer_seen;
    for (const int peer_id : request.peer_gpu_ids) {
        if (peer_id == devices[0].device_id) {
            return "peer_gpu_ids cannot contain primary device " + std::to_string(peer_id);
        }
        if (!device_ids.contains(peer_id)) {
            return "peer_gpu_ids references unknown device " + std::to_string(peer_id);
        }
        if (!peer_seen.insert(peer_id).second) {
            return "duplicate peer_gpu_id " + std::to_string(peer_id);
        }
    }
    std::unordered_set<int> reclaim_seen;
    for (const auto& [device_id, reclaim_bytes] : request.reclaim_bytes) {
        if (!reclaim_seen.insert(device_id).second) {
            return "duplicate reclaim_bytes entry for device " + std::to_string(device_id);
        }
        const auto found = std::ranges::find(devices, device_id, &DeviceSnapshot::device_id);
        if (found == devices.end()) {
            return "reclaim_bytes references unknown device " + std::to_string(device_id);
        }
        if (reclaim_bytes > found->total_vram_bytes) {
            return "reclaim_bytes for device " + std::to_string(device_id) +
                   " exceeds total_vram_bytes";
        }
    }
    if (!request.ctx.is_uncapped_auto() && request.ctx.tokens < k_min_ctx_tokens) {
        return "ctx.tokens must be >= 16";
    }
    if (request.max_batch_slots < 1) return "max_batch_slots must be >= 1";
    if (request.max_decode_m < 1) return "max_decode_m must be >= 1";
    if (request.kv_pool_tokens && *request.kv_pool_tokens < k_min_ctx_tokens) {
        return "kv_pool_tokens must be >= 16";
    }
    if (request.kv_pool_floor_tokens < 0) return "kv_pool_floor_tokens must be non-negative";
    if (request.kv_pool_tokens && request.kv_pool_floor_tokens > *request.kv_pool_tokens) {
        return "kv_pool_floor_tokens exceeds kv_pool_tokens";
    }
    for (const LayerExpertFootprint& layer : footprint.moe_layers) {
        if (layer.experts <= 0 || layer.top_k < 0 || layer.top_k > layer.experts) {
            return "invalid MoE layer footprint on layer " + std::to_string(layer.layer);
        }
        if (!std::isfinite(layer.slot_weight) || layer.slot_weight <= 0.0f) {
            return "invalid MoE slot_weight on layer " + std::to_string(layer.layer);
        }
    }
    return {};
}

bool is_kv_supported(const KvFormatFootprint& kv_layout) noexcept {
    return kv_layout.page_tokens > 0 && kv_layout.bytes_per_page() > 0;
}

std::optional<kv::Format> resolve_kv_format(const ModelFootprint& footprint,
                                            const PlanRequest& request, std::string& error_out) {
    const auto format_index = [](kv::Format format) noexcept {
        return static_cast<std::size_t>(format);
    };
    if (!request.is_kv_format_explicit && footprint.prefer_default_kv_format &&
        is_kv_supported(footprint.kv_by_format[format_index(footprint.default_kv_format)])) {
        return footprint.default_kv_format;
    }
    if (is_kv_supported(footprint.kv_by_format[format_index(request.kv_format)])) {
        return request.kv_format;
    }
    if (request.is_kv_format_explicit) {
        std::string supported;
        for (std::size_t idx = 0; idx < kv::k_format_count; ++idx) {
            if (!is_kv_supported(footprint.kv_by_format[idx])) continue;
            if (!supported.empty()) supported += ", ";
            supported += kv::name_of(static_cast<kv::Format>(idx));
        }
        error_out = "requested kv format '" + std::string(kv::name_of(request.kv_format)) +
                    "' is unsupported by model (supported: " +
                    (supported.empty() ? std::string("none") : supported) + ")";
        return std::nullopt;
    }
    const kv::Format fallback = footprint.kv_fallback[format_index(request.kv_format)];
    if (format_index(fallback) < kv::k_format_count &&
        is_kv_supported(footprint.kv_by_format[format_index(fallback)])) {
        return fallback;
    }
    if (is_kv_supported(footprint.kv_by_format[format_index(footprint.default_kv_format)])) {
        return footprint.default_kv_format;
    }
    for (std::size_t idx = 0; idx < kv::k_format_count; ++idx) {
        if (is_kv_supported(footprint.kv_by_format[idx])) return static_cast<kv::Format>(idx);
    }
    error_out = "model footprint declares no supported KV format";
    return std::nullopt;
}

struct SpillModeDecision {
    SpillMode mode = SpillMode::gpu;
    std::string fallback_reason;
    std::string reject_reason;
};

SpillModeDecision resolve_pre_spill_mode(const DeviceSnapshot& primary, const HostSnapshot& host,
                                         const ModelFootprint& footprint,
                                         const PlanRequest& request) {
    SpillModeDecision decision{};
    if (primary.is_unified_memory) {
        decision.reject_reason =
            "insufficient VRAM: spilled MoE experts are unsupported on unified-memory GPUs "
            "(all experts must fit resident)";
        return decision;
    }
    if (request.spill_mode == SpillMode::gpu) return decision;
    std::string ineligible;
    if (!footprint.supports_cpu_miss_compute) {
        ineligible = "model MoE format does not support CPU-in-place miss compute";
    } else if (!host.supports_avx2) {
        ineligible = "host CPU lacks AVX2 support for hybrid spilled MoE";
    } else if (host.usable_physical_cores < 4) {
        ineligible = "host has fewer than 4 usable physical CPU cores (" +
                     std::to_string(host.usable_physical_cores) + ")";
    } else if (request.has_dynamic_moe_lora) {
        ineligible = "dynamic MoE LoRA is active";
    }
    if (ineligible.empty()) {
        decision.mode = SpillMode::hybrid;
        return decision;
    }
    if (request.spill_mode == SpillMode::hybrid) {
        decision.reject_reason = "requested --spill-mode hybrid unavailable: " + ineligible;
        return decision;
    }
    decision.fallback_reason = std::move(ineligible);
    return decision;
}

std::string format_kv_fit_hint(const std::array<int, kv::k_format_count>& max_ctx_by_fmt,
                               kv::Format current_format, int target_ctx_tokens) {
    const int current_ctx = max_ctx_by_fmt[static_cast<std::size_t>(current_format)];
    std::optional<kv::Format> fitting_format;
    kv::Format best_format = current_format;
    int best_ctx = current_ctx;
    for (std::size_t idx = 0; idx < kv::k_format_count; ++idx) {
        const auto format = static_cast<kv::Format>(idx);
        const int ctx_tokens = max_ctx_by_fmt[idx];
        if (!fitting_format && ctx_tokens >= target_ctx_tokens) fitting_format = format;
        if (ctx_tokens > best_ctx) {
            best_ctx = ctx_tokens;
            best_format = format;
        }
    }
    if (fitting_format) {
        if (current_ctx > 0) {
            return "; try --ctx " + std::to_string(current_ctx) + " or --quant kv=" +
                   std::string(kv::name_of(*fitting_format));
        }
        return "; try --quant kv=" + std::string(kv::name_of(*fitting_format));
    }
    if (best_ctx > 0) {
        if (best_format != current_format && current_ctx > 0) {
            return "; max context is " + std::to_string(current_ctx) + " tokens with --quant kv=" +
                   std::string(kv::name_of(current_format)) + " or " + std::to_string(best_ctx) +
                   " tokens with --quant kv=" + std::string(kv::name_of(best_format));
        }
        return "; max context is " + std::to_string(best_ctx) + " tokens with --quant kv=" +
               std::string(kv::name_of(best_format));
    }
    return {};
}

Snapshot observe_snapshot(std::span<const DeviceSnapshot> devices, const HostSnapshot& host,
                          const PlanRequest& request) {
    Snapshot observed;
    const HostMemInfo& mem = host.mem;
    std::size_t available_bytes = mem.available_bytes;
    std::size_t commit_bytes = mem.commit_available_bytes;
    std::size_t shared_floor_bytes = 0;
    for (const DeviceSnapshot& device : devices) {
        const std::size_t free_bytes =
            device.has_nvml_free ? std::min(device.cuda_free_bytes, device.nvml_free_bytes)
                                 : device.cuda_free_bytes;
        const std::size_t occupied_bytes = device.total_vram_bytes - free_bytes;
        std::size_t reclaim_bytes =
            std::min(occupied_bytes, find_reclaim_bytes(request, device.device_id));
        if (device.is_unified_memory) {
            reclaim_bytes = std::min(
                reclaim_bytes, mem.total_bytes - std::min(mem.total_bytes, available_bytes));
            available_bytes = add(available_bytes, reclaim_bytes);
            commit_bytes = add(commit_bytes, reclaim_bytes);
        }
        const std::size_t usable_free_bytes = add(free_bytes, reclaim_bytes);
        const std::size_t floor_bytes = vram::startup_floor_bytes(
            device.is_wddm, usable_free_bytes, device.total_vram_bytes,
            request.vram_reserve_bytes);
        if (device.is_unified_memory) {
            available_bytes = std::min(available_bytes, usable_free_bytes);
            shared_floor_bytes = std::max(shared_floor_bytes, floor_bytes);
        }
        observed.limits.push_back({{ResourceKind::device, device.device_id},
                                   {usable_free_bytes, floor_bytes, 0, request.vram_budget_bytes},
                                   true,
                                   device.is_unified_memory});
    }
    const std::size_t pin_budget_bytes = vram::probe_host_budget(
        mem, host.pinned_bytes, host.pin_limit_bytes, host.pin_headroom_bytes,
        host.has_pin_limit_override, host.is_windows, host.is_wddm_host || host.is_windows, false,
        host.platform_pin_budget_bytes);
    observed.limits.push_back({k_ram, {available_bytes, shared_floor_bytes}});
    observed.limits.push_back({k_commit, {commit_bytes}});
    observed.limits.push_back({k_pin, {pin_budget_bytes}});
    observed.limits.push_back({k_file, {std::numeric_limits<std::size_t>::max()}});
    return observed;
}

const admission::Account& find_account(const Snapshot& snapshot, Resource resource) {
    const auto found = std::ranges::find(snapshot.limits, resource, &Limit::resource);
    if (found == snapshot.limits.end()) throw std::invalid_argument("missing resource account");
    return found->account;
}

void charge_resource(std::vector<PhaseCost>& costs, Phase phase, Resource resource,
                     std::size_t acquire_bytes, std::size_t release_bytes = 0) {
    if (acquire_bytes || release_bytes) {
        costs.push_back({phase, add(costs.size(), 1), resource, acquire_bytes, release_bytes});
    }
}

void charge_host(std::vector<PhaseCost>& costs, Phase phase, std::size_t bytes, bool is_pinned) {
    charge_resource(costs, phase, k_ram, bytes);
    charge_resource(costs, phase, k_commit, bytes);
    if (is_pinned) charge_resource(costs, phase, k_pin, bytes);
}

void release_host(std::vector<PhaseCost>& costs, Phase phase, std::size_t bytes, bool is_pinned) {
    charge_resource(costs, phase, k_ram, 0, bytes);
    charge_resource(costs, phase, k_commit, 0, bytes);
    if (is_pinned) charge_resource(costs, phase, k_pin, 0, bytes);
}

std::size_t kv_extent_bytes(const KvFormatFootprint& layout, int pages) {
    const auto bytes = layout.extent(pages, layout.granularity_bytes);
    if (!bytes) throw std::overflow_error("KV plane extent overflow");
    return *bytes;
}

std::size_t kv_planes_extent_bytes(const KvFormatFootprint& layout, int pages,
                                   std::size_t granularity) {
    const auto bytes = layout.kv_planes_extent(pages, granularity);
    if (!bytes) throw std::overflow_error("KV resident plane extent overflow");
    return *bytes;
}

std::size_t index_plane_extent_bytes(const KvFormatFootprint& layout, int pages,
                                     std::size_t granularity) {
    const auto bytes = layout.index_plane_extent(pages, granularity);
    if (!bytes) throw std::overflow_error("KV index plane extent overflow");
    return *bytes;
}

int kv_resident_min_pages(const KvResidentCapability& cap, int active_slots) {
    const int pages_per_row = std::max(0, cap.max_selected_blocks_per_row) + 2;
    const int slots = std::max(1, active_slots);
    const int row_bound = checked::narrow<int>(mul(slots, pages_per_row));
    return std::max(std::max(1024, cap.min_resident_pages), row_bound);
}

std::size_t kv_resident_slab_pin_bytes(const KvFormatFootprint& layout,
                                       std::size_t host_page_bytes) {
    std::size_t slab_bytes = 0;
    for (const auto& plane : {layout.keys, layout.values, layout.auxiliary}) {
        if (plane.stride_bytes == 0 || plane.copies == 0) continue;
        const std::size_t plane_slab = vram::kv_resident_plane_span_bytes(
            static_cast<std::size_t>(k_kv_resident_slab_pages), plane.stride_bytes,
            k_kv_resident_plane_align_bytes);
        slab_bytes = add(slab_bytes, mul(plane_slab, plane.copies));
    }
    return checked::round_up(slab_bytes, host_page_bytes);
}

std::size_t kv_resident_host_bytes(const KvFormatFootprint& layout, int reserved_pages,
                                   std::size_t host_page_bytes) {
    const std::size_t total_slabs = std::max<std::size_t>(
        1, vram::kv_resident_slab_count(static_cast<std::size_t>(std::max(1, reserved_pages)),
                                        static_cast<std::size_t>(k_kv_resident_slab_pages)));
    return mul(total_slabs, kv_resident_slab_pin_bytes(layout, host_page_bytes));
}

std::size_t kv_resident_metadata_vram_bytes(const KvFormatFootprint& layout,
                                            const KvResidentCapability& cap, int reserved_pages,
                                            int resident_pages, int max_step_rows,
                                            int prefill_chunk_tokens) {
    const std::size_t layers = std::max(layout.keys.copies, layout.values.copies);
    const int page_tokens = std::max(1, layout.page_tokens);
    const int pages_per_row = std::max(0, cap.max_selected_blocks_per_row) + 2;
    const int raw_misses = checked::narrow<int>(mul(std::max(1, max_step_rows), pages_per_row));
    const int max_misses = std::min(std::max(1, resident_pages), std::max(1024, raw_misses));
    const std::size_t used_words = checked::ceil_div(resident_pages, 32);
    const std::size_t per_layer = sum_bytes({
        checked::round_up(mul(reserved_pages, sizeof(int32_t)), k_kv_resident_plane_align_bytes),
        checked::round_up(mul(resident_pages, sizeof(int32_t)), k_kv_resident_plane_align_bytes),
        checked::round_up(mul(used_words, sizeof(uint32_t)), k_kv_resident_plane_align_bytes),
        checked::round_up(mul(resident_pages, sizeof(uint32_t)), k_kv_resident_plane_align_bytes),
        checked::round_up(mul(mul(2, max_misses), sizeof(int32_t)),
                          k_kv_resident_plane_align_bytes),
        k_kv_resident_plane_align_bytes,
    });
    const int total_slabs = std::max(
        1, checked::narrow<int>(checked::ceil_div(std::max(1, reserved_pages),
                                                  k_kv_resident_slab_pages)));
    const std::size_t d_chunks_bytes =
        checked::round_up(mul(total_slabs, sizeof(uint64_t)), k_kv_resident_plane_align_bytes);
    const int sparse_budget_tokens = checked::narrow<int>(
        mul(std::max(0, cap.max_selected_blocks_per_row), std::max(1, cap.sparse_block_tokens)));
    const int stage_pages = std::max(
        checked::narrow<int>(checked::ceil_div(std::max(1, prefill_chunk_tokens), page_tokens)) + 2,
        checked::narrow<int>(checked::ceil_div(std::max(1, sparse_budget_tokens), page_tokens)) +
            2);
    std::size_t single_stage_bytes = 0;
    std::size_t per_page_bytes = 0;
    for (const auto& plane : {layout.keys, layout.values, layout.auxiliary}) {
        if (plane.stride_bytes == 0) continue;
        per_page_bytes = add(per_page_bytes, plane.stride_bytes);
        single_stage_bytes = add(
            single_stage_bytes,
            checked::round_up(mul(stage_pages, plane.stride_bytes),
                              k_kv_resident_plane_align_bytes));
    }
    std::size_t transient_stage_bytes = 0;
    const std::size_t transient_pad = mul(3, k_kv_resident_plane_align_bytes);
    if (per_page_bytes > 0 && k_kv_resident_transient_prefill_stage_budget_bytes > transient_pad) {
        const std::size_t cap_pages = std::min<std::size_t>(
            (k_kv_resident_transient_prefill_stage_budget_bytes - transient_pad) / per_page_bytes,
            static_cast<std::size_t>(std::max(0, reserved_pages)));
        if (cap_pages > 0) {
            for (const auto& plane : {layout.keys, layout.values, layout.auxiliary}) {
                if (plane.stride_bytes == 0) continue;
                transient_stage_bytes = add(
                    transient_stage_bytes,
                    checked::round_up(mul(cap_pages, plane.stride_bytes),
                                      k_kv_resident_plane_align_bytes));
            }
        }
    }
    return sum_bytes(
        {mul(layers, per_layer), d_chunks_bytes, mul(2, single_stage_bytes), transient_stage_bytes});
}

std::size_t layer_plane_bytes(const LayerExpertFootprint& layer, int slots,
                              std::size_t granularity_bytes) {
    if (!granularity_bytes) return mul(slots, layer.expert_slab_bytes);
    std::size_t total_bytes = 0;
    for (const std::size_t stride_bytes : layer.plane_strides) {
        if (stride_bytes) {
            total_bytes = add(total_bytes,
                              checked::round_up(mul(stride_bytes, slots), granularity_bytes));
        }
    }
    return total_bytes
               ? total_bytes
               : checked::round_up(mul(slots, layer.expert_slab_bytes), granularity_bytes);
}

struct Inventory {
    std::vector<LayerExpertPlan> layers;
    std::vector<std::size_t> resident_bytes;
    std::vector<int> device_slots;
    std::size_t reserve_bytes = 0;
    std::size_t host_bytes = 0;
    std::size_t mapped_bytes = 0;
    std::size_t disjoint_bytes = 0;
    std::size_t stage_bytes = 0;
    std::size_t pinned_stage_bytes = 0;
    Capacity capacity{.is_fully_resident = true};
};

struct ExpertPlacement {
    Inventory fixed;
    std::vector<CacheLayer> cache_layers;
    std::vector<std::size_t> cache_indices;
    ExpertBacking backing = ExpertBacking::none;
    SpillMode mode = SpillMode::gpu;
    std::size_t granularity_bytes = 0;
    bool is_elastic = false;
    bool uses_tier = false;
    bool is_valid = true;
    bool moe_host_budget_exceeded = false;
    std::size_t host_pin_deficit_bytes = 0;
};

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

ExpertPlacement place_experts(const Snapshot& snapshot, std::span<const DeviceSnapshot> devices,
                              const HostSnapshot& host, const ModelFootprint& footprint,
                              const PlanRequest& request, SpillMode mode, ExpertBacking backing,
                              bool use_peers, std::size_t promoted_layers,
                              std::size_t reserved_pin_bytes = 0) {
    ExpertPlacement placement;
    placement.mode = mode;
    placement.backing = backing;
    placement.uses_tier = footprint.supports_nvme_experts && mode == SpillMode::gpu;
    placement.is_elastic =
        backing != ExpertBacking::none && request.kv_grow && footprint.supports_kv_grow() &&
        !placement.uses_tier && devices.front().vmm_granularity_bytes > 0;
    placement.granularity_bytes =
        placement.is_elastic || placement.uses_tier ? devices.front().vmm_granularity_bytes : 0;
    Inventory& fixed = placement.fixed;
    fixed.resident_bytes.resize(devices.size());
    fixed.device_slots.resize(devices.size());
    const std::size_t pin_headroom_bytes =
        vram::sat_sub(find_account(snapshot, k_pin).free_bytes, reserved_pin_bytes);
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
            const auto full_tier = layer.measure_tier(layer, 0, layer.experts,
                                                      placement.granularity_bytes, host.page_bytes);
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
            fixed.capacity.resident_experts =
                add(fixed.capacity.resident_experts, layer.experts);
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
                const auto gap = snapshot.limits[card_index].account.check(total_bytes, total_bytes);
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
                layer_plan.ram_slots =
                    largest_fitting({&span, 1}, [&](int count) {
                        return ram_need_bytes(count) <= available_pin_bytes;
                    }).value_or(0);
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
                    layer, slot_count, layer_plan.ram_slots, placement.granularity_bytes, page_bytes);
                inventory.stage_bytes = std::max(inventory.stage_bytes, tier.shared_stage_bytes);
                inventory.pinned_stage_bytes =
                    std::max(inventory.pinned_stage_bytes, tier.shared_pinned_stage_bytes);
                return tier.device_bytes;
            }
            return layer_plane_bytes(layer, slot_count + fetch_slots, placement.granularity_bytes);
        };

        const std::size_t live_bytes = device_bytes_for(live_slots);
        const std::size_t base_bytes = layer_plan.is_elastic ? device_bytes_for(floor_slots) : live_bytes;
        inventory.reserve_bytes = add(inventory.reserve_bytes, live_bytes - base_bytes);
        inventory.resident_bytes.front() = add(inventory.resident_bytes.front(), base_bytes);
        inventory.device_slots.front() =
            checked::narrow<int>(add(inventory.device_slots.front(), live_slots + fetch_slots));
        inventory.capacity.resident_experts =
            add(inventory.capacity.resident_experts, live_slots);
        if (live_slots < layer.experts) inventory.capacity.is_fully_resident = false;
        inventory.capacity.min_cached_slots =
            idx > 0 ? std::min(live_slots, inventory.capacity.min_cached_slots) : live_slots;
        inventory.disjoint_bytes =
            add(inventory.disjoint_bytes, mul(layer.experts - live_slots, layer.expert_slab_bytes));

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

int recommended_batch_slots(const ModelFootprint& footprint,
                            std::span<const LayerExpertPlan> layers,
                            int max_batch_slots) noexcept {
    const int cap = std::max(1, max_batch_slots);
    if (footprint.moe_layers.empty()) return cap;
    int best_slots = cap;
    constexpr std::array<int, 7> k_candidates{1, 2, 4, 8, 16, 32, 64};
    for (std::size_t idx = 0; idx < footprint.moe_layers.size(); ++idx) {
        const LayerExpertFootprint& layer = footprint.moe_layers[idx];
        const LayerExpertPlan& layer_plan = layers[idx];
        if (layer_plan.primary_vram_slots >= layer.experts || layer.experts <= 0) continue;
        if (layer_plan.primary_vram_slots <= 0) return 1;
        int layer_best = 1;
        for (const int slots : k_candidates) {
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

template <class AcceptsFn>
PoolConfig fit_pool_config(const PoolLimits& limits, const MemoryPlan& plan,
                           int prefill_chunk_tokens, AcceptsFn&& accepts, bool prepare_only) {
    if (limits.max_slots < 1 || limits.max_slots > 64 || limits.checkpoint_slots < 0 ||
        limits.target_active_slots < 1 || limits.target_checkpoint_slots < 0 ||
        limits.max_neural_slots < 0 || limits.max_suffix_slots < 0 ||
        plan.kv_initial_mapped_pages < 1 ||
        plan.kv_initial_mapped_pages > plan.kv_reserved_pages || plan.fitted_ctx_tokens < 1 ||
        prefill_chunk_tokens < 1) {
        throw std::invalid_argument("invalid target pool dimensions");
    }
    int max_slots = limits.max_slots;
    int max_verify_rows = limits.max_spec_verify_rows;
    if (limits.hybrid_max_decode_rows > 0 && plan.resolved_spill_mode == SpillMode::hybrid &&
        plan.has_spilled_experts) {
        max_slots = std::min(max_slots, limits.hybrid_max_decode_rows);
        max_verify_rows = std::min(max_verify_rows, limits.hybrid_max_decode_rows);
    }
    int max_neural_slots = limits.max_neural_slots;
    if (limits.use_drafter_placement_neural_cap && plan.drafter_placement) {
        max_neural_slots = plan.drafter_placement->max_neural_slots;
    }
    const int max_suffix_slots = std::min(limits.max_suffix_slots, max_slots);

    PoolConfig pool{};
    pool.ctx_tokens = plan.fitted_ctx_tokens;
    pool.prefill_chunk_tokens = std::min(prefill_chunk_tokens, pool.ctx_tokens);
    pool.reserved_kv_pages = plan.kv_reserved_pages;
    pool.initial_kv_pages = plan.kv_initial_mapped_pages;
    if (!accepts(pool)) return {.max_slots = 0};

    const int active_cap = std::min(max_slots, limits.target_active_slots);
    const int checkpoint_cap = std::min(limits.checkpoint_slots, limits.target_checkpoint_slots);

    const auto maximize = [&](int PoolConfig::*field, int cap) {
        if (cap <= pool.*field) return;
        const auto build_candidate = [&](int count) {
            PoolConfig next = pool;
            next.*field = count;
            if (field == &PoolConfig::max_spec_verify_rows) {
                next.*field = floor_verify_bucket_rows(count);
                if (next.*field > 0) {
                    if (max_neural_slots > 0) next.neural_slots = std::max(next.neural_slots, 1);
                    else next.suffix_slots = std::max(next.suffix_slots, 1);
                }
            }
            return next;
        };
        const Interval span{pool.*field + 1, cap, true};
        const auto best = largest_fitting({&span, 1}, [&](int count) {
            return accepts(build_candidate(count));
        });
        if (best) pool = build_candidate(*best);
    };

    const auto fit_draft_slots = [&] {
        const int slot_cap = pool.max_spec_verify_rows > 0 ? pool.max_slots : 1;
        maximize(&PoolConfig::neural_slots, std::min(max_neural_slots, slot_cap));
        maximize(&PoolConfig::suffix_slots, std::min(max_suffix_slots, slot_cap));
    };
    const auto fit_verify_rows = [&](int cap) {
        const int draft_slots = limits.use_multi_slot_spec ? pool.max_slots : 1;
        if (draft_slots > 1 && (max_neural_slots > 0 || max_suffix_slots > 0)) {
            maximize(&PoolConfig::max_spec_verify_rows, cap);
        }
    };

    if (limits.auto_expand_slots) {
        maximize(&PoolConfig::checkpoint_slots, std::min(checkpoint_cap, 1));
        maximize(&PoolConfig::max_slots, active_cap);
    } else {
        maximize(&PoolConfig::max_slots, active_cap);
        maximize(&PoolConfig::checkpoint_slots, std::min(checkpoint_cap, 1));
    }
    const int initial_verify_cap = limits.auto_expand_slots
                                       ? std::min(max_verify_rows, k_initial_auto_expand_verify_rows)
                                       : max_verify_rows;
    fit_verify_rows(initial_verify_cap);
    fit_draft_slots();
    if (prepare_only) return pool;
    if (limits.auto_expand_slots) {
        const int target_slots = std::min(max_slots, limits.recommended_max_slots);
        const int draft_paired_slots = (pool.max_spec_verify_rows > 0 && max_neural_slots > 0)
                                           ? std::min(target_slots, max_neural_slots)
                                           : 0;
        if (draft_paired_slots > pool.max_slots) {
            const auto build_paired = [&](int count) {
                PoolConfig next = pool;
                next.max_slots = count;
                next.neural_slots = std::max(next.neural_slots, count);
                if (max_suffix_slots > 0) {
                    next.suffix_slots =
                        std::max(next.suffix_slots, std::min(max_suffix_slots, count));
                }
                return next;
            };
            const Interval span{pool.max_slots + 1, draft_paired_slots, true};
            const auto best = largest_fitting({&span, 1}, [&](int count) {
                return accepts(build_paired(count));
            });
            if (best) pool = build_paired(*best);
        }
        maximize(&PoolConfig::max_slots, target_slots);
        fit_draft_slots();
        fit_verify_rows(max_verify_rows);
        fit_draft_slots();
    }
    maximize(&PoolConfig::checkpoint_slots, checkpoint_cap);
    return pool;
}

struct PolicyVariant {
    const draft::Placement* drafter = nullptr;
    VisionMode vision = VisionMode::off;
    PleIoPreference ple_io = PleIoPreference::auto_pick;
    bool is_embed_host = false;
    bool dense_repack = false;
    std::size_t profile_order = 0;
    std::size_t working_set_order = 0;
    std::size_t tier_order = 0;
    std::size_t upgrade_order = 0;
    uint64_t policy_index = 0;
};

struct PlannerState {
    std::span<const DeviceSnapshot> devices;
    const HostSnapshot& host;
    const ModelFootprint& footprint;
    const PlanRequest& request;
    const Snapshot observed;
    Frontier frontier;
    MemoryPlan best;
    std::array<int, kv::k_format_count> max_ctx_by_fmt{};
    std::array<int, kv::k_format_count> gpu_floor_max_ctx_by_fmt{};
    Fit refusal{};
    bool minimum_only = false;
    bool moe_host_budget_exceeded = false;
    std::size_t host_pin_deficit_bytes = 0;

    PlannerState(std::span<const DeviceSnapshot> devs, const HostSnapshot& host_snap,
                 const ModelFootprint& fp, const PlanRequest& req)
        : devices(devs),
          host(host_snap),
          footprint(fp),
          request(req),
          observed(observe_snapshot(devs, host_snap, req)),
          frontier(observed, req.pressures) {
        minimum_only = std::ranges::any_of(req.pressures, [](const Pressure& failure) {
            return !failure.shortfall_bytes;
        });
    }

    std::size_t align_pin_bytes(std::size_t bytes) const {
        return checked::round_up(bytes, host.page_bytes);
    }

    std::size_t effective_aux_pin_bytes() const {
        const std::size_t raw = align_pin_bytes(footprint.aux_pinned_ram_bytes);
        const std::size_t pin_free = find_account(observed, k_pin).free_bytes;
        return raw <= pin_free ? raw : 0;
    }

    struct AdjustedExperts {
        ExpertPlacement placement{};
        std::size_t promoted_layers = 0;
        bool ok = false;
    };

    AdjustedExperts fit_spilled_experts_with_pin_reserve(const ExpertPlacement& base_placement,
                                                         bool use_peers,
                                                         std::size_t promoted_layers,
                                                         std::size_t reserved_pin_bytes) const {
        if (base_placement.uses_tier) {
            ExpertPlacement adj = place_experts(
                observed, devices, host, footprint, request, base_placement.mode,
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
            ExpertPlacement cand = place_experts(
                observed, devices, host, footprint, request, base_placement.mode,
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
        return {std::move(best_layout), *best_promoted, true};
    }

    std::size_t non_expert_pin_bytes(const PolicyVariant& policy,
                                     bool uses_kv_resident = false) const {
        const std::size_t ple_pin_bytes =
            policy.ple_io == PleIoPreference::ram ? align_pin_bytes(footprint.aux_mmap_bytes) : 0;
        const std::size_t fixed_kv_pin_bytes =
            (!uses_kv_resident && footprint.supports_tier_parking &&
             request.kv_host_mode == tier::HostMode::fixed_bytes)
                ? align_pin_bytes(request.kv_host_budget_bytes)
                : 0;
        return sum_bytes({effective_aux_pin_bytes(),
                          policy.is_embed_host ? footprint.embed_host_bytes(host.page_bytes) : 0,
                          policy.drafter ? align_pin_bytes(policy.drafter->pinned_host_bytes) : 0,
                          ple_pin_bytes, fixed_kv_pin_bytes});
    }

    bool evaluate_candidate(const PolicyVariant& policy, const ExpertPlacement& placement,
                            const Inventory& inventory, kv::Format format, std::size_t format_rank,
                            int ctx_tokens, int prefix_slots, bool record_refusal,
                            bool publish_winner, bool prepare_only,
                            const PoolConfig* fixed_pool = nullptr,
                            PoolConfig* chosen_pool_out = nullptr, int resident_pages = 0) {
        const DeviceSnapshot& primary_device = devices.front();
        const Resource primary_resource = observed.limits.front().resource;
        const draft::Placement* draft = policy.drafter;

        MemoryPlan plan;
        plan.fitted_ctx_tokens = ctx_tokens;
        plan.kv_layout = footprint.kv_by_format[static_cast<std::size_t>(format)];
        const bool is_growing = request.kv_grow && footprint.supports_kv_grow() &&
                                primary_device.vmm_granularity_bytes > 0;
        plan.kv_layout.granularity_bytes =
            footprint.uses_vmm(is_growing) ? primary_device.vmm_granularity_bytes : 0;
        const auto to_pages = [&](int tokens) {
            return checked::narrow<int>(checked::ceil_div(tokens, plan.kv_layout.page_tokens));
        };
        plan.kv_reserved_pages = to_pages(ctx_tokens);
        const bool use_min_prefill =
            placement.mode == SpillMode::hybrid && !placement.cache_layers.empty() &&
            footprint.min_prefill_chunk_tokens > 0;
        int effective_max_prefill_chunk =
            footprint.max_prefill_chunk_tokens > 0
                ? std::min(std::max(1, request.preferred_prefill_tokens),
                           footprint.max_prefill_chunk_tokens)
                : std::max(1, request.preferred_prefill_tokens);
        if (use_min_prefill) {
            effective_max_prefill_chunk =
                std::min(effective_max_prefill_chunk, footprint.min_prefill_chunk_tokens);
        }
        const int prefill_chunk = std::min(ctx_tokens, effective_max_prefill_chunk);
        const int floor_tokens = std::max(prefill_chunk, request.kv_pool_floor_tokens);
        plan.kv_floor_pages =
            is_growing ? to_pages(std::min(ctx_tokens, floor_tokens)) : plan.kv_reserved_pages;
        plan.kv_initial_mapped_pages =
            is_growing
                ? to_pages(std::min(ctx_tokens, std::max(floor_tokens, k_kv_grow_steady_tokens)))
                : plan.kv_reserved_pages;
        const bool uses_kv_resident = resident_pages > 0;
        plan.resident_pages = resident_pages;
        std::size_t initial_kv_base_bytes = 0;
        std::size_t kv_vram_grow_bytes = 0;
        std::size_t init_host_kv_bytes = 0;
        std::size_t grow_host_kv_bytes = 0;
        if (uses_kv_resident) {
            const std::size_t vram_kv_pool_bytes =
                kv_planes_extent_bytes(plan.kv_layout, resident_pages,
                                       plan.kv_layout.granularity_bytes);
            const std::size_t init_index_bytes = index_plane_extent_bytes(
                plan.kv_layout, plan.kv_initial_mapped_pages, plan.kv_layout.granularity_bytes);
            const std::size_t res_index_bytes = index_plane_extent_bytes(
                plan.kv_layout, plan.kv_reserved_pages, plan.kv_layout.granularity_bytes);
            initial_kv_base_bytes = add(vram_kv_pool_bytes, init_index_bytes);
            kv_vram_grow_bytes = res_index_bytes - init_index_bytes;
            const std::size_t slab_pin = kv_resident_slab_pin_bytes(plan.kv_layout, host.page_bytes);
            const int total_slabs = std::max(
                1, checked::narrow<int>(checked::ceil_div(std::max(1, plan.kv_reserved_pages),
                                                          k_kv_resident_slab_pages)));
            const int init_slabs = std::min(
                total_slabs,
                std::max(1, checked::narrow<int>(
                                checked::ceil_div(std::max(1, plan.kv_initial_mapped_pages),
                                                  k_kv_resident_slab_pages))));
            init_host_kv_bytes = mul(init_slabs, slab_pin);
            grow_host_kv_bytes = mul(total_slabs - init_slabs, slab_pin);
        } else {
            initial_kv_base_bytes = kv_extent_bytes(plan.kv_layout, plan.kv_initial_mapped_pages);
            const std::size_t full_reserved =
                kv_extent_bytes(plan.kv_layout, plan.kv_reserved_pages);
            kv_vram_grow_bytes = full_reserved - initial_kv_base_bytes;
        }
        const std::size_t reserved_kv_base_bytes = add(initial_kv_base_bytes, kv_vram_grow_bytes);

        plan.resolved_kv_format = format;
        plan.is_embed_host = policy.is_embed_host;
        plan.vision_mode = policy.vision;
        plan.dense_fp8_repack = policy.dense_repack;
        plan.dense_fp8_repack_bytes = policy.dense_repack ? footprint.dense_fp8_repack_delta_bytes : 0;
        plan.resolved_ple_io = policy.ple_io;
        plan.ple_host_ram_bytes =
            policy.ple_io == PleIoPreference::ram
                ? footprint.aux_mmap_bytes
                : (policy.ple_io == PleIoPreference::direct
                       ? vram::resolve_host_table_cache_bytes(footprint.aux_mmap_bytes,
                                                              request.ple_cache_bytes, host.mem)
                             .bytes
                       : 0);
        plan.lm_head_q6 = request.lm_head_q6 && footprint.lm_head_q6_bytes > 0;
        plan.resolved_spill_mode = placement.mode;
        plan.spill_mode_explicit = (request.spill_mode == SpillMode::hybrid);
        plan.has_spilled_experts = !placement.cache_layers.empty();
        plan.expert_backing = placement.backing;
        plan.expert_ram_bytes = inventory.host_bytes;
        plan.runtime_pin_overhead_bytes = inventory.pinned_stage_bytes;
        plan.expert_mmap_bytes = inventory.mapped_bytes;
        plan.expert_disjoint_host_bytes = inventory.disjoint_bytes;
        plan.kv_elastic_reclaimable_bytes = uses_kv_resident ? 0 : inventory.reserve_bytes;
        plan.mem_bw_gbps = primary_device.facts.mem_bw_gbps;
        if (draft) plan.drafter_placement = *draft;

        const std::size_t draft_storage_bytes =
            draft ? draft->device_bytes : footprint.drafter.storage.minimum_bytes;
        const std::size_t neural_ring_bytes =
            draft ? draft->neural_slot_bytes : footprint.drafter.neural_slot_bytes;
        const std::size_t draft_weights_bytes = request.has_drafter ? draft_storage_bytes : 0;
        const std::size_t target_weights_bytes = sum_bytes(
            {footprint.static_dense_bytes, policy.is_embed_host ? 0 : footprint.embed_bytes,
             plan.lm_head_q6 ? footprint.lm_head_q6_bytes : footprint.lm_head_bytes,
             policy.vision == VisionMode::resident ? footprint.vision_bytes : 0,
             footprint.pruned_unembed_bytes, plan.dense_fp8_repack_bytes});
        const std::size_t total_weights_bytes = add(target_weights_bytes, draft_weights_bytes);

        const std::size_t pinned_aux_bytes = sum_bytes(
            {effective_aux_pin_bytes(),
             policy.is_embed_host ? footprint.embed_host_bytes(host.page_bytes) : 0,
             draft ? align_pin_bytes(draft->pinned_host_bytes) : 0, inventory.host_bytes,
             inventory.pinned_stage_bytes});
        const std::size_t ple_host_aligned_bytes = align_pin_bytes(plan.ple_host_ram_bytes);
        const bool is_ple_pinned = policy.ple_io == PleIoPreference::ram;
        const std::size_t load_pin_bytes = add(pinned_aux_bytes, is_ple_pinned ? ple_host_aligned_bytes : 0);
        const std::size_t load_ram_bytes = add(pinned_aux_bytes, ple_host_aligned_bytes);

        const bool fmt_has_checkpoints = footprint.format_has_slot_checkpoints(format);
        const std::size_t fmt_slot_state_bytes = footprint.format_bytes_per_slot_state(format);
        const std::size_t fmt_checkpoint_bytes = footprint.format_bytes_per_checkpoint(format);
        const std::size_t fmt_verify_row_bytes = footprint.format_bytes_per_verify_row(format);

        if (uses_kv_resident) {
            plan.host_kv_budget_bytes = 0;
            plan.host_kv_disable_reason = "kv_resident_active";
        } else if (!footprint.supports_tier_parking) {
            plan.host_kv_disable_reason = "unsupported_model";
        } else if (request.kv_host_mode == tier::HostMode::disabled) {
            plan.host_kv_disable_reason = "user_disabled";
        } else if (request.kv_host_mode == tier::HostMode::fixed_bytes) {
            plan.host_kv_budget_bytes = align_pin_bytes(request.kv_host_budget_bytes);
        } else if (request.kv_host_mode == tier::HostMode::auto_size) {
            if (primary_device.is_unified_memory) {
                plan.host_kv_disable_reason = "unified_memory";
            } else {
                const auto& pin_acc = find_account(observed, k_pin);
                const auto& ram_acc = find_account(observed, k_ram);
                const auto& commit_acc = find_account(observed, k_commit);
                const std::size_t raw_avail_pin_bytes =
                    std::min({vram::sat_sub(pin_acc.free_bytes, load_pin_bytes),
                              vram::sat_sub(ram_acc.free_bytes, load_ram_bytes),
                              vram::sat_sub(commit_acc.free_bytes, load_ram_bytes)});
                const std::size_t avail_pin_bytes =
                    vram::avail_pin_for_host_kv(raw_avail_pin_bytes);
                plan.host_kv_budget_bytes = vram::auto_host_kv_budget_bytes(
                    host.mem.total_bytes, add(host.pinned_bytes, load_pin_bytes), avail_pin_bytes,
                    add(reserved_kv_base_bytes, fmt_checkpoint_bytes), host.page_bytes);
                if (!plan.host_kv_budget_bytes) {
                    plan.host_kv_disable_reason = "insufficient_free_ram";
                }
            }
        }

        Choice choice;
        choice.id.path = PathId{
            .policy_index = policy.policy_index,
            .format_rank = static_cast<uint32_t>(format_rank),
            .has_drafter = request.has_drafter,
            .uses_kv_resident = uses_kv_resident,
            .static_prefix_slots = placement.is_elastic ? 0 : prefix_slots,
        };
        choice.id.extension = checked::narrow<uint64_t>(prefix_slots);
        const bool has_pinned_host_table =
            footprint.aux_mmap_bytes > 0 && policy.ple_io == PleIoPreference::ram;
        const bool downgraded_host_table_mmap =
            footprint.aux_mmap_bytes > 0 && request.ple_io == PleIoPreference::auto_pick &&
            policy.ple_io == PleIoPreference::mmap;
        constexpr std::size_t k_direct_elastic_gpu_prefer_pct = 85;
        std::size_t total_moe_experts = 0;
        for (const LayerExpertFootprint& layer : footprint.moe_layers) {
            total_moe_experts = add(total_moe_experts, static_cast<std::size_t>(layer.experts));
        }
        std::size_t effective_tier_order = policy.tier_order;
        if (request.spill_mode == SpillMode::auto_pick && placement.mode == SpillMode::gpu &&
            placement.is_elastic && !placement.uses_tier &&
            placement.backing == ExpertBacking::pinned_ram && total_moe_experts > 0 &&
            inventory.capacity.resident_experts * 100u >=
                total_moe_experts * k_direct_elastic_gpu_prefer_pct) {
            effective_tier_order = 1u;
        }
        choice.preference = {ctx_tokens,
                             add(mul(format_rank, kv::k_format_count), policy.profile_order),
                             policy.working_set_order, effective_tier_order, policy.upgrade_order,
                             {}, uses_kv_resident, has_pinned_host_table,
                             downgraded_host_table_mmap};

        auto& prepare_costs = choice.prepare;
        charge_resource(prepare_costs, Phase::load, primary_resource, target_weights_bytes);
        charge_host(prepare_costs, Phase::load, pinned_aux_bytes, true);
        charge_host(prepare_costs, Phase::load, ple_host_aligned_bytes, is_ple_pinned);
        charge_resource(prepare_costs, Phase::load, k_file,
                        add(inventory.mapped_bytes, footprint.aux_mmap_bytes));
        for (std::size_t idx = 0; idx < devices.size(); ++idx) {
            const std::size_t expert_load_bytes =
                (idx == 0 && uses_kv_resident)
                    ? add(inventory.resident_bytes[idx], inventory.reserve_bytes)
                    : inventory.resident_bytes[idx];
            charge_resource(prepare_costs, Phase::load, observed.limits[idx].resource,
                            expert_load_bytes);
        }
        if (footprint.lora_stage_bytes > 0) {
            charge_resource(prepare_costs, Phase::load, primary_resource, footprint.lora_stage_bytes);
            charge_resource(prepare_costs, Phase::load, primary_resource, 0,
                            footprint.lora_stage_bytes);
        }
        if (draft_weights_bytes > 0) {
            charge_resource(prepare_costs, Phase::load, primary_resource, draft_weights_bytes);
        }
        if (draft && draft->load_peak_bytes > draft->device_bytes) {
            const std::size_t load_temp_bytes = draft->load_peak_bytes - draft->device_bytes;
            charge_resource(prepare_costs, Phase::load, primary_resource, load_temp_bytes);
            charge_resource(prepare_costs, Phase::load, primary_resource, 0, load_temp_bytes);
        }

        const std::size_t load_cost_count = prepare_costs.size();
        const int active_target = request.is_max_batch_explicit ? request.max_batch_slots : 2;
        const auto& primary_acc = observed.limits.front().account;
        const std::size_t primary_vram_headroom_bytes =
            vram::sat_sub(primary_acc.free_bytes, primary_acc.floor_bytes);
        const std::size_t park_bounce_bytes =
            (footprint.num_layers > 0 && footprint.supports_tier_parking &&
             request.charge_park_bounce && !uses_kv_resident &&
             request.kv_host_mode != tier::HostMode::disabled)
                ? vram::choose_vram_park_bounce_bytes(
                      add(reserved_kv_base_bytes, fmt_checkpoint_bytes),
                      primary_vram_headroom_bytes)
                : std::size_t{0};
        const std::size_t prepare_blas_bytes =
            (footprint.num_layers > 0 && request.charge_blas_workspace)
                ? k_prepare_blas_workspace_bytes
                : std::size_t{0};
        const std::size_t fixed_prepare_bytes = add(park_bounce_bytes, prepare_blas_bytes);

        const auto score_pool = [&](const PoolConfig& pool_candidate, bool should_publish) {
            if (uses_kv_resident &&
                resident_pages <
                    kv_resident_min_pages(footprint.kv_resident, pool_candidate.max_slots)) {
                return false;
            }
            const int protected_slots = std::min(active_target, pool_candidate.max_slots);
            const bool auto_expand =
                request.pool_limits && request.pool_limits->auto_expand_slots;
            const int protected_verify_rows =
                auto_expand
                    ? std::min(pool_candidate.max_spec_verify_rows,
                               k_initial_auto_expand_verify_rows)
                    : pool_candidate.max_spec_verify_rows;
            const int has_checkpoint = std::min(1, pool_candidate.checkpoint_slots);
            choice.preference.protected_work =
                auto_expand
                    ? std::array<int, 7>{pool_candidate.prefill_chunk_tokens,
                                         has_checkpoint,
                                         protected_slots,
                                         protected_verify_rows,
                                         std::min(protected_slots, pool_candidate.neural_slots),
                                         std::min(protected_slots, pool_candidate.suffix_slots),
                                         pool_candidate.initial_kv_pages}
                    : std::array<int, 7>{pool_candidate.prefill_chunk_tokens,
                                         protected_slots,
                                         has_checkpoint,
                                         protected_verify_rows,
                                         std::min(protected_slots, pool_candidate.neural_slots),
                                         std::min(protected_slots, pool_candidate.suffix_slots),
                                         pool_candidate.initial_kv_pages};
            choice.id.preparation = PreparationId{
                .ctx_tokens = ctx_tokens,
                .max_slots = pool_candidate.max_slots,
                .checkpoint_slots = pool_candidate.checkpoint_slots,
                .max_spec_verify_rows = pool_candidate.max_spec_verify_rows,
                .neural_slots = pool_candidate.neural_slots,
                .suffix_slots = pool_candidate.suffix_slots,
            };
            choice.capacity = inventory.capacity;
            choice.capacity.active_slots = pool_candidate.max_slots;
            choice.capacity.checkpoint_slots = pool_candidate.checkpoint_slots;
            choice.base = choice.capacity;

            prepare_costs.resize(load_cost_count);
            const int active_chunk = pool_candidate.prefill_chunk_tokens > 0
                                         ? pool_candidate.prefill_chunk_tokens
                                         : prefill_chunk;
            const std::size_t prefill_working_bytes =
                (use_min_prefill && active_chunk <= footprint.min_prefill_chunk_tokens)
                    ? footprint.prefill.minimum_bytes
                    : footprint.prefill.preferred_bytes;
            const std::size_t base_scratch_bytes =
                footprint.aliases_prefill_decode_scratch
                    ? std::max(prefill_working_bytes, footprint.decode_scratch_bytes)
                    : add(prefill_working_bytes, footprint.decode_scratch_bytes);
            const int solo_verify_rows = request.has_drafter ? std::max(1, request.max_decode_m) : 1;
            const int verify_rows =
                std::max({pool_candidate.max_spec_verify_rows, pool_candidate.max_slots,
                          solo_verify_rows, footprint.min_verify_rows});
            const bool dual_dispatch_graphs =
                placement.is_elastic && placement.mode == SpillMode::gpu && !placement.uses_tier &&
                !placement.cache_layers.empty() && total_moe_experts > 0 &&
                inventory.capacity.resident_experts == total_moe_experts;
            const std::size_t graph_prepare_bytes = prepare_graph_bytes(
                footprint.num_layers, request.use_cuda_graphs, request.has_drafter, pool_candidate,
                footprint.expected_warm_graph_count, dual_dispatch_graphs);
            const std::size_t kv_res_meta_bytes =
                uses_kv_resident
                    ? kv_resident_metadata_vram_bytes(
                          plan.kv_layout, footprint.kv_resident, plan.kv_reserved_pages,
                          resident_pages,
                          kv_resident_max_step_rows(verify_rows, request.max_decode_m,
                                                    pool_candidate.max_slots),
                          pool_candidate.prefill_chunk_tokens > 0
                              ? pool_candidate.prefill_chunk_tokens
                              : prefill_chunk)
                    : std::size_t{0};
            const std::size_t initial_kv_bytes = add(initial_kv_base_bytes, kv_res_meta_bytes);
            const std::size_t reserved_kv_bytes = add(initial_kv_bytes, kv_vram_grow_bytes);
            const std::size_t working_bytes = sum_bytes(
                {base_scratch_bytes, fixed_prepare_bytes, graph_prepare_bytes,
                 inventory.stage_bytes,
                 mul(pool_candidate.max_slots, fmt_slot_state_bytes),
                 mul(pool_candidate.checkpoint_slots, fmt_checkpoint_bytes),
                 mul(verify_rows, fmt_verify_row_bytes),
                 mul(std::max(0, pool_candidate.neural_slots - 1), neural_ring_bytes)});
            charge_resource(prepare_costs, Phase::prepare, primary_resource, working_bytes);
            charge_resource(prepare_costs, Phase::prepare, primary_resource, initial_kv_bytes);
            if (uses_kv_resident) {
                charge_host(prepare_costs, Phase::prepare, init_host_kv_bytes, true);
            }

            const std::size_t host_kv_grow_bytes =
                uses_kv_resident ? grow_host_kv_bytes : plan.host_kv_budget_bytes;
            auto& continuation = choice.protected_path;
            continuation.clear();
            charge_resource(continuation, Phase::grow, primary_resource, kv_vram_grow_bytes);
            charge_host(continuation, Phase::grow, host_kv_grow_bytes, true);
            if (policy.vision == VisionMode::dynamic) {
                const std::size_t vision_peak_bytes =
                    footprint.vision_dynamic_peak_bytes ? footprint.vision_dynamic_peak_bytes
                                                        : footprint.vision_bytes;
                charge_resource(continuation, Phase::prefill, primary_resource, vision_peak_bytes);
                charge_resource(continuation, Phase::release, primary_resource, 0,
                                vision_peak_bytes);
            }
            charge_resource(continuation, Phase::shrink, primary_resource, 0, kv_vram_grow_bytes);
            release_host(continuation, Phase::shrink, host_kv_grow_bytes, true);

            choice.fill.clear();
            choice.filled_path.clear();
            if (!uses_kv_resident && inventory.reserve_bytes > 0) {
                choice.base.is_fully_resident = false;
                for (std::size_t idx = 0; idx < placement.cache_layers.size(); ++idx) {
                    const int floor_slots = placement.cache_layers[idx].floor_slots;
                    const int live_slots =
                        inventory.layers[placement.cache_indices[idx]].primary_vram_slots;
                    choice.base.resident_experts -= static_cast<std::size_t>(live_slots - floor_slots);
                    choice.base.min_cached_slots = std::min(floor_slots, choice.base.min_cached_slots);
                }
                charge_resource(choice.fill, Phase::fill, primary_resource, inventory.reserve_bytes);
                charge_resource(choice.filled_path, Phase::grow, primary_resource, 0,
                                inventory.reserve_bytes);
                choice.filled_path.insert(choice.filled_path.end(), continuation.begin(),
                                          continuation.end());
                charge_resource(choice.filled_path, Phase::shrink, primary_resource,
                                inventory.reserve_bytes);
            }

            const Fit fit = frontier.consider(choice, should_publish);
            if (!fit) {
                if (record_refusal || refusal.shortfall_bytes == 0) refusal = fit;
                return false;
            }
            if (!should_publish || !frontier.winner() || frontier.winner()->id != choice.id) {
                return true;
            }

            plan.is_feasible = true;
            plan.pool = pool_candidate;
            plan.has_spilled_experts = !inventory.capacity.is_fully_resident;
            plan.expert_layers = inventory.layers;
            plan.selected = choice;
            plan.observed = observed;
            plan.recommended_max_slots =
                request.pool_limits
                    ? pool_candidate.max_slots
                    : recommended_batch_slots(footprint, inventory.layers, request.max_batch_slots);
            plan.cards.clear();
            for (std::size_t idx = 0; idx < devices.size(); ++idx) {
                CardAllocation& card = plan.cards.emplace_back();
                card.device_id = devices[idx].device_id;
                const auto& projected = fit.projection.limits[idx].account;
                card.vram_floor_bytes = projected.floor_bytes;
                card.estimated_free_vram_bytes = projected.free_bytes - projected.charged_bytes;
                if (devices[idx].is_unified_memory) {
                    for (const Resource shared_scope : {k_ram, k_commit}) {
                        const auto& shared_acc = find_account(fit.projection, shared_scope);
                        card.estimated_free_vram_bytes =
                            std::min(card.estimated_free_vram_bytes,
                                     shared_acc.free_bytes - shared_acc.charged_bytes);
                    }
                }
                card.expert_vram_bytes =
                    add(inventory.resident_bytes[idx], idx == 0 ? inventory.reserve_bytes : 0);
                card.expert_slots_total = inventory.device_slots[idx];
                if (idx > 0) continue;
                card.static_weights_bytes = total_weights_bytes;
                card.kv_initial_mapped_bytes = initial_kv_bytes;
                card.kv_reserved_bytes = reserved_kv_bytes;
                card.scratch_and_graph_bytes = working_bytes;
            }
            best = std::move(plan);
            return true;
        };

        PoolConfig pool{.max_slots = request.is_max_batch_explicit ? request.max_batch_slots : 1,
                        .reserved_kv_pages = plan.kv_reserved_pages,
                        .initial_kv_pages = plan.kv_initial_mapped_pages,
                        .checkpoint_slots = fmt_has_checkpoints ? 1 : 0,
                        .ctx_tokens = ctx_tokens,
                        .prefill_chunk_tokens = prefill_chunk};
        if (fixed_pool) {
            pool = *fixed_pool;
        } else if (request.pool_limits) {
            PoolLimits eff_limits = *request.pool_limits;
            if (!fmt_has_checkpoints) {
                eff_limits.checkpoint_slots = 0;
                eff_limits.target_checkpoint_slots = 0;
            }
            const bool suppress_auto_expand =
                eff_limits.auto_expand_slots && !inventory.capacity.is_fully_resident;
            pool = fit_pool_config(
                eff_limits, plan, prefill_chunk,
                [&](const PoolConfig& candidate) {
                    if (minimum_only &&
                        (candidate.max_slots > 1 || candidate.checkpoint_slots > 0 ||
                         candidate.max_spec_verify_rows > 0 || candidate.neural_slots > 1 ||
                         candidate.suffix_slots > 1)) {
                        return false;
                    }
                    return score_pool(candidate, false);
                },
                prepare_only || suppress_auto_expand);
            if (!pool.max_slots) return false;
        }
        const bool accepted = score_pool(pool, publish_winner);
        if (accepted && chosen_pool_out) *chosen_pool_out = pool;
        return accepted;
    }

    void search_formats(const PolicyVariant& variant, const ExpertPlacement& placement,
                        const CacheSchedule& schedule, const std::vector<kv::Format>& formats,
                        const CtxLimit& target, bool use_peers, std::size_t promoted_layers) {
        const DeviceSnapshot& primary = devices.front();
        const std::size_t pin_free_bytes = find_account(observed, k_pin).free_bytes;
        const int extra_slots = checked::narrow<int>(schedule.extra_slots());
        const auto build_inventory = [&](const ExpertPlacement& p, const CacheSchedule& sch,
                                         int prefix_slots) {
            return measure_inventory(p, footprint,
                                     sch.prefix(static_cast<std::size_t>(prefix_slots)),
                                     host.page_bytes);
        };
        const Inventory floor_inventory = build_inventory(placement, schedule, 0);
        const bool is_coupled_hybrid = placement.mode == SpillMode::hybrid &&
                                       !placement.is_elastic &&
                                       footprint.measure_hybrid_stage_bytes != nullptr;

        for (std::size_t format_rank = 0; format_rank < formats.size(); ++format_rank) {
            const kv::Format format = formats[format_rank];
            int& format_max_ctx = max_ctx_by_fmt[static_cast<std::size_t>(format)];
            const bool is_permitted = format_rank == 0 || !request.is_kv_format_explicit;
            const std::size_t profile_order =
                add(mul(format_rank, kv::k_format_count), variant.profile_order);
            const auto check_competitive = [&](int cap_tokens) {
                const Preference& winner_pref = best.selected.preference;
                return is_permitted && (!best.is_feasible || best.fitted_ctx_tokens < cap_tokens ||
                                        profile_order <= winner_pref.profile_order);
            };
            int format_target_tokens = target.tokens;
            if (request.ctx.is_uncapped_auto() && footprint.max_position_embeddings <= 0) {
                const KvFormatFootprint& kv_fmt =
                    footprint.kv_by_format[static_cast<std::size_t>(format)];
                if (kv_fmt.page_tokens > 0 && kv_fmt.bytes_per_page() > 0) {
                    const int max_pages = std::numeric_limits<int>::max() / kv_fmt.page_tokens;
                    const int fit_pages =
                        kv_fmt.fitting_pages(devices.front().total_vram_bytes, max_pages);
                    format_target_tokens =
                        std::max(k_min_ctx_tokens,
                                 std::min(target.tokens, fit_pages * kv_fmt.page_tokens));
                }
            }

            if (request.kv_resident_mode != KvResidentMode::fixed) {
                const bool is_vram_competitive = check_competitive(format_target_tokens);
                int min_ctx = std::max(k_min_ctx_tokens, request.kv_pool_floor_tokens);
                if (!is_vram_competitive) min_ctx = std::max(min_ctx, format_max_ctx + 1);
                if (target.mode == CtxMode::fixed && !request.pressures.empty()) {
                    min_ctx = format_target_tokens;
                }
                if ((is_vram_competitive || format_max_ctx != format_target_tokens) &&
                    min_ctx <= format_target_tokens) {
                    const int max_ctx = minimum_only && target.mode == CtxMode::auto_fit
                                            ? min_ctx
                                            : format_target_tokens;
                    const auto fits_context = [&](int ctx_tokens) {
                        if (evaluate_candidate(variant, placement, floor_inventory, format,
                                               format_rank, ctx_tokens, 0, false, false, true)) {
                            return true;
                        }
                        if (!is_coupled_hybrid) return false;
                        for (int prefix = 1; prefix <= extra_slots; ++prefix) {
                            if (evaluate_candidate(variant, placement,
                                                   build_inventory(placement, schedule, prefix),
                                                   format, format_rank, ctx_tokens, prefix, false,
                                                   false, true)) {
                                return true;
                            }
                        }
                        return false;
                    };
                    const Interval ctx_range{min_ctx, max_ctx, true};
                    const auto fitted_ctx = largest_fitting({&ctx_range, 1}, fits_context);
                    if (fitted_ctx) {
                        format_max_ctx = std::max(format_max_ctx, *fitted_ctx);
                        if (placement.mode == SpillMode::gpu) {
                            auto& gpu_max =
                                gpu_floor_max_ctx_by_fmt[static_cast<std::size_t>(format)];
                            gpu_max = std::max(gpu_max, *fitted_ctx);
                        }
                        const Preference& winner_pref = best.selected.preference;
                        const bool cand_has_pinned_table =
                            footprint.aux_mmap_bytes > 0 && variant.ple_io == PleIoPreference::ram;
                        const bool skip_full =
                            !is_vram_competitive ||
                            (target.mode == CtxMode::fixed && *fitted_ctx != target.tokens) ||
                            (best.is_feasible &&
                             (*fitted_ctx < best.fitted_ctx_tokens ||
                              (*fitted_ctx == best.fitted_ctx_tokens &&
                               (profile_order > winner_pref.profile_order ||
                                (profile_order == winner_pref.profile_order &&
                                 !request.pool_limits &&
                                 best.selected.capacity.is_fully_resident &&
                                 !best.selected.preference.uses_kv_resident &&
                                 (winner_pref.has_pinned_host_table || !cand_has_pinned_table) &&
                                 ((winner_pref.tier_order == 0 &&
                                   variant.tier_order > winner_pref.tier_order) ||
                                  (variant.tier_order == winner_pref.tier_order &&
                                   (variant.working_set_order > winner_pref.working_set_order ||
                                    (variant.working_set_order == winner_pref.working_set_order &&
                                     variant.upgrade_order > winner_pref.upgrade_order)))))))));
                        if (!skip_full) {
                            if (extra_slots == 0) {
                                evaluate_candidate(variant, placement, floor_inventory, format,
                                                   format_rank, *fitted_ctx, 0, true, true, false);
                            } else if (is_coupled_hybrid) {
                                const Interval prefix_range{0, extra_slots, false};
                                const auto winning_prefix =
                                    largest_fitting({&prefix_range, 1}, [&](int prefix) {
                                        return evaluate_candidate(
                                            variant, placement,
                                            build_inventory(placement, schedule, prefix), format,
                                            format_rank, *fitted_ctx, prefix, true, false, true);
                                    });
                                if (winning_prefix) {
                                    evaluate_candidate(
                                        variant, placement,
                                        build_inventory(placement, schedule, *winning_prefix),
                                        format, format_rank, *fitted_ctx, *winning_prefix, true,
                                        true, false);
                                }
                            } else {
                                PoolConfig protected_pool{};
                                if (evaluate_candidate(variant, placement, floor_inventory, format,
                                                       format_rank, *fitted_ctx, 0, true, false,
                                                       true, nullptr, &protected_pool)) {
                                    const Interval prefix_range{1, extra_slots, true};
                                    const auto winning_prefix =
                                        largest_fitting({&prefix_range, 1}, [&](int prefix) {
                                            return evaluate_candidate(
                                                variant, placement,
                                                build_inventory(placement, schedule, prefix),
                                                format, format_rank, *fitted_ctx, prefix, false,
                                                false, true, &protected_pool);
                                        });
                                    const int chosen_prefix = winning_prefix.value_or(0);
                                    evaluate_candidate(
                                        variant, placement,
                                        build_inventory(placement, schedule, chosen_prefix), format,
                                        format_rank, *fitted_ctx, chosen_prefix, true, true, false);
                                }
                            }
                        }
                    }
                }
            }

            const KvFormatFootprint& fmt_layout =
                footprint.kv_by_format[static_cast<std::size_t>(format)];
            const bool can_kv_res =
                request.kv_resident_mode != KvResidentMode::off &&
                footprint.kv_resident.supported && !primary.is_unified_memory &&
                primary.facts.can_map_host_memory && !kv::is_sealed(format) &&
                is_kv_supported(fmt_layout);
            if (!can_kv_res) continue;

            const bool is_competitive = check_competitive(target.tokens);
            if (!is_competitive && format_max_ctx == target.tokens) continue;

            const int min_slots = request.is_max_batch_explicit ? request.max_batch_slots : 1;
            const int min_res_pages =
                kv_resident_min_pages(footprint.kv_resident, min_slots);
            const int probe_res_pages =
                (request.kv_resident_mode == KvResidentMode::fixed)
                    ? checked::narrow<int>(
                          checked::ceil_div(request.kv_resident_tokens, fmt_layout.page_tokens))
                    : min_res_pages;
            if (probe_res_pages < min_res_pages) continue;

            std::optional<ExpertPlacement> adjusted_res_placement;
            std::optional<CacheSchedule> adjusted_res_schedule;
            const ExpertPlacement* res_placement_ptr = &placement;
            const CacheSchedule* res_schedule_ptr = &schedule;
            if (placement.backing == ExpertBacking::pinned_ram) {
                const int target_pages = checked::narrow<int>(
                    checked::ceil_div(target.tokens, fmt_layout.page_tokens));
                const std::size_t kv_res_pin_bytes =
                    kv_resident_host_bytes(fmt_layout, target_pages, host.page_bytes);
                const std::size_t reserved_pin_bytes =
                    add(non_expert_pin_bytes(variant, true), kv_res_pin_bytes);
                const std::size_t base_expert_pin_bytes =
                    add(placement.fixed.host_bytes, placement.fixed.pinned_stage_bytes);
                if (reserved_pin_bytes > 0 && reserved_pin_bytes <= pin_free_bytes &&
                    base_expert_pin_bytes > pin_free_bytes - reserved_pin_bytes) {
                    AdjustedExperts adj = fit_spilled_experts_with_pin_reserve(
                        placement, use_peers, promoted_layers, reserved_pin_bytes);
                    if (!adj.ok) continue;
                    adjusted_res_placement = std::move(adj.placement);
                    adjusted_res_schedule.emplace(adjusted_res_placement->cache_layers);
                    res_placement_ptr = &*adjusted_res_placement;
                    res_schedule_ptr = &*adjusted_res_schedule;
                }
            }

            const ExpertPlacement& res_placement = *res_placement_ptr;
            const CacheSchedule& res_schedule = *res_schedule_ptr;
            const int res_extra_slots = checked::narrow<int>(res_schedule.extra_slots());
            const Inventory res_floor_inventory =
                build_inventory(res_placement, res_schedule, 0);
            const bool res_coupled_hybrid = res_placement.mode == SpillMode::hybrid &&
                                            !res_placement.is_elastic &&
                                            footprint.measure_hybrid_stage_bytes != nullptr;

            int res_min_ctx = std::max(k_min_ctx_tokens, request.kv_pool_floor_tokens);
            if (!is_competitive) res_min_ctx = std::max(res_min_ctx, format_max_ctx + 1);
            if (target.mode == CtxMode::fixed && !request.pressures.empty()) {
                res_min_ctx = target.tokens;
            }
            if (res_min_ctx > target.tokens) continue;
            const int res_max_ctx =
                minimum_only && target.mode == CtxMode::auto_fit ? res_min_ctx : target.tokens;

            const auto fits_res_context = [&](int ctx_tokens) {
                if (evaluate_candidate(variant, res_placement, res_floor_inventory, format,
                                       format_rank, ctx_tokens, 0, false, false, true, nullptr,
                                       nullptr, probe_res_pages)) {
                    return true;
                }
                if (!res_coupled_hybrid) return false;
                for (int prefix = 1; prefix <= res_extra_slots; ++prefix) {
                    if (evaluate_candidate(variant, res_placement,
                                           build_inventory(res_placement, res_schedule, prefix),
                                           format, format_rank, ctx_tokens, prefix, false, false,
                                           true, nullptr, nullptr, probe_res_pages)) {
                        return true;
                    }
                }
                return false;
            };
            const Interval res_ctx_range{res_min_ctx, res_max_ctx, true};
            const auto res_fitted_ctx = largest_fitting({&res_ctx_range, 1}, fits_res_context);
            if (!res_fitted_ctx) continue;
            format_max_ctx = std::max(format_max_ctx, *res_fitted_ctx);
            if (!is_competitive ||
                (target.mode == CtxMode::fixed && *res_fitted_ctx != target.tokens)) {
                continue;
            }
            const int res_fitted_pages = checked::narrow<int>(
                checked::ceil_div(*res_fitted_ctx, fmt_layout.page_tokens));
            if (request.kv_resident_mode == KvResidentMode::auto_pick &&
                res_fitted_pages <= min_res_pages) {
                continue;
            }
            const Preference& winner_pref = best.selected.preference;
            const bool cand_has_pinned_table =
                footprint.aux_mmap_bytes > 0 && variant.ple_io == PleIoPreference::ram;
            if (best.is_feasible &&
                (*res_fitted_ctx < best.fitted_ctx_tokens ||
                 (*res_fitted_ctx == best.fitted_ctx_tokens &&
                  (profile_order > winner_pref.profile_order ||
                   (profile_order == winner_pref.profile_order && !request.pool_limits &&
                    best.selected.capacity.is_fully_resident &&
                    !best.selected.preference.uses_kv_resident &&
                    (winner_pref.has_pinned_host_table || !cand_has_pinned_table) &&
                    ((winner_pref.tier_order == 0 &&
                      variant.tier_order > winner_pref.tier_order) ||
                     (variant.tier_order == winner_pref.tier_order &&
                      (variant.working_set_order > winner_pref.working_set_order ||
                       (variant.working_set_order == winner_pref.working_set_order &&
                        variant.upgrade_order > winner_pref.upgrade_order))))))))) {
                continue;
            }

            int chosen_prefix = 0;
            PoolConfig res_protected_pool{};
            bool has_protected_pool = false;
            if (res_extra_slots > 0) {
                if (res_coupled_hybrid) {
                    const Interval prefix_range{0, res_extra_slots, false};
                    const auto winning_prefix =
                        largest_fitting({&prefix_range, 1}, [&](int prefix) {
                            return evaluate_candidate(
                                variant, res_placement,
                                build_inventory(res_placement, res_schedule, prefix), format,
                                format_rank, *res_fitted_ctx, prefix, true, false, true, nullptr,
                                nullptr, probe_res_pages);
                        });
                    if (!winning_prefix) continue;
                    chosen_prefix = *winning_prefix;
                } else {
                    if (!evaluate_candidate(variant, res_placement, res_floor_inventory, format,
                                            format_rank, *res_fitted_ctx, 0, true, false, true,
                                            nullptr, &res_protected_pool, probe_res_pages)) {
                        continue;
                    }
                    has_protected_pool = true;
                    const Interval prefix_range{1, res_extra_slots, true};
                    const auto winning_prefix =
                        largest_fitting({&prefix_range, 1}, [&](int prefix) {
                            return evaluate_candidate(
                                variant, res_placement,
                                build_inventory(res_placement, res_schedule, prefix), format,
                                format_rank, *res_fitted_ctx, prefix, false, false, true,
                                &res_protected_pool, nullptr, probe_res_pages);
                        });
                    chosen_prefix = winning_prefix.value_or(0);
                }
            }

            const Inventory chosen_inv =
                build_inventory(res_placement, res_schedule, chosen_prefix);
            int chosen_res_pages = probe_res_pages;
            if (request.kv_resident_mode == KvResidentMode::auto_pick &&
                res_fitted_pages - 1 > probe_res_pages) {
                const Interval win_range{probe_res_pages, res_fitted_pages - 1, true};
                const auto fitted_win = largest_fitting({&win_range, 1}, [&](int cand_pages) {
                    return evaluate_candidate(variant, res_placement, chosen_inv, format,
                                              format_rank, *res_fitted_ctx, chosen_prefix, false,
                                              false, true,
                                              has_protected_pool ? &res_protected_pool : nullptr,
                                              nullptr, cand_pages);
                });
                if (fitted_win) chosen_res_pages = *fitted_win;
            }

            evaluate_candidate(variant, res_placement, chosen_inv, format, format_rank,
                               *res_fitted_ctx, chosen_prefix, true, true, false, nullptr, nullptr,
                               chosen_res_pages);
        }
    }

    MemoryPlan choose(kv::Format preferred_format) {
        const CtxLimit target =
            request.context_limit(footprint, devices.front().total_vram_bytes);
        std::vector<kv::Format> formats{preferred_format};
        for (std::size_t idx = 0; idx < kv::k_format_count; ++idx) {
            const auto candidate_format = static_cast<kv::Format>(idx);
            if (candidate_format != preferred_format &&
                is_kv_supported(footprint.kv_by_format[idx])) {
                formats.push_back(candidate_format);
            }
        }
        const DeviceSnapshot& primary = devices.front();
        const auto finalize_infeasible = [&]() {
            best.resolved_kv_format = preferred_format;
            best.mem_bw_gbps = primary.facts.mem_bw_gbps;
            best.resident_layers = 0;
            best.total_layers = 0;
            best.resident_ratio = 0.0;
            best.cards.clear();
            const std::size_t static_bytes = sum_bytes({
                footprint.static_dense_bytes,
                request.is_embed_host.value_or(false) ? std::size_t{0} : footprint.embed_bytes,
                (request.lm_head_q6 && footprint.lm_head_q6_bytes > 0)
                    ? footprint.lm_head_q6_bytes
                    : footprint.lm_head_bytes,
                request.vision_preference == VisionPreference::resident ? footprint.vision_bytes
                                                                        : std::size_t{0},
                footprint.pruned_unembed_bytes,
            });
            for (std::size_t idx = 0; idx < devices.size(); ++idx) {
                CardAllocation& card = best.cards.emplace_back();
                card.device_id = devices[idx].device_id;
                const auto& acc = observed.limits[idx].account;
                card.vram_floor_bytes = acc.floor_bytes;
                card.estimated_free_vram_bytes = acc.free_bytes;
                if (idx == 0) card.static_weights_bytes = static_bytes;
            }
        };
        if (request.dense_repack == DenseRepackMode::fp8 && !primary.facts.has_fp8) {
            best.reject_reason = "dense FP8 repack requires an FP8-capable GPU (sm_89+)";
            finalize_infeasible();
            return std::move(best);
        }
        if (request.kv_resident_mode == KvResidentMode::fixed) {
            if (request.kv_resident_tokens <= 0) {
                best.reject_reason = "--kv-resident tokens must be positive";
                finalize_infeasible();
                return std::move(best);
            }
            if (!footprint.kv_resident.supported) {
                best.reject_reason = "--kv-resident is not supported by this model family";
                finalize_infeasible();
                return std::move(best);
            }
            if (primary.is_unified_memory) {
                best.reject_reason = "--kv-resident is not supported on unified-memory GPUs";
                finalize_infeasible();
                return std::move(best);
            }
            if (!primary.facts.can_map_host_memory) {
                best.reject_reason =
                    "--kv-resident requires CUDA mapped host memory (can_map_host_memory)";
                finalize_infeasible();
                return std::move(best);
            }
            if (request.is_kv_format_explicit && kv::is_sealed(request.kv_format)) {
                best.reject_reason = "--kv-resident does not support sealed KV format " +
                                     std::string(kv::name_of(request.kv_format));
                finalize_infeasible();
                return std::move(best);
            }
            const kv::Format check_fmt =
                !kv::is_sealed(preferred_format)
                    ? preferred_format
                    : [&]() {
                          for (const kv::Format f : formats) {
                              if (!kv::is_sealed(f)) return f;
                          }
                          return preferred_format;
                      }();
            if (kv::is_sealed(check_fmt)) {
                best.reject_reason = "--kv-resident requires an unsealed KV format";
                finalize_infeasible();
                return std::move(best);
            }
            const KvFormatFootprint& check_layout =
                footprint.kv_by_format[static_cast<std::size_t>(check_fmt)];
            const int min_slots = request.is_max_batch_explicit ? request.max_batch_slots : 1;
            const int min_pages =
                kv_resident_min_pages(footprint.kv_resident, min_slots);
            const int requested_pages = checked::narrow<int>(
                checked::ceil_div(request.kv_resident_tokens, std::max(1, check_layout.page_tokens)));
            if (requested_pages < min_pages) {
                best.reject_reason =
                    "--kv-resident tokens (" + std::to_string(request.kv_resident_tokens) +
                    ") is below minimum required (" +
                    std::to_string(min_pages * std::max(1, check_layout.page_tokens)) + " tokens)";
                finalize_infeasible();
                return std::move(best);
            }
        }
        const SpillModeDecision spill = resolve_pre_spill_mode(primary, host, footprint, request);

        std::vector<VisionMode> vision_modes;
        switch (request.vision_preference) {
            case VisionPreference::auto_pick:
                if (footprint.vision_bytes > 0 || footprint.vision_dynamic_peak_bytes > 0) {
                    vision_modes.push_back(VisionMode::resident);
                    if (footprint.vision_dynamic_peak_bytes > 0) {
                        vision_modes.push_back(VisionMode::dynamic);
                    }
                }
                vision_modes.push_back(VisionMode::off);
                break;
            case VisionPreference::enabled:
                vision_modes.push_back(VisionMode::resident);
                if (footprint.vision_dynamic_peak_bytes > 0) {
                    vision_modes.push_back(VisionMode::dynamic);
                }
                break;
            case VisionPreference::resident:
                vision_modes.push_back(VisionMode::resident);
                break;
            case VisionPreference::dynamic:
                vision_modes.push_back(VisionMode::dynamic);
                break;
            case VisionPreference::off:
                vision_modes.push_back(VisionMode::off);
                break;
        }
        std::vector<bool> repack_modes{
            request.dense_repack == DenseRepackMode::fp8 &&
            (footprint.has_lowbit_gguf_dense || footprint.has_gguf_quant_dense)};
        if (request.dense_repack == DenseRepackMode::auto_pick && primary.facts.has_fp8 &&
            footprint.has_lowbit_gguf_dense && footprint.dense_fp8_repack_delta_bytes > 0) {
            repack_modes.insert(repack_modes.begin(), true);
        }
        if (request.is_embed_host == true && !footprint.supports_embed_host) {
            best.reject_reason = "model does not support host embeddings";
            return std::move(best);
        }
        std::vector<bool> embed_modes{request.is_embed_host.value_or(false)};
        if (!request.is_embed_host && footprint.supports_embed_host && footprint.embed_bytes > 0) {
            if (primary.is_unified_memory || footprint.moe_layers.empty()) {
                embed_modes.push_back(true);
            } else {
                embed_modes.insert(embed_modes.begin(), true);
            }
        }
        if (footprint.aux_mmap_bytes > 0 && request.ple_io == PleIoPreference::ram &&
            !footprint.supports_ple_ram) {
            best.reject_reason = "model does not support PLE RAM placement";
            return std::move(best);
        }
        std::vector<PleIoPreference> ple_modes{request.ple_io};
        if (footprint.aux_mmap_bytes > 0 && request.ple_io == PleIoPreference::auto_pick) {
            ple_modes = {PleIoPreference::mmap};
            if (footprint.supports_ple_ram && !primary.is_unified_memory) {
                ple_modes.insert(ple_modes.begin(), PleIoPreference::ram);
            }
        }
        std::vector<const draft::Placement*> drafter_choices;
        if (request.has_drafter) {
            for (const draft::Placement& draft : footprint.drafter.choices) {
                if (draft.device_bytes == 0 || draft.load_peak_bytes < draft.device_bytes ||
                    draft.max_neural_slots < 0) {
                    best.reject_reason = "invalid drafter placement";
                    return std::move(best);
                }
                drafter_choices.push_back(&draft);
            }
        }
        if (drafter_choices.empty()) drafter_choices.push_back(nullptr);

        const std::size_t pin_free_bytes = find_account(observed, k_pin).free_bytes;
        if (request.moe_host_bytes && *request.moe_host_bytes > pin_free_bytes) {
            best.reject_reason = "requested --moe-host-budget (" +
                                 format_gib(*request.moe_host_bytes) +
                                 " GiB) exceeds host pin budget (" + format_gib(pin_free_bytes) +
                                 " GiB)";
            return std::move(best);
        }
        uint64_t next_policy_index = 0;

        const auto explore_placement = [&](const ExpertPlacement& base_placement,
                                           std::size_t tier_order, bool use_peers,
                                           std::size_t promoted_layers) {
            if (!base_placement.is_valid) return;
            const CacheSchedule base_schedule(base_placement.cache_layers);
            std::vector<bool> placement_embed_modes = embed_modes;
            if (!request.is_embed_host && placement_embed_modes.size() == 2 &&
                base_placement.backing == ExpertBacking::none) {
                placement_embed_modes = {false, true};
            }
            const auto eval_policy = [&](bool repack, bool embed_host, PleIoPreference ple_mode,
                                         const draft::Placement* draft, VisionMode vision_mode,
                                         std::size_t profile_order, std::size_t working_set_order,
                                         std::size_t& upgrade_idx) {
                const PolicyVariant policy{draft,       vision_mode,       ple_mode,
                                           embed_host,  repack,            profile_order,
                                           working_set_order, tier_order,  upgrade_idx++,
                                           next_policy_index++};
                const std::size_t reserved_pin_bytes = non_expert_pin_bytes(policy);
                const std::size_t base_expert_pin_bytes =
                    add(base_placement.fixed.host_bytes, base_placement.fixed.pinned_stage_bytes);
                if (base_placement.backing == ExpertBacking::pinned_ram &&
                    reserved_pin_bytes > 0 && reserved_pin_bytes <= pin_free_bytes &&
                    base_expert_pin_bytes > pin_free_bytes - reserved_pin_bytes) {
                    const AdjustedExperts adjusted = fit_spilled_experts_with_pin_reserve(
                        base_placement, use_peers, promoted_layers, reserved_pin_bytes);
                    if (!adjusted.ok) return;
                    const CacheSchedule adjusted_schedule(adjusted.placement.cache_layers);
                    search_formats(policy, adjusted.placement, adjusted_schedule, formats, target,
                                   use_peers, adjusted.promoted_layers);
                } else {
                    search_formats(policy, base_placement, base_schedule, formats, target,
                                   use_peers, promoted_layers);
                }
            };
            const bool has_resident_vision = vision_modes.front() == VisionMode::resident;
            const bool has_enabled_vision = vision_modes.front() != VisionMode::off;
            std::vector<weights::DenseFormat> drafter_formats;
            for (const draft::Placement* draft : drafter_choices) {
                if (draft == nullptr) continue;
                if (std::ranges::find(drafter_formats, draft->format) == drafter_formats.end()) {
                    drafter_formats.push_back(draft->format);
                }
            }
            const std::size_t drafter_format_stride =
                std::max<std::size_t>(1, drafter_formats.size());
            for (const VisionMode vision_mode : vision_modes) {
                const std::size_t vision_profile_order =
                    (vision_mode == VisionMode::off && has_enabled_vision) ? 1u : 0u;
                const std::size_t vision_ws_order =
                    (vision_mode == VisionMode::dynamic && has_resident_vision) ? 1u : 0u;
                std::vector<std::size_t> format_ws_counts(drafter_format_stride, 0);
                for (const draft::Placement* draft : drafter_choices) {
                    std::size_t drafter_fmt_rank = 0;
                    if (draft != nullptr) {
                        const auto it = std::ranges::find(drafter_formats, draft->format);
                        drafter_fmt_rank = static_cast<std::size_t>(it - drafter_formats.begin());
                    }
                    const std::size_t drafter_ws_rank = format_ws_counts[drafter_fmt_rank]++;
                    const std::size_t profile_order =
                        add(mul(vision_profile_order, drafter_format_stride), drafter_fmt_rank);
                    const std::size_t working_set_order =
                        add(mul(drafter_ws_rank, std::size_t{2}), vision_ws_order);
                    std::size_t dispatch_idx = 0;
                    if (base_placement.backing == ExpertBacking::none) {
                        for (const PleIoPreference ple_mode : ple_modes) {
                            for (const bool embed_host : placement_embed_modes) {
                                for (const bool repack : repack_modes) {
                                    eval_policy(repack, embed_host, ple_mode, draft, vision_mode,
                                                profile_order, working_set_order, dispatch_idx);
                                }
                            }
                        }
                    } else {
                        for (const PleIoPreference ple_mode : ple_modes) {
                            for (const bool repack : repack_modes) {
                                for (const bool embed_host : placement_embed_modes) {
                                    eval_policy(repack, embed_host, ple_mode, draft, vision_mode,
                                                profile_order, working_set_order, dispatch_idx);
                                }
                            }
                        }
                    }
                }
            }
        };

        const auto examine_topology = [&](bool use_peers) {
            explore_placement(place_experts(observed, devices, host, footprint, request,
                                            SpillMode::gpu, ExpertBacking::none, use_peers, 0),
                              0, use_peers, 0);
            if (footprint.moe_layers.empty() || !spill.reject_reason.empty()) return;
            if (best.is_feasible && best.selected.capacity.is_fully_resident &&
                best.fitted_ctx_tokens == target.tokens &&
                best.selected.preference.profile_order == 0 &&
                best.selected.preference.working_set_order == 0 &&
                best.selected.preference.tier_order == 0 &&
                best.selected.preference.upgrade_order == 0 && !request.pool_limits &&
                std::ranges::all_of(formats, [&](kv::Format format) {
                    return max_ctx_by_fmt[static_cast<std::size_t>(format)] == target.tokens;
                })) {
                return;
            }
            std::vector<SpillMode> spill_modes{spill.mode};
            if (spill.mode == SpillMode::hybrid && request.spill_mode == SpillMode::auto_pick) {
                spill_modes.push_back(SpillMode::gpu);
            }
            const auto choose_pin_headroom_promoted =
                [&](const ExpertPlacement& base, SpillMode mode) -> std::size_t {
                if (!base.is_valid || !base.is_elastic || base.uses_tier ||
                    base.cache_layers.size() <= 1 || footprint.aux_mmap_bytes == 0 ||
                    !footprint.supports_ple_ram || primary.is_unified_memory ||
                    request.ple_io == PleIoPreference::mmap ||
                    request.ple_io == PleIoPreference::direct) {
                    return 0;
                }
                const std::size_t ple_pin_bytes = align_pin_bytes(footprint.aux_mmap_bytes);
                const std::size_t aux_pin_bytes = align_pin_bytes(footprint.aux_pinned_ram_bytes);
                const std::size_t embed_pin_bytes =
                    (!embed_modes.empty() && embed_modes.front())
                        ? footprint.embed_host_bytes(host.page_bytes)
                        : std::size_t{0};
                const std::size_t draft_pin_bytes =
                    (!drafter_choices.empty() && drafter_choices.front() != nullptr)
                        ? align_pin_bytes(drafter_choices.front()->pinned_host_bytes)
                        : std::size_t{0};
                const std::size_t reserved_pin_bytes =
                    sum_bytes({ple_pin_bytes, aux_pin_bytes, embed_pin_bytes, draft_pin_bytes});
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
                while (lo <= hi) {
                    const std::size_t mid = lo + (hi - lo) / 2;
                    const ExpertPlacement cand = place_experts(
                        observed, devices, host, footprint, request, mode,
                        ExpertBacking::pinned_ram, use_peers, mid, reserved_pin_bytes);
                    if (cand.is_valid) {
                        best_promoted = mid;
                        if (mid == lo) break;
                        hi = mid - 1;
                    } else {
                        lo = mid + 1;
                    }
                }
                return best_promoted;
            };
            for (const SpillMode mode : spill_modes) {
                const std::size_t tier_order =
                    (request.spill_mode == SpillMode::auto_pick && spill.mode == SpillMode::hybrid)
                        ? (mode == SpillMode::hybrid ? 2u : 3u)
                        : (mode == spill.mode ? 1u : 2u);
                for (std::size_t promoted = 0; promoted < footprint.moe_layers.size(); ++promoted) {
                    const ExpertPlacement layout = place_experts(
                        observed, devices, host, footprint, request, mode,
                        ExpertBacking::pinned_ram, use_peers, promoted);
                    if (!layout.is_valid) {
                        if (layout.moe_host_budget_exceeded) moe_host_budget_exceeded = true;
                        if (layout.host_pin_deficit_bytes > 0) {
                            host_pin_deficit_bytes =
                                host_pin_deficit_bytes == 0
                                    ? layout.host_pin_deficit_bytes
                                    : std::min(host_pin_deficit_bytes,
                                               layout.host_pin_deficit_bytes);
                        }
                        continue;
                    }
                    if (promoted == 0) {
                        const std::size_t min_promoted =
                            choose_pin_headroom_promoted(layout, mode);
                        if (min_promoted > 0 && min_promoted < footprint.moe_layers.size()) {
                            const ExpertPlacement compact = place_experts(
                                observed, devices, host, footprint, request, mode,
                                ExpertBacking::pinned_ram, use_peers, min_promoted);
                            if (compact.is_valid) {
                                explore_placement(compact, tier_order, use_peers, min_promoted);
                            }
                        }
                    }
                    explore_placement(layout, tier_order, use_peers, promoted);
                    if (promoted == 0 || layout.cache_layers.empty()) break;
                }
                if (mode == SpillMode::hybrid && footprint.supports_mmap_experts) {
                    explore_placement(
                        place_experts(observed, devices, host, footprint, request, mode,
                                      ExpertBacking::file_mmap, use_peers, 0),
                        4u, use_peers, 0);
                }
            }
        };

        examine_topology(false);
        if (devices.size() > 1) examine_topology(true);

        if (best.is_feasible && !best.uses_kv_resident() &&
            request.kv_resident_mode == KvResidentMode::auto_pick &&
            footprint.kv_resident.supported) {
            if (primary.is_unified_memory) {
                best.kv_resident_disable_reason = "unified_memory";
            } else if (!primary.facts.can_map_host_memory) {
                best.kv_resident_disable_reason = "no_mapped_host_memory";
            } else if (kv::is_sealed(best.resolved_kv_format)) {
                best.kv_resident_disable_reason = "kv_resident_sealed_unsupported";
            }
        }
        best.is_wddm = primary.is_wddm;
        best.vmm_ram_parking = !host.is_windows && !host.is_wddm_host && !primary.is_wddm;
        best.host_pin_limit_bytes = host.pin_limit_bytes;
        best.max_startable_ctx_by_fmt = max_ctx_by_fmt;
        best.refusal = refusal;
        if (!best.is_feasible) {
            if (!footprint.moe_layers.empty() && !spill.reject_reason.empty()) {
                best.reject_reason = spill.reject_reason;
            } else if (!footprint.moe_layers.empty() && moe_host_budget_exceeded) {
                best.reject_reason = "insufficient --moe-host-budget for spilled MoE experts";
            } else if (!footprint.moe_layers.empty() && host_pin_deficit_bytes > 0) {
                best.reject_reason = "insufficient host pin budget for spilled MoE experts "
                                     "(deficit " + format_mib(host_pin_deficit_bytes) +
                                     " MiB; raise SEPPIA_HOST_PIN_LIMIT_MB or add host RAM)";
            } else {
                if (request.ple_io == PleIoPreference::ram && footprint.aux_mmap_bytes > 0 &&
                    (refusal.resource.kind == ResourceKind::pin ||
                     refusal.resource.kind == ResourceKind::ram ||
                     refusal.resource.kind == ResourceKind::commit)) {
                    best.reject_reason = "insufficient host pin budget for --ple-io ram";
                } else if (refusal.resource.kind == ResourceKind::pin) {
                    best.reject_reason =
                        "insufficient host pin budget for requested context and placement";
                } else if (refusal.resource.kind == ResourceKind::device &&
                           !footprint.moe_layers.empty()) {
                    best.reject_reason =
                        "insufficient VRAM for minimum live slots and requested context";
                } else {
                    const char* resource_label =
                        refusal.resource.kind == ResourceKind::device ? "VRAM" : "memory";
                    best.reject_reason = std::string("insufficient ") + resource_label +
                                         " for requested context and placement";
                }
                best.reject_reason += format_kv_fit_hint(max_ctx_by_fmt, preferred_format,
                                                         target.tokens);
            }
            finalize_infeasible();
            return std::move(best);
        }
        if (best.has_spilled_experts && best.resolved_spill_mode == SpillMode::gpu) {
            best.spill_mode_fallback_reason = spill.fallback_reason;
        }
        best.gpu_floor_fits_reserved_kv =
            gpu_floor_max_ctx_by_fmt[static_cast<std::size_t>(best.resolved_kv_format)] >=
            best.fitted_ctx_tokens;
        const ResidencySummary residency = summarize_residency(
            best, checked::narrow<int>(footprint.moe_layers.size()),
            footprint.moe_layers.empty() ? 0 : footprint.moe_layers.front().experts);
        best.resident_layers = residency.resident_layers;
        best.total_layers = residency.total_layers;
        best.resident_ratio = residency.resident_ratio;
        return std::move(best);
    }
};

nlohmann::ordered_json layout_record(const MemoryPlan& plan, std::string_view stage,
                                     uint64_t generation) {
    using Json = nlohmann::ordered_json;
    const PoolConfig& pool = plan.pool;
    Json shape{{"ctx_tokens", pool.ctx_tokens},
               {"kv_format", kv::name_of(plan.resolved_kv_format)},
               {"prefill_chunk_tokens", pool.prefill_chunk_tokens},
               {"pool_slots", pool.max_slots},
               {"checkpoint_slots", pool.checkpoint_slots},
               {"verify_rows", pool.max_spec_verify_rows},
               {"neural_slots", pool.neural_slots},
               {"suffix_slots", pool.suffix_slots},
               {"mapped_pages", pool.initial_kv_pages},
               {"reserved_pages", pool.reserved_kv_pages},
               {"expert_slots", Json::array()},
               {"fetch_slots", Json::array()},
               {"layer_ids", Json::array()},
               {"vram_budget_bytes",
                plan.vram_budget_bytes ? Json(*plan.vram_budget_bytes) : Json(nullptr)}};
    for (const LayerExpertPlan& layer : plan.expert_layers) {
        shape["layer_ids"].push_back(layer.layer);
        shape["expert_slots"].push_back(layer.primary_vram_slots);
        shape["fetch_slots"].push_back(layer.fetch_scratch_slots);
    }
    return {{"stage", stage},
            {"generation", generation},
            {"source_id", os::hex_u64(plan.source_id)},
            {"snapshot_id", plan.snapshot_id},
            {"shape", std::move(shape)},
            {"adjustment", plan.is_feasible ? plan.adjustment : plan.reject_reason},
            {"completion",
             plan.has_unresolved_costs ? "unresolved" : (generation ? "acquired" : "preview")}};
}

}  // namespace

std::size_t prepare_graph_bytes(int num_layers, bool use_cuda_graphs, bool has_drafter,
                                const PoolConfig& pool, int expected_warm_graph_count,
                                bool dual_dispatch_graphs) {
    if (num_layers <= 0 || !use_cuda_graphs) return 0;
    const std::size_t layers = static_cast<std::size_t>(num_layers);
    const std::size_t extra_buckets =
        static_cast<std::size_t>(std::max(0, warm_slot_bucket_count(pool.max_slots) - 1));
    constexpr int k_prepare_verify_max_rows_per_slot = 16;
    const int capped_verify_rows =
        std::min(pool.max_spec_verify_rows,
                 std::max(k_initial_auto_expand_verify_rows,
                          std::max(1, pool.max_slots) * k_prepare_verify_max_rows_per_slot));
    const std::size_t extra_verify_buckets =
        capped_verify_rows > k_prepare_verify_base_rows
            ? static_cast<std::size_t>(
                  (capped_verify_rows - k_prepare_verify_base_rows +
                   k_prepare_verify_bucket_step_rows - 1) /
                  k_prepare_verify_bucket_step_rows)
            : std::size_t{0};
    constexpr std::size_t k_base_decode_graphs = 2;
    const std::size_t default_decode_graphs =
        add(k_base_decode_graphs, mul(extra_buckets, std::size_t{2}));
    const std::size_t verify_slot_buckets = std::max<std::size_t>(1, extra_buckets);
    const std::size_t verify_graphs = mul(extra_verify_buckets, verify_slot_buckets);
    std::size_t total_graphs = add(default_decode_graphs, verify_graphs);
    if (expected_warm_graph_count > 0) {
        const std::size_t target_graphs = static_cast<std::size_t>(expected_warm_graph_count);
        if (extra_buckets == 0 || target_graphs <= k_base_decode_graphs) {
            total_graphs = add(std::min(target_graphs, default_decode_graphs), verify_graphs);
        } else {
            constexpr std::size_t k_ref_extra_buckets = 5;
            const std::size_t extra_target = target_graphs - k_base_decode_graphs;
            const std::size_t scaled_extra =
                (mul(extra_target, extra_buckets) + k_ref_extra_buckets - 1) / k_ref_extra_buckets;
            total_graphs =
                std::max(add(default_decode_graphs, verify_graphs),
                         add(k_base_decode_graphs, scaled_extra));
        }
    }
    const std::size_t dispatch_sets = dual_dispatch_graphs ? std::size_t{2} : std::size_t{1};
    const std::size_t graph_bytes =
        mul(mul(mul(layers, total_graphs), dispatch_sets),
            k_prepare_graph_per_layer_per_graph_bytes);
    const std::size_t drafter_bytes =
        has_drafter
            ? add(k_prepare_drafter_graph_bytes,
                  pool.neural_slots >= 8 ? k_prepare_drafter_batch8_graph_bytes : std::size_t{0})
            : std::size_t{0};
    return sum_bytes({k_prepare_graph_context_baseline_bytes, graph_bytes, drafter_bytes});
}

std::size_t estimate_second_graph_set_bytes(int num_layers, bool use_cuda_graphs, bool has_drafter,
                                            const PoolConfig& pool, int expected_warm_graph_count,
                                            std::size_t measured_first_set_bytes,
                                            int extra_resident_verify_pairs) {
    if (num_layers <= 0 || !use_cuda_graphs) return 0;
    const std::size_t single = prepare_graph_bytes(num_layers, true, has_drafter, pool,
                                                   expected_warm_graph_count, false);
    const std::size_t dual = prepare_graph_bytes(num_layers, true, has_drafter, pool,
                                                 expected_warm_graph_count, true);
    const std::size_t planned_second = vram::sat_sub(dual, single);
    const std::size_t extra_pairs =
        static_cast<std::size_t>(std::max(0, extra_resident_verify_pairs));
    const std::size_t extra_verify_graphs =
        extra_pairs > 0 ? std::max<std::size_t>(mul(extra_pairs, std::size_t{2}), std::size_t{6})
                        : std::size_t{0};
    const std::size_t extra_verify_bytes =
        mul(mul(static_cast<std::size_t>(num_layers), extra_verify_graphs),
            k_prepare_graph_per_layer_per_graph_bytes);
    const std::size_t extra_drafter_bytes =
        (has_drafter && extra_pairs > 0) ? mul(k_prepare_drafter_graph_bytes, std::size_t{2})
                                         : std::size_t{0};
    return vram::sat_add(std::max(measured_first_set_bytes, planned_second),
                         vram::sat_add(extra_verify_bytes, extra_drafter_bytes));
}

std::size_t compute_elastic_fill_headroom_bytes(
    std::size_t planned_graph_bytes, std::size_t graph_pool_reserved_bytes, bool use_cuda_graphs,
    bool graphs_captured, std::size_t pending_second_graph_set_bytes) noexcept {
    if (!use_cuda_graphs) return vram::k_min_safety_bytes;
    if (graphs_captured) {
        return std::max(vram::k_min_safety_bytes, pending_second_graph_set_bytes);
    }
    const std::size_t unspent_graph_bytes =
        vram::sat_sub(planned_graph_bytes, graph_pool_reserved_bytes);
    return std::max({vram::k_min_safety_bytes, unspent_graph_bytes,
                     pending_second_graph_set_bytes});
}

PoolConfig select_pool(const PoolLimits& limits, const MemoryPlan& plan, int prefill_chunk_tokens,
                       const std::function<bool(const PoolConfig&)>& accepts, bool prepare_only) {
    return fit_pool_config(
        limits, plan, prefill_chunk_tokens,
        [&](const PoolConfig& candidate) { return !accepts || accepts(candidate); }, prepare_only);
}

MemoryPlan plan_memory(std::span<const DeviceSnapshot> devices, const HostSnapshot& host,
                       const ModelFootprint& footprint, const PlanRequest& request) {
    MemoryPlan result;
    result.reject_reason = validate_inputs(devices, footprint, request);
    if (!result.reject_reason.empty()) return result;
    if (!host.page_bytes || (host.page_bytes & (host.page_bytes - 1))) {
        result.reject_reason = "invalid host page extent";
        return result;
    }
    const auto format = resolve_kv_format(footprint, request, result.reject_reason);
    if (!format) return result;
    try {
        return PlannerState(devices, host, footprint, request).choose(*format);
    } catch (const std::overflow_error& err) {
        result.reject_reason = err.what();
        result.refusal.status = FitStatus::overflow;
    } catch (const std::invalid_argument& err) {
        result.reject_reason = err.what();
        result.refusal.status = FitStatus::invalid;
    }
    return result;
}

ResidencySummary summarize_residency(const MemoryPlan& plan, int total_layers,
                                     int experts_per_layer) noexcept {
    ResidencySummary summary{};
    const int moe_layers = static_cast<int>(plan.expert_layers.size());
    summary.total_layers = total_layers > 0 ? total_layers : moe_layers;
    summary.is_spilled = plan.has_spilled_experts;
    if (!plan.has_spilled_experts || plan.expert_layers.empty()) {
        summary.resident_ratio = 1.0;
        summary.resident_layers = summary.total_layers;
        return summary;
    }

    std::size_t vram_slots = 0;
    std::size_t total_slots = 0;
    for (const LayerExpertPlan& layer_plan : plan.expert_layers) {
        const std::size_t on_gpu_slots =
            static_cast<std::size_t>(std::max(0, layer_plan.primary_vram_slots)) +
            static_cast<std::size_t>(std::max(0, layer_plan.peer_vram_slots));
        const std::size_t off_gpu_slots =
            static_cast<std::size_t>(std::max(0, layer_plan.ram_slots)) +
            static_cast<std::size_t>(std::max(0, layer_plan.nvme_slots));
        const std::size_t layer_total_slots =
            experts_per_layer > 0 ? static_cast<std::size_t>(experts_per_layer)
                                  : (on_gpu_slots + off_gpu_slots);
        vram_slots += std::min(on_gpu_slots, layer_total_slots);
        total_slots += std::max(on_gpu_slots, layer_total_slots);
    }
    summary.resident_ratio =
        total_slots > 0
            ? std::clamp(static_cast<double>(vram_slots) / static_cast<double>(total_slots), 0.0,
                         1.0)
            : 0.0;

    const int dense_layers = std::max(0, summary.total_layers - moe_layers);
    const int accounted_moe = std::min(summary.total_layers, moe_layers);
    const double effective_layers = static_cast<double>(dense_layers) +
                                    summary.resident_ratio * static_cast<double>(accounted_moe);
    int rounded_layers = static_cast<int>(std::lround(effective_layers));
    if (summary.total_layers > 0) {
        rounded_layers = std::clamp(rounded_layers, 0, summary.total_layers - 1);
    }
    summary.resident_layers = rounded_layers;
    return summary;
}

std::string format_layout(const MemoryPlan& plan, std::string_view stage, uint64_t generation,
                          std::span<const Backing> arenas, const admission::Account& account) {
    auto record = layout_record(plan, stage, generation);
    record["observed_owned_bytes"] = account.owned_bytes;
    record["observed_pending_bytes"] = account.pending_bytes;
    auto& storage = record["arenas"] = nlohmann::ordered_json::array();
    for (const Backing& arena : arenas) {
        if (arena.base && arena.bytes) {
            storage.push_back({{"id", reinterpret_cast<std::uintptr_t>(arena.base)},
                               {"bytes", arena.bytes}});
        }
    }
    return record.dump();
}

std::string format_plan(const MemoryPlan& plan, bool as_json) {
    if (as_json) {
        nlohmann::ordered_json json;
        json["is_feasible"] = plan.is_feasible;
        json["layout_v1"] = layout_record(plan, "preview", 0);
        if (plan.drafter_placement) {
            const draft::Placement& draft = *plan.drafter_placement;
            json["drafter_placement"] = {{"format", weights::name_of(draft.format)},
                                         {"codebook_format", weights::name_of(draft.codebook_format)},
                                         {"host_codebooks", draft.host_codebooks},
                                         {"compact_tier", draft.compact_tier},
                                         {"full_ring_cap", draft.full_ring_cap},
                                         {"device_bytes", draft.device_bytes},
                                         {"load_peak_bytes", draft.load_peak_bytes},
                                         {"pinned_host_bytes", draft.pinned_host_bytes},
                                         {"neural_slot_bytes", draft.neural_slot_bytes},
                                         {"max_neural_slots", draft.max_neural_slots}};
        }
        json["reject_reason"] = plan.reject_reason;
        json["resolved_kv_format"] = kv::name_of(plan.resolved_kv_format);
        json["is_embed_host"] = plan.is_embed_host;
        json["dense_fp8_repack"] = plan.dense_fp8_repack;
        json["dense_fp8_repack_bytes"] = plan.dense_fp8_repack_bytes;
        json["vision_mode"] = name_of(plan.vision_mode);
        json["fitted_ctx_tokens"] = plan.fitted_ctx_tokens;
        json["mem_bw_gbps"] = plan.mem_bw_gbps;
        int elastic_layers = 0;
        for (const LayerExpertPlan& layer : plan.expert_layers) {
            if (layer.is_elastic) ++elastic_layers;
        }
        json["resident_layers"] = plan.resident_layers;
        json["total_layers"] = plan.total_layers;
        json["resident_ratio"] = plan.resident_ratio;
        json["elastic_layers"] = elastic_layers;
        json["expert_ram_bytes"] = plan.expert_ram_bytes;
        json["expert_mmap_bytes"] = plan.expert_mmap_bytes;
        json["expert_disjoint_host_bytes"] = plan.expert_disjoint_host_bytes;
        json["expert_backing"] = name_of(plan.expert_backing);
        json["lm_head_q6"] = plan.lm_head_q6;
        json["resolved_ple_io"] = name_of(plan.resolved_ple_io);
        json["ple_host_ram_bytes"] = plan.ple_host_ram_bytes;
        json["kv_reserved_pages"] = plan.kv_reserved_pages;
        json["kv_initial_mapped_pages"] = plan.kv_initial_mapped_pages;
        json["kv_floor_pages"] = plan.kv_floor_pages;
        json["resident_pages"] = plan.resident_pages;
        json["kv_resident_disable_reason"] = plan.kv_resident_disable_reason;
        json["kv_elastic_reclaimable_bytes"] = plan.kv_elastic_reclaimable_bytes;
        json["checkpoint_slots"] = plan.pool.checkpoint_slots;
        json["recommended_max_slots"] = plan.recommended_max_slots;
        json["host_kv_budget_bytes"] = plan.host_kv_budget_bytes;
        json["host_kv_disable_reason"] = plan.host_kv_disable_reason;
        json["is_wddm"] = plan.is_wddm;
        json["vmm_ram_parking"] = plan.vmm_ram_parking;
        json["host_pin_limit_bytes"] = plan.host_pin_limit_bytes;
        json["runtime_pin_overhead_bytes"] = plan.runtime_pin_overhead_bytes;
        json["resolved_spill_mode"] = name_of(plan.resolved_spill_mode);
        json["has_spilled_experts"] = plan.has_spilled_experts;
        json["spill_mode_fallback_reason"] = plan.spill_mode_fallback_reason;

        if (plan.spec_plan) {
            const SpecPlanSummary& spec = *plan.spec_plan;
            json["spec"] = {{"kind", std::string(draft::name_of(spec.kind))},
                            {"is_auto", spec.is_auto},
                            {"max_verify_nodes", spec.max_verify_nodes},
                            {"initial_mtp_depth", spec.initial_mtp_depth},
                            {"drafter_format", std::string(weights::name_of(spec.drafter_format))},
                            {"summary", spec.label}};
        }

        nlohmann::ordered_json cards_json = nlohmann::ordered_json::array();
        for (const CardAllocation& card : plan.cards) {
            cards_json.push_back({{"device_id", card.device_id},
                                  {"vram_floor_bytes", card.vram_floor_bytes},
                                  {"static_weights_bytes", card.static_weights_bytes},
                                  {"expert_vram_bytes", card.expert_vram_bytes},
                                  {"kv_reserved_bytes", card.kv_reserved_bytes},
                                  {"kv_initial_mapped_bytes", card.kv_initial_mapped_bytes},
                                  {"scratch_and_graph_bytes", card.scratch_and_graph_bytes},
                                  {"estimated_free_vram_bytes", card.estimated_free_vram_bytes},
                                  {"expert_slots_total", card.expert_slots_total}});
        }
        json["cards"] = std::move(cards_json);

        nlohmann::ordered_json layers_json = nlohmann::ordered_json::array();
        for (const LayerExpertPlan& layer : plan.expert_layers) {
            layers_json.push_back({{"layer", layer.layer},
                                   {"fetch_scratch_slots", layer.fetch_scratch_slots},
                                   {"primary_vram_slots", layer.primary_vram_slots},
                                   {"peer_device_id", layer.peer_device_id},
                                   {"peer_vram_slots", layer.peer_vram_slots},
                                   {"ram_slots", layer.ram_slots},
                                   {"nvme_slots", layer.nvme_slots},
                                   {"is_elastic", layer.is_elastic}});
        }
        json["expert_layers"] = std::move(layers_json);

        nlohmann::ordered_json max_ctx_json = nlohmann::ordered_json::object();
        for (std::size_t idx = 0; idx < kv::k_format_count; ++idx) {
            max_ctx_json[std::string(kv::name_of(static_cast<kv::Format>(idx)))] =
                plan.max_startable_ctx_by_fmt[idx];
        }
        json["max_startable_ctx_by_fmt"] = std::move(max_ctx_json);
        return json.dump(2);
    }

    std::string out;
    out += "GPU Memory Plan: ";
    out += plan.is_feasible ? "FEASIBLE\n" : ("INFEASIBLE (" + plan.reject_reason + ")\n");
    out += (plan.is_feasible ? "  kv_format=" : "  requested_kv_format=") +
           std::string(kv::name_of(plan.resolved_kv_format)) +
           " ctx=" + std::to_string(plan.fitted_ctx_tokens) +
           " embed_host=" + (plan.is_embed_host ? "on" : "off") +
           " dense_fp8_repack=" + (plan.dense_fp8_repack ? "on" : "off") +
           " vision=" + std::string(name_of(plan.vision_mode)) +
           " rec_max_slots=" + std::to_string(plan.recommended_max_slots);
    if (!plan.is_feasible && plan.refusal.shortfall_bytes > 0) {
        out += " shortfall=" + format_mib(plan.refusal.shortfall_bytes) + " MiB";
    }
    if (plan.lm_head_q6) out += " lm_head_q6=on";
    if (plan.uses_kv_resident()) out += " kv_resident=" + std::to_string(plan.resident_pages) + "p";
    if (plan.has_spilled_experts) {
        out += " spill_mode=" + std::string(name_of(plan.resolved_spill_mode)) +
               " expert_backing=" + std::string(name_of(plan.expert_backing));
        if (!plan.spill_mode_fallback_reason.empty()) {
            out += " (" + plan.spill_mode_fallback_reason + ")";
        }
    }
    out += "\n";
    if (plan.total_layers > 0) {
        out += "  residency: ";
        if (plan.has_spilled_experts) {
            char pct_buf[32];
            std::snprintf(pct_buf, sizeof(pct_buf), "%.1f%%", plan.resident_ratio * 100.0);
            out += "spilled (" + std::to_string(plan.resident_layers) + "/" +
                   std::to_string(plan.total_layers) + " VRAM, " + pct_buf + ")";
        } else {
            out += "resident (" + std::to_string(plan.resident_layers) + "/" +
                   std::to_string(plan.total_layers) + ")";
        }
        if (plan.is_embed_host) out += ", embed_host=on";
        out += "\n";
    }
    if (plan.spec_plan) {
        const SpecPlanSummary& spec = *plan.spec_plan;
        out += "  spec: ";
        if (!spec.label.empty()) {
            out += parse::normalize_display_glyphs(spec.label, false);
        } else if (spec.kind == draft::Kind::none) {
            out += spec.is_auto ? "off" : "off (user)";
        } else {
            out += std::string(draft::name_of(spec.kind));
        }
        out += "\n";
    }
    out += "  host_ram: expert_pinned=" + format_gib(plan.expert_ram_bytes) + " GiB";
    if (plan.expert_mmap_bytes > 0) {
        out += ", expert_mmap=" + format_gib(plan.expert_mmap_bytes) +
               " GiB (disjoint_off_gpu=" + format_gib(plan.expert_disjoint_host_bytes) + " GiB)";
    }
    out += ", kv_budget=" + format_gib(plan.host_kv_budget_bytes) + " GiB";
    if (plan.host_kv_budget_bytes == 0 && !plan.host_kv_disable_reason.empty()) {
        out += " (" + plan.host_kv_disable_reason + ")";
    }
    if (plan.resolved_ple_io != PleIoPreference::auto_pick || plan.ple_host_ram_bytes > 0) {
        out += ", ple=" + format_gib(plan.ple_host_ram_bytes) + " GiB (" +
               std::string(name_of(plan.resolved_ple_io)) + ")";
    }
    out += "\n";
    const std::string bandwidth_str = format_bandwidth(plan.mem_bw_gbps);
    for (std::size_t idx = 0; idx < plan.cards.size(); ++idx) {
        const CardAllocation& card = plan.cards[idx];
        out += "  gpu[" + std::to_string(card.device_id) + "]: static=" +
               format_gib(card.static_weights_bytes) + " GiB, experts=" +
               format_gib(card.expert_vram_bytes) + " GiB (" +
               std::to_string(card.expert_slots_total) + " slots), kv_init=" +
               format_mib(card.kv_initial_mapped_bytes) + " MiB (res=" +
               format_mib(card.kv_reserved_bytes) + " MiB), scratch=" +
               format_mib(card.scratch_and_graph_bytes) + " MiB, floor=" +
               format_mib(card.vram_floor_bytes) + " MiB, est_free=" +
               format_gib(card.estimated_free_vram_bytes) + " GiB";
        if (idx == 0 && !bandwidth_str.empty()) out += ", bw=" + bandwidth_str;
        out += "\n";
    }
    return out;
}

}  // namespace seppia::gpu
