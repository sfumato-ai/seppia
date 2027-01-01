#include "mem/plan.h"

#include "core/checked.h"
#include "core/os.h"
#include "core/parse.h"
#include "mem/experts.h"
#include "seppia/mem.h"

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

namespace seppia::mem {
namespace {

using gpu::KvResidentMode;
using gpu::VisionMode;
using gpu::VisionPreference;
using checked::add;
using checked::mul;
using parse::format_gib;
using parse::format_mib;

constexpr int k_min_ctx_tokens = 16;
constexpr std::size_t k_prepare_blas_workspace_bytes = std::size_t{32} << 20;

constexpr Resource k_ram{ResourceKind::ram};
constexpr Resource k_commit{ResourceKind::commit};
constexpr Resource k_pin{ResourceKind::pin};
constexpr Resource k_file{ResourceKind::file};

std::size_t sum_bytes(std::initializer_list<std::size_t> terms) {
    std::size_t total_bytes = 0;
    for (const std::size_t term_bytes : terms) total_bytes = add(total_bytes, term_bytes);
    return total_bytes;
}

std::size_t charge_extra_neural_slots(int neural_slots, std::size_t neural_ring_bytes,
                                      const spec::Placement* draft,
                                      const DrafterLayout& drafter) {
    const int extra_neural = std::max(0, neural_slots - 1);
    const std::size_t raw_neural_extra = mul(extra_neural, neural_ring_bytes);
    if (draft || drafter.neural_extra_budget_bytes == 0) return raw_neural_extra;
    const std::size_t capped_extra =
        std::max(drafter.neural_extra_budget_bytes,
                 mul(extra_neural, drafter.neural_slot_min_bytes));
    return std::min(raw_neural_extra, capped_extra);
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
    if (!kv::is_supported_format(request.kv_format) ||
        !kv::is_supported_format(footprint.default_kv_format)) {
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
    if (footprint.staged_aux_prefill_chunk_tokens < 0) {
        return "staged_aux_prefill_chunk_tokens must be non-negative";
    }
    if (footprint.min_prefill_chunk_tokens > 0 && footprint.max_prefill_chunk_tokens > 0 &&
        footprint.min_prefill_chunk_tokens > footprint.max_prefill_chunk_tokens) {
        return "min_prefill_chunk_tokens exceeds max_prefill_chunk_tokens";
    }
    if (footprint.min_verify_rows < 0) return "min_verify_rows must be non-negative";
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
    const auto is_auto_ok = [&](kv::Format format) noexcept {
        return kv::is_auto_eligible(format) &&
               is_kv_supported(footprint.kv_by_format[format_index(format)]);
    };
    if (request.is_kv_format_explicit) {
        if (is_kv_supported(footprint.kv_by_format[format_index(request.kv_format)])) {
            return request.kv_format;
        }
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
    if (footprint.prefer_default_kv_format && is_auto_ok(footprint.default_kv_format)) {
        return footprint.default_kv_format;
    }
    if (is_auto_ok(request.kv_format)) {
        return request.kv_format;
    }
    const kv::Format fallback = footprint.kv_fallback[format_index(request.kv_format)];
    if (kv::is_supported_format(fallback) && is_auto_ok(fallback)) {
        return fallback;
    }
    if (is_auto_ok(footprint.default_kv_format)) {
        return footprint.default_kv_format;
    }
    for (std::size_t idx = 0; idx < kv::k_format_count; ++idx) {
        const auto fmt = static_cast<kv::Format>(idx);
        if (is_auto_ok(fmt)) return fmt;
    }
    error_out = "model footprint declares no auto-eligible KV format "
                "(bf16, fp8, int8, seal4); specify --quant kv=<format>";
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
    } else if (request.has_dynamic_moe_lora || footprint.has_moe_lora) {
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
        const std::size_t free_bytes = std::min(
            physical_free_vram_bytes(device.cuda_free_bytes, device.nvml_free_bytes,
                                     device.has_nvml_free, device.is_wddm,
                                     device.is_unified_memory),
            device.total_vram_bytes);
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
        const std::size_t floor_bytes = startup_floor_bytes(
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
    const std::size_t pin_budget_bytes = probe_host_budget(
        mem, host.pinned_bytes, host.pin_limit_bytes, host.pin_headroom_bytes,
        host.has_pin_limit_override, host.is_windows, host.is_wddm_host || host.is_windows, false,
        host.platform_pin_budget_bytes);
    observed.limits.push_back({k_ram, {available_bytes, shared_floor_bytes}});
    observed.limits.push_back({k_commit, {commit_bytes}});
    observed.limits.push_back({k_pin, {pin_budget_bytes}});
    observed.limits.push_back({k_file, {std::numeric_limits<std::size_t>::max()}});
    return observed;
}

Budget make_budget(const Snapshot& observed) {
    const Account& primary = observed.limits.front().account;
    Budget b{};
    b.vram_free_bytes = primary.free_bytes;
    b.vram_floor_bytes = primary.floor_bytes;
    b.vram_cap_bytes = primary.cap_bytes.value_or(0);
    b.vram_owned_bytes = primary.owned_bytes;
    b.host_ram_free_bytes = find_account(observed, k_ram).free_bytes;
    b.host_commit_free_bytes = find_account(observed, k_commit).free_bytes;
    b.host_pin_free_bytes = find_account(observed, k_pin).free_bytes;
    return b;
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

int kv_resident_min_pages(const KvResidentCapability& cap, int active_slots) {
    const int pages_per_row = std::max(0, cap.max_selected_blocks_per_row) + 2;
    const int slots = std::max(1, active_slots);
    const int row_bound = checked::narrow<int>(mul(slots, pages_per_row));
    return std::max(std::max(1024, cap.min_resident_pages), row_bound);
}

std::size_t kv_resident_host_bytes_for(const KvFormatFootprint& layout, int reserved_pages,
                                       std::size_t host_page_bytes) {
    const KvExtentInput in = layout.extent_input(std::max(1, reserved_pages), 0, true, host_page_bytes);
    bool valid = false;
    const std::size_t slab_pin = kv_resident_slab_pin_bytes(in, valid);
    if (!valid) throw std::overflow_error("KV resident host slab overflow");
    const std::size_t total_slabs = std::max<std::size_t>(
        1, kv_resident_slab_count(static_cast<std::size_t>(std::max(1, reserved_pages)),
                                  static_cast<std::size_t>(k_kv_resident_slab_pages)));
    return mul(total_slabs, slab_pin);
}

enum class PoolFitMode : std::uint8_t {
    full = 0,
    prepare_only = 1,
    no_auto_expand = 2,
};

constexpr bool has_spec_verify_target(bool has_drafter, int max_verify_rows, int max_neural_slots,
                                      int max_suffix_slots) noexcept {
    return has_drafter ||
           (max_verify_rows > 1 && (max_neural_slots > 0 || max_suffix_slots > 0));
}

constexpr int needed_verify_rows_cap(int cap, int max_neural_slots, int max_suffix_slots,
                                     bool use_multi_slot_spec, int slots) noexcept {
    if (max_neural_slots <= 0 && max_suffix_slots <= 0) return 0;
    return (use_multi_slot_spec && slots > 1) ? cap
                                              : std::min(cap, k_initial_auto_expand_verify_rows);
}

template <class AcceptsFn>
PoolConfig fit_pool_config(const PoolLimits& limits, const MemoryPlan& plan,
                           PoolGeometry base_geom, int seal_tail_if_ckpt,
                           bool grow_initial_with_tail, int prefill_chunk_tokens,
                           bool has_drafter, AcceptsFn&& accepts, PoolFitMode mode) {
    if (limits.max_slots < 1 || limits.max_slots > 64 || limits.checkpoint_slots < 0 ||
        limits.target_active_slots < 1 || limits.target_checkpoint_slots < 0 ||
        limits.max_neural_slots < 0 || limits.max_suffix_slots < 0 ||
        base_geom.initial_mapped_pages < 1 ||
        base_geom.initial_mapped_pages > base_geom.reserved_pages || seal_tail_if_ckpt < 0 ||
        base_geom.ctx_tokens < 1 || prefill_chunk_tokens < 1) {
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
    pool.kv = base_geom;
    pool.prefill_chunk_tokens = std::min(prefill_chunk_tokens, base_geom.ctx_tokens);
    if (!accepts(pool)) return {.max_slots = 0};

    const int active_cap = std::min(max_slots, limits.target_active_slots);
    const int checkpoint_cap = std::min(limits.checkpoint_slots, limits.target_checkpoint_slots);

    const auto maximize = [&](int PoolConfig::*field, int cap) {
        const int min_count = (field == &PoolConfig::max_spec_verify_rows)
                                  ? std::max(pool.*field + 1, 2)
                                  : (pool.*field + 1);
        if (cap < min_count) return;
        const auto build_candidate = [&](int count) {
            PoolConfig next = pool;
            next.*field = count;
            if (field == &PoolConfig::checkpoint_slots && count > 0 && seal_tail_if_ckpt > 0) {
                next.kv = retarget_pool_geometry_tail(base_geom, seal_tail_if_ckpt,
                                                      grow_initial_with_tail);
                if (next.kv.reserved_pages <= 0) throw std::overflow_error("KV tail overflow");
            } else if (field == &PoolConfig::max_spec_verify_rows) {
                const int bucketed = floor_verify_bucket_rows(count);
                next.*field = bucketed >= 2 ? bucketed : 0;
                if (next.*field >= 2) {
                    if (max_neural_slots > 0) next.neural_slots = std::max(next.neural_slots, 1);
                    else next.suffix_slots = std::max(next.suffix_slots, 1);
                }
            }
            return next;
        };
        const Interval span{min_count, cap, true};
        const auto fits_cand = [&](int count) { return accepts(build_candidate(count)); };
        const auto best = largest_fitting({&span, 1}, fits_cand);
        if (best) pool = build_candidate(*best);
    };

    const auto fit_draft_slots = [&] {
        const int slot_cap = pool.max_spec_verify_rows >= 2 ? pool.max_slots : 1;
        maximize(&PoolConfig::neural_slots, std::min(max_neural_slots, slot_cap));
        maximize(&PoolConfig::suffix_slots, std::min(max_suffix_slots, slot_cap));
    };
    const auto fit_verify_rows = [&](int cap) {
        const int raw_cap = needed_verify_rows_cap(
            cap, max_neural_slots, max_suffix_slots, limits.use_multi_slot_spec, pool.max_slots);
        const int effective_cap = cap_verify_rows(
            limits.use_multi_slot_spec ? pool.max_slots : 1, limits.max_decode_m, raw_cap,
            limits.min_verify_rows);
        if (effective_cap > 1) maximize(&PoolConfig::max_spec_verify_rows, effective_cap);
    };

    const bool spec_verify_target =
        has_spec_verify_target(has_drafter, max_verify_rows, max_neural_slots, max_suffix_slots);
    const bool protect_checkpoint = limits.checkpoint_slots_explicit || active_cap > 1;
    const int initial_verify_cap = limits.auto_expand_slots
                                       ? std::min(max_verify_rows, k_initial_auto_expand_verify_rows)
                                       : max_verify_rows;
    if (limits.auto_expand_slots) {
        if (spec_verify_target && !limits.checkpoint_slots_explicit) {
            fit_verify_rows(std::min(initial_verify_cap, 2));
        }
        if (protect_checkpoint) {
            maximize(&PoolConfig::checkpoint_slots, std::min(checkpoint_cap, 1));
        }
        maximize(&PoolConfig::max_slots, active_cap);
        fit_verify_rows(initial_verify_cap);
    } else {
        maximize(&PoolConfig::max_slots, active_cap);
        if (protect_checkpoint) {
            maximize(&PoolConfig::checkpoint_slots, std::min(checkpoint_cap, 1));
        }
        fit_verify_rows(initial_verify_cap);
    }
    fit_draft_slots();
    if (mode == PoolFitMode::prepare_only) return pool;
    if (!protect_checkpoint) {
        maximize(&PoolConfig::checkpoint_slots, std::min(checkpoint_cap, 1));
    }
    if (limits.auto_expand_slots && mode == PoolFitMode::full) {
        const int target_slots = std::min(max_slots, limits.recommended_max_slots);
        const int draft_paired_slots = (pool.max_spec_verify_rows >= 2 && max_neural_slots > 0)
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
            const auto fits_paired = [&](int count) { return accepts(build_paired(count)); };
            const auto best = largest_fitting({&span, 1}, fits_paired);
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
    const spec::Placement* drafter = nullptr;
    VisionMode vision = VisionMode::off;
    PleIoPreference ple_io = PleIoPreference::auto_pick;
    bool is_embed_host = false;
    bool dense_repack = false;
    std::size_t profile_order = 0;
    std::size_t profile_order_stride = 1;
    std::size_t working_set_order = 0;
    std::size_t vision_order = 0;
    std::size_t tier_order = 0;
    std::size_t upgrade_order = 0;
    uint64_t policy_index = 0;
};

enum class EvalMode : uint8_t {
    probe = 0,
    record_prepare = 1,
    publish = 2,
};

struct Planner {
    std::span<const DeviceSnapshot> devices;
    const HostSnapshot& host;
    const ModelFootprint& footprint;
    const PlanRequest& request;
    const Snapshot observed;
    const Budget budget;
    Frontier frontier;
    MemoryPlan best;
    std::array<int, kv::k_format_count> max_ctx_by_fmt{};
    std::array<int, kv::k_format_count> gpu_floor_max_ctx_by_fmt{};
    Fit refusal{};
    std::size_t total_moe_experts = 0;
    bool minimum_only = false;
    bool moe_host_budget_exceeded = false;
    std::size_t host_pin_deficit_bytes = 0;

    Planner(std::span<const DeviceSnapshot> devs, const HostSnapshot& host_snap,
                 const ModelFootprint& fp, const PlanRequest& req)
        : devices(devs),
          host(host_snap),
          footprint(fp),
          request(req),
          observed(observe_snapshot(devs, host_snap, req)),
          budget(make_budget(observed)),
          frontier(observed, req.pressures) {
        minimum_only = std::ranges::any_of(req.pressures, [](const Pressure& failure) {
            return !failure.shortfall_bytes;
        });
        for (const LayerExpertFootprint& layer : footprint.moe_layers) {
            total_moe_experts = add(total_moe_experts, static_cast<std::size_t>(layer.experts));
        }
    }

    std::size_t align_pin_bytes(std::size_t bytes) const {
        return checked::round_up(bytes, host.page_bytes);
    }

    std::size_t effective_aux_pin_bytes() const {
        const std::size_t raw = align_pin_bytes(footprint.aux_pinned_ram_bytes);
        return raw <= budget.host_pin_free_bytes ? raw : 0;
    }

    std::size_t non_expert_pin_bytes(const PolicyVariant& policy,
                                     bool uses_kv_resident = false) const {
        const std::size_t ple_pin_bytes =
            policy.ple_io == PleIoPreference::ram ? align_pin_bytes(footprint.aux_mmap_bytes) : 0;
        const std::size_t vision_host_pin_bytes =
            policy.vision == VisionMode::dynamic ? align_pin_bytes(footprint.vision_bytes) : 0;
        const std::size_t fixed_kv_pin_bytes =
            (!uses_kv_resident && footprint.supports_tier_parking &&
             request.kv_host_mode == tier::HostMode::fixed_bytes)
                ? align_pin_bytes(request.kv_host_budget_bytes)
                : 0;
        return sum_bytes({effective_aux_pin_bytes(),
                          policy.is_embed_host ? footprint.embed_host_bytes(host.page_bytes) : 0,
                          policy.drafter ? align_pin_bytes(policy.drafter->pinned_host_bytes) : 0,
                          ple_pin_bytes, vision_host_pin_bytes, fixed_kv_pin_bytes});
    }

    int max_prefill_chunk_tokens(PleIoPreference ple_io, int ctx_tokens) const noexcept {
        int chunk = footprint.max_prefill_chunk_tokens > 0
                        ? std::min(std::max(1, request.preferred_prefill_tokens),
                                   footprint.max_prefill_chunk_tokens)
                        : std::max(1, request.preferred_prefill_tokens);
        if (footprint.staged_aux_prefill_chunk_tokens > 0 && ple_io != PleIoPreference::ram) {
            chunk = std::min(chunk, footprint.staged_aux_prefill_chunk_tokens);
        }
        return std::min(ctx_tokens, chunk);
    }

    bool evaluate_candidate(const PolicyVariant& policy, const ExpertPlacement& placement,
                            const Inventory& inventory, kv::Format format, std::size_t format_rank,
                            int ctx_tokens, int prefix_slots, EvalMode mode,
                            const PoolConfig* fixed_pool = nullptr,
                            PoolConfig* chosen_pool_out = nullptr, int resident_pages = 0,
                            bool force_min_prefill = false) {
        const bool record_refusal = mode != EvalMode::probe;
        const bool publish_winner = mode == EvalMode::publish;
        const bool prepare_only = mode != EvalMode::publish;
        const DeviceSnapshot& primary_device = devices.front();
        const Resource primary_resource = observed.limits.front().resource;
        const spec::Placement* draft = policy.drafter;

        MemoryPlan plan;
        plan.kv_layout = footprint.kv_by_format[static_cast<std::size_t>(format)];
        const bool is_growing = request.kv_grow && footprint.supports_kv_grow() &&
                                primary_device.vmm_granularity_bytes > 0;
        plan.kv_layout.granularity_bytes =
            footprint.uses_vmm(is_growing) ? primary_device.vmm_granularity_bytes : 0;
        const bool fmt_has_checkpoints = footprint.format_has_slot_checkpoints(format);
        const bool allow_seal_checkpoints =
            kv::is_sealed(format) && fmt_has_checkpoints &&
            (!request.pool_limits || (request.pool_limits->checkpoint_slots > 0 &&
                                      request.pool_limits->target_checkpoint_slots > 0));
        const int seal_tail_if_ckpt =
            kv::checkpoint_tail_pages(format, allow_seal_checkpoints, plan.kv_layout.page_tokens);
        const bool use_min_prefill =
            (force_min_prefill ||
             (placement.mode == SpillMode::hybrid && !placement.cache_layers.empty())) &&
            footprint.min_prefill_chunk_tokens > 0;
        int effective_max_prefill_chunk = max_prefill_chunk_tokens(policy.ple_io, ctx_tokens);
        if (use_min_prefill) {
            effective_max_prefill_chunk =
                std::min(effective_max_prefill_chunk, footprint.min_prefill_chunk_tokens);
        }
        const int prefill_chunk = effective_max_prefill_chunk;
        const int floor_tokens = std::max(prefill_chunk, request.kv_pool_floor_tokens);
        const PoolGeometry base_geom = make_pool_geometry(PoolGeometryInput{
            .ctx_tokens = ctx_tokens,
            .page_tokens = plan.kv_layout.page_tokens,
            .floor_tokens = floor_tokens,
            .steady_tokens = k_kv_grow_steady_tokens,
            .tail_pages = 0,
            .is_growing = is_growing,
        });
        const PoolGeometry default_geom = make_pool_geometry(PoolGeometryInput{
            .ctx_tokens = ctx_tokens,
            .page_tokens = plan.kv_layout.page_tokens,
            .floor_tokens = floor_tokens,
            .steady_tokens = k_kv_grow_steady_tokens,
            .tail_pages = seal_tail_if_ckpt,
            .is_growing = is_growing,
        });
        if (!base_geom.is_valid() || !default_geom.is_valid()) {
            throw std::overflow_error("KV pool geometry overflow");
        }
        const bool uses_kv_resident = resident_pages > 0;
        plan.resident_pages = resident_pages;

        const auto charge_kv = [&](const PoolGeometry& geom, int max_step_rows,
                                   int active_chunk) -> KvBytes {
            const KvExtentInput ext_in = plan.kv_layout.extent_input(
                geom.reserved_pages, plan.kv_layout.granularity_bytes, uses_kv_resident,
                host.page_bytes, resident_pages, footprint.kv_resident.max_selected_blocks_per_row,
                footprint.kv_resident.sparse_block_tokens, max_step_rows, active_chunk);
            const KvBytes bytes = kv_phase_bytes(
                ext_in, static_cast<std::size_t>(geom.reserved_pages),
                static_cast<std::size_t>(geom.initial_mapped_pages));
            if (!bytes.valid) throw std::overflow_error("KV plane extent overflow");
            return bytes;
        };
        const KvBytes default_kv = charge_kv(default_geom, 1, prefill_chunk);

        plan.resolved_kv_format = format;
        plan.is_embed_host = policy.is_embed_host;
        plan.vision_mode = policy.vision;
        plan.dense_fp8_repack = policy.dense_repack;
        plan.dense_fp8_repack_bytes =
            policy.dense_repack ? footprint.dense_fp8_repack_delta_bytes : 0;
        plan.resolved_ple_io = policy.ple_io;
        plan.ple_host_ram_bytes =
            policy.ple_io == PleIoPreference::ram
                ? footprint.aux_mmap_bytes
                : (policy.ple_io == PleIoPreference::direct
                       ? plan_host_table_cache_bytes(footprint.aux_mmap_bytes,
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

        const std::size_t dynamic_vision_pin_bytes =
            policy.vision == VisionMode::dynamic ? align_pin_bytes(footprint.vision_bytes) : 0;
        const HostLoadCost host_cost = host_load_cost(
            add(effective_aux_pin_bytes(), dynamic_vision_pin_bytes),
            policy.is_embed_host ? footprint.embed_host_bytes(host.page_bytes) : 0,
            draft ? align_pin_bytes(draft->pinned_host_bytes) : 0, inventory.host_bytes,
            inventory.pinned_stage_bytes, align_pin_bytes(plan.ple_host_ram_bytes),
            policy.ple_io == PleIoPreference::ram);

        const std::size_t fmt_slot_state_bytes = footprint.format_bytes_per_slot_state(format);
        const std::size_t fmt_checkpoint_bytes = footprint.format_bytes_per_checkpoint(format);
        const std::size_t fmt_verify_row_bytes = footprint.format_bytes_per_verify_row(format);

        if (uses_kv_resident) {
            plan.host_kv_budget_bytes = 0;
            plan.host_kv_disable_reason = KvDisableReason::kv_resident_active;
        } else if (!footprint.supports_tier_parking) {
            plan.host_kv_disable_reason = KvDisableReason::unsupported_model;
        } else if (request.kv_host_mode == tier::HostMode::disabled) {
            plan.host_kv_disable_reason = KvDisableReason::user_disabled;
        } else if (request.kv_host_mode == tier::HostMode::fixed_bytes) {
            plan.host_kv_budget_bytes = align_pin_bytes(request.kv_host_budget_bytes);
        } else if (request.kv_host_mode == tier::HostMode::auto_size) {
            if (primary_device.is_unified_memory) {
                plan.host_kv_disable_reason = KvDisableReason::unified_memory;
            } else {
                const std::size_t raw_avail_pin_bytes =
                    budget.host_pin_usable_bytes(host_cost.load_pin_bytes, host_cost.load_ram_bytes);
                const std::size_t avail_pin_bytes = avail_pin_for_host_kv(raw_avail_pin_bytes);
                plan.host_kv_budget_bytes = auto_host_kv_budget_bytes(
                    host.mem.total_bytes, add(host.pinned_bytes, host_cost.load_pin_bytes),
                    avail_pin_bytes, add(default_kv.reserved_vram_bytes, fmt_checkpoint_bytes),
                    host.page_bytes);
                if (!plan.host_kv_budget_bytes) {
                    plan.host_kv_disable_reason = KvDisableReason::insufficient_free_ram;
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
        const bool has_compact_drafter = draft != nullptr && draft->compact_tier >= 0;
        const bool has_vram_codebooks = draft != nullptr && !draft->host_codebooks;
        const bool downgraded_host_table_mmap =
            footprint.aux_mmap_bytes > 0 && request.ple_io == PleIoPreference::auto_pick &&
            policy.ple_io == PleIoPreference::mmap;
        const bool is_auto_direct_elastic_gpu =
            request.spill_mode == SpillMode::auto_pick && placement.mode == SpillMode::gpu &&
            placement.is_elastic && !placement.uses_tier &&
            placement.backing == ExpertBacking::pinned_ram;
        const std::size_t tier_rank = effective_tier_order(
            policy.tier_order, is_auto_direct_elastic_gpu, inventory.capacity.resident_experts,
            total_moe_experts);
        choice.preference = {
            .ctx_tokens = ctx_tokens,
            .profile_order =
                add(mul(format_rank, policy.profile_order_stride), policy.profile_order),
            .working_set_order = policy.working_set_order,
            .tier_order = tier_rank,
            .upgrade_order = policy.upgrade_order,
            .protected_work = {},
            .uses_kv_resident = uses_kv_resident,
            .has_pinned_host_table = has_pinned_host_table,
            .has_compact_drafter = has_compact_drafter,
            .has_vram_codebooks = has_vram_codebooks,
            .downgraded_host_table_mmap = downgraded_host_table_mmap,
            .allows_direct_dispatch = true,
            .vision_order = policy.vision_order,
        };

        auto& prepare_costs = choice.prepare;
        charge_resource(prepare_costs, Phase::load, primary_resource, target_weights_bytes);
        charge_host(prepare_costs, Phase::load, host_cost.pinned_aux_bytes, true);
        charge_host(prepare_costs, Phase::load, host_cost.ple_host_aligned_bytes,
                    host_cost.is_ple_pinned);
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
        const std::size_t primary_vram_headroom_bytes =
            sat_sub(budget.vram_free_bytes, budget.vram_floor_bytes);
        const std::size_t park_bounce_bytes =
            (footprint.num_layers > 0 && footprint.supports_tier_parking &&
             request.charge_park_bounce && !uses_kv_resident &&
             request.kv_host_mode != tier::HostMode::disabled)
                ? pick_vram_park_bounce_bytes(
                      add(default_kv.reserved_vram_bytes, fmt_checkpoint_bytes),
                      primary_vram_headroom_bytes)
                : std::size_t{0};
        const std::size_t prepare_blas_bytes =
            (footprint.num_layers > 0 && request.charge_blas_workspace)
                ? k_prepare_blas_workspace_bytes
                : std::size_t{0};
        const std::size_t fixed_prepare_bytes = add(park_bounce_bytes, prepare_blas_bytes);

        const bool can_dual_dispatch =
            placement.is_elastic && placement.mode == SpillMode::gpu && !placement.uses_tier &&
            total_moe_experts > 0 && inventory.capacity.resident_experts == total_moe_experts;
        bool allow_dual_dispatch = can_dual_dispatch;

        const GraphCostFlags base_graph_flags{
            .embed_on_host = policy.is_embed_host,
            .kv_is_sealed = kv::is_sealed(format),
            .solo_wide = request.solo_wide,
        };
        const std::optional<PoolLimits> effective_pool_limits = [&]() -> std::optional<PoolLimits> {
            if (!request.pool_limits) return std::nullopt;
            PoolLimits lim = *request.pool_limits;
            if (!fmt_has_checkpoints) {
                lim.checkpoint_slots = 0;
                lim.target_checkpoint_slots = 0;
            }
            if (lim.max_decode_m <= 0) {
                lim.max_decode_m = footprint.warm_graphs.max_decode_m > 0
                                       ? footprint.warm_graphs.max_decode_m
                                       : (request.has_drafter ? request.max_decode_m : 0);
            }
            if (lim.min_verify_rows <= 0) {
                lim.min_verify_rows = footprint.min_verify_rows;
            }
            const int solo_wide_rows =
                max_solo_wide_verify_rows(footprint.warm_graphs, base_graph_flags);
            if (solo_wide_rows > lim.min_verify_rows) {
                lim.min_verify_rows = solo_wide_rows;
            }
            return lim;
        }();

        const auto score_pool = [&](const PoolConfig& pool_candidate, bool should_publish) {
            if (uses_kv_resident &&
                resident_pages <
                    kv_resident_min_pages(footprint.kv_resident, pool_candidate.max_slots)) {
                return false;
            }
            const int protected_slots = std::min(active_target, pool_candidate.max_slots);
            const bool auto_expand =
                effective_pool_limits && effective_pool_limits->auto_expand_slots;
            const bool spec_verify_target = has_spec_verify_target(
                request.has_drafter,
                effective_pool_limits ? effective_pool_limits->max_spec_verify_rows : 0,
                effective_pool_limits ? effective_pool_limits->max_neural_slots : 0,
                effective_pool_limits ? effective_pool_limits->max_suffix_slots : 0);
            const int protected_verify_rows = [&] {
                if (!effective_pool_limits) return pool_candidate.max_spec_verify_rows;
                const PoolLimits& lim = *effective_pool_limits;
                const int raw_cap =
                    lim.auto_expand_slots
                        ? std::min(pool_candidate.max_spec_verify_rows,
                                   k_initial_auto_expand_verify_rows)
                        : pool_candidate.max_spec_verify_rows;
                return cap_verify_rows(lim.use_multi_slot_spec ? protected_slots : 1,
                                       lim.max_decode_m, raw_cap, lim.min_verify_rows);
            }();
            const bool checkpoint_slots_explicit =
                !effective_pool_limits || effective_pool_limits->checkpoint_slots_explicit;
            const bool protect_checkpoint =
                checkpoint_slots_explicit || pool_candidate.max_slots > 1;
            const int has_checkpoint =
                protect_checkpoint ? std::min(1, pool_candidate.checkpoint_slots) : 0;
            const int spec_verify_active = (protected_verify_rows >= 2) ? 1 : 0;
            const int protected_prefill_chunk =
                footprint.min_prefill_chunk_tokens > 0
                    ? std::min(pool_candidate.prefill_chunk_tokens,
                               footprint.min_prefill_chunk_tokens)
                    : pool_candidate.prefill_chunk_tokens;
            choice.preference.prefill_chunk_tokens = pool_candidate.prefill_chunk_tokens;
            if (auto_expand && spec_verify_target) {
                choice.preference.protected_work = std::array<int, 7>{
                    protected_prefill_chunk,
                    checkpoint_slots_explicit ? has_checkpoint : spec_verify_active,
                    checkpoint_slots_explicit ? spec_verify_active : has_checkpoint,
                    protected_slots,
                    protected_verify_rows,
                    std::min(protected_slots, pool_candidate.neural_slots) +
                        std::min(protected_slots, pool_candidate.suffix_slots),
                    pool_candidate.kv.initial_mapped_pages};
            } else {
                choice.preference.protected_work =
                    auto_expand
                        ? std::array<int, 7>{protected_prefill_chunk,
                                             has_checkpoint,
                                             protected_slots,
                                             protected_verify_rows,
                                             std::min(protected_slots, pool_candidate.neural_slots),
                                             std::min(protected_slots, pool_candidate.suffix_slots),
                                             pool_candidate.kv.initial_mapped_pages}
                        : std::array<int, 7>{protected_prefill_chunk,
                                             protected_slots,
                                             has_checkpoint,
                                             protected_verify_rows,
                                             std::min(protected_slots, pool_candidate.neural_slots),
                                             std::min(protected_slots, pool_candidate.suffix_slots),
                                             pool_candidate.kv.initial_mapped_pages};
            }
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
            const std::size_t base_prefill_bytes =
                (footprint.min_prefill_chunk_tokens > 0 &&
                 active_chunk <= footprint.min_prefill_chunk_tokens)
                    ? footprint.prefill.minimum_bytes
                    : footprint.prefill.preferred_bytes;
            const std::size_t prefill_working_bytes = add(
                base_prefill_bytes,
                mul(pool_candidate.kv.reserved_pages,
                    plan.kv_layout.prefill_scratch_bytes_per_page));
            const std::size_t base_scratch_bytes =
                footprint.aliases_prefill_decode_scratch
                    ? std::max(prefill_working_bytes, footprint.decode_scratch_bytes)
                    : add(prefill_working_bytes, footprint.decode_scratch_bytes);
            const int solo_verify_rows =
                request.has_drafter ? std::max(1, request.max_decode_m) : 1;
            const int raw_verify_rows =
                std::max({pool_candidate.max_spec_verify_rows, pool_candidate.max_slots,
                          solo_verify_rows, footprint.min_verify_rows});
            const int bucketed_verify_rows =
                snap_step_row_bucket(raw_verify_rows, footprint.warm_graphs);
            const bool keep_dual_graphs =
                pool_candidate.kv.reserved_pages > pool_candidate.kv.initial_mapped_pages;
            const bool dual_dispatch_graphs = allow_dual_dispatch && keep_dual_graphs;
            choice.preference.allows_direct_dispatch =
                !can_dual_dispatch || !keep_dual_graphs || allow_dual_dispatch;
            GraphCostFlags graph_flags = base_graph_flags;
            graph_flags.dual_dispatch = dual_dispatch_graphs;
            const std::size_t graph_prepare_bytes = prepare_graph_bytes(
                footprint.num_layers, request.use_cuda_graphs, request.has_drafter, pool_candidate,
                footprint.warm_graphs, graph_flags);
            const std::size_t dual_cap_safety_bytes =
                (dual_dispatch_graphs && request.use_cuda_graphs &&
                 request.vram_budget_bytes.has_value())
                    ? k_dual_cap_safety_bytes
                    : std::size_t{0};
            const int step_rows = kv_resident_max_step_rows(
                raw_verify_rows, request.max_decode_m, pool_candidate.max_slots);
            const KvBytes kv_bytes = charge_kv(pool_candidate.kv, step_rows, active_chunk);
            const std::size_t neural_extra_bytes = charge_extra_neural_slots(
                pool_candidate.neural_slots, neural_ring_bytes, draft, footprint.drafter);
            const std::size_t working_bytes = sum_bytes(
                {base_scratch_bytes, fixed_prepare_bytes, graph_prepare_bytes,
                 dual_cap_safety_bytes, inventory.stage_bytes,
                 mul(pool_candidate.max_slots, fmt_slot_state_bytes),
                 mul(pool_candidate.checkpoint_slots, fmt_checkpoint_bytes),
                 mul(bucketed_verify_rows, fmt_verify_row_bytes), neural_extra_bytes});
            charge_resource(prepare_costs, Phase::prepare, primary_resource, working_bytes);
            charge_resource(prepare_costs, Phase::prepare, primary_resource,
                            kv_bytes.initial_vram_bytes);
            if (uses_kv_resident) {
                charge_host(prepare_costs, Phase::prepare, kv_bytes.initial_host_bytes, true);
            }

            const std::size_t host_kv_grow_bytes =
                uses_kv_resident ? kv_bytes.grow_host_bytes : plan.host_kv_budget_bytes;
            auto& continuation = choice.protected_path;
            continuation.clear();
            charge_resource(continuation, Phase::grow, primary_resource, kv_bytes.grow_vram_bytes);
            charge_host(continuation, Phase::grow, host_kv_grow_bytes, true);
            if (policy.vision == VisionMode::dynamic) {
                const std::size_t vision_peak_bytes =
                    footprint.vision_dynamic_peak_bytes ? footprint.vision_dynamic_peak_bytes
                                                        : footprint.vision_bytes;
                charge_resource(continuation, Phase::prefill, primary_resource, vision_peak_bytes);
                charge_resource(continuation, Phase::release, primary_resource, 0,
                                vision_peak_bytes);
            }
            charge_resource(continuation, Phase::shrink, primary_resource, 0,
                            kv_bytes.grow_vram_bytes);
            release_host(continuation, Phase::shrink, host_kv_grow_bytes, true);

            choice.fill.clear();
            choice.filled_path.clear();
            if (!uses_kv_resident && inventory.reserve_bytes > 0) {
                choice.base.is_fully_resident = false;
                for (std::size_t idx = 0; idx < placement.cache_layers.size(); ++idx) {
                    const int floor_slots = placement.cache_layers[idx].floor_slots;
                    const int live_slots =
                        inventory.layers[placement.cache_indices[idx]].primary_vram_slots;
                    choice.base.resident_experts -=
                        static_cast<std::size_t>(live_slots - floor_slots);
                    choice.base.min_cached_slots =
                        std::min(floor_slots, choice.base.min_cached_slots);
                }
                charge_resource(choice.fill, Phase::fill, primary_resource,
                                inventory.reserve_bytes);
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
            plan.pool.kv.floor_pages =
                is_growing ? std::min(pool_candidate.kv.initial_mapped_pages, base_geom.floor_pages)
                           : pool_candidate.kv.reserved_pages;
            plan.has_spilled_experts = !inventory.capacity.is_fully_resident;
            plan.allow_dual_dispatch = dual_dispatch_graphs;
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
                card.kv_initial_mapped_bytes = kv_bytes.initial_vram_bytes;
                card.kv_reserved_bytes = kv_bytes.reserved_vram_bytes;
                card.scratch_and_graph_bytes = working_bytes;
            }
            best = std::move(plan);
            return true;
        };

        auto try_fit_pool = [&]() -> std::optional<PoolConfig> {
            PoolConfig pool{
                .max_slots = request.is_max_batch_explicit ? request.max_batch_slots : 1,
                .kv = fmt_has_checkpoints ? default_geom : base_geom,
                .checkpoint_slots = fmt_has_checkpoints ? 1 : 0,
                .prefill_chunk_tokens = prefill_chunk,
            };
            if (fixed_pool) {
                pool = *fixed_pool;
                return score_pool(pool, false) ? std::optional<PoolConfig>(pool) : std::nullopt;
            }
            if (effective_pool_limits) {
                const PoolLimits& eff_limits = *effective_pool_limits;
                const bool suppress_auto_expand =
                    eff_limits.auto_expand_slots &&
                    (!inventory.capacity.is_fully_resident ||
                     (can_dual_dispatch && !allow_dual_dispatch));
                auto fit_for_chunk = [&](int chunk) {
                    return fit_pool_config(
                        eff_limits, plan, base_geom, seal_tail_if_ckpt, !is_growing, chunk,
                        request.has_drafter,
                        [&](const PoolConfig& candidate) {
                            if (minimum_only &&
                                (candidate.max_slots > 1 || candidate.checkpoint_slots > 0 ||
                                 candidate.max_spec_verify_rows > 0 ||
                                 candidate.neural_slots > 1 || candidate.suffix_slots > 1)) {
                                return false;
                            }
                            return score_pool(candidate, false);
                        },
                        prepare_only ? PoolFitMode::prepare_only
                                     : (suppress_auto_expand ? PoolFitMode::no_auto_expand
                                                             : PoolFitMode::full));
                };
                pool = fit_for_chunk(prefill_chunk);
                const bool need_min_chunk =
                    !pool.max_slots || pool.max_slots < active_target ||
                    (fmt_has_checkpoints && pool.checkpoint_slots == 0);
                if (need_min_chunk && footprint.min_prefill_chunk_tokens > 0 &&
                    prefill_chunk > footprint.min_prefill_chunk_tokens) {
                    const int min_chunk = std::min(ctx_tokens, footprint.min_prefill_chunk_tokens);
                    const PoolConfig min_pool = fit_for_chunk(min_chunk);
                    const auto rank_pool = [&](const PoolConfig& p) {
                        return std::tuple{p.max_slots > 0, std::min(active_target, p.max_slots),
                                          std::min(1, p.checkpoint_slots), p.max_spec_verify_rows};
                    };
                    if (rank_pool(min_pool) > rank_pool(pool)) pool = min_pool;
                }
                if (!pool.max_slots) return std::nullopt;
                return pool;
            }
            return score_pool(pool, false) ? std::optional<PoolConfig>(pool) : std::nullopt;
        };

        auto is_protected_pool_squeezed = [&](const PoolConfig& pool) -> bool {
            if (minimum_only || !effective_pool_limits || fixed_pool != nullptr) return false;
            if (pool.kv.reserved_pages <= pool.kv.initial_mapped_pages) return false;
            const PoolLimits& lim = *effective_pool_limits;
            const int protected_slots_target =
                std::min({lim.max_slots, lim.target_active_slots, active_target});
            const bool protect_ckpt = lim.checkpoint_slots_explicit || protected_slots_target > 1;
            const int protected_ckpt_target =
                (fmt_has_checkpoints && protect_ckpt && lim.checkpoint_slots > 0 &&
                 lim.target_checkpoint_slots > 0)
                    ? 1
                    : 0;
            const int max_neural =
                (lim.use_drafter_placement_neural_cap && plan.drafter_placement)
                    ? plan.drafter_placement->max_neural_slots
                    : lim.max_neural_slots;
            const int max_suffix = std::min(lim.max_suffix_slots, lim.max_slots);
            const int initial_verify_cap =
                lim.auto_expand_slots
                    ? std::min(lim.max_spec_verify_rows, k_initial_auto_expand_verify_rows)
                    : lim.max_spec_verify_rows;
            const int raw_verify_cap = needed_verify_rows_cap(
                initial_verify_cap, max_neural, max_suffix, lim.use_multi_slot_spec,
                protected_slots_target);
            const int capped_verify = cap_verify_rows(
                lim.use_multi_slot_spec ? protected_slots_target : 1, lim.max_decode_m,
                raw_verify_cap, lim.min_verify_rows);
            const int target_verify_rows =
                capped_verify > 1 ? floor_verify_bucket_rows(capped_verify) : 0;
            const int slot_cap = target_verify_rows > 0 ? protected_slots_target : 1;
            const int target_neural = std::min(max_neural, slot_cap);
            const int target_suffix = std::min(max_suffix, slot_cap);
            return pool.max_slots < protected_slots_target ||
                   pool.checkpoint_slots < protected_ckpt_target ||
                   pool.max_spec_verify_rows < target_verify_rows ||
                   pool.neural_slots < target_neural || pool.suffix_slots < target_suffix;
        };

        const Fit saved_refusal = refusal;
        std::optional<PoolConfig> chosen_pool = try_fit_pool();
        if (!chosen_pool && allow_dual_dispatch) {
            allow_dual_dispatch = false;
            chosen_pool = try_fit_pool();
        } else if (chosen_pool && allow_dual_dispatch && request.use_cuda_graphs &&
                   is_protected_pool_squeezed(*chosen_pool)) {
            if (score_pool(*chosen_pool, false)) {
                const ChoiceRank dual_rank = choice_rank(choice);
                allow_dual_dispatch = false;
                if (std::optional<PoolConfig> single_pool = try_fit_pool();
                    single_pool && score_pool(*single_pool, false)) {
                    const ChoiceRank single_rank = choice_rank(choice);
                    const bool beats_protected = std::lexicographical_compare(
                        std::begin(dual_rank.protected_work), std::end(dual_rank.protected_work),
                        std::begin(single_rank.protected_work),
                        std::end(single_rank.protected_work));
                    if (beats_protected) {
                        chosen_pool = single_pool;
                    } else {
                        allow_dual_dispatch = true;
                    }
                } else {
                    allow_dual_dispatch = true;
                }
            }
        }
        if (!chosen_pool) {
            if (!force_min_prefill && fixed_pool == nullptr &&
                placement.backing == ExpertBacking::none &&
                footprint.min_prefill_chunk_tokens > 0 &&
                prefill_chunk > footprint.min_prefill_chunk_tokens) {
                refusal = saved_refusal;
                return evaluate_candidate(policy, placement, inventory, format, format_rank,
                                          ctx_tokens, prefix_slots, mode, fixed_pool,
                                          chosen_pool_out, resident_pages, true);
            }
            return false;
        }
        const bool accepted = publish_winner ? score_pool(*chosen_pool, true) : true;
        if (accepted && chosen_pool_out) *chosen_pool_out = *chosen_pool;
        return accepted;
    }

    struct CandidateSpec {
        const PolicyVariant& variant;
        const ExpertPlacement& placement;
        const CacheSchedule& schedule;
        kv::Format format = kv::Format::fp8;
        std::size_t format_rank = 0;
        std::size_t profile_order = 0;
        int cap_tokens = 0;
        int probe_res_pages = 0;
        int min_res_pages = 0;
        bool is_competitive = false;
        bool is_coupled_hybrid = false;
    };

    void search_candidate(const CandidateSpec& spec, const Inventory& floor_inventory,
                          const CtxLimit& target, int& format_max_ctx) {
        const bool is_resident = spec.probe_res_pages > 0;
        const int extra_slots = checked::narrow<int>(spec.schedule.extra_slots());
        const auto build_inv = [&](int prefix_slots) {
            return measure_inventory(spec.placement, footprint,
                                     spec.schedule.prefix(static_cast<std::size_t>(prefix_slots)),
                                     host.page_bytes);
        };

        int min_ctx = std::max(k_min_ctx_tokens, request.kv_pool_floor_tokens);
        if (!spec.is_competitive) min_ctx = std::max(min_ctx, format_max_ctx + 1);
        if (target.mode == CtxMode::fixed && !request.pressures.empty()) {
            min_ctx = spec.cap_tokens;
        }
        if ((!spec.is_competitive && format_max_ctx == spec.cap_tokens) ||
            min_ctx > spec.cap_tokens) {
            return;
        }
        const int max_ctx =
            minimum_only && target.mode == CtxMode::auto_fit ? min_ctx : spec.cap_tokens;

        const auto fits_context = [&](int ctx_tokens) {
            if (evaluate_candidate(spec.variant, spec.placement, floor_inventory, spec.format,
                                   spec.format_rank, ctx_tokens, 0, EvalMode::probe, nullptr,
                                   nullptr, spec.probe_res_pages)) {
                return true;
            }
            if (!spec.is_coupled_hybrid) return false;
            for (int prefix = 1; prefix <= extra_slots; ++prefix) {
                if (evaluate_candidate(spec.variant, spec.placement, build_inv(prefix),
                                       spec.format, spec.format_rank, ctx_tokens, prefix,
                                       EvalMode::probe, nullptr, nullptr, spec.probe_res_pages)) {
                    return true;
                }
            }
            return false;
        };
        const Interval ctx_range{min_ctx, max_ctx, true};
        const auto fitted_ctx = largest_fitting({&ctx_range, 1}, fits_context);
        if (!fitted_ctx) return;

        format_max_ctx = std::max(format_max_ctx, *fitted_ctx);
        if (!is_resident && spec.placement.mode == SpillMode::gpu) {
            auto& gpu_max = gpu_floor_max_ctx_by_fmt[static_cast<std::size_t>(spec.format)];
            gpu_max = std::max(gpu_max, *fitted_ctx);
        }
        if (!spec.is_competitive ||
            (target.mode == CtxMode::fixed && *fitted_ctx != spec.cap_tokens)) {
            return;
        }
        const KvFormatFootprint& fmt_layout =
            footprint.kv_by_format[static_cast<std::size_t>(spec.format)];
        const int fitted_pages =
            is_resident ? checked::narrow<int>(checked::ceil_div(*fitted_ctx, fmt_layout.page_tokens))
                        : 0;
        if (is_resident && request.kv_resident_mode == KvResidentMode::auto_pick &&
            fitted_pages <= spec.min_res_pages) {
            return;
        }

        if (best.is_feasible) {
            const int cand_max_chunk =
                max_prefill_chunk_tokens(spec.variant.ple_io, *fitted_ctx);
            ChoiceUpperBound bound{};
            bound.max_ctx_tokens = *fitted_ctx;
            bound.min_profile_order = spec.profile_order;
            bound.can_beat_protected_work =
                request.pool_limits.has_value() || !best.selected.capacity.is_fully_resident ||
                best.pool.prefill_chunk_tokens < cand_max_chunk;
            bound.can_be_fully_resident =
                spec.placement.backing == ExpertBacking::none ||
                (spec.placement.is_elastic && spec.placement.mode == SpillMode::gpu &&
                 !spec.placement.uses_tier);
            bound.min_tier_order = spec.variant.tier_order;
            bound.can_promote_direct_elastic_gpu =
                request.spill_mode == SpillMode::auto_pick &&
                spec.placement.mode == SpillMode::gpu && spec.placement.is_elastic &&
                !spec.placement.uses_tier && spec.placement.backing == ExpertBacking::pinned_ram;
            bound.can_have_pinned_host_table =
                footprint.aux_mmap_bytes > 0 && spec.variant.ple_io == PleIoPreference::ram;
            bound.can_allow_direct_dispatch = true;
            bound.can_have_compact_drafter =
                spec.variant.drafter != nullptr && spec.variant.drafter->compact_tier >= 0;
            bound.can_have_vram_codebooks =
                spec.variant.drafter != nullptr && !spec.variant.drafter->host_codebooks;
            bound.must_use_kv_resident = is_resident;
            bound.min_working_set_order = spec.variant.working_set_order;
            bound.max_resident_experts = total_moe_experts;
            bound.min_vision_order = spec.variant.vision_order;
            bound.min_upgrade_order = spec.variant.upgrade_order;
            if (!can_outrank(bound, choice_rank(best.selected))) return;
        }

        int chosen_prefix = 0;
        PoolConfig protected_pool{};
        bool has_protected_pool = false;
        if (extra_slots > 0) {
            if (spec.is_coupled_hybrid) {
                const Interval prefix_range{0, extra_slots, false};
                const auto fits_prefix = [&](int prefix) {
                    return evaluate_candidate(spec.variant, spec.placement, build_inv(prefix),
                                              spec.format, spec.format_rank, *fitted_ctx, prefix,
                                              EvalMode::record_prepare, nullptr, nullptr,
                                              spec.probe_res_pages);
                };
                const auto winning_prefix = largest_fitting({&prefix_range, 1}, fits_prefix);
                if (!winning_prefix) return;
                chosen_prefix = *winning_prefix;
            } else {
                if (!evaluate_candidate(spec.variant, spec.placement, floor_inventory, spec.format,
                                        spec.format_rank, *fitted_ctx, 0, EvalMode::record_prepare,
                                        nullptr, &protected_pool, spec.probe_res_pages)) {
                    return;
                }
                has_protected_pool = true;
                const Interval prefix_range{1, extra_slots, true};
                const auto fits_prefix = [&](int prefix) {
                    return evaluate_candidate(spec.variant, spec.placement, build_inv(prefix),
                                              spec.format, spec.format_rank, *fitted_ctx, prefix,
                                              EvalMode::probe, &protected_pool, nullptr,
                                              spec.probe_res_pages);
                };
                const auto winning_prefix = largest_fitting({&prefix_range, 1}, fits_prefix);
                chosen_prefix = winning_prefix.value_or(0);
            }
        }

        const Inventory chosen_inv = chosen_prefix == 0 ? floor_inventory : build_inv(chosen_prefix);
        int chosen_res_pages = spec.probe_res_pages;
        if (is_resident && request.kv_resident_mode == KvResidentMode::auto_pick &&
            fitted_pages - 1 > spec.probe_res_pages) {
            const Interval win_range{spec.probe_res_pages, fitted_pages - 1, true};
            const auto fits_win = [&](int cand_pages) {
                return evaluate_candidate(spec.variant, spec.placement, chosen_inv, spec.format,
                                          spec.format_rank, *fitted_ctx, chosen_prefix,
                                          EvalMode::probe,
                                          has_protected_pool ? &protected_pool : nullptr, nullptr,
                                          cand_pages);
            };
            const auto fitted_win = largest_fitting({&win_range, 1}, fits_win);
            if (fitted_win) chosen_res_pages = *fitted_win;
        }

        evaluate_candidate(spec.variant, spec.placement, chosen_inv, spec.format, spec.format_rank,
                           *fitted_ctx, chosen_prefix, EvalMode::publish, nullptr, nullptr,
                           chosen_res_pages);
    }

    void search_formats(const PolicyVariant& variant, const ExpertPlacement& placement,
                        const CacheSchedule& schedule, const std::vector<kv::Format>& formats,
                        const CtxLimit& target, bool use_peers, std::size_t promoted_layers) {
        const DeviceSnapshot& primary = devices.front();
        const Inventory floor_inventory =
            measure_inventory(placement, footprint, schedule.prefix(0), host.page_bytes);
        const bool is_coupled_hybrid = placement.mode == SpillMode::hybrid &&
                                       !placement.is_elastic &&
                                       footprint.measure_hybrid_stage_bytes != nullptr;

        for (std::size_t format_rank = 0; format_rank < formats.size(); ++format_rank) {
            const kv::Format format = formats[format_rank];
            int& format_max_ctx = max_ctx_by_fmt[static_cast<std::size_t>(format)];
            const bool is_permitted =
                format_rank == 0 || (!request.is_kv_format_explicit && kv::is_auto_eligible(format));
            const std::size_t profile_order =
                add(mul(format_rank, variant.profile_order_stride), variant.profile_order);
            const auto check_competitive = [&](int cap_tokens) {
                return is_permitted &&
                       (!best.is_feasible || best.pool.kv.ctx_tokens < cap_tokens ||
                        profile_order <= best.selected.preference.profile_order);
            };
            int format_target_tokens = target.tokens;
            if (request.ctx.is_uncapped_auto() && footprint.max_position_embeddings <= 0) {
                const KvFormatFootprint& kv_fmt =
                    footprint.kv_by_format[static_cast<std::size_t>(format)];
                if (kv_fmt.page_tokens > 0 && kv_fmt.bytes_per_page() > 0) {
                    const int max_pages = std::numeric_limits<int>::max() / kv_fmt.page_tokens;
                    const int fit_pages =
                        kv_fmt.fitting_pages(primary.total_vram_bytes, max_pages);
                    format_target_tokens = std::max(
                        k_min_ctx_tokens, std::min(target.tokens, fit_pages * kv_fmt.page_tokens));
                }
            }

            if (request.kv_resident_mode != KvResidentMode::fixed) {
                search_candidate(CandidateSpec{.variant = variant,
                                               .placement = placement,
                                               .schedule = schedule,
                                               .format = format,
                                               .format_rank = format_rank,
                                               .profile_order = profile_order,
                                               .cap_tokens = format_target_tokens,
                                               .is_competitive =
                                                   check_competitive(format_target_tokens),
                                               .is_coupled_hybrid = is_coupled_hybrid},
                                 floor_inventory, target, format_max_ctx);
            }

            const KvFormatFootprint& fmt_layout =
                footprint.kv_by_format[static_cast<std::size_t>(format)];
            const bool can_kv_res = request.kv_resident_mode != KvResidentMode::off &&
                                    footprint.kv_resident.supported && !primary.is_unified_memory &&
                                    primary.facts.can_map_host_memory && !kv::is_sealed(format) &&
                                    is_kv_supported(fmt_layout);
            if (!can_kv_res) continue;

            const bool is_competitive = check_competitive(target.tokens);
            if (!is_competitive && format_max_ctx == target.tokens) continue;

            const int min_slots = request.is_max_batch_explicit ? request.max_batch_slots : 1;
            const int min_res_pages = kv_resident_min_pages(footprint.kv_resident, min_slots);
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
                const int reserve_pages =
                    (request.ctx.mode == CtxMode::fixed)
                        ? checked::narrow<int>(
                              checked::ceil_div(target.tokens, fmt_layout.page_tokens))
                        : probe_res_pages;
                const std::size_t kv_res_pin_bytes =
                    kv_resident_host_bytes_for(fmt_layout, reserve_pages, host.page_bytes);
                const std::size_t reserved_pin_bytes =
                    add(non_expert_pin_bytes(variant, true), kv_res_pin_bytes);
                const std::size_t base_expert_pin_bytes =
                    add(placement.fixed.host_bytes, placement.fixed.pinned_stage_bytes);
                if (reserved_pin_bytes > 0 && reserved_pin_bytes <= budget.host_pin_free_bytes &&
                    base_expert_pin_bytes > budget.host_pin_free_bytes - reserved_pin_bytes) {
                    AdjustedExperts adj = fit_spilled_experts_with_pin_reserve(
                        observed, devices, host, footprint, request, placement, use_peers,
                        promoted_layers, reserved_pin_bytes);
                    if (!adj.ok) continue;
                    adjusted_res_placement = std::move(adj.placement);
                    adjusted_res_schedule.emplace(adjusted_res_placement->cache_layers);
                    res_placement_ptr = &*adjusted_res_placement;
                    res_schedule_ptr = &*adjusted_res_schedule;
                }
            }

            const ExpertPlacement& res_placement = *res_placement_ptr;
            const CacheSchedule& res_schedule = *res_schedule_ptr;
            const Inventory res_floor_inventory =
                res_placement_ptr == &placement
                    ? floor_inventory
                    : measure_inventory(res_placement, footprint, res_schedule.prefix(0),
                                        host.page_bytes);
            const bool res_coupled_hybrid = res_placement.mode == SpillMode::hybrid &&
                                            !res_placement.is_elastic &&
                                            footprint.measure_hybrid_stage_bytes != nullptr;

            search_candidate(CandidateSpec{.variant = variant,
                                           .placement = res_placement,
                                           .schedule = res_schedule,
                                           .format = format,
                                           .format_rank = format_rank,
                                           .profile_order = profile_order,
                                           .cap_tokens = target.tokens,
                                           .probe_res_pages = probe_res_pages,
                                           .min_res_pages = min_res_pages,
                                           .is_competitive = is_competitive,
                                           .is_coupled_hybrid = res_coupled_hybrid},
                             res_floor_inventory, target, format_max_ctx);
        }
    }

    std::string validate_fixed_kv_resident(const DeviceSnapshot& primary,
                                           kv::Format preferred_format,
                                           std::span<const kv::Format> formats) const {
        if (request.kv_resident_tokens <= 0) return "--kv-resident tokens must be positive";
        if (!footprint.kv_resident.supported) {
            return "--kv-resident is not supported by this model family";
        }
        if (primary.is_unified_memory) {
            return "--kv-resident is not supported on unified-memory GPUs";
        }
        if (!primary.facts.can_map_host_memory) {
            return "--kv-resident requires CUDA mapped host memory (can_map_host_memory)";
        }
        if (request.is_kv_format_explicit && kv::is_sealed(request.kv_format)) {
            return "--kv-resident does not support sealed KV format " +
                   std::string(kv::name_of(request.kv_format));
        }
        kv::Format check_fmt = preferred_format;
        if (kv::is_sealed(check_fmt)) {
            for (const kv::Format fmt : formats) {
                if (!kv::is_sealed(fmt)) {
                    check_fmt = fmt;
                    break;
                }
            }
        }
        if (kv::is_sealed(check_fmt)) return "--kv-resident requires an unsealed KV format";
        const KvFormatFootprint& check_layout =
            footprint.kv_by_format[static_cast<std::size_t>(check_fmt)];
        const int min_slots = request.is_max_batch_explicit ? request.max_batch_slots : 1;
        const int min_pages = kv_resident_min_pages(footprint.kv_resident, min_slots);
        const int pt = std::max(1, check_layout.page_tokens);
        const int requested_pages =
            checked::narrow<int>(checked::ceil_div(request.kv_resident_tokens, pt));
        if (requested_pages < min_pages) {
            return "--kv-resident tokens (" + std::to_string(request.kv_resident_tokens) +
                   ") is below minimum required (" + std::to_string(min_pages * pt) + " tokens)";
        }
        return {};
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
                (request.lm_head_q6 && footprint.lm_head_q6_bytes > 0) ? footprint.lm_head_q6_bytes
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
            best.reject_reason = validate_fixed_kv_resident(primary, preferred_format, formats);
            if (!best.reject_reason.empty()) {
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
            case VisionPreference::resident: vision_modes.push_back(VisionMode::resident); break;
            case VisionPreference::dynamic: vision_modes.push_back(VisionMode::dynamic); break;
            case VisionPreference::off: vision_modes.push_back(VisionMode::off); break;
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
        std::vector<const spec::Placement*> drafter_choices;
        if (request.has_drafter) {
            for (const spec::Placement& draft : footprint.drafter.choices) {
                if (draft.device_bytes == 0 || draft.load_peak_bytes < draft.device_bytes ||
                    draft.max_neural_slots < 0) {
                    best.reject_reason = "invalid drafter placement";
                    return std::move(best);
                }
                drafter_choices.push_back(&draft);
            }
        }
        if (drafter_choices.empty()) drafter_choices.push_back(nullptr);
        std::array<std::vector<const spec::Placement*>, 2> drafter_choices_by_embed{};
        for (const spec::Placement* draft : drafter_choices) {
            if (draft == nullptr) {
                drafter_choices_by_embed[0].push_back(nullptr);
                drafter_choices_by_embed[1].push_back(nullptr);
            } else {
                drafter_choices_by_embed[draft->embed_on_host ? 1u : 0u].push_back(draft);
            }
        }
        if (drafter_choices_by_embed[0].empty()) drafter_choices_by_embed[0] = drafter_choices;
        if (drafter_choices_by_embed[1].empty()) drafter_choices_by_embed[1] = drafter_choices;

        if (request.moe_host_bytes && *request.moe_host_bytes > budget.host_pin_free_bytes) {
            best.reject_reason = "requested --moe-host-budget (" +
                                 format_gib(*request.moe_host_bytes) +
                                 " GiB) exceeds host pin budget (" +
                                 format_gib(budget.host_pin_free_bytes) + " GiB)";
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
            const bool has_resident_vision = vision_modes.front() == VisionMode::resident;
            const bool has_enabled_vision = vision_modes.front() != VisionMode::off;
            std::vector<weights::QuantFormat> drafter_formats;
            for (const spec::Placement* draft : drafter_choices) {
                if (draft == nullptr) continue;
                if (std::ranges::find(drafter_formats, draft->format) == drafter_formats.end()) {
                    drafter_formats.push_back(draft->format);
                }
            }
            const std::size_t drafter_format_stride =
                std::max<std::size_t>(1, drafter_formats.size());
            const std::size_t drafter_profile_stride = mul(drafter_format_stride, std::size_t{2});
            const std::size_t profile_order_stride =
                mul(has_enabled_vision ? std::size_t{2} : std::size_t{1}, drafter_profile_stride);
            const auto eval_policy = [&](bool repack, bool embed_host, PleIoPreference ple_mode,
                                         const spec::Placement* draft, VisionMode vision_mode,
                                         std::size_t profile_order, std::size_t working_set_order,
                                         std::size_t vision_order, std::size_t upgrade_order) {
                const PolicyVariant policy{draft,
                                           vision_mode,
                                           ple_mode,
                                           embed_host,
                                           repack,
                                           profile_order,
                                           profile_order_stride,
                                           working_set_order,
                                           vision_order,
                                           tier_order,
                                           upgrade_order,
                                           next_policy_index++};
                const std::size_t reserved_pin_bytes = non_expert_pin_bytes(policy);
                const std::size_t base_expert_pin_bytes =
                    add(base_placement.fixed.host_bytes, base_placement.fixed.pinned_stage_bytes);
                if (base_placement.backing == ExpertBacking::pinned_ram &&
                    reserved_pin_bytes > 0 && reserved_pin_bytes <= budget.host_pin_free_bytes &&
                    base_expert_pin_bytes > budget.host_pin_free_bytes - reserved_pin_bytes) {
                    const AdjustedExperts adjusted = fit_spilled_experts_with_pin_reserve(
                        observed, devices, host, footprint, request, base_placement, use_peers,
                        promoted_layers, reserved_pin_bytes);
                    if (!adjusted.ok) return;
                    const CacheSchedule adjusted_schedule(adjusted.placement.cache_layers);
                    search_formats(policy, adjusted.placement, adjusted_schedule, formats, target,
                                   use_peers, adjusted.promoted_layers);
                } else {
                    search_formats(policy, base_placement, base_schedule, formats, target,
                                   use_peers, promoted_layers);
                }
            };
            const std::size_t ple_n = ple_modes.size();
            const std::size_t embed_n = placement_embed_modes.size();
            const std::size_t repack_n = repack_modes.size();
            for (const VisionMode vision_mode : vision_modes) {
                const std::size_t vision_profile_order =
                    (vision_mode == VisionMode::off && has_enabled_vision) ? 1u : 0u;
                const std::size_t vision_ws_order =
                    (vision_mode == VisionMode::dynamic && has_resident_vision) ? 1u : 0u;
                for (std::size_t ple_idx = 0; ple_idx < ple_n; ++ple_idx) {
                    const PleIoPreference ple_mode = ple_modes[ple_idx];
                    for (std::size_t embed_idx = 0; embed_idx < embed_n; ++embed_idx) {
                        const bool embed_host = placement_embed_modes[embed_idx];
                        const auto& mode_choices =
                            drafter_choices_by_embed[embed_host ? 1u : 0u];
                        for (std::size_t repack_idx = 0; repack_idx < repack_n; ++repack_idx) {
                            const bool repack = repack_modes[repack_idx];
                            const std::size_t upgrade_order =
                                (base_placement.backing == ExpertBacking::none)
                                    ? ((ple_idx * embed_n + embed_idx) * repack_n + repack_idx)
                                    : ((ple_idx * repack_n + repack_idx) * embed_n + embed_idx);
                            std::vector<std::size_t> format_ws_counts(drafter_profile_stride, 0);
                            for (const spec::Placement* draft : mode_choices) {
                                std::size_t drafter_fmt_rank = 0;
                                std::size_t host_cb_order = 0;
                                if (draft != nullptr) {
                                    const auto it =
                                        std::ranges::find(drafter_formats, draft->format);
                                    drafter_fmt_rank =
                                        static_cast<std::size_t>(it - drafter_formats.begin());
                                    host_cb_order = draft->host_codebooks ? 1u : 0u;
                                }
                                const std::size_t drafter_profile_rank =
                                    add(mul(host_cb_order, drafter_format_stride),
                                        drafter_fmt_rank);
                                const std::size_t drafter_ws_rank =
                                    format_ws_counts[drafter_profile_rank]++;
                                const std::size_t profile_order =
                                    add(mul(vision_profile_order, drafter_profile_stride),
                                        drafter_profile_rank);
                                const std::size_t working_set_order = drafter_ws_rank;
                                eval_policy(repack, embed_host, ple_mode, draft, vision_mode,
                                            profile_order, working_set_order, vision_ws_order,
                                            upgrade_order);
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
                best.pool.kv.ctx_tokens == target.tokens &&
                best.selected.preference.profile_order == 0 &&
                best.selected.preference.working_set_order == 0 &&
                best.selected.preference.vision_order == 0 &&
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
            const auto& pin_reserve_drafters =
                drafter_choices_by_embed[(!embed_modes.empty() && embed_modes.front()) ? 1u : 0u];
            const std::size_t pin_headroom_reserve = sum_bytes({
                align_pin_bytes(footprint.aux_mmap_bytes),
                align_pin_bytes(footprint.aux_pinned_ram_bytes),
                (!embed_modes.empty() && embed_modes.front())
                    ? footprint.embed_host_bytes(host.page_bytes)
                    : std::size_t{0},
                (!pin_reserve_drafters.empty() && pin_reserve_drafters.front() != nullptr)
                    ? align_pin_bytes(pin_reserve_drafters.front()->pinned_host_bytes)
                    : std::size_t{0},
            });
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
                        const std::size_t min_promoted = choose_pin_headroom_promoted(
                            observed, devices, host, footprint, request, layout, mode, use_peers,
                            pin_headroom_reserve, budget.host_pin_free_bytes);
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
                best.kv_resident_disable_reason = KvDisableReason::unified_memory;
            } else if (!primary.facts.can_map_host_memory) {
                best.kv_resident_disable_reason = KvDisableReason::no_mapped_host_memory;
            } else if (kv::is_sealed(best.resolved_kv_format)) {
                best.kv_resident_disable_reason = KvDisableReason::sealed_unsupported;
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
                best.reject_reason +=
                    format_kv_fit_hint(max_ctx_by_fmt, preferred_format, target.tokens);
            }
            finalize_infeasible();
            return std::move(best);
        }
        apply_residency(best, footprint);
        if (best.has_spilled_experts && best.resolved_spill_mode == SpillMode::gpu) {
            best.spill_mode_fallback_reason = spill.fallback_reason;
        }
        best.gpu_floor_fits_reserved_kv =
            gpu_floor_max_ctx_by_fmt[static_cast<std::size_t>(best.resolved_kv_format)] >=
            best.pool.kv.ctx_tokens;
        return std::move(best);
    }
};

nlohmann::ordered_json layout_record_json(const MemoryPlan& plan, std::string_view stage,
                                          uint64_t generation) {
    using Json = nlohmann::ordered_json;
    const PoolConfig& pool = plan.pool;
    Json shape{{"ctx_tokens", pool.kv.ctx_tokens},
               {"kv_format", kv::name_of(plan.resolved_kv_format)},
               {"prefill_chunk_tokens", pool.prefill_chunk_tokens},
               {"pool_slots", pool.max_slots},
               {"checkpoint_slots", pool.checkpoint_slots},
               {"verify_rows", pool.max_spec_verify_rows},
               {"neural_slots", pool.neural_slots},
               {"suffix_slots", pool.suffix_slots},
               {"mapped_pages", pool.kv.initial_mapped_pages},
               {"reserved_pages", pool.kv.reserved_pages},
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

int reconcile_pages(const ReconcileInput& in) noexcept {
    const std::size_t eff_gran =
        std::max(in.vmm_granularity_bytes, in.kv_layout.vmm_grow_chunk_bytes);
    ReconcilePagesInput req{};
    req.planned_reserved_pages = in.planned_reserved_pages;
    req.initial_mapped_pages = in.initial_mapped_pages;
    req.is_auto_ctx = in.is_auto_ctx;
    req.free_vram_bytes = in.free_vram_bytes;
    req.steady_floor_bytes = in.steady_floor_bytes;
    req.cap_bytes = in.cap_bytes.value_or(0);
    req.has_cap = in.cap_bytes.has_value();
    req.observed_used_bytes = in.observed_used_bytes;
    req.elastic_reclaimable_bytes = in.elastic_reclaimable_bytes;
    req.host_pin_headroom_bytes = in.host_pin_headroom_bytes;
    req.host_ram_headroom_bytes = in.host_ram_headroom_bytes;
    req.kv = in.kv_layout.extent_input(
        in.initial_mapped_pages, eff_gran, in.uses_kv_resident, in.host_page_bytes,
        in.resident_pages, in.kv_resident.max_selected_blocks_per_row,
        in.kv_resident.sparse_block_tokens, in.max_step_rows, in.prefill_chunk_tokens);
    return mem::reconcile_pages(req);
}

std::size_t kv_resident_grow_vram_bytes(const MemoryPlan& plan, std::size_t vmm_granularity_bytes,
                                        const KvResidentCapability& kv_resident, int max_decode_m,
                                        std::size_t host_page_bytes) noexcept {
    const int floor_pages = std::max(1, plan.pool.kv.initial_mapped_pages);
    if (!plan.uses_kv_resident() || plan.pool.kv.reserved_pages <= floor_pages) return 0;
    const std::size_t eff_gran =
        std::max(vmm_granularity_bytes, plan.kv_layout.vmm_grow_chunk_bytes);
    const int step_rows = kv_resident_max_step_rows(plan.pool.max_spec_verify_rows, max_decode_m,
                                                    plan.pool.max_slots);
    const KvExtentInput kv_in = plan.kv_layout.extent_input(
        floor_pages, eff_gran, true, host_page_bytes, plan.resident_pages,
        kv_resident.max_selected_blocks_per_row, kv_resident.sparse_block_tokens, step_rows,
        std::max(1, plan.pool.prefill_chunk_tokens));
    const KvBytes phase = kv_phase_bytes(kv_in, static_cast<std::size_t>(plan.pool.kv.reserved_pages),
                                         static_cast<std::size_t>(floor_pages));
    return phase.valid ? phase.grow_vram_bytes : std::size_t{0};
}

PoolConfig pick_pool(const PoolLimits& limits, const MemoryPlan& plan, int prefill_chunk_tokens,
                     FunctionRef<bool(const PoolConfig&)> accepts, bool prepare_only) {
    const int page_tokens = plan.pool.kv.page_tokens > 0
                                ? plan.pool.kv.page_tokens
                                : (plan.kv_layout.page_tokens > 0 ? plan.kv_layout.page_tokens : 16);
    const int existing_tail = std::max(0, plan.pool.kv.tail_pages);
    const int base_pages =
        existing_tail > 0 && plan.pool.kv.reserved_pages > existing_tail
            ? (plan.pool.kv.reserved_pages - existing_tail)
            : plan.pool.kv.reserved_pages;
    const bool is_growing = plan.pool.kv.initial_mapped_pages < plan.pool.kv.reserved_pages;
    const int base_initial =
        is_growing ? std::min(plan.pool.kv.initial_mapped_pages, base_pages) : base_pages;
    const int base_floor =
        plan.pool.kv.floor_pages > 0 ? std::min(plan.pool.kv.floor_pages, base_initial)
                                     : base_initial;
    const int seal_tail_if_ckpt =
        existing_tail > 0
            ? existing_tail
            : kv::checkpoint_tail_pages(
                  plan.resolved_kv_format,
                  kv::is_sealed(plan.resolved_kv_format) && limits.checkpoint_slots > 0 &&
                      limits.target_checkpoint_slots > 0,
                  page_tokens);
    PoolGeometry base_geom{};
    base_geom.ctx_tokens = plan.pool.kv.ctx_tokens;
    base_geom.page_tokens = page_tokens;
    base_geom.reserved_pages = base_pages;
    base_geom.initial_mapped_pages = base_initial;
    base_geom.floor_pages = base_floor;
    base_geom.tail_pages = 0;
    return fit_pool_config(
        limits, plan, base_geom, seal_tail_if_ckpt, !is_growing, prefill_chunk_tokens,
        plan.selected.id.path.has_drafter || plan.drafter_placement.has_value(),
        [&](const PoolConfig& candidate) { return !accepts || accepts(candidate); },
        prepare_only ? PoolFitMode::prepare_only : PoolFitMode::full);
}

MemoryPlan plan(std::span<const DeviceSnapshot> devices, const HostSnapshot& host,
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
        return Planner(devices, host, footprint, request).choose(*format);
    } catch (const std::overflow_error& err) {
        result.reject_reason = err.what();
        result.refusal.status = FitStatus::overflow;
    } catch (const std::invalid_argument& err) {
        result.reject_reason = err.what();
        result.refusal.status = FitStatus::invalid;
    }
    return result;
}

std::string format_layout(const MemoryPlan& plan, std::string_view stage, uint64_t generation,
                          std::span<const Backing> arenas, const Account& account) {
    nlohmann::ordered_json json = layout_record_json(plan, stage, generation);
    json["observed_owned_bytes"] = account.owned_bytes;
    json["observed_pending_bytes"] = account.pending_bytes;
    nlohmann::ordered_json arenas_json = nlohmann::ordered_json::array();
    for (const Backing& arena : arenas) {
        if (arena.base && arena.bytes) {
            arenas_json.push_back({{"id", reinterpret_cast<std::uintptr_t>(arena.base)},
                                   {"bytes", arena.bytes}});
        }
    }
    json["arenas"] = std::move(arenas_json);
    return json.dump();
}

std::string format_plan(const MemoryPlan& plan, bool as_json) {
    if (as_json) {
        nlohmann::ordered_json json;
        json["is_feasible"] = plan.is_feasible;
        json["layout_v1"] = layout_record_json(plan, "preview", 0);
        if (plan.drafter_placement) {
            const spec::Placement& draft = *plan.drafter_placement;
            json["drafter_placement"] = {{"format", weights::name_of(draft.format)},
                                         {"codebook_format", weights::name_of(draft.codebook_format)},
                                         {"host_codebooks", draft.host_codebooks},
                                         {"embed_on_host", draft.embed_on_host},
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
        json["vision_mode"] = gpu::name_of(plan.vision_mode);
        json["fitted_ctx_tokens"] = plan.pool.kv.ctx_tokens;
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
        json["resolved_ple_io"] = seppia::name_of(plan.resolved_ple_io);
        json["ple_host_ram_bytes"] = plan.ple_host_ram_bytes;
        json["kv_reserved_pages"] = plan.pool.kv.reserved_pages;
        json["kv_initial_mapped_pages"] = plan.pool.kv.initial_mapped_pages;
        json["kv_floor_pages"] = plan.pool.kv.floor_pages;
        json["resident_pages"] = plan.resident_pages;
        json["kv_resident_disable_reason"] = name_of(plan.kv_resident_disable_reason);
        json["kv_elastic_reclaimable_bytes"] = plan.kv_elastic_reclaimable_bytes;
        json["checkpoint_slots"] = plan.pool.checkpoint_slots;
        json["recommended_max_slots"] = plan.recommended_max_slots;
        json["host_kv_budget_bytes"] = plan.host_kv_budget_bytes;
        json["host_kv_disable_reason"] = name_of(plan.host_kv_disable_reason);
        json["is_wddm"] = plan.is_wddm;
        json["vmm_ram_parking"] = plan.vmm_ram_parking;
        json["host_pin_limit_bytes"] = plan.host_pin_limit_bytes;
        json["runtime_pin_overhead_bytes"] = plan.runtime_pin_overhead_bytes;
        json["resolved_spill_mode"] = seppia::name_of(plan.resolved_spill_mode);
        json["has_spilled_experts"] = plan.has_spilled_experts;
        json["allow_dual_dispatch"] = plan.allow_dual_dispatch;
        json["spill_mode_fallback_reason"] = plan.spill_mode_fallback_reason;
        if (plan.spec_plan) {
            const SpecPlanSummary& spec = *plan.spec_plan;
            json["spec"] = {{"kind", std::string(spec::name_of(spec.kind))},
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
           " ctx=" + std::to_string(plan.pool.kv.ctx_tokens) +
           " embed_host=" + (plan.is_embed_host ? "on" : "off") +
           " dense_fp8_repack=" + (plan.dense_fp8_repack ? "on" : "off") +
           " vision=" + std::string(gpu::name_of(plan.vision_mode)) +
           " rec_max_slots=" + std::to_string(plan.recommended_max_slots);
    if (!plan.is_feasible && plan.refusal.shortfall_bytes > 0) {
        out += " shortfall=" + format_mib(plan.refusal.shortfall_bytes) + " MiB";
    }
    if (plan.lm_head_q6) out += " lm_head_q6=on";
    if (plan.uses_kv_resident()) out += " kv_resident=" + std::to_string(plan.resident_pages) + "p";
    if (plan.has_spilled_experts) {
        out += " spill_mode=" + std::string(seppia::name_of(plan.resolved_spill_mode)) +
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
        } else if (spec.kind == spec::Kind::none) {
            out += spec.is_auto ? "off" : "off (user)";
        } else {
            out += std::string(spec::name_of(spec.kind));
        }
        out += "\n";
    }
    out += "  host_ram: expert_pinned=" + format_gib(plan.expert_ram_bytes) + " GiB";
    if (plan.expert_mmap_bytes > 0) {
        out += ", expert_mmap=" + format_gib(plan.expert_mmap_bytes) +
               " GiB (disjoint_off_gpu=" + format_gib(plan.expert_disjoint_host_bytes) + " GiB)";
    }
    out += ", kv_budget=" + format_gib(plan.host_kv_budget_bytes) + " GiB";
    const std::string_view host_disable = name_of(plan.host_kv_disable_reason);
    if (plan.host_kv_budget_bytes == 0 && !host_disable.empty()) {
        out += " (";
        out += host_disable;
        out += ")";
    }
    if (plan.resolved_ple_io != PleIoPreference::auto_pick || plan.ple_host_ram_bytes > 0) {
        out += ", ple=" + format_gib(plan.ple_host_ram_bytes) + " GiB (" +
               std::string(seppia::name_of(plan.resolved_ple_io)) + ")";
    }
    out += "\n";
    const std::string bandwidth_str = gpu::format_bandwidth(plan.mem_bw_gbps);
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

}  // namespace seppia::mem
