#include "core/os.h"
#include "core/parse.h"
#include "gpu/layout.h"
#include "seppia/vram.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace seppia::gpu {
inline namespace v084 {

namespace {

constexpr std::size_t k_mib = std::size_t{1} << 20;
constexpr std::size_t k_gib = std::size_t{1} << 30;
constexpr std::size_t k_vmm_gran_bytes = std::size_t{2} << 20;
constexpr std::size_t k_spilled_vmm_plane_rounding_bytes = 2 * k_vmm_gran_bytes;
constexpr std::size_t k_spilled_hybrid_min_floor_bytes = std::size_t{1536} * k_mib;
constexpr std::size_t k_spill_moe_pin_overhead_bytes = std::size_t{64} * k_mib;
constexpr std::size_t k_drafter_pin_overhead_bytes = std::size_t{16} * k_mib;
constexpr std::size_t k_ple_ring_pin_overhead_bytes = std::size_t{32} * k_mib;
constexpr std::size_t k_park_stage_pin_overhead_bytes = std::size_t{16} * k_mib;
constexpr std::size_t k_load_runtime_rss_bytes = std::size_t{1792} * k_mib;
constexpr int k_min_ctx_tokens = 16;

constexpr std::size_t compute_runtime_pin_overhead_bytes(const ModelFootprint& fp,
                                                         const PlanRequest& req,
                                                         bool has_spilled_or_elastic_moe,
                                                         bool is_unified_memory) noexcept {
    if (is_unified_memory) return 0;
    std::size_t total = 0;
    if (has_spilled_or_elastic_moe) total = vram::sat_add(total, k_spill_moe_pin_overhead_bytes);
    if (req.has_drafter) total = vram::sat_add(total, k_drafter_pin_overhead_bytes);
    if (fp.aux_mmap_bytes > 0) total = vram::sat_add(total, k_ple_ring_pin_overhead_bytes);
    if (fp.supports_tier_parking && req.kv_host_mode != tier::HostMode::disabled) {
        total = vram::sat_add(total, k_park_stage_pin_overhead_bytes);
    }
    return total;
}
constexpr int k_default_kv_floor_tokens = 2048;
constexpr int k_default_max_startable_cap_tokens = 512000;

constexpr std::size_t ceil_div_size(std::size_t a, std::size_t b) noexcept {
    if (b == 0 || a == 0) return 0;
    return (a - 1) / b + 1;
}

constexpr std::size_t align_down_size(std::size_t a, std::size_t align) noexcept {
    if (align == 0) return a;
    return (a / align) * align;
}

std::string format_mib(std::size_t bytes) {
    char buf[32]{};
    const double mib = static_cast<double>(bytes) / static_cast<double>(k_mib);
    std::snprintf(buf, sizeof(buf), "%.1f", mib);
    return buf;
}

std::string format_gib(std::size_t bytes) {
    char buf[32]{};
    const double gib = static_cast<double>(bytes) / static_cast<double>(k_gib);
    std::snprintf(buf, sizeof(buf), "%.2f", gib);
    return buf;
}

std::size_t find_reclaim_bytes(const PlanRequest& req, int device_id) noexcept {
    for (const auto& [dev, bytes] : req.reclaim_bytes) {
        if (dev == device_id) return bytes;
    }
    return 0;
}

std::size_t os_tier_floor_bytes(const DeviceSnapshot& snap, bool has_spilled_moe,
                                bool use_hybrid_spill_floor) noexcept {
    const std::size_t total = snap.total_vram_bytes;
    if (snap.is_unified_memory) {
        std::size_t base = 700 * k_mib;
        if (total <= (std::size_t{17} << 29)) base = 480 * k_mib;
        else if (total <= (std::size_t{25} << 29)) base = 550 * k_mib;
        const std::size_t late = has_spilled_moe ? (256 * k_mib) : 0;
        return vram::sat_add(base, late);
    }
    if (snap.is_wddm) {
        std::size_t base = 448 * k_mib;
        if (total >= 15 * k_gib) base = 1280 * k_mib;
        else if (total >= (std::size_t{19} << 29)) base = 960 * k_mib;
        else if (total >= (std::size_t{11} << 29)) base = 640 * k_mib;
        const std::size_t late =
            has_spilled_moe ? (use_hybrid_spill_floor ? (256 * k_mib) : (192 * k_mib)) : 0;
        const std::size_t floor_b = vram::sat_add(base, late);
        if (has_spilled_moe && use_hybrid_spill_floor && total >= 15 * k_gib) {
            return std::max(floor_b, k_spilled_hybrid_min_floor_bytes);
        }
        return floor_b;
    }
    return 0;
}

constexpr std::size_t spilled_layer_vmm_overhead_bytes(const ModelFootprint& fp) noexcept {
    return std::max(fp.vmm_plane_overhead_per_layer_bytes, k_spilled_vmm_plane_rounding_bytes);
}

struct CardBudget {
    std::size_t base_free_bytes = 0;
    std::size_t reclaim_bytes = 0;
    std::size_t floor_bytes = 0;
    std::size_t usable_bytes = 0;
};

CardBudget compute_card_budget(const DeviceSnapshot& snap, const HostSnapshot& host,
                               std::size_t reclaim_bytes, std::size_t cap_bytes,
                               std::optional<std::size_t> reserve_override,
                               bool has_spilled_moe, bool use_hybrid_spill_floor) noexcept {
    const std::size_t clamped_nvml = std::min(snap.nvml_free_bytes, snap.total_vram_bytes);
    const std::size_t raw_free =
        snap.has_nvml_free ? std::min(snap.cuda_free_bytes, clamped_nvml) : snap.cuda_free_bytes;
    const std::size_t base_free =
        snap.is_unified_memory ? std::min(raw_free, host.mem.effective_available_bytes())
                               : raw_free;
    const std::size_t hw_bytes = vram::sat_add(base_free, reclaim_bytes);
    const std::size_t os_floor =
        reserve_override.has_value()
            ? *reserve_override
            : std::max(vram::safety_bytes(hw_bytes),
                       os_tier_floor_bytes(snap, has_spilled_moe, use_hybrid_spill_floor));

    CardBudget out{};
    out.base_free_bytes = base_free;
    out.reclaim_bytes = reclaim_bytes;
    out.usable_bytes = vram::usable_with_floor(hw_bytes, os_floor, cap_bytes);
    out.floor_bytes = os_floor;
    return out;
}

std::string validate_inputs(std::span<const DeviceSnapshot> devices, const ModelFootprint& fp,
                            const PlanRequest& req) {
    if (devices.empty()) return "no CUDA devices provided";
    if (static_cast<std::size_t>(req.kv_format) >= kv::k_format_count ||
        static_cast<std::size_t>(fp.default_kv_format) >= kv::k_format_count) {
        return "invalid KV format";
    }
    if (fp.drafter.max_neural_slots < 0 ||
        fp.drafter.storage.minimum_bytes > fp.drafter.storage.preferred_bytes ||
        fp.prefill.minimum_bytes > fp.prefill.preferred_bytes) {
        return "invalid working set";
    }
    std::unordered_set<int> dev_ids;
    for (const DeviceSnapshot& d : devices) {
        if (d.device_id < 0) return "negative device_id";
        if (!dev_ids.insert(d.device_id).second) {
            return "duplicate device_id " + std::to_string(d.device_id);
        }
        if (d.cuda_free_bytes > d.total_vram_bytes) {
            return "device " + std::to_string(d.device_id) + ": cuda_free_bytes exceeds total_vram_bytes";
        }
    }
    std::unordered_set<int> peer_seen;
    for (int pid : req.peer_gpu_ids) {
        if (pid == devices[0].device_id) {
            return "peer_gpu_ids cannot contain primary device " + std::to_string(pid);
        }
        if (!dev_ids.contains(pid)) {
            return "peer_gpu_ids references unknown device " + std::to_string(pid);
        }
        if (!peer_seen.insert(pid).second) {
            return "duplicate peer_gpu_id " + std::to_string(pid);
        }
    }
    std::unordered_set<int> reclaim_seen;
    for (const auto& [dev_id, bytes] : req.reclaim_bytes) {
        if (!reclaim_seen.insert(dev_id).second) {
            return "duplicate reclaim_bytes entry for device " + std::to_string(dev_id);
        }
        const auto it = std::find_if(devices.begin(), devices.end(),
                                     [dev_id](const DeviceSnapshot& d) { return d.device_id == dev_id; });
        if (it == devices.end()) {
            return "reclaim_bytes references unknown device " + std::to_string(dev_id);
        }
        if (bytes > it->total_vram_bytes) {
            return "reclaim_bytes for device " + std::to_string(dev_id) + " exceeds total_vram_bytes";
        }
    }
    if (req.ctx.tokens < k_min_ctx_tokens) return "ctx.tokens must be >= 16";
    if (req.max_batch_slots < 1) return "max_batch_slots must be >= 1";
    if (req.max_decode_m < 1) return "max_decode_m must be >= 1";
    if (req.kv_pool_tokens.has_value() && *req.kv_pool_tokens < k_min_ctx_tokens) {
        return "kv_pool_tokens must be >= 16";
    }
    if (req.kv_pool_floor_tokens < 0) return "kv_pool_floor_tokens must be non-negative";
    if (req.kv_pool_tokens.has_value() && req.kv_pool_floor_tokens > *req.kv_pool_tokens) {
        return "kv_pool_floor_tokens exceeds kv_pool_tokens";
    }
    for (const LayerExpertFootprint& l : fp.moe_layers) {
        if (l.experts <= 0 || l.top_k < 0 || l.top_k > l.experts) {
            return "invalid MoE layer footprint on layer " + std::to_string(l.layer);
        }
        if (!std::isfinite(l.slot_weight) || l.slot_weight <= 0.0f) {
            return "invalid MoE slot_weight on layer " + std::to_string(l.layer);
        }
    }
    return {};
}

bool is_kv_supported(const KvFormatFootprint& kvf) noexcept {
    return kvf.page_tokens > 0 && kvf.bytes_per_page() > 0;
}

std::optional<kv::Format> resolve_kv_format(const ModelFootprint& fp, const PlanRequest& req,
                                            std::string& err_out) {
    const auto idx_of = [](kv::Format f) noexcept { return static_cast<std::size_t>(f); };
    if (!req.is_kv_format_explicit && fp.prefer_default_kv_format &&
        is_kv_supported(fp.kv_by_format[idx_of(fp.default_kv_format)])) {
        return fp.default_kv_format;
    }
    if (is_kv_supported(fp.kv_by_format[idx_of(req.kv_format)])) return req.kv_format;
    if (req.is_kv_format_explicit) {
        std::string supported;
        for (std::size_t i = 0; i < kv::k_format_count; ++i) {
            if (!is_kv_supported(fp.kv_by_format[i])) continue;
            if (!supported.empty()) supported += ", ";
            supported += kv::name_of(static_cast<kv::Format>(i));
        }
        err_out = "requested kv format '" + std::string(kv::name_of(req.kv_format)) +
                  "' is unsupported by model (supported: " +
                  (supported.empty() ? std::string("none") : supported) + ")";
        return std::nullopt;
    }
    const kv::Format fb = fp.kv_fallback[idx_of(req.kv_format)];
    if (idx_of(fb) < kv::k_format_count && is_kv_supported(fp.kv_by_format[idx_of(fb)])) return fb;
    if (is_kv_supported(fp.kv_by_format[idx_of(fp.default_kv_format)])) return fp.default_kv_format;
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        if (is_kv_supported(fp.kv_by_format[i])) return static_cast<kv::Format>(i);
    }
    err_out = "model footprint declares no supported KV format";
    return std::nullopt;
}

int compute_min_live_slots(const LayerExpertFootprint& l, int max_decode_m,
                           SpillMode spill_mode) noexcept {
    if (spill_mode == SpillMode::hybrid) return 0;
    if (l.experts <= 1 || l.top_k <= 0) return 0;
    const std::size_t want =
        static_cast<std::size_t>(max_decode_m) * static_cast<std::size_t>(l.top_k);
    return static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(l.experts - 1), want));
}

int compute_reclaim_floor_slots(const LayerExpertFootprint& l, int max_decode_m,
                                SpillMode spill_mode) noexcept {
    if (l.experts <= 1 || l.top_k <= 0) return 0;
    if (spill_mode == SpillMode::hybrid) return std::min(l.experts - 1, l.top_k);
    return compute_min_live_slots(l, max_decode_m, SpillMode::gpu);
}

struct SpillModeDecision {
    SpillMode mode = SpillMode::gpu;
    std::string fallback_reason;
    std::string reject_reason;
};

SpillModeDecision resolve_pre_spill_mode(const DeviceSnapshot& primary, const HostSnapshot& host,
                                         const ModelFootprint& fp, const PlanRequest& req) {
    SpillModeDecision out{};
    if (primary.is_unified_memory) {
        out.reject_reason =
            "spilled MoE experts are unsupported on unified-memory GPUs (all experts must fit resident)";
        return out;
    }
    if (req.spill_mode == SpillMode::gpu) {
        out.mode = SpillMode::gpu;
        return out;
    }
    std::string ineligible;
    if (!fp.supports_cpu_miss_compute) {
        ineligible = "model MoE format does not support CPU-in-place miss compute";
    } else if (!host.supports_avx2) {
        ineligible = "host CPU lacks AVX2 support for hybrid spilled MoE";
    } else if (host.usable_physical_cores < 4) {
        ineligible = "host has fewer than 4 usable physical CPU cores (" +
                     std::to_string(host.usable_physical_cores) + ")";
    } else if (req.has_dynamic_moe_lora) {
        ineligible = "dynamic MoE LoRA is active";
    }
    if (ineligible.empty()) {
        out.mode = SpillMode::hybrid;
        return out;
    }
    if (req.spill_mode == SpillMode::hybrid) {
        out.reject_reason = "requested --spill-mode hybrid unavailable: " + ineligible;
        return out;
    }
    out.mode = SpillMode::gpu;
    out.fallback_reason = std::move(ineligible);
    return out;
}

void distribute_weighted_slots(std::span<const std::size_t> unplaced, const ModelFootprint& fp,
                               std::vector<LayerExpertPlan>& layers_out,
                               std::size_t& rem_vram, bool allow_promote_to_full = true) {
    const std::size_t layer_vmm_overhead = spilled_layer_vmm_overhead_bytes(fp);
    if (allow_promote_to_full) {
        for (std::size_t idx : unplaced) {
            const LayerExpertFootprint& l = fp.moe_layers[idx];
            LayerExpertPlan& lp = layers_out[idx];
            if (!l.is_resident_preferred || lp.primary_vram_slots >= l.experts) continue;
            const std::size_t full_b =
                vram::mul_div_floor(static_cast<std::size_t>(l.experts), l.expert_slab_bytes, 1);
            const std::size_t paid_b = vram::sat_add(
                vram::mul_div_floor(static_cast<std::size_t>(lp.primary_vram_slots),
                                    l.expert_slab_bytes, 1),
                layer_vmm_overhead);
            const std::size_t extra_need = vram::sat_sub(full_b, paid_b);
            const std::size_t extra_refund = vram::sat_sub(paid_b, full_b);
            std::size_t other_topk_reserve = 0;
            for (std::size_t j : unplaced) {
                if (j == idx) continue;
                const LayerExpertFootprint& lj = fp.moe_layers[j];
                const LayerExpertPlan& lpj = layers_out[j];
                if (lpj.primary_vram_slots >= lj.experts) continue;
                const int want_s =
                    std::max(0, std::min(lj.top_k, lj.experts) - lpj.primary_vram_slots);
                other_topk_reserve = vram::sat_add(
                    other_topk_reserve,
                    vram::mul_div_floor(static_cast<std::size_t>(want_s), lj.expert_slab_bytes, 1));
            }
            if (extra_need <= rem_vram) {
                const std::size_t after = vram::sat_add(rem_vram - extra_need, extra_refund);
                if (after >= other_topk_reserve) {
                    lp.fetch_scratch_slots = 0;
                    lp.primary_vram_slots = l.experts;
                    rem_vram = after;
                }
            }
        }
    }
    const auto slot_cap_of = [&](const LayerExpertFootprint& l, const LayerExpertPlan& lp) noexcept {
        return allow_promote_to_full ? l.experts
                                     : std::max(lp.primary_vram_slots, std::max(0, l.experts - 1));
    };

    std::map<uint16_t, std::vector<std::size_t>> classes;
    for (std::size_t idx : unplaced) {
        const LayerExpertFootprint& l = fp.moe_layers[idx];
        const LayerExpertPlan& lp = layers_out[idx];
        if (lp.primary_vram_slots < slot_cap_of(l, lp)) {
            classes[l.size_class_id].push_back(idx);
        }
    }
    if (classes.empty()) return;

    struct ClassInfo {
        std::vector<std::size_t> members;
        double weight = 0.0;
        std::size_t cap_bytes = 0;
        std::size_t budget_bytes = 0;
        bool is_fixed = false;
    };
    std::vector<ClassInfo> cls_list;
    cls_list.reserve(classes.size());
    for (auto& [cid, members] : classes) {
        (void)cid;
        ClassInfo ci{};
        ci.members = std::move(members);
        for (std::size_t idx : ci.members) {
            const LayerExpertFootprint& l = fp.moe_layers[idx];
            const LayerExpertPlan& lp = layers_out[idx];
            const int rem_cap_slots = std::max(0, slot_cap_of(l, lp) - lp.primary_vram_slots);
            ci.weight += static_cast<double>(l.slot_weight) * static_cast<double>(l.expert_slab_bytes);
            ci.cap_bytes = vram::sat_add(
                ci.cap_bytes,
                vram::mul_div_floor(static_cast<std::size_t>(rem_cap_slots), l.expert_slab_bytes, 1));
        }
        cls_list.push_back(std::move(ci));
    }

    std::size_t unalloc_bytes = rem_vram;
    for (;;) {
        double sum_w = 0.0;
        for (const ClassInfo& ci : cls_list) {
            if (!ci.is_fixed) sum_w += ci.weight;
        }
        if (sum_w <= 0.0 || unalloc_bytes == 0) break;
        bool clamped = false;
        for (ClassInfo& ci : cls_list) {
            if (ci.is_fixed) continue;
            const double share = static_cast<double>(unalloc_bytes) * (ci.weight / sum_w);
            if (share >= static_cast<double>(ci.cap_bytes)) {
                ci.budget_bytes = ci.cap_bytes;
                ci.is_fixed = true;
                unalloc_bytes = vram::sat_sub(unalloc_bytes, ci.cap_bytes);
                clamped = true;
            }
        }
        if (!clamped) {
            double rem_w = sum_w;
            std::size_t rem_b = unalloc_bytes;
            for (ClassInfo& ci : cls_list) {
                if (ci.is_fixed) continue;
                const std::size_t share = std::min(
                    ci.cap_bytes,
                    static_cast<std::size_t>(static_cast<double>(rem_b) * (ci.weight / rem_w)));
                ci.budget_bytes = share;
                rem_b = vram::sat_sub(rem_b, share);
                rem_w -= ci.weight;
                if (rem_w <= 0.0) break;
            }
            break;
        }
    }

    for (const ClassInfo& ci : cls_list) {
        const std::size_t k = ci.members.size();
        if (k == 0 || ci.budget_bytes == 0) continue;
        const std::size_t base_slab = fp.moe_layers[ci.members[0]].expert_slab_bytes;
        if (base_slab == 0) continue;
        bool uniform_slab = true;
        for (std::size_t j = 1; j < k; ++j) {
            if (fp.moe_layers[ci.members[j]].expert_slab_bytes != base_slab) {
                uniform_slab = false;
                break;
            }
        }
        if (uniform_slab) {
            const std::size_t add_slots = ci.budget_bytes / base_slab;
            if (add_slots == 0) continue;
            std::vector<int> base_slots(k, 0);
            std::vector<int> lo(k, 0);
            std::vector<int> hi(k, 0);
            std::size_t base_sum = 0;
            for (std::size_t j = 0; j < k; ++j) {
                const LayerExpertFootprint& l = fp.moe_layers[ci.members[j]];
                const LayerExpertPlan& lp = layers_out[ci.members[j]];
                base_slots[j] = lp.primary_vram_slots;
                base_sum += static_cast<std::size_t>(base_slots[j]);
                lo[j] = base_slots[j];
                hi[j] = slot_cap_of(l, lp);
            }
            const std::size_t total_slots = base_sum + add_slots;
            std::size_t lo_sum = base_sum;
            for (std::size_t j = 0; j < k; ++j) {
                if (lo[j] == 0 && total_slots >= k && hi[j] >= 1 && lo_sum < total_slots) {
                    lo[j] = 1;
                    ++lo_sum;
                }
            }
            if (lo_sum > total_slots) lo = base_slots;

            std::vector<int> slots(k, 0);
            std::vector<bool> fixed(k, false);
            std::vector<double> exact(k, 0.0);
            std::size_t rem_slots = total_slots;
            for (;;) {
                double sum_w = 0.0;
                for (std::size_t j = 0; j < k; ++j) {
                    if (!fixed[j]) sum_w += static_cast<double>(fp.moe_layers[ci.members[j]].slot_weight);
                }
                if (sum_w <= 0.0) break;
                bool clamped = false;
                for (std::size_t j = 0; j < k; ++j) {
                    if (fixed[j]) continue;
                    exact[j] = static_cast<double>(rem_slots) *
                               static_cast<double>(fp.moe_layers[ci.members[j]].slot_weight) / sum_w;
                    if (exact[j] < static_cast<double>(lo[j])) {
                        slots[j] = lo[j];
                        fixed[j] = true;
                        rem_slots = vram::sat_sub(rem_slots, static_cast<std::size_t>(lo[j]));
                        clamped = true;
                    } else if (exact[j] > static_cast<double>(hi[j])) {
                        slots[j] = hi[j];
                        fixed[j] = true;
                        rem_slots = vram::sat_sub(rem_slots, static_cast<std::size_t>(hi[j]));
                        clamped = true;
                    }
                }
                if (!clamped) break;
            }
            std::size_t assigned_unfixed = 0;
            for (std::size_t j = 0; j < k; ++j) {
                if (fixed[j]) continue;
                const int fl = std::clamp(static_cast<int>(std::floor(exact[j])), lo[j], hi[j]);
                slots[j] = fl;
                assigned_unfixed += static_cast<std::size_t>(fl);
            }
            std::size_t extra = vram::sat_sub(rem_slots, assigned_unfixed);
            while (extra > 0) {
                std::size_t best = k;
                double best_rem = -1.0;
                for (std::size_t j = 0; j < k; ++j) {
                    if (fixed[j] || slots[j] >= hi[j]) continue;
                    const double frac = exact[j] - static_cast<double>(slots[j]);
                    if (best == k || frac > best_rem + 1e-12 ||
                        (std::abs(frac - best_rem) <= 1e-12 &&
                         fp.moe_layers[ci.members[j]].layer < fp.moe_layers[ci.members[best]].layer)) {
                        best = j;
                        best_rem = frac;
                    }
                }
                if (best == k) break;
                ++slots[best];
                --extra;
            }
            for (std::size_t j = 0; j < k; ++j) {
                const std::size_t idx = ci.members[j];
                const LayerExpertFootprint& l = fp.moe_layers[idx];
                LayerExpertPlan& lp = layers_out[idx];
                const int add = std::max(0, slots[j] - lp.primary_vram_slots);
                const std::size_t cost =
                    vram::mul_div_floor(static_cast<std::size_t>(add), l.expert_slab_bytes, 1);
                if (add > 0 && cost <= rem_vram) {
                    lp.primary_vram_slots += add;
                    rem_vram -= cost;
                    if (lp.primary_vram_slots >= l.experts) {
                        lp.fetch_scratch_slots = 0;
                        lp.primary_vram_slots = l.experts;
                        rem_vram = vram::sat_add(rem_vram, layer_vmm_overhead);
                    }
                }
            }
        } else {
            double sum_w = 0.0;
            for (std::size_t idx : ci.members) {
                sum_w += static_cast<double>(fp.moe_layers[idx].slot_weight);
            }
            if (sum_w <= 0.0) continue;
            for (std::size_t idx : ci.members) {
                const LayerExpertFootprint& l = fp.moe_layers[idx];
                LayerExpertPlan& lp = layers_out[idx];
                if (l.expert_slab_bytes == 0) continue;
                const int hi = std::max(0, slot_cap_of(l, lp) - lp.primary_vram_slots);
                const std::size_t share_b = static_cast<std::size_t>(
                    static_cast<double>(ci.budget_bytes) *
                    (static_cast<double>(l.slot_weight) / sum_w));
                const int add = static_cast<int>(
                    std::min<std::size_t>(static_cast<std::size_t>(hi), share_b / l.expert_slab_bytes));
                const std::size_t cost =
                    vram::mul_div_floor(static_cast<std::size_t>(add), l.expert_slab_bytes, 1);
                if (add > 0 && cost <= rem_vram) {
                    lp.primary_vram_slots += add;
                    rem_vram -= cost;
                    if (lp.primary_vram_slots >= l.experts) {
                        lp.fetch_scratch_slots = 0;
                        lp.primary_vram_slots = l.experts;
                        rem_vram = vram::sat_add(rem_vram, layer_vmm_overhead);
                    }
                }
            }
        }
    }

    for (;;) {
        std::size_t best_idx = unplaced.size();
        double best_score = -1.0;
        for (std::size_t pos = 0; pos < unplaced.size(); ++pos) {
            const std::size_t idx = unplaced[pos];
            const LayerExpertFootprint& l = fp.moe_layers[idx];
            const LayerExpertPlan& lp = layers_out[idx];
            if (lp.primary_vram_slots >= slot_cap_of(l, lp)) continue;
            const std::size_t step_cost =
                (lp.primary_vram_slots + 1 == l.experts)
                    ? vram::sat_sub(l.expert_slab_bytes, layer_vmm_overhead)
                    : l.expert_slab_bytes;
            if (step_cost > rem_vram) continue;
            const double score =
                static_cast<double>(l.slot_weight) / static_cast<double>(lp.primary_vram_slots + 1);
            if (best_idx == unplaced.size() || score > best_score + 1e-12 ||
                (std::abs(score - best_score) <= 1e-12 &&
                 l.layer < fp.moe_layers[unplaced[best_idx]].layer)) {
                best_idx = pos;
                best_score = score;
            }
        }
        if (best_idx == unplaced.size()) break;
        const std::size_t idx = unplaced[best_idx];
        const LayerExpertFootprint& l = fp.moe_layers[idx];
        LayerExpertPlan& lp = layers_out[idx];
        if (lp.primary_vram_slots + 1 < l.experts) {
            ++lp.primary_vram_slots;
            rem_vram -= l.expert_slab_bytes;
        } else {
            lp.fetch_scratch_slots = 0;
            lp.primary_vram_slots = l.experts;
            rem_vram = vram::sat_sub(
                vram::sat_add(rem_vram, layer_vmm_overhead),
                l.expert_slab_bytes);
        }
    }
}

bool try_pack_layers_for_host_budget(std::span<const std::size_t> unplaced,
                                     std::span<const std::size_t> full_bytes,
                                     std::size_t primary_budget, std::size_t moe_host_cap,
                                     std::size_t min_kv_reclaim_bytes,
                                     const ModelFootprint& fp, const PlanRequest& req,
                                     SpillMode eff_spill_mode,
                                     std::vector<LayerExpertPlan>& layers_out) {
    const std::size_t layer_vmm_overhead = spilled_layer_vmm_overhead_bytes(fp);
    std::vector<LayerExpertPlan> packed = layers_out;
    std::size_t base_vram = 0;
    std::size_t cur_host_need = 0;
    for (std::size_t idx : unplaced) {
        const LayerExpertFootprint& l = fp.moe_layers[idx];
        const int min_s =
            (eff_spill_mode == SpillMode::hybrid)
                ? std::min(1, std::max(0, l.experts - 1))
                : compute_min_live_slots(l, req.max_decode_m, eff_spill_mode);
        packed[idx].fetch_scratch_slots = 0;
        packed[idx].primary_vram_slots = min_s;
        const std::size_t min_layer_vram = vram::sat_add(
            vram::mul_div_floor(static_cast<std::size_t>(min_s), l.expert_slab_bytes, 1),
            layer_vmm_overhead);
        base_vram = vram::sat_add(base_vram, min_layer_vram);
        cur_host_need = vram::sat_add(cur_host_need, full_bytes[idx]);
    }
    if (base_vram > primary_budget) return false;
    std::size_t pack_rem_vram = primary_budget - base_vram;
    const std::size_t reserve_for_kv =
        min_kv_reclaim_bytes > 0
            ? vram::sat_add(min_kv_reclaim_bytes, k_vmm_gran_bytes)
            : std::size_t{0};

    std::vector<std::size_t> order(unplaced.begin(), unplaced.end());
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        const LayerExpertFootprint& la = fp.moe_layers[a];
        const LayerExpertFootprint& lb = fp.moe_layers[b];
        if (la.is_resident_preferred != lb.is_resident_preferred) {
            return la.is_resident_preferred;
        }
        if (std::abs(la.slot_weight - lb.slot_weight) > 1e-6f) {
            return la.slot_weight > lb.slot_weight;
        }
        if (full_bytes[a] != full_bytes[b]) return full_bytes[a] > full_bytes[b];
        return la.layer < lb.layer;
    });

    for (std::size_t idx : order) {
        if (cur_host_need <= moe_host_cap) break;
        const LayerExpertFootprint& l = fp.moe_layers[idx];
        const std::size_t min_layer_vram = vram::sat_add(
            vram::mul_div_floor(static_cast<std::size_t>(packed[idx].primary_vram_slots),
                                l.expert_slab_bytes, 1),
            layer_vmm_overhead);
        const std::size_t delta_vram = vram::sat_sub(full_bytes[idx], min_layer_vram);
        const std::size_t refund_vram = vram::sat_sub(min_layer_vram, full_bytes[idx]);
        if (delta_vram <= pack_rem_vram) {
            const std::size_t next_rem = vram::sat_add(pack_rem_vram - delta_vram, refund_vram);
            if (next_rem < reserve_for_kv) continue;
            packed[idx].primary_vram_slots = l.experts;
            pack_rem_vram = next_rem;
            cur_host_need = vram::sat_sub(cur_host_need, full_bytes[idx]);
        }
    }
    if (cur_host_need > moe_host_cap || pack_rem_vram < reserve_for_kv) return false;

    std::vector<std::size_t> spilled_unplaced;
    spilled_unplaced.reserve(unplaced.size());
    for (std::size_t idx : unplaced) {
        if (packed[idx].primary_vram_slots < fp.moe_layers[idx].experts) {
            spilled_unplaced.push_back(idx);
        }
    }
    if (!spilled_unplaced.empty()) {
        distribute_weighted_slots(spilled_unplaced, fp, packed, pack_rem_vram,
                                  reserve_for_kv == 0);
    }
    layers_out = std::move(packed);
    return true;
}

bool try_full_resident_moe(std::span<const DeviceSnapshot> devices,
                           std::span<const CardBudget> budgets, std::size_t primary_moe_avail,
                           const ModelFootprint& fp, std::vector<LayerExpertPlan>& layers_out,
                           std::vector<CardAllocation>& cards_out) {
    const std::size_t n = fp.moe_layers.size();
    layers_out.assign(n, LayerExpertPlan{});
    if (n == 0) return true;

    std::vector<std::size_t> full_bytes(n, 0);
    for (std::size_t i = 0; i < n; ++i) {
        layers_out[i].layer = fp.moe_layers[i].layer;
        full_bytes[i] = vram::mul_div_floor(static_cast<std::size_t>(fp.moe_layers[i].experts),
                                            fp.moe_layers[i].expert_slab_bytes, 1);
    }

    const int primary_cnt = vram::fit_resident(primary_moe_avail, full_bytes);
    std::size_t cursor = static_cast<std::size_t>(primary_cnt);
    for (std::size_t i = 0; i < cursor; ++i) {
        layers_out[i].primary_vram_slots = fp.moe_layers[i].experts;
        cards_out[0].expert_vram_bytes = vram::sat_add(cards_out[0].expert_vram_bytes, full_bytes[i]);
        cards_out[0].expert_slots_total += fp.moe_layers[i].experts;
    }

    for (std::size_t c = 1; c < devices.size() && cursor < n; ++c) {
        if (budgets[c].usable_bytes == 0) continue;
        const int peer_cnt =
            vram::fit_resident(budgets[c].usable_bytes, std::span<const std::size_t>(full_bytes).subspan(cursor));
        for (int k = 0; k < peer_cnt; ++k) {
            const std::size_t idx = cursor + static_cast<std::size_t>(k);
            layers_out[idx].peer_device_id = devices[c].device_id;
            layers_out[idx].peer_vram_slots = fp.moe_layers[idx].experts;
            cards_out[c].expert_vram_bytes = vram::sat_add(cards_out[c].expert_vram_bytes, full_bytes[idx]);
            cards_out[c].expert_slots_total += fp.moe_layers[idx].experts;
        }
        cursor += static_cast<std::size_t>(peer_cnt);
    }
    return cursor == n;
}

bool place_spilled_moe(std::span<const DeviceSnapshot> devices, std::span<const CardBudget> budgets,
                       std::size_t primary_moe_avail, std::size_t moe_host_cap,
                       std::size_t min_kv_reclaim_bytes,
                       const ModelFootprint& fp, const PlanRequest& req, SpillMode eff_spill_mode,
                       std::vector<LayerExpertPlan>& layers_out,
                       std::vector<CardAllocation>& cards_out, std::string& err_out) {
    const std::size_t n = fp.moe_layers.size();
    layers_out.assign(n, LayerExpertPlan{});
    for (std::size_t i = 0; i < n; ++i) layers_out[i].layer = fp.moe_layers[i].layer;

    std::vector<std::size_t> full_bytes(n, 0);
    for (std::size_t i = 0; i < n; ++i) {
        full_bytes[i] = vram::mul_div_floor(static_cast<std::size_t>(fp.moe_layers[i].experts),
                                            fp.moe_layers[i].expert_slab_bytes, 1);
    }

    std::vector<bool> on_peer(n, false);
    std::size_t peer_cursor = n;
    for (std::size_t c = 1; c < devices.size() && peer_cursor > 0; ++c) {
        if (budgets[c].usable_bytes == 0) continue;
        std::vector<std::size_t> rev_bytes(peer_cursor);
        for (std::size_t k = 0; k < peer_cursor; ++k) {
            rev_bytes[k] = full_bytes[peer_cursor - 1 - k];
        }
        const int fit = vram::fit_resident(budgets[c].usable_bytes, rev_bytes);
        for (int k = 0; k < fit; ++k) {
            const std::size_t idx = peer_cursor - 1 - static_cast<std::size_t>(k);
            on_peer[idx] = true;
            layers_out[idx].peer_device_id = devices[c].device_id;
            layers_out[idx].peer_vram_slots = fp.moe_layers[idx].experts;
            cards_out[c].expert_vram_bytes = vram::sat_add(cards_out[c].expert_vram_bytes, full_bytes[idx]);
            cards_out[c].expert_slots_total += fp.moe_layers[idx].experts;
        }
        peer_cursor -= static_cast<std::size_t>(fit);
    }

    const std::size_t layer_vmm_overhead = spilled_layer_vmm_overhead_bytes(fp);
    std::vector<std::size_t> unplaced;
    unplaced.reserve(n);
    std::size_t mandatory_bytes = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (on_peer[i]) continue;
        unplaced.push_back(i);
        const int min_s = compute_min_live_slots(fp.moe_layers[i], req.max_decode_m, eff_spill_mode);
        layers_out[i].fetch_scratch_slots = 0;
        layers_out[i].primary_vram_slots = min_s;
        const std::size_t min_bytes = vram::mul_div_floor(
            static_cast<std::size_t>(min_s), fp.moe_layers[i].expert_slab_bytes, 1);
        mandatory_bytes =
            vram::sat_add(mandatory_bytes, vram::sat_add(min_bytes, layer_vmm_overhead));
    }

    const std::size_t primary_budget = primary_moe_avail;
    if (mandatory_bytes > primary_budget) {
        err_out = "insufficient primary VRAM for MoE minimum live slots + VMM overhead (need " +
                  format_mib(mandatory_bytes) + " MiB, available " + format_mib(primary_budget) +
                  " MiB, deficit " + format_mib(mandatory_bytes - primary_budget) + " MiB)";
        return false;
    }

    std::size_t rem_vram = primary_budget - mandatory_bytes;
    distribute_weighted_slots(unplaced, fp, layers_out, rem_vram);

    const bool must_fit_host_pin =
        !fp.supports_nvme_experts && !(eff_spill_mode == SpillMode::hybrid && fp.supports_mmap_experts);
    if (must_fit_host_pin) {
        std::size_t spilled_host_need = 0;
        for (std::size_t idx : unplaced) {
            if (layers_out[idx].primary_vram_slots < fp.moe_layers[idx].experts) {
                spilled_host_need = vram::sat_add(spilled_host_need, full_bytes[idx]);
            }
        }
        if (spilled_host_need > moe_host_cap) {
            (void)try_pack_layers_for_host_budget(unplaced, full_bytes, primary_budget,
                                                  moe_host_cap, min_kv_reclaim_bytes, fp, req,
                                                  eff_spill_mode, layers_out);
        }
    }

    if (layer_vmm_overhead > 0) {
        std::size_t used_vram = 0;
        std::size_t reclaimable_bytes = 0;
        for (std::size_t idx : unplaced) {
            const LayerExpertFootprint& l = fp.moe_layers[idx];
            const LayerExpertPlan& lp = layers_out[idx];
            const bool is_reclaimable = (lp.primary_vram_slots < l.experts) || lp.is_elastic;
            const int slots_on_card = lp.fetch_scratch_slots + lp.primary_vram_slots;
            const std::size_t slots_bytes = vram::mul_div_floor(
                static_cast<std::size_t>(slots_on_card), l.expert_slab_bytes, 1);
            used_vram = vram::sat_add(
                used_vram, vram::sat_add(slots_bytes, is_reclaimable ? layer_vmm_overhead : 0));
            if (is_reclaimable) {
                const int floor_s = std::min(
                    lp.primary_vram_slots,
                    compute_reclaim_floor_slots(l, req.max_decode_m,
                                                lp.is_elastic ? SpillMode::gpu : eff_spill_mode));
                reclaimable_bytes = vram::sat_add(
                    reclaimable_bytes,
                    vram::mul_div_floor(static_cast<std::size_t>(lp.primary_vram_slots - floor_s),
                                        l.expert_slab_bytes, 1));
            }
        }
        std::size_t rem_budget = vram::sat_sub(primary_budget, used_vram);
        bool promoted_any = false;
        for (std::size_t idx : unplaced) {
            const LayerExpertFootprint& l = fp.moe_layers[idx];
            LayerExpertPlan& lp = layers_out[idx];
            if (lp.primary_vram_slots >= l.experts || lp.is_elastic) continue;
            const int floor_s = std::min(
                lp.primary_vram_slots,
                compute_reclaim_floor_slots(l, req.max_decode_m, eff_spill_mode));
            const std::size_t layer_reclaim = vram::mul_div_floor(
                static_cast<std::size_t>(lp.primary_vram_slots - floor_s), l.expert_slab_bytes, 1);
            const std::size_t next_reclaim = vram::sat_sub(reclaimable_bytes, layer_reclaim);
            if (min_kv_reclaim_bytes > 0 &&
                align_down_size(next_reclaim, k_vmm_gran_bytes) < min_kv_reclaim_bytes) {
                continue;
            }
            const int slots_on_card = lp.fetch_scratch_slots + lp.primary_vram_slots;
            const std::size_t paid_b = vram::sat_add(
                vram::mul_div_floor(static_cast<std::size_t>(slots_on_card), l.expert_slab_bytes,
                                    1),
                layer_vmm_overhead);
            if (full_bytes[idx] > vram::sat_add(paid_b, rem_budget)) continue;
            lp.fetch_scratch_slots = 0;
            lp.primary_vram_slots = l.experts;
            rem_budget = vram::sat_sub(vram::sat_add(rem_budget, paid_b), full_bytes[idx]);
            reclaimable_bytes = next_reclaim;
            promoted_any = true;
        }
        if (promoted_any && rem_budget > 0) {
            std::vector<std::size_t> remaining_spilled;
            remaining_spilled.reserve(unplaced.size());
            for (std::size_t idx : unplaced) {
                if (layers_out[idx].primary_vram_slots < fp.moe_layers[idx].experts) {
                    remaining_spilled.push_back(idx);
                }
            }
            if (!remaining_spilled.empty()) {
                distribute_weighted_slots(remaining_spilled, fp, layers_out, rem_budget,
                                          min_kv_reclaim_bytes == 0);
            }
        }
    }

    if (min_kv_reclaim_bytes > 0) {
        std::size_t used_vram = 0;
        std::size_t reclaimable_bytes = 0;
        std::size_t host_need_bytes = 0;
        for (std::size_t idx : unplaced) {
            const LayerExpertFootprint& l = fp.moe_layers[idx];
            const LayerExpertPlan& lp = layers_out[idx];
            const bool is_reclaimable = (lp.primary_vram_slots < l.experts) || lp.is_elastic;
            const int slots_on_card = lp.fetch_scratch_slots + lp.primary_vram_slots;
            const std::size_t slots_bytes = vram::mul_div_floor(
                static_cast<std::size_t>(slots_on_card), l.expert_slab_bytes, 1);
            used_vram = vram::sat_add(
                used_vram, vram::sat_add(slots_bytes, is_reclaimable ? layer_vmm_overhead : 0));
            if (is_reclaimable) {
                const int floor_s = std::min(
                    lp.primary_vram_slots,
                    compute_reclaim_floor_slots(l, req.max_decode_m,
                                                lp.is_elastic ? SpillMode::gpu : eff_spill_mode));
                reclaimable_bytes = vram::sat_add(
                    reclaimable_bytes,
                    vram::mul_div_floor(static_cast<std::size_t>(lp.primary_vram_slots - floor_s),
                                        l.expert_slab_bytes, 1));
                host_need_bytes = vram::sat_add(host_need_bytes, full_bytes[idx]);
            }
        }

        for (std::size_t r = unplaced.size();
             r > 0 && align_down_size(reclaimable_bytes, k_vmm_gran_bytes) < min_kv_reclaim_bytes;
             --r) {
            const std::size_t idx = unplaced[r - 1];
            const LayerExpertFootprint& l = fp.moe_layers[idx];
            LayerExpertPlan& lp = layers_out[idx];
            if (lp.peer_vram_slots > 0 || lp.is_elastic || lp.primary_vram_slots < l.experts) {
                continue;
            }
            const int floor_s = compute_reclaim_floor_slots(l, req.max_decode_m, SpillMode::gpu);
            if (l.experts <= floor_s) continue;
            if (must_fit_host_pin && vram::sat_add(host_need_bytes, full_bytes[idx]) > moe_host_cap) {
                continue;
            }
            if (vram::sat_add(used_vram, layer_vmm_overhead) <= primary_budget) {
                lp.is_elastic = true;
                used_vram = vram::sat_add(used_vram, layer_vmm_overhead);
                host_need_bytes = vram::sat_add(host_need_bytes, full_bytes[idx]);
                reclaimable_bytes = vram::sat_add(
                    reclaimable_bytes,
                    vram::mul_div_floor(static_cast<std::size_t>(l.experts - floor_s),
                                        l.expert_slab_bytes, 1));
            } else if (l.expert_slab_bytes > 0) {
                const std::size_t deficit =
                    vram::sat_sub(vram::sat_add(used_vram, layer_vmm_overhead), primary_budget);
                const int drop_slots =
                    static_cast<int>(ceil_div_size(deficit, l.expert_slab_bytes));
                const int spill_floor =
                    compute_reclaim_floor_slots(l, req.max_decode_m, eff_spill_mode);
                const int min_live = compute_min_live_slots(l, req.max_decode_m, eff_spill_mode);
                const int new_slots = l.experts - drop_slots;
                if (drop_slots > 0 && new_slots >= min_live && new_slots > spill_floor) {
                    lp.primary_vram_slots = new_slots;
                    const std::size_t freed_bytes = vram::mul_div_floor(
                        static_cast<std::size_t>(drop_slots), l.expert_slab_bytes, 1);
                    used_vram = vram::sat_sub(vram::sat_add(used_vram, layer_vmm_overhead),
                                              freed_bytes);
                    host_need_bytes = vram::sat_add(host_need_bytes, full_bytes[idx]);
                    reclaimable_bytes = vram::sat_add(
                        reclaimable_bytes,
                        vram::mul_div_floor(static_cast<std::size_t>(new_slots - spill_floor),
                                            l.expert_slab_bytes, 1));
                }
            }
        }
    }

    if (eff_spill_mode == SpillMode::hybrid) {
        for (std::size_t idx : unplaced) {
            if (layers_out[idx].primary_vram_slots <= 0) {
                err_out = "primary GPU VRAM too small to hold even 1 LRU slot per spilled layer "
                          "in hybrid spill mode";
                return false;
            }
        }
    }

    for (std::size_t idx : unplaced) {
        const LayerExpertFootprint& l = fp.moe_layers[idx];
        const LayerExpertPlan& lp = layers_out[idx];
        const bool is_spilled = lp.primary_vram_slots < l.experts;
        const int slots_on_card = lp.fetch_scratch_slots + lp.primary_vram_slots;
        const std::size_t slots_bytes =
            vram::mul_div_floor(static_cast<std::size_t>(slots_on_card), l.expert_slab_bytes, 1);
        const std::size_t layer_vram =
            vram::sat_add(slots_bytes, (is_spilled || lp.is_elastic) ? layer_vmm_overhead : 0);
        cards_out[0].expert_vram_bytes = vram::sat_add(cards_out[0].expert_vram_bytes, layer_vram);
        cards_out[0].expert_slots_total += slots_on_card;
    }
    return true;
}

int compute_recommended_max_slots(const ModelFootprint& fp, const std::vector<LayerExpertPlan>& layers,
                                  int max_batch_slots) noexcept {
    constexpr std::array<int, 7> k_candidates = {1, 2, 4, 8, 16, 32, 64};
    const int cap_b = std::max(1, max_batch_slots);
    int best_b = cap_b;
    for (std::size_t i = 0; i < fp.moe_layers.size(); ++i) {
        const LayerExpertFootprint& l = fp.moe_layers[i];
        const LayerExpertPlan& lp = layers[i];
        if (lp.peer_vram_slots > 0 || lp.primary_vram_slots >= l.experts) continue;
        if (l.experts <= 0 || l.top_k <= 0 || l.top_k > l.experts) continue;
        if (lp.primary_vram_slots <= 0) return 1;
        const double e_d = static_cast<double>(l.experts);
        const double p_miss = 1.0 - static_cast<double>(l.top_k) / e_d;
        const double thresh = 0.75 * static_cast<double>(lp.primary_vram_slots);
        int layer_b = 1;
        for (int b : k_candidates) {
            if (b > cap_b) break;
            const double unique_expected = e_d * (1.0 - std::pow(p_miss, static_cast<double>(b)));
            if (unique_expected <= thresh) layer_b = b;
        }
        best_b = std::min(best_b, layer_b);
    }
    return std::max(1, best_b);
}

void fill_max_startable_by_fmt(const ModelFootprint& fp, std::size_t granularity,
                               std::size_t avail_for_kv, int ctx_cap,
                               std::array<int, kv::k_format_count>& out) noexcept {
    const int cap = std::max(ctx_cap, k_default_max_startable_cap_tokens);
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        auto layout = fp.kv_by_format[i];
        layout.granularity_bytes = granularity;
        out[i] = largest_context(avail_for_kv, layout, cap);
    }
}

std::string format_kv_fit_hint(const std::array<int, kv::k_format_count>& max_by_fmt,
                               kv::Format cur_fmt, int target_ctx_tokens) {
    const int cur_ctx = max_by_fmt[static_cast<std::size_t>(cur_fmt)];
    std::optional<kv::Format> fit_fmt;
    kv::Format best_fmt = cur_fmt;
    int best_ctx = cur_ctx;
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        const auto fmt = static_cast<kv::Format>(i);
        const int ctx = max_by_fmt[i];
        if (!fit_fmt.has_value() && ctx >= target_ctx_tokens) fit_fmt = fmt;
        if (ctx > best_ctx) {
            best_ctx = ctx;
            best_fmt = fmt;
        }
    }
    if (fit_fmt.has_value()) {
        if (cur_ctx > 0) {
            return "; try --ctx " + std::to_string(cur_ctx) + " or --quant kv=" +
                   std::string(kv::name_of(*fit_fmt));
        }
        return "; try --quant kv=" + std::string(kv::name_of(*fit_fmt));
    }
    if (best_ctx > 0) {
        if (best_fmt != cur_fmt && cur_ctx > 0) {
            return "; max context is " + std::to_string(cur_ctx) + " tokens with --quant kv=" +
                   std::string(kv::name_of(cur_fmt)) + " or " + std::to_string(best_ctx) +
                   " tokens with --quant kv=" + std::string(kv::name_of(best_fmt));
        }
        return "; max context is " + std::to_string(best_ctx) + " tokens with --quant kv=" +
               std::string(kv::name_of(best_fmt));
    }
    return {};
}

std::size_t compute_direct_ple_cache_bytes(std::size_t aux_mmap_bytes,
                                           std::optional<std::size_t> requested,
                                           const HostMemInfo& mem) noexcept {
    if (aux_mmap_bytes == 0) return 0;
    const std::size_t reserve_bytes =
        mem.total_bytes > 0 ? std::clamp(mem.total_bytes / 8, k_gib, 4 * k_gib) : std::size_t{0};
    const std::size_t spare_bytes = vram::sat_sub(mem.effective_available_bytes(), reserve_bytes);
    if (requested.has_value()) {
        if (*requested == 0) return 0;
        const std::size_t capped = std::min(*requested, aux_mmap_bytes);
        return mem.total_bytes > 0 ? std::min(capped, spare_bytes) : capped;
    }
    if (mem.total_bytes == 0) return 0;
    const std::size_t auto_bytes = std::min({spare_bytes / 4, 2 * k_gib, aux_mmap_bytes / 4});
    return auto_bytes >= (64 * k_mib) ? auto_bytes : std::size_t{0};
}

}  // namespace

int largest_context(std::size_t avail_bytes, const KvFormatFootprint& kvf,
                    int cap_tokens) noexcept {
    if (cap_tokens <= 0 || kvf.page_tokens <= 0) return 0;
    const int cap_pages = 1 + (cap_tokens - 1) / kvf.page_tokens;
    const int pages = kvf.fitting_pages(avail_bytes, cap_pages);
    return pages == cap_pages ? cap_tokens : pages * kvf.page_tokens;
}

namespace {

MemoryPlan plan_layout(std::span<const DeviceSnapshot> devices, const HostSnapshot& host,
                       const ModelFootprint& fp, const PlanRequest& raw_req,
                       const draft::Placement* choice) {
    PlanRequest req = raw_req;
    if (!fp.supports_kv_grow()) req.kv_grow = false;
    const auto limit = req.context_limit(fp);
    if (limit.mode == CtxMode::auto_fit) req.ctx = limit;

    MemoryPlan plan{};
    plan.vision_mode = req.vision_mode;

    if (std::string err = validate_inputs(devices, fp, req); !err.empty()) {
        plan.reject_reason = std::move(err);
        return plan;
    }

    if (fp.embed_host_bytes(host.page_bytes) == vram::k_size_max ||
        fp.ple_pin_bytes(host.page_bytes) == vram::k_size_max) {
        plan.reject_reason = "invalid host page extent";
        return plan;
    }
    if (choice && (choice->load_peak_bytes < choice->device_bytes ||
                   choice->max_neural_slots < 0 || choice->device_bytes == 0)) {
        plan.reject_reason = "invalid drafter placement";
        return plan;
    }

    const auto kv_fmt_opt = resolve_kv_format(fp, req, plan.reject_reason);
    if (!kv_fmt_opt.has_value()) return plan;
    plan.resolved_kv_format = *kv_fmt_opt;
    auto& kvf = plan.kv_layout;
    kvf = fp.kv_by_format[static_cast<std::size_t>(plan.resolved_kv_format)];
    kvf.granularity_bytes = fp.uses_vmm(req.kv_grow) ? devices.front().vmm_granularity_bytes : 0;

    std::vector<DeviceSnapshot> active_devices;
    active_devices.reserve(devices.size());
    active_devices.push_back(devices[0]);
    if (req.peer_gpu_ids.empty()) {
        for (std::size_t i = 1; i < devices.size(); ++i) active_devices.push_back(devices[i]);
    } else {
        for (int pid : req.peer_gpu_ids) {
            const auto it = std::find_if(devices.begin() + 1, devices.end(),
                                         [pid](const DeviceSnapshot& d) { return d.device_id == pid; });
            if (it != devices.end()) active_devices.push_back(*it);
        }
    }

    const DeviceSnapshot& primary = active_devices[0];
    plan.mem_bw_gbps = primary.facts.mem_bw_gbps;
    const std::size_t primary_cap = req.vram_budget_bytes.value_or(0);
    HostMemInfo plan_mem = host.mem;
    if (!primary.is_unified_memory) {
        const std::size_t rss_headroom =
            std::min(k_load_runtime_rss_bytes, plan_mem.total_bytes / 16u);
        plan_mem.available_bytes = vram::sat_sub(plan_mem.available_bytes, rss_headroom);
        plan_mem.commit_available_bytes =
            vram::sat_sub(plan_mem.commit_available_bytes, rss_headroom);
    }
    const std::size_t pin_cap =
        vram::probe_host_budget(plan_mem, host.pinned_bytes, host.pin_limit_bytes,
                                host.pin_headroom_bytes, host.has_pin_limit_override,
                                host.is_windows, primary.is_unified_memory);

    const auto auxiliary_pin_bytes =
        vram::sat_add(fp.aux_pinned_ram_bytes, choice ? choice->pinned_host_bytes : 0);
    const auto storage = choice ? WorkingSet{choice->device_bytes} : fp.drafter.storage;
    const auto ring_bytes = choice ? choice->neural_slot_bytes : fp.drafter.neural_slot_bytes;
    const int ring_limit = choice ? choice->max_neural_slots : fp.drafter.max_neural_slots;
    const auto conversion = choice ? choice->load_peak_bytes - choice->device_bytes : 0;

    const bool use_lm_head_q6 =
        req.lm_head_q6 && fp.lm_head_q6_bytes > 0 && fp.lm_head_q6_bytes < fp.lm_head_bytes;
    plan.lm_head_q6 = use_lm_head_q6;
    const std::size_t eff_lm_head_bytes = use_lm_head_q6 ? fp.lm_head_q6_bytes : fp.lm_head_bytes;

    const std::size_t static_without_vision = vram::sat_add(
        vram::sat_add(fp.static_dense_bytes,
                      vram::sat_add(eff_lm_head_bytes, fp.pruned_unembed_bytes)),
        vram::sat_add(fp.lora_bytes, req.has_drafter ? storage.minimum_bytes : 0));
    const int extra_slots = req.is_max_batch_explicit ? req.max_batch_slots - 1 : 0;
    const int neural_slots = req.has_drafter && ring_limit > 1
                                 ? std::min(extra_slots, ring_limit - 1)
                                 : 0;
    const std::size_t extra_explicit_slots = vram::sat_add(
        vram::mul_div_floor(extra_slots, fp.bytes_per_slot_state, 1),
        vram::mul_div_floor(neural_slots, ring_bytes, 1));
    const std::size_t scratch_and_graph = vram::sat_add(
        vram::sat_add(fp.decode_scratch_bytes, fp.prefill.minimum_bytes),
        vram::sat_add(fp.graph_overhead_bytes,
                      vram::sat_add(fp.bytes_per_slot_state,
                                    fp.has_slot_checkpoints ? fp.bytes_per_checkpoint : 0)));

    const int target_ctx_tokens = limit.tokens;
    const bool is_fixed_ctx = limit.mode == CtxMode::fixed;
    const int kv_floor_tok = req.kv_pool_floor_tokens > 0
                                 ? req.kv_pool_floor_tokens
                                 : std::min(target_ctx_tokens, k_default_kv_floor_tokens);
    plan.kv_floor_pages = static_cast<int>(ceil_div_size(
        static_cast<std::size_t>(kv_floor_tok), static_cast<std::size_t>(kvf.page_tokens)));
    const std::size_t kv_floor_bytes = kvf.mapped_bytes(plan.kv_floor_pages);
    const auto runtime_peak = [&](std::size_t kv_bytes) noexcept {
        return vram::phase_peak(conversion, scratch_and_graph, kv_bytes);
    };
    const std::size_t min_runtime_bytes = runtime_peak(kv_floor_bytes);

    const SpillModeDecision pre_spill_dec =
        fp.moe_layers.empty() ? SpillModeDecision{} : resolve_pre_spill_mode(primary, host, fp, req);
    const bool use_hybrid_spill_floor =
        !fp.moe_layers.empty() && pre_spill_dec.reject_reason.empty() &&
        pre_spill_dec.mode == SpillMode::hybrid;

    std::vector<CardBudget> res_budgets(active_devices.size());
    std::vector<CardBudget> spill_budgets(active_devices.size());
    for (std::size_t c = 0; c < active_devices.size(); ++c) {
        const std::size_t rec = find_reclaim_bytes(req, active_devices[c].device_id);
        const std::size_t cap = primary_cap;
        res_budgets[c] = compute_card_budget(active_devices[c], host, rec, cap,
                                             req.vram_reserve_bytes, false, false);
        spill_budgets[c] = compute_card_budget(active_devices[c], host, rec, cap,
                                               req.vram_reserve_bytes, true,
                                               c == 0 && use_hybrid_spill_floor);
    }

    const bool can_embed_host = fp.supports_embed_host && fp.embed_bytes > 0;
    const std::size_t uma_ple_ram_bytes =
        (primary.is_unified_memory && fp.aux_mmap_bytes > 0 && req.ple_io == PleIoPreference::ram)
            ? fp.aux_mmap_bytes
            : std::size_t{0};
    bool auto_downgraded_vision = false;
    if (!req.is_vision_explicit && req.vision_mode == VisionMode::resident && fp.vision_bytes > 0) {
        const bool probe_embed_host =
            can_embed_host && req.is_embed_host.value_or(!primary.is_unified_memory);
        const std::size_t probe_uma =
            primary.is_unified_memory
                ? vram::sat_add(vram::sat_add(auxiliary_pin_bytes, uma_ple_ram_bytes),
                                probe_embed_host ? fp.embed_bytes : 0)
                : 0;
        const std::size_t probe_usable = vram::sat_sub(res_budgets[0].usable_bytes, probe_uma);
        const std::size_t base_need_no_vis = vram::sat_add(
            vram::sat_add(static_without_vision, probe_embed_host ? 0 : fp.embed_bytes),
            min_runtime_bytes);
        const std::size_t base_need_vis = vram::sat_add(base_need_no_vis, fp.vision_bytes);
        bool keep_vision_resident = probe_usable >= base_need_vis;
        if (keep_vision_resident && !fp.moe_layers.empty()) {
            std::vector<LayerExpertPlan> probe_layers;
            std::vector<CardAllocation> probe_cards(active_devices.size());
            keep_vision_resident = try_full_resident_moe(
                active_devices, res_budgets, probe_usable - base_need_vis, fp, probe_layers,
                probe_cards);
        }
        if (!keep_vision_resident) {
            const bool can_dynamic =
                fp.vision_dynamic_peak_bytes > 0 && fp.vision_dynamic_peak_bytes < fp.vision_bytes &&
                probe_usable >= vram::sat_add(base_need_no_vis, fp.vision_dynamic_peak_bytes);
            req.vision_mode = can_dynamic ? VisionMode::dynamic : VisionMode::off;
            plan.vision_mode = req.vision_mode;
            auto_downgraded_vision = (req.vision_mode == VisionMode::dynamic);
        }
    }
    const std::size_t base_static_no_embed = vram::sat_add(
        static_without_vision, req.vision_mode == VisionMode::resident ? fp.vision_bytes : 0);
    const std::size_t repack_reserve_bytes =
        fp.has_lowbit_gguf_dense
            ? std::max(fp.dense_fp8_repack_delta_bytes, k_dense_fp8_repack_reserve_bytes)
            : fp.dense_fp8_repack_delta_bytes;
    if (req.dense_repack == DenseRepackMode::fp8) {
        if (!primary.facts.has_fp8) {
            plan.reject_reason = "dense FP8 repack requires an FP8-capable GPU (sm_89+)";
            return plan;
        }
        if (fp.has_lowbit_gguf_dense || fp.has_gguf_quant_dense) {
            plan.dense_fp8_repack = true;
            plan.dense_fp8_repack_bytes = repack_reserve_bytes;
        }
    } else if (req.dense_repack == DenseRepackMode::auto_pick && fp.has_lowbit_gguf_dense &&
               primary.facts.has_fp8) {
        const std::size_t test_static_no_embed =
            vram::sat_add(base_static_no_embed, repack_reserve_bytes);
        const bool test_embed_host = can_embed_host && req.is_embed_host.value_or(false);
        const std::size_t test_static =
            vram::sat_add(test_static_no_embed, test_embed_host ? 0 : fp.embed_bytes);
        const std::size_t test_uma_host =
            primary.is_unified_memory
                ? vram::sat_add(vram::sat_add(auxiliary_pin_bytes, uma_ple_ram_bytes),
                                test_embed_host ? fp.embed_bytes : 0)
                : 0;
        const std::size_t test_usable = vram::sat_sub(res_budgets[0].usable_bytes, test_uma_host);
        const int test_upfront_pages =
            (!req.kv_grow && is_fixed_ctx)
                ? static_cast<int>(ceil_div_size(static_cast<std::size_t>(target_ctx_tokens),
                                                 static_cast<std::size_t>(kvf.page_tokens)))
                : plan.kv_floor_pages;
        const std::size_t test_upfront_kv = kvf.mapped_bytes(test_upfront_pages);
        const std::size_t test_need =
            vram::sat_add(test_static, vram::sat_add(scratch_and_graph, test_upfront_kv));
        if (test_usable >= test_need) {
            bool moe_ok = true;
            if (!fp.moe_layers.empty()) {
                const std::size_t base_static =
                    vram::sat_add(base_static_no_embed, test_embed_host ? 0 : fp.embed_bytes);
                const std::size_t base_need =
                    vram::sat_add(base_static, vram::sat_add(scratch_and_graph, test_upfront_kv));
                std::vector<LayerExpertPlan> probe_layers;
                std::vector<CardAllocation> probe_cards(active_devices.size());
                const bool base_fits_res =
                    test_usable >= base_need &&
                    try_full_resident_moe(active_devices, res_budgets, test_usable - base_need, fp,
                                          probe_layers, probe_cards);
                moe_ok = base_fits_res &&
                         try_full_resident_moe(active_devices, res_budgets,
                                               test_usable - test_need, fp, probe_layers,
                                               probe_cards);
            }
            if (moe_ok) {
                plan.dense_fp8_repack = true;
                plan.dense_fp8_repack_bytes = repack_reserve_bytes;
            }
        }
    }
    const std::size_t static_no_embed =
        vram::sat_add(base_static_no_embed, plan.dense_fp8_repack_bytes);
    if (!can_embed_host) {
        plan.is_embed_host = false;
    } else if (primary.is_unified_memory) {
        plan.is_embed_host = req.is_embed_host.value_or(false);
    } else if (req.is_embed_host.has_value()) {
        plan.is_embed_host = *req.is_embed_host;
    } else {
        const std::size_t need_with_embed =
            vram::sat_add(vram::sat_add(static_no_embed, fp.embed_bytes), min_runtime_bytes);
        if (res_budgets[0].usable_bytes < need_with_embed) {
            plan.is_embed_host = true;
        } else if (!fp.moe_layers.empty()) {
            std::vector<LayerExpertPlan> probe_layers;
            std::vector<CardAllocation> probe_cards(active_devices.size());
            const std::size_t avail_moe_with_embed =
                res_budgets[0].usable_bytes - need_with_embed;
            const bool fits_res =
                try_full_resident_moe(active_devices, res_budgets, avail_moe_with_embed, fp,
                                      probe_layers, probe_cards);
            const std::size_t base_pin_overhead_bytes =
                compute_runtime_pin_overhead_bytes(fp, req, !fp.moe_layers.empty(),
                                                   primary.is_unified_memory);
            const bool host_can_take_embed =
                vram::sat_sub(pin_cap, base_pin_overhead_bytes) >=
                vram::sat_add(fp.embed_bytes, auxiliary_pin_bytes);
            if (!fits_res && host_can_take_embed) plan.is_embed_host = true;
        }
    }

    const std::size_t primary_static_bytes =
        vram::sat_add(static_no_embed, plan.is_embed_host ? 0 : fp.embed_bytes);
    const std::size_t uma_fixed_host_bytes =
        primary.is_unified_memory
            ? vram::sat_add(vram::sat_add(auxiliary_pin_bytes, uma_ple_ram_bytes),
                            plan.is_embed_host ? fp.embed_bytes : 0)
            : 0;
    const std::size_t primary_usable_res =
        vram::sat_sub(res_budgets[0].usable_bytes, uma_fixed_host_bytes);
    const std::size_t primary_usable_spill =
        vram::sat_sub(spill_budgets[0].usable_bytes, uma_fixed_host_bytes);

    const std::size_t min_primary_need = vram::sat_add(primary_static_bytes, min_runtime_bytes);
    if (primary_usable_res < min_primary_need) {
        fill_max_startable_by_fmt(
            fp, kvf.granularity_bytes, vram::sat_sub(primary_usable_res, vram::sat_add(primary_static_bytes, scratch_and_graph)),
            target_ctx_tokens, plan.max_startable_ctx_by_fmt);
        plan.reject_reason = "insufficient primary VRAM for static weights + minimum runtime (need " +
                             format_mib(min_primary_need) + " MiB, usable " +
                             format_mib(primary_usable_res) + " MiB, deficit " +
                             format_mib(min_primary_need - primary_usable_res) + " MiB)";
        return plan;
    }

    int upfront_kv_pages = plan.kv_floor_pages;
    if (!req.kv_grow) {
        if (is_fixed_ctx) {
            upfront_kv_pages = static_cast<int>(ceil_div_size(
                static_cast<std::size_t>(target_ctx_tokens), static_cast<std::size_t>(kvf.page_tokens)));
        } else {
            const std::size_t kv_plus_moe_res =
                vram::sat_sub(primary_usable_res, vram::sat_add(primary_static_bytes, scratch_and_graph));
            std::vector<LayerExpertPlan> probe_layers;
            std::vector<CardAllocation> probe_cards(active_devices.size());
            const int min_pages = static_cast<int>(
                ceil_div_size(static_cast<std::size_t>(k_min_ctx_tokens),
                              static_cast<std::size_t>(kvf.page_tokens)));
            const std::size_t min_kv_bytes = kvf.mapped_bytes(min_pages);
            const bool res_fits =
                kv_plus_moe_res >= min_kv_bytes &&
                try_full_resident_moe(active_devices, res_budgets, kv_plus_moe_res - min_kv_bytes,
                                      fp, probe_layers, probe_cards);
            std::size_t auto_kv_avail = 0;
            if (res_fits) {
                auto_kv_avail = vram::sat_sub(kv_plus_moe_res, probe_cards[0].expert_vram_bytes);
            } else {
                if (!pre_spill_dec.reject_reason.empty()) {
                    plan.reject_reason = pre_spill_dec.reject_reason;
                    return plan;
                }
                std::size_t mand_moe = 0;
                const std::size_t layer_vmm_overhead = spilled_layer_vmm_overhead_bytes(fp);
                for (const LayerExpertFootprint& l : fp.moe_layers) {
                    const int min_s =
                        compute_min_live_slots(l, req.max_decode_m, pre_spill_dec.mode);
                    mand_moe = vram::sat_add(
                        mand_moe,
                        vram::sat_add(vram::mul_div_floor(static_cast<std::size_t>(min_s),
                                                          l.expert_slab_bytes, 1),
                                      layer_vmm_overhead));
                }
                auto_kv_avail = vram::sat_sub(
                    primary_usable_spill,
                    vram::sat_add(vram::sat_add(primary_static_bytes, scratch_and_graph), mand_moe));
            }
            const int auto_tok = largest_context(auto_kv_avail, kvf, target_ctx_tokens);
            if (auto_tok < k_min_ctx_tokens) {
                plan.reject_reason = "insufficient VRAM to fit minimum 16-token context (--kv-grow=off)";
                return plan;
            }
            upfront_kv_pages = static_cast<int>(ceil_div_size(
                static_cast<std::size_t>(auto_tok), static_cast<std::size_t>(kvf.page_tokens)));
            plan.fitted_ctx_tokens = auto_tok;
        }
    }
    const std::size_t upfront_kv_bytes = kvf.mapped_bytes(upfront_kv_pages);
    const std::size_t upfront_base_need =
        vram::sat_add(primary_static_bytes, runtime_peak(upfront_kv_bytes));
    if (primary_usable_res < upfront_base_need) {
        fill_max_startable_by_fmt(
            fp, kvf.granularity_bytes, vram::sat_sub(primary_usable_res, vram::sat_add(primary_static_bytes, scratch_and_graph)),
            target_ctx_tokens, plan.max_startable_ctx_by_fmt);
        plan.reject_reason =
            "insufficient primary VRAM for upfront KV cache (need " +
            format_mib(upfront_base_need) + " MiB, usable " + format_mib(primary_usable_res) +
            " MiB, deficit " + format_mib(upfront_base_need - primary_usable_res) + " MiB)" +
            format_kv_fit_hint(plan.max_startable_ctx_by_fmt, plan.resolved_kv_format,
                               target_ctx_tokens);
        return plan;
    }

    plan.cards.resize(active_devices.size());
    for (std::size_t c = 0; c < active_devices.size(); ++c) {
        plan.cards[c].device_id = active_devices[c].device_id;
    }

    const std::size_t pre_runtime_pin_overhead_bytes = compute_runtime_pin_overhead_bytes(
        fp, req, !fp.moe_layers.empty(), primary.is_unified_memory);
    const std::size_t pre_fixed_host = vram::sat_add(
        vram::sat_add(pre_runtime_pin_overhead_bytes,
                      vram::sat_add(plan.is_embed_host ? fp.embed_bytes : 0, auxiliary_pin_bytes)),
        vram::sat_add((fp.supports_tier_parking && req.kv_host_mode == tier::HostMode::fixed_bytes)
                          ? req.kv_host_budget_bytes
                          : 0,
                      (fp.aux_mmap_bytes > 0 && req.ple_io == PleIoPreference::ram)
                          ? fp.aux_mmap_bytes
                          : 0));
    const std::size_t pre_rem_pin = vram::sat_sub(pin_cap, pre_fixed_host);
    const std::size_t moe_host_cap =
        req.moe_host_bytes.has_value() ? std::min(*req.moe_host_bytes, pre_rem_pin) : pre_rem_pin;

    bool is_spilled_moe = false;
    SpillMode eff_spill_mode = SpillMode::gpu;
    std::vector<CardAllocation> res_cards = plan.cards;
    const std::size_t res_moe_avail = primary_usable_res - upfront_base_need;
    bool used_resident_path = try_full_resident_moe(active_devices, res_budgets, res_moe_avail, fp,
                                                    plan.expert_layers, res_cards);
    std::size_t spill_pool_headroom = 0;
    const std::size_t min_pool_floor = extra_explicit_slots;
    if (used_resident_path && req.kv_grow && !fp.moe_layers.empty()) {
        const int target_kv_pages = static_cast<int>(ceil_div_size(
            static_cast<std::size_t>(target_ctx_tokens), static_cast<std::size_t>(kvf.page_tokens)));
        const std::size_t need_full_kv = kvf.mapped_bytes(target_kv_pages);
        const std::size_t res_non_kv = vram::sat_add(
            vram::sat_add(primary_static_bytes, scratch_and_graph), res_cards[0].expert_vram_bytes);
        const std::size_t res_kv_avail_now = vram::sat_sub(primary_usable_res, res_non_kv);
        const std::size_t res_kv_after_pool = vram::sat_sub(res_kv_avail_now, min_pool_floor);
        if (need_full_kv > res_kv_after_pool) {
            bool covered_by_elastic = false;
            std::size_t all_elastic_moe_bytes = 0;
            for (std::size_t i = 0; i < fp.moe_layers.size(); ++i) {
                const LayerExpertFootprint& l = fp.moe_layers[i];
                const LayerExpertPlan& lp = plan.expert_layers[i];
                if (lp.peer_vram_slots > 0 || lp.primary_vram_slots < l.experts) continue;
                all_elastic_moe_bytes = vram::sat_add(
                    all_elastic_moe_bytes,
                    vram::mul_div_floor(static_cast<std::size_t>(l.experts), l.expert_slab_bytes,
                                        1));
            }
            const bool auto_ple_fits_with_elastic =
                !is_fixed_ctx
                    ? (fp.aux_mmap_bytes <= moe_host_cap)
                    : (vram::sat_add(all_elastic_moe_bytes, fp.aux_mmap_bytes) <= moe_host_cap);
            const std::size_t elastic_ple_reserve =
                (fp.aux_mmap_bytes > 0 && !primary.is_unified_memory &&
                 (req.ple_io == PleIoPreference::ram ||
                  (req.ple_io == PleIoPreference::auto_pick && auto_ple_fits_with_elastic)))
                    ? fp.aux_mmap_bytes
                    : std::size_t{0};
            const std::size_t moe_host_after_ple = vram::sat_sub(moe_host_cap, elastic_ple_reserve);
            const std::size_t elastic_kv_host_reserve =
                (req.kv_host_mode == tier::HostMode::auto_size && !primary.is_unified_memory)
                    ? std::min(moe_host_after_ple / 4u, 2 * k_gib)
                    : std::size_t{0};
            const std::size_t elastic_host_cap =
                vram::sat_sub(moe_host_after_ple, elastic_kv_host_reserve);
            if (!primary.is_unified_memory && elastic_host_cap > 0) {
                const std::size_t layer_vmm_oh = spilled_layer_vmm_overhead_bytes(fp);
                std::vector<std::size_t> cand_indices;
                cand_indices.reserve(fp.moe_layers.size());
                std::size_t cand_vmm_oh = 0;
                std::size_t cand_host = 0;
                std::size_t cand_reclaim = 0;
                std::size_t pool_headroom = 0;
                if (is_fixed_ctx && target_kv_pages > upfront_kv_pages) {
                    if (!req.is_max_batch_explicit && fp.has_slot_checkpoints) {
                        const int steady_step_pages = std::min(
                            target_kv_pages - upfront_kv_pages,
                            static_cast<int>(ceil_div_size(
                                static_cast<std::size_t>(k_kv_grow_steady_tokens),
                                static_cast<std::size_t>(kvf.page_tokens))));
                        const std::size_t steady_delta_bytes = vram::sat_sub(
                            kvf.mapped_bytes(upfront_kv_pages + steady_step_pages), upfront_kv_bytes);
                        pool_headroom = steady_delta_bytes;
                    } else if (req.is_max_batch_explicit && extra_explicit_slots > 0 &&
                               res_kv_avail_now < need_full_kv) {
                        pool_headroom = extra_explicit_slots;
                    }
                }
                const std::size_t raw_spare = vram::sat_sub(res_kv_avail_now, upfront_kv_bytes);
                const std::size_t target_floor = std::max(min_pool_floor, pool_headroom);
                const std::size_t pool_need = vram::sat_add(upfront_kv_bytes, target_floor);
                const std::size_t spare_above_upfront =
                    (res_kv_avail_now >= pool_need) ? (res_kv_avail_now - pool_need) : raw_spare;
                for (std::size_t r = fp.moe_layers.size(); r > 0; --r) {
                    const std::size_t i = r - 1;
                    const LayerExpertFootprint& l = fp.moe_layers[i];
                    const LayerExpertPlan& lp = plan.expert_layers[i];
                    if (lp.peer_vram_slots > 0 || lp.primary_vram_slots < l.experts) continue;
                    const int floor_s =
                        compute_reclaim_floor_slots(l, req.max_decode_m, SpillMode::gpu);
                    if (l.experts <= floor_s) continue;
                    const std::size_t layer_full_b = vram::mul_div_floor(
                        static_cast<std::size_t>(l.experts), l.expert_slab_bytes, 1);
                    const std::size_t layer_reclaim_b = vram::mul_div_floor(
                        static_cast<std::size_t>(l.experts - floor_s), l.expert_slab_bytes, 1);
                    if (layer_reclaim_b <= layer_vmm_oh) continue;
                    if (vram::sat_add(cand_host, layer_full_b) > elastic_host_cap) continue;
                    if (vram::sat_add(cand_vmm_oh, layer_vmm_oh) > spare_above_upfront) break;
                    cand_indices.push_back(i);
                    cand_host = vram::sat_add(cand_host, layer_full_b);
                    cand_vmm_oh = vram::sat_add(cand_vmm_oh, layer_vmm_oh);
                    cand_reclaim = vram::sat_add(cand_reclaim, layer_reclaim_b);
                    const std::size_t eff_kv_now = vram::sat_sub(res_kv_after_pool, cand_vmm_oh);
                    const std::size_t eff_reclaim = align_down_size(cand_reclaim, k_vmm_gran_bytes);
                    if (vram::sat_add(eff_kv_now, eff_reclaim) >= need_full_kv) {
                        covered_by_elastic = true;
                    }
                }
                const bool apply_elastic =
                    is_fixed_ctx ? covered_by_elastic
                                 : (!cand_indices.empty() &&
                                    align_down_size(cand_reclaim, k_vmm_gran_bytes) > cand_vmm_oh);
                const std::size_t eff_free_after_kv =
                    vram::sat_sub(vram::sat_sub(res_kv_avail_now, cand_vmm_oh), upfront_kv_bytes);
                const bool starves_pool =
                    pool_headroom > 0 &&
                    ((apply_elastic && eff_free_after_kv < pool_headroom) ||
                     (is_fixed_ctx && !covered_by_elastic && res_kv_avail_now >= pool_need));
                if (apply_elastic && !starves_pool) {
                    for (std::size_t idx : cand_indices) {
                        plan.expert_layers[idx].is_elastic = true;
                    }
                    res_cards[0].expert_vram_bytes =
                        vram::sat_add(res_cards[0].expert_vram_bytes, cand_vmm_oh);
                } else if (starves_pool) {
                    spill_pool_headroom = pool_headroom;
                    used_resident_path = false;
                }
            }
            if (is_fixed_ctx && !covered_by_elastic && !primary.is_unified_memory) {
                used_resident_path = false;
            }
        }
    }

    if (used_resident_path) {
        plan.cards = std::move(res_cards);
    } else {
        is_spilled_moe = true;
        if (!pre_spill_dec.reject_reason.empty()) {
            plan.reject_reason = pre_spill_dec.reject_reason;
            return plan;
        }
        eff_spill_mode = pre_spill_dec.mode;
        plan.resolved_spill_mode = eff_spill_mode;
        plan.spill_mode_fallback_reason = pre_spill_dec.fallback_reason;
        if (primary_usable_spill < upfront_base_need) {
            fill_max_startable_by_fmt(
                fp, kvf.granularity_bytes,
                vram::sat_sub(primary_usable_spill,
                              vram::sat_add(primary_static_bytes, scratch_and_graph)),
                target_ctx_tokens, plan.max_startable_ctx_by_fmt);
            plan.reject_reason =
                "insufficient primary VRAM after spilled-MoE reserve (need " +
                format_mib(upfront_base_need) + " MiB, usable " + format_mib(primary_usable_spill) +
                " MiB, deficit " + format_mib(upfront_base_need - primary_usable_spill) + " MiB)" +
                format_kv_fit_hint(plan.max_startable_ctx_by_fmt, plan.resolved_kv_format,
                                   target_ctx_tokens);
            return plan;
        }
        const std::size_t spill_moe_base = primary_usable_spill - upfront_base_need;
        const std::size_t fixed_target_kv =
            (req.kv_grow && is_fixed_ctx)
                ? kvf.mapped_bytes(static_cast<int>(ceil_div_size(
                               static_cast<std::size_t>(target_ctx_tokens),
                               static_cast<std::size_t>(kvf.page_tokens))))
                : std::size_t{0};
        const std::size_t min_kv_reclaim_bytes = vram::sat_sub(fixed_target_kv, upfront_kv_bytes);
        const int steady_pages = req.kv_grow
            ? static_cast<int>(ceil_div_size(
                  static_cast<std::size_t>(std::min(target_ctx_tokens, k_kv_grow_steady_tokens)),
                  static_cast<std::size_t>(kvf.page_tokens)))
            : upfront_kv_pages;
        const WorkingSet kv{upfront_kv_bytes,
                            kvf.mapped_bytes(std::max(upfront_kv_pages, steady_pages))};
        const auto runtime_upgrade = vram::sat_add(
            vram::sat_add(fp.prefill.upgrade_bytes(), kv.upgrade_bytes()),
            req.has_drafter ? storage.upgrade_bytes() : 0);
        const auto slot_target = std::max(spill_pool_headroom, extra_explicit_slots);
        const auto preferred = std::max(spill_pool_headroom,
                                        vram::sat_add(runtime_upgrade, extra_explicit_slots));
        bool placed = false;
        std::optional<std::size_t> previous;
        for (const auto reserve : {preferred, slot_target, spill_pool_headroom}) {
            if (previous == reserve || (reserve >= spill_moe_base && reserve > spill_pool_headroom)) {
                continue;
            }
            previous = reserve;
            auto cards = plan.cards;
            std::vector<LayerExpertPlan> layers;
            std::string rejection;
            if (place_spilled_moe(active_devices, spill_budgets,
                                  vram::sat_sub(spill_moe_base, reserve), moe_host_cap,
                                  min_kv_reclaim_bytes, fp, req, eff_spill_mode, layers, cards,
                                  rejection)) {
                plan.expert_layers = std::move(layers);
                plan.cards = std::move(cards);
                plan.reject_reason.clear();
                placed = true;
                break;
            }
            plan.reject_reason = std::move(rejection);
        }
        if (!placed) {
            std::size_t mand_moe = 0;
            const std::size_t vmm_oh = spilled_layer_vmm_overhead_bytes(fp);
            for (const LayerExpertFootprint& l : fp.moe_layers) {
                const int min_s = compute_min_live_slots(l, req.max_decode_m, eff_spill_mode);
                mand_moe = vram::sat_add(
                    mand_moe,
                    vram::sat_add(vram::mul_div_floor(static_cast<std::size_t>(min_s),
                                                      l.expert_slab_bytes, 1),
                                  vmm_oh));
            }
            const std::size_t kv_avail_after_moe = vram::sat_sub(
                primary_usable_spill,
                vram::sat_add(vram::sat_add(primary_static_bytes, scratch_and_graph), mand_moe));
            fill_max_startable_by_fmt(fp, kvf.granularity_bytes, kv_avail_after_moe, target_ctx_tokens,
                                      plan.max_startable_ctx_by_fmt);
            plan.reject_reason += format_kv_fit_hint(
                plan.max_startable_ctx_by_fmt, plan.resolved_kv_format, target_ctx_tokens);
            return plan;
        }
    }
    bool any_layer_spilled = false;
    for (std::size_t i = 0; i < fp.moe_layers.size(); ++i) {
        const LayerExpertFootprint& l = fp.moe_layers[i];
        const LayerExpertPlan& lp = plan.expert_layers[i];
        if (lp.peer_vram_slots == 0 && lp.primary_vram_slots < l.experts) {
            any_layer_spilled = true;
            break;
        }
    }
    plan.has_spilled_experts = any_layer_spilled;
    if (!any_layer_spilled) {
        plan.resolved_spill_mode = SpillMode::gpu;
        plan.spill_mode_fallback_reason.clear();
    }

    const std::vector<CardBudget>& active_budgets = is_spilled_moe ? spill_budgets : res_budgets;
    const std::size_t primary_usable = is_spilled_moe ? primary_usable_spill : primary_usable_res;

    const std::size_t layer_vmm_overhead = spilled_layer_vmm_overhead_bytes(fp);
    std::size_t reclaimable_lru_bytes = 0;
    std::size_t min_moe_vram_bytes = 0;
    for (std::size_t i = 0; i < fp.moe_layers.size(); ++i) {
        const LayerExpertFootprint& l = fp.moe_layers[i];
        const LayerExpertPlan& lp = plan.expert_layers[i];
        if (lp.peer_vram_slots > 0) continue;
        if (lp.primary_vram_slots < l.experts || lp.is_elastic) {
            const int floor_slots = std::min(
                lp.primary_vram_slots,
                compute_reclaim_floor_slots(l, req.max_decode_m,
                                            lp.is_elastic ? SpillMode::gpu : eff_spill_mode));
            const int reclaim_slots = lp.primary_vram_slots - floor_slots;
            const std::size_t lru_bytes = vram::mul_div_floor(
                static_cast<std::size_t>(reclaim_slots), l.expert_slab_bytes, 1);
            reclaimable_lru_bytes = vram::sat_add(reclaimable_lru_bytes, lru_bytes);
            const std::size_t keep_bytes = vram::mul_div_floor(
                static_cast<std::size_t>(lp.fetch_scratch_slots + floor_slots),
                l.expert_slab_bytes, 1);
            min_moe_vram_bytes = vram::sat_add(
                min_moe_vram_bytes, vram::sat_add(keep_bytes, layer_vmm_overhead));
        } else {
            min_moe_vram_bytes = vram::sat_add(
                min_moe_vram_bytes,
                vram::mul_div_floor(static_cast<std::size_t>(l.experts), l.expert_slab_bytes, 1));
        }
    }
    plan.kv_elastic_reclaimable_bytes =
        req.kv_grow ? align_down_size(reclaimable_lru_bytes, k_vmm_gran_bytes) : 0;

    const std::size_t primary_non_kv = vram::sat_add(
        vram::sat_add(primary_static_bytes, scratch_and_graph), plan.cards[0].expert_vram_bytes);
    const std::size_t primary_kv_avail_now = vram::sat_sub(primary_usable, primary_non_kv);
    const std::size_t primary_kv_avail_max =
        vram::sat_add(primary_kv_avail_now, plan.kv_elastic_reclaimable_bytes);

    if (!req.kv_grow) {
        if (is_fixed_ctx) {
            plan.fitted_ctx_tokens = target_ctx_tokens;
        } else if (plan.fitted_ctx_tokens < k_min_ctx_tokens) {
            plan.reject_reason = "insufficient VRAM to fit minimum 16-token context (--kv-grow=off)";
            return plan;
        }
        plan.kv_reserved_pages = upfront_kv_pages;
        plan.kv_initial_mapped_pages = upfront_kv_pages;
        const std::size_t need_kv = kvf.mapped_bytes(plan.kv_reserved_pages);
        if (need_kv > primary_kv_avail_now) {
            fill_max_startable_by_fmt(fp, kvf.granularity_bytes, primary_kv_avail_now, target_ctx_tokens,
                                      plan.max_startable_ctx_by_fmt);
            plan.reject_reason =
                "insufficient primary VRAM for contiguous KV cache (need " + format_mib(need_kv) +
                " MiB, available " + format_mib(primary_kv_avail_now) + " MiB)" +
                format_kv_fit_hint(plan.max_startable_ctx_by_fmt, plan.resolved_kv_format,
                                   target_ctx_tokens);
            return plan;
        }
    } else {
        if (is_fixed_ctx) {
            plan.fitted_ctx_tokens = target_ctx_tokens;
            plan.kv_reserved_pages = static_cast<int>(ceil_div_size(
                static_cast<std::size_t>(plan.fitted_ctx_tokens), static_cast<std::size_t>(kvf.page_tokens)));
            const std::size_t need_kv = kvf.mapped_bytes(plan.kv_reserved_pages);
            const std::size_t max_possible_kv =
                vram::sat_sub(primary_usable,
                              vram::sat_add(vram::sat_add(primary_static_bytes, scratch_and_graph),
                                            min_moe_vram_bytes));
            if (need_kv > primary_kv_avail_max || need_kv > max_possible_kv) {
                const std::size_t raw_kv_budget = std::min(primary_kv_avail_max, max_possible_kv);
                fill_max_startable_by_fmt(fp, kvf.granularity_bytes, raw_kv_budget, target_ctx_tokens,
                                          plan.max_startable_ctx_by_fmt);
                plan.reject_reason =
                    "requested context (" + std::to_string(plan.fitted_ctx_tokens) + " tokens, " +
                    format_mib(need_kv) +
                    " MiB KV) exceeds primary VRAM + elastic MoE reclaim (" +
                    format_mib(raw_kv_budget) + " MiB)" +
                    format_kv_fit_hint(plan.max_startable_ctx_by_fmt, plan.resolved_kv_format,
                                       target_ctx_tokens);
                return plan;
            }
        } else {
            plan.fitted_ctx_tokens = largest_context(primary_kv_avail_max, kvf, target_ctx_tokens);
            if (plan.fitted_ctx_tokens < k_min_ctx_tokens) {
                plan.reject_reason = "insufficient VRAM to fit minimum 16-token context";
                return plan;
            }
            plan.kv_reserved_pages = static_cast<int>(ceil_div_size(
                static_cast<std::size_t>(plan.fitted_ctx_tokens), static_cast<std::size_t>(kvf.page_tokens)));
        }
        const int want_pages = std::min(
            plan.kv_reserved_pages,
            static_cast<int>(ceil_div_size(static_cast<std::size_t>(k_kv_grow_steady_tokens),
                                           static_cast<std::size_t>(kvf.page_tokens))));
        const int floor_pages = std::min(plan.kv_floor_pages, plan.kv_reserved_pages);
        plan.kv_initial_mapped_pages =
            std::max(floor_pages, kvf.fitting_pages(primary_kv_avail_now, want_pages));
    }

    const auto reserved = kvf.extent(plan.kv_reserved_pages, kvf.granularity_bytes);
    if (!reserved) {
        plan.reject_reason = "KV mapping exceeds the addressable byte range";
        return plan;
    }
    const std::size_t kv_reserved_bytes = *reserved;
    const std::size_t kv_initial_mapped_bytes = kvf.mapped_bytes(plan.kv_initial_mapped_pages);
    plan.pool.checkpoint_slots = fp.has_slot_checkpoints ? 1 : 0;

    const bool any_elastic_full =
        std::any_of(plan.expert_layers.begin(), plan.expert_layers.end(),
                    [](const LayerExpertPlan& lp) noexcept { return lp.is_elastic; });
    plan.runtime_pin_overhead_bytes = compute_runtime_pin_overhead_bytes(
        fp, req, plan.has_spilled_experts || any_elastic_full, primary.is_unified_memory);
    const std::size_t avail_pin_cap = vram::sat_sub(pin_cap, plan.runtime_pin_overhead_bytes);

    const std::size_t fixed_host_bytes =
        vram::sat_add(plan.is_embed_host ? fp.embed_bytes : 0, auxiliary_pin_bytes);
    if (!primary.is_unified_memory && fixed_host_bytes > 0 && fixed_host_bytes > avail_pin_cap) {
        plan.reject_reason = "host pinned RAM needed for embeddings/aux (" +
                             format_mib(fixed_host_bytes) + " MiB + " +
                             format_mib(plan.runtime_pin_overhead_bytes) +
                             " MiB runtime overhead) exceeds safe host pin budget (" +
                             format_mib(pin_cap) + " MiB)";
        return plan;
    }
    std::size_t rem_pin_cap = vram::sat_sub(avail_pin_cap, fixed_host_bytes);

    if (!fp.supports_tier_parking) {
        plan.host_kv_budget_bytes = 0;
    } else if (req.kv_host_mode == tier::HostMode::fixed_bytes) {
        if (req.kv_host_budget_bytes > rem_pin_cap) {
            plan.reject_reason = "requested --kv-host-budget (" +
                                 format_mib(req.kv_host_budget_bytes) +
                                 " MiB) exceeds remaining safe host pin budget (" +
                                 format_mib(rem_pin_cap) + " MiB)";
            return plan;
        }
        plan.host_kv_budget_bytes = req.kv_host_budget_bytes;
        plan.host_kv_disable_reason =
            plan.host_kv_budget_bytes == 0 ? std::string("user_disabled") : std::string{};
        rem_pin_cap -= req.kv_host_budget_bytes;
    }

    if (fp.aux_mmap_bytes > 0 && req.ple_io == PleIoPreference::ram) {
        if (!primary.is_unified_memory && fp.aux_mmap_bytes > rem_pin_cap) {
            plan.reject_reason = "requested --ple-io ram needs " + format_mib(fp.aux_mmap_bytes) +
                                 " MiB pinned host RAM, exceeding remaining safe host pin budget (" +
                                 format_mib(rem_pin_cap) + " MiB)";
            return plan;
        }
        plan.resolved_ple_io = PleIoPreference::ram;
        plan.ple_host_ram_bytes = fp.aux_mmap_bytes;
        rem_pin_cap = vram::sat_sub(rem_pin_cap, fp.aux_mmap_bytes);
    }

    bool ple_reserved_early = false;
    if (fp.aux_mmap_bytes > 0 && req.ple_io == PleIoPreference::auto_pick &&
        !primary.is_unified_memory && fp.aux_mmap_bytes <= rem_pin_cap &&
        (!req.moe_host_bytes.has_value() ||
         *req.moe_host_bytes <= vram::sat_sub(rem_pin_cap, fp.aux_mmap_bytes))) {
        std::size_t required_moe_ram = 0;
        for (std::size_t i = 0; i < fp.moe_layers.size(); ++i) {
            const LayerExpertFootprint& l = fp.moe_layers[i];
            const LayerExpertPlan& lp = plan.expert_layers[i];
            if (lp.peer_vram_slots > 0 ||
                (lp.primary_vram_slots >= l.experts && !lp.is_elastic)) {
                continue;
            }
            required_moe_ram = vram::sat_add(
                required_moe_ram,
                vram::mul_div_floor(static_cast<std::size_t>(l.experts), l.expert_slab_bytes, 1));
        }
        const std::size_t moe_budget_left = vram::sat_sub(rem_pin_cap, fp.aux_mmap_bytes);
        const bool allow_nvme_tradeoff =
            fp.supports_nvme_experts && !is_fixed_ctx && !any_elastic_full;
        if (required_moe_ram <= moe_budget_left || allow_nvme_tradeoff) {
            plan.resolved_ple_io = PleIoPreference::ram;
            plan.ple_host_ram_bytes = fp.aux_mmap_bytes;
            rem_pin_cap -= fp.aux_mmap_bytes;
            ple_reserved_early = true;
        }
    }

    if (req.moe_host_bytes.has_value() && *req.moe_host_bytes > rem_pin_cap) {
        plan.reject_reason = "requested --moe-host-budget (" + format_mib(*req.moe_host_bytes) +
                             " MiB) exceeds remaining safe host pin budget (" +
                             format_mib(rem_pin_cap) + " MiB)";
        return plan;
    }
    std::size_t moe_ram_rem = req.moe_host_bytes.value_or(rem_pin_cap);
    std::size_t spilled_need_bytes = 0;
    std::size_t disjoint_need_bytes = 0;
    std::size_t nvme_deficit_bytes = 0;
    bool has_nvme_spill = false;
    for (std::size_t i = 0; i < fp.moe_layers.size(); ++i) {
        const LayerExpertFootprint& l = fp.moe_layers[i];
        LayerExpertPlan& lp = plan.expert_layers[i];
        if (lp.peer_vram_slots > 0) continue;
        if (lp.primary_vram_slots >= l.experts && !lp.is_elastic) continue;
        const std::size_t layer_full_bytes =
            vram::mul_div_floor(static_cast<std::size_t>(l.experts), l.expert_slab_bytes, 1);
        const int off_gpu_slots = std::max(0, l.experts - lp.primary_vram_slots);
        const std::size_t layer_disjoint_bytes =
            vram::mul_div_floor(static_cast<std::size_t>(off_gpu_slots), l.expert_slab_bytes, 1);
        spilled_need_bytes = vram::sat_add(spilled_need_bytes, layer_full_bytes);
        disjoint_need_bytes = vram::sat_add(disjoint_need_bytes, layer_disjoint_bytes);
        const int fit_ram =
            l.expert_slab_bytes > 0
                ? static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(l.experts),
                                                         moe_ram_rem / l.expert_slab_bytes))
                : 0;
        lp.ram_slots = fit_ram;
        lp.nvme_slots = l.experts - fit_ram;
        const std::size_t used =
            vram::mul_div_floor(static_cast<std::size_t>(fit_ram), l.expert_slab_bytes, 1);
        moe_ram_rem = vram::sat_sub(moe_ram_rem, used);
        plan.expert_ram_bytes = vram::sat_add(plan.expert_ram_bytes, used);
        if (lp.nvme_slots > 0) {
            has_nvme_spill = true;
            nvme_deficit_bytes = vram::sat_add(
                nvme_deficit_bytes,
                vram::mul_div_floor(static_cast<std::size_t>(lp.nvme_slots), l.expert_slab_bytes, 1));
        }
    }
    if (!plan.has_spilled_experts && !any_elastic_full) {
        plan.expert_backing = ExpertBacking::none;
    } else if (!has_nvme_spill) {
        plan.expert_backing = ExpertBacking::pinned_ram;
        plan.expert_disjoint_host_bytes = disjoint_need_bytes;
    } else if (eff_spill_mode == SpillMode::hybrid && fp.supports_mmap_experts) {
        plan.expert_ram_bytes = 0;
        for (std::size_t i = 0; i < fp.moe_layers.size(); ++i) {
            const LayerExpertFootprint& l = fp.moe_layers[i];
            LayerExpertPlan& lp = plan.expert_layers[i];
            if (lp.peer_vram_slots > 0 || (lp.primary_vram_slots >= l.experts && !lp.is_elastic)) {
                continue;
            }
            lp.ram_slots = 0;
            lp.nvme_slots = l.experts;
        }
        plan.expert_backing = ExpertBacking::file_mmap;
        plan.expert_mmap_bytes = spilled_need_bytes;
        plan.expert_disjoint_host_bytes = disjoint_need_bytes;
    } else {
        if (!fp.supports_nvme_experts) {
            if (req.moe_host_bytes.has_value() && *req.moe_host_bytes == 0) {
                plan.reject_reason =
                    "spilled MoE experts require " + format_mib(spilled_need_bytes) +
                    " MiB pinned host RAM, but --moe-host-budget is off (model does not support NVMe expert tier)";
            } else if (req.moe_host_bytes.has_value()) {
                plan.reject_reason =
                    "spilled MoE experts require " + format_mib(spilled_need_bytes) +
                    " MiB pinned host RAM, exceeding --moe-host-budget (" +
                    format_mib(*req.moe_host_bytes) + " MiB, deficit " +
                    format_mib(nvme_deficit_bytes) +
                    " MiB; model does not support NVMe expert tier)";
            } else {
                plan.reject_reason =
                    "spilled MoE experts require " + format_mib(spilled_need_bytes) +
                    " MiB pinned host RAM, exceeding remaining safe host pin budget (" +
                    format_mib(rem_pin_cap) + " MiB, deficit " + format_mib(nvme_deficit_bytes) +
                    " MiB; raise SEPPIA_HOST_PIN_LIMIT_MB or add host RAM; model does not support NVMe expert tier)";
            }
            return plan;
        }
        if (eff_spill_mode == SpillMode::hybrid) {
            if (req.spill_mode == SpillMode::hybrid) {
                plan.reject_reason =
                    "requested --spill-mode hybrid does not support NVMe expert spilling (" +
                    format_mib(nvme_deficit_bytes) + " MiB expert deficit in host RAM)";
                return plan;
            }
            PlanRequest gpu_req = req;
            gpu_req.spill_mode = SpillMode::gpu;
            MemoryPlan fallback = plan_layout(devices, host, fp, gpu_req, choice);
            if (fallback.has_spilled_experts) {
                fallback.spill_mode_fallback_reason =
                    "NVMe expert tier active (" + format_mib(nvme_deficit_bytes) +
                    " MiB overflow beyond host RAM)";
            }
            return fallback;
        }
        plan.expert_backing = ExpertBacking::pinned_ram;
        plan.expert_disjoint_host_bytes = disjoint_need_bytes;
    }
    rem_pin_cap = vram::sat_sub(rem_pin_cap, plan.expert_ram_bytes);

    if (fp.aux_mmap_bytes > 0 && req.ple_io != PleIoPreference::ram && !ple_reserved_early) {
        if (req.ple_io == PleIoPreference::direct) {
            plan.resolved_ple_io = PleIoPreference::direct;
            plan.ple_host_ram_bytes =
                compute_direct_ple_cache_bytes(fp.aux_mmap_bytes, req.ple_cache_bytes, host.mem);
            rem_pin_cap = vram::sat_sub(rem_pin_cap, plan.ple_host_ram_bytes);
        } else if (req.ple_io == PleIoPreference::mmap) {
            plan.resolved_ple_io = PleIoPreference::mmap;
            plan.ple_host_ram_bytes = 0;
        } else {
            if (!primary.is_unified_memory && fp.aux_mmap_bytes <= rem_pin_cap) {
                plan.resolved_ple_io = PleIoPreference::ram;
                plan.ple_host_ram_bytes = fp.aux_mmap_bytes;
                rem_pin_cap -= fp.aux_mmap_bytes;
            } else {
                plan.resolved_ple_io = PleIoPreference::mmap;
                plan.ple_host_ram_bytes = 0;
            }
        }
    }

    if (!fp.supports_tier_parking) {
        plan.host_kv_budget_bytes = 0;
        plan.host_kv_disable_reason = "unsupported_model";
    } else if (req.kv_host_mode == tier::HostMode::auto_size) {
        const std::size_t already_pinned_bytes = vram::sat_add(
            vram::sat_add(host.pinned_bytes, fixed_host_bytes),
            vram::sat_add(plan.expert_ram_bytes, plan.ple_host_ram_bytes));
        const std::size_t full_snapshot_bytes =
            vram::sat_add(kv_reserved_bytes, fp.bytes_per_checkpoint);
        plan.host_kv_budget_bytes = vram::auto_host_kv_budget_bytes(
            host.mem.total_bytes, already_pinned_bytes, rem_pin_cap, full_snapshot_bytes,
            host.page_bytes);
        if (plan.host_kv_budget_bytes > 0) {
            plan.host_kv_disable_reason.clear();
        } else if (primary.is_unified_memory) {
            plan.host_kv_disable_reason = "unified_memory";
        } else if (rem_pin_cap > 0 && rem_pin_cap >= host.page_bytes && full_snapshot_bytes == 0) {
            plan.host_kv_disable_reason = "no_kv_snapshot";
        } else {
            plan.host_kv_disable_reason = "insufficient_free_ram";
        }
    } else if (req.kv_host_mode == tier::HostMode::disabled) {
        plan.host_kv_budget_bytes = 0;
        plan.host_kv_disable_reason = "user_disabled";
    }

    plan.cards[0].static_weights_bytes = primary_static_bytes;
    plan.cards[0].kv_reserved_bytes = kv_reserved_bytes;
    plan.cards[0].kv_initial_mapped_bytes = kv_initial_mapped_bytes;
    plan.cards[0].scratch_and_graph_bytes = scratch_and_graph;

    const std::size_t uma_total_host =
        primary.is_unified_memory ? vram::sat_add(uma_fixed_host_bytes, plan.host_kv_budget_bytes) : 0;
    for (std::size_t c = 0; c < active_devices.size(); ++c) {
        CardAllocation& ca = plan.cards[c];
        const CardBudget& cb = active_budgets[c];
        ca.vram_floor_bytes = cb.floor_bytes;
        const std::size_t allocated = vram::sat_add(
            vram::sat_add(ca.static_weights_bytes, ca.expert_vram_bytes),
            vram::sat_add(ca.kv_initial_mapped_bytes, ca.scratch_and_graph_bytes));
        const std::size_t card_uma_host = (c == 0) ? uma_total_host : 0;
        const auto runtime = vram::phase_peak(c == 0 ? conversion : 0, ca.scratch_and_graph_bytes,
                                               ca.kv_initial_mapped_bytes);
        if (!vram::fits(cb.usable_bytes, ca.static_weights_bytes, ca.expert_vram_bytes, runtime,
                        card_uma_host)) {
            plan.reject_reason = "device " + std::to_string(ca.device_id) +
                                 ": simultaneous allocations exceed the usable budget";
            return plan;
        }
        ca.estimated_free_vram_bytes =
            vram::sat_sub(vram::sat_add(cb.base_free_bytes, cb.reclaim_bytes),
                          vram::sat_add(allocated, card_uma_host));
    }

    if (req.vision_mode == VisionMode::dynamic) {
        const std::size_t vision_need =
            fp.vision_dynamic_peak_bytes > 0 ? fp.vision_dynamic_peak_bytes : fp.vision_bytes;
        const std::size_t primary_allocated = vram::sat_add(
            vram::sat_add(plan.cards[0].static_weights_bytes, plan.cards[0].expert_vram_bytes),
            vram::sat_add(plan.cards[0].kv_initial_mapped_bytes,
                          plan.cards[0].scratch_and_graph_bytes));
        const std::size_t primary_unused = vram::sat_sub(primary_usable, primary_allocated);
        const std::size_t dynamic_avail = vram::sat_add(primary_unused, reclaimable_lru_bytes);
        if (vision_need > dynamic_avail) {
            if (auto_downgraded_vision) {
                req.vision_mode = VisionMode::off;
                plan.vision_mode = VisionMode::off;
            } else {
                plan.reject_reason = "VisionMode::dynamic needs " + format_mib(vision_need) +
                                     " MiB peak VRAM, but only " + format_mib(dynamic_avail) +
                                     " MiB is available above floor + reclaimable MoE LRU";
                return plan;
            }
        }
    }

    plan.recommended_max_slots =
        compute_recommended_max_slots(fp, plan.expert_layers, req.max_batch_slots);
    const std::size_t avail_for_kv_all_fmts = vram::sat_sub(
        primary_usable, vram::sat_add(vram::sat_add(primary_static_bytes, scratch_and_graph),
                                      min_moe_vram_bytes));
    fill_max_startable_by_fmt(fp, kvf.granularity_bytes, avail_for_kv_all_fmts, target_ctx_tokens,
                              plan.max_startable_ctx_by_fmt);
    const int fp_experts = fp.moe_layers.empty() ? 0 : fp.moe_layers[0].experts;
    const ResidencySummary res =
        summarize_residency(plan, static_cast<int>(fp.moe_layers.size()), fp_experts);
    plan.resident_layers = res.resident_layers;
    plan.total_layers = res.total_layers;
    plan.resident_ratio = res.resident_ratio;
    if (choice) plan.drafter_placement = *choice;
    plan.is_feasible = true;
    return plan;
}

}  // namespace

MemoryPlan plan_memory(std::span<const DeviceSnapshot> devices, const HostSnapshot& host,
                       const ModelFootprint& fp, const PlanRequest& req) {
    if (!req.has_drafter || fp.drafter.choices.empty()) {
        return plan_layout(devices, host, fp, req, nullptr);
    }
    const auto limit = req.context_limit(fp);
    MemoryPlan best;
    for (const auto& choice : fp.drafter.choices) {
        MemoryPlan plan = plan_layout(devices, host, fp, req, &choice);
        if (plan.is_feasible && plan.fitted_ctx_tokens == limit.tokens) return plan;
        if (!best.is_feasible || (plan.is_feasible && plan.fitted_ctx_tokens > best.fitted_ctx_tokens)) {
            best = std::move(plan);
        }
    }
    return best;
}

ResidencySummary summarize_residency(const MemoryPlan& plan, int total_layers,
                                     int experts_per_layer) noexcept {
    ResidencySummary out{};
    const int moe_layers = static_cast<int>(plan.expert_layers.size());
    out.total_layers = total_layers > 0 ? total_layers : moe_layers;
    out.is_spilled = plan.has_spilled_experts;
    if (!plan.has_spilled_experts || plan.expert_layers.empty()) {
        out.resident_ratio = 1.0;
        out.resident_layers = out.total_layers;
        return out;
    }

    std::size_t vram_slots = 0;
    std::size_t total_slots = 0;
    for (const LayerExpertPlan& lp : plan.expert_layers) {
        const std::size_t v =
            static_cast<std::size_t>(std::max(0, lp.primary_vram_slots)) +
            static_cast<std::size_t>(std::max(0, lp.peer_vram_slots));
        const std::size_t off =
            static_cast<std::size_t>(std::max(0, lp.ram_slots)) +
            static_cast<std::size_t>(std::max(0, lp.nvme_slots));
        const std::size_t layer_total =
            (experts_per_layer > 0) ? static_cast<std::size_t>(experts_per_layer) : (v + off);
        vram_slots += std::min(v, layer_total);
        total_slots += std::max(v, layer_total);
    }
    out.resident_ratio =
        total_slots > 0
            ? std::clamp(static_cast<double>(vram_slots) / static_cast<double>(total_slots), 0.0,
                         1.0)
            : 0.0;

    const int dense_layers = std::max(0, out.total_layers - moe_layers);
    const int accounted_moe = std::min(out.total_layers, moe_layers);
    const double eff_layers =
        static_cast<double>(dense_layers) +
        out.resident_ratio * static_cast<double>(accounted_moe);
    int rounded = static_cast<int>(std::lround(eff_layers));
    if (out.total_layers > 0) rounded = std::clamp(rounded, 0, out.total_layers - 1);
    out.resident_layers = rounded;
    return out;
}

namespace {

nlohmann::ordered_json layout_record(const MemoryPlan& plan, std::string_view stage,
                                     uint64_t generation) {
    using Json = nlohmann::ordered_json;
    const auto& pool = plan.pool;
    Json shape{
        {"ctx_tokens", pool.ctx_tokens},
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
        {"vram_budget_bytes", plan.vram_budget_bytes ? Json(*plan.vram_budget_bytes) : Json(nullptr)}};
    for (const auto& layer : plan.expert_layers) {
        shape["layer_ids"].push_back(layer.layer);
        shape["expert_slots"].push_back(layer.primary_vram_slots);
        shape["fetch_slots"].push_back(layer.fetch_scratch_slots);
    }
    return {{"stage", stage},
            {"generation", generation},
            {"source_id", os::hex_u64(plan.source_id)},
            {"snapshot_id", plan.snapshot_id},
            {"shape", std::move(shape)},
            {"adjustment", plan.is_feasible ? plan.spill_mode_fallback_reason : plan.reject_reason},
            {"completion", plan.has_unresolved_costs ? "unresolved" : generation ? "acquired" : "preview"}};
}

}  // namespace

std::string format_layout(const MemoryPlan& plan, std::string_view stage, uint64_t generation,
                          std::span<const Backing> arenas, const admission::Account& account) {
    auto record = layout_record(plan, stage, generation);
    record["observed_owned_bytes"] = account.owned_bytes;
    record["observed_pending_bytes"] = account.pending_bytes;
    auto& storage = record["arenas"] = nlohmann::ordered_json::array();
    for (const auto& arena : arenas) {
        if (arena.base && arena.bytes) {
            storage.push_back({{"id", reinterpret_cast<std::uintptr_t>(arena.base)},
                               {"bytes", arena.bytes}});
        }
    }
    return record.dump();
}

std::string format_plan(const MemoryPlan& plan, bool as_json) {
    if (as_json) {
        nlohmann::ordered_json j;
        j["is_feasible"] = plan.is_feasible;
        j["layout_v1"] = layout_record(plan, "preview", 0);
        if (plan.drafter_placement) {
            const auto& d = *plan.drafter_placement;
            j["drafter_placement"] = {
                {"format", weights::name_of(d.format)},
                {"codebook_format", weights::name_of(d.codebook_format)},
                {"host_codebooks", d.host_codebooks},
                {"compact_tier", d.compact_tier},
                {"full_ring_cap", d.full_ring_cap},
                {"device_bytes", d.device_bytes},
                {"load_peak_bytes", d.load_peak_bytes},
                {"pinned_host_bytes", d.pinned_host_bytes},
                {"neural_slot_bytes", d.neural_slot_bytes},
                {"max_neural_slots", d.max_neural_slots}};
        }
        j["reject_reason"] = plan.reject_reason;
        j["resolved_kv_format"] = kv::name_of(plan.resolved_kv_format);
        j["is_embed_host"] = plan.is_embed_host;
        j["dense_fp8_repack"] = plan.dense_fp8_repack;
        j["dense_fp8_repack_bytes"] = plan.dense_fp8_repack_bytes;
        j["vision_mode"] = name_of(plan.vision_mode);
        j["fitted_ctx_tokens"] = plan.fitted_ctx_tokens;
        j["mem_bw_gbps"] = plan.mem_bw_gbps;
        int elastic_layers = 0;
        for (const LayerExpertPlan& l : plan.expert_layers) {
            if (l.is_elastic) ++elastic_layers;
        }
        j["resident_layers"] = plan.resident_layers;
        j["total_layers"] = plan.total_layers;
        j["resident_ratio"] = plan.resident_ratio;
        j["elastic_layers"] = elastic_layers;
        j["expert_ram_bytes"] = plan.expert_ram_bytes;
        j["expert_mmap_bytes"] = plan.expert_mmap_bytes;
        j["expert_disjoint_host_bytes"] = plan.expert_disjoint_host_bytes;
        j["expert_backing"] = name_of(plan.expert_backing);
        j["lm_head_q6"] = plan.lm_head_q6;
        j["resolved_ple_io"] = name_of(plan.resolved_ple_io);
        j["ple_host_ram_bytes"] = plan.ple_host_ram_bytes;
        j["kv_reserved_pages"] = plan.kv_reserved_pages;
        j["kv_initial_mapped_pages"] = plan.kv_initial_mapped_pages;
        j["kv_floor_pages"] = plan.kv_floor_pages;
        j["kv_elastic_reclaimable_bytes"] = plan.kv_elastic_reclaimable_bytes;
        j["checkpoint_slots"] = plan.pool.checkpoint_slots;
        j["recommended_max_slots"] = plan.recommended_max_slots;
        j["host_kv_budget_bytes"] = plan.host_kv_budget_bytes;
        j["host_kv_disable_reason"] = plan.host_kv_disable_reason;
        j["runtime_pin_overhead_bytes"] = plan.runtime_pin_overhead_bytes;
        j["resolved_spill_mode"] = name_of(plan.resolved_spill_mode);
        j["has_spilled_experts"] = plan.has_spilled_experts;
        j["spill_mode_fallback_reason"] = plan.spill_mode_fallback_reason;

        if (plan.spec_plan.has_value()) {
            const SpecPlanSummary& sp = *plan.spec_plan;
            j["spec"] = {
                {"kind", std::string(draft::name_of(sp.kind))},
                {"is_auto", sp.is_auto},
                {"max_verify_nodes", sp.max_verify_nodes},
                {"initial_mtp_depth", sp.initial_mtp_depth},
                {"drafter_format", std::string(weights::name_of(sp.drafter_format))},
                {"summary", sp.label},
            };
        }

        nlohmann::ordered_json cards = nlohmann::ordered_json::array();
        for (const CardAllocation& c : plan.cards) {
            cards.push_back({
                {"device_id", c.device_id},
                {"vram_floor_bytes", c.vram_floor_bytes},
                {"static_weights_bytes", c.static_weights_bytes},
                {"expert_vram_bytes", c.expert_vram_bytes},
                {"kv_reserved_bytes", c.kv_reserved_bytes},
                {"kv_initial_mapped_bytes", c.kv_initial_mapped_bytes},
                {"scratch_and_graph_bytes", c.scratch_and_graph_bytes},
                {"estimated_free_vram_bytes", c.estimated_free_vram_bytes},
                {"expert_slots_total", c.expert_slots_total},
            });
        }
        j["cards"] = std::move(cards);

        nlohmann::ordered_json layers = nlohmann::ordered_json::array();
        for (const LayerExpertPlan& l : plan.expert_layers) {
            layers.push_back({
                {"layer", l.layer},
                {"fetch_scratch_slots", l.fetch_scratch_slots},
                {"primary_vram_slots", l.primary_vram_slots},
                {"peer_device_id", l.peer_device_id},
                {"peer_vram_slots", l.peer_vram_slots},
                {"ram_slots", l.ram_slots},
                {"nvme_slots", l.nvme_slots},
                {"is_elastic", l.is_elastic},
            });
        }
        j["expert_layers"] = std::move(layers);

        nlohmann::ordered_json max_ctx = nlohmann::ordered_json::object();
        for (std::size_t i = 0; i < kv::k_format_count; ++i) {
            max_ctx[std::string(kv::name_of(static_cast<kv::Format>(i)))] =
                plan.max_startable_ctx_by_fmt[i];
        }
        j["max_startable_ctx_by_fmt"] = std::move(max_ctx);
        return j.dump(2);
    }

    std::string out;
    out += "GPU Memory Plan: ";
    out += plan.is_feasible ? "FEASIBLE\n" : ("INFEASIBLE (" + plan.reject_reason + ")\n");
    out += "  kv_format=" + std::string(kv::name_of(plan.resolved_kv_format)) +
           " ctx=" + std::to_string(plan.fitted_ctx_tokens) +
           " embed_host=" + (plan.is_embed_host ? "on" : "off") +
           " dense_fp8_repack=" + (plan.dense_fp8_repack ? "on" : "off") +
           " vision=" + std::string(name_of(plan.vision_mode)) +
           " rec_max_slots=" + std::to_string(plan.recommended_max_slots);
    if (plan.lm_head_q6) out += " lm_head_q6=on";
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
    if (plan.spec_plan.has_value()) {
        const SpecPlanSummary& sp = *plan.spec_plan;
        out += "  spec: ";
        if (!sp.label.empty()) {
            out += parse::normalize_display_glyphs(sp.label, false);
        } else if (sp.kind == draft::Kind::none) {
            out += sp.is_auto ? "off" : "off (user)";
        } else {
            out += std::string(draft::name_of(sp.kind));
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
    const std::string bw_str = format_bandwidth(plan.mem_bw_gbps);
    for (std::size_t idx = 0; idx < plan.cards.size(); ++idx) {
        const CardAllocation& c = plan.cards[idx];
        out += "  gpu[" + std::to_string(c.device_id) + "]: static=" +
               format_gib(c.static_weights_bytes) + " GiB, experts=" +
               format_gib(c.expert_vram_bytes) + " GiB (" + std::to_string(c.expert_slots_total) +
               " slots), kv_init=" + format_mib(c.kv_initial_mapped_bytes) +
               " MiB (res=" + format_mib(c.kv_reserved_bytes) + " MiB), scratch=" +
               format_mib(c.scratch_and_graph_bytes) + " MiB, floor=" +
               format_mib(c.vram_floor_bytes) + " MiB, est_free=" +
               format_gib(c.estimated_free_vram_bytes) + " GiB";
        if (idx == 0 && !bw_str.empty()) out += ", bw=" + bw_str;
        out += "\n";
    }
    return out;
}

}  // namespace v084

}  // namespace seppia::gpu
