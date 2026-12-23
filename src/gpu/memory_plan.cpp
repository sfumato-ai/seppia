#include "core/checked.h"
#include "core/os.h"
#include "seppia/memory_cost.h"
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
constexpr int k_min_ctx_tokens = 16;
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

using checked::add;
using checked::mul;

std::size_t sum(std::initializer_list<std::size_t> terms) {
    std::size_t bytes = 0;
    for (auto value : terms) bytes = add(bytes, value);
    return bytes;
}

constexpr Resource ram{ResourceKind::ram};
constexpr Resource commit{ResourceKind::commit};
constexpr Resource pin{ResourceKind::pin};
constexpr Resource file{ResourceKind::file};

Snapshot observe(std::span<const DeviceSnapshot> devices, const HostSnapshot& host,
                 const PlanRequest& request) {
    Snapshot observed;
    const auto& mem = host.mem;
    auto available = mem.available_bytes;
    auto committed = mem.commit_available_bytes;
    std::size_t shared_floor = 0;
    for (const auto& device : devices) {
        const auto free = device.has_nvml_free ? std::min(device.cuda_free_bytes, device.nvml_free_bytes)
                                                : device.cuda_free_bytes;
        const auto occupied = device.total_vram_bytes - free;
        auto increment = std::min(occupied, find_reclaim_bytes(request, device.device_id));
        if (device.is_unified_memory) {
            increment = std::min(increment, mem.total_bytes - std::min(mem.total_bytes, available));
            available = add(available, increment);
            committed = add(committed, increment);
        }
        const auto bytes = add(free, increment);
        const auto floor = request.vram_reserve_bytes.value_or(vram::safety_bytes(bytes));
        if (device.is_unified_memory) {
            available = std::min(available, bytes);
            shared_floor = std::max(shared_floor, floor);
        }
        observed.limits.push_back({{ResourceKind::device, device.device_id},
                                   {bytes, floor, 0, request.vram_budget_bytes},
                                   true, device.is_unified_memory});
    }
    const auto pins = vram::probe_host_budget(mem, host.pinned_bytes, host.pin_limit_bytes,
                                              host.pin_headroom_bytes, host.has_pin_limit_override,
                                              host.is_windows, false);
    observed.limits.push_back({ram, {available, shared_floor}});
    observed.limits.push_back({commit, {committed}});
    observed.limits.push_back({pin, {pins}});
    observed.limits.push_back({file, {std::numeric_limits<std::size_t>::max()}});
    return observed;
}

const admission::Account& account(const Snapshot& snapshot, Resource resource) {
    const auto it = std::ranges::find(snapshot.limits, resource, &Limit::resource);
    if (it == snapshot.limits.end()) throw std::invalid_argument("missing resource account");
    return it->account;
}

void charge(std::vector<PhaseCost>& costs, Phase phase, Resource resource, std::size_t acquire,
            std::size_t release = 0) {
    if (acquire || release) costs.push_back({phase, add(costs.size(), 1), resource, acquire, release});
}

void host_charge(std::vector<PhaseCost>& costs, Phase phase, std::size_t bytes, bool pinned) {
    charge(costs, phase, ram, bytes);
    charge(costs, phase, commit, bytes);
    if (pinned) charge(costs, phase, pin, bytes);
}

std::size_t extent(const KvFormatFootprint& layout, int pages) {
    const auto bytes = layout.extent(pages, layout.granularity_bytes);
    if (!bytes) throw std::overflow_error("KV plane extent overflow");
    return *bytes;
}

std::size_t plane_bytes(const LayerExpertFootprint& l, int slots, std::size_t unit) {
    if (!unit) return mul(slots, l.expert_slab_bytes);
    std::size_t bytes = 0;
    for (const auto stride : l.plane_strides) {
        if (stride) bytes = add(bytes, checked::round_up(mul(stride, slots), unit));
    }
    return bytes ? bytes : checked::round_up(mul(slots, l.expert_slab_bytes), unit);
}

struct Inventory {
    std::vector<LayerExpertPlan> layers;
    std::vector<std::size_t> resident;
    std::vector<int> slots;
    std::size_t reserve = 0;
    std::size_t host = 0;
    std::size_t mapped = 0;
    std::size_t disjoint = 0;
    std::size_t stage = 0;
    std::size_t pinned_stage = 0;
    Capacity capacity{.is_fully_resident = true};
};

struct Placement {
    Inventory fixed;
    std::vector<CacheLayer> cache;
    std::vector<std::size_t> index;
    ExpertBacking backing = ExpertBacking::none;
    SpillMode mode = SpillMode::gpu;
    std::size_t unit = 0;
    bool elastic = false;
    bool uses_tier = false;
    bool valid = true;
};

std::uint32_t integer_weight(float value) {
    if (!(value > 0) || !std::isfinite(value)) throw std::invalid_argument("invalid expert weight");
    const double scaled = std::round(static_cast<double>(value) * 65536);
    if (scaled < 1 || scaled > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("invalid expert weight range");
    }
    return static_cast<std::uint32_t>(scaled);
}

Placement place(const Snapshot& snapshot, std::span<const DeviceSnapshot> devices,
                const HostSnapshot& host, const ModelFootprint& fp, const PlanRequest& request,
                SpillMode mode, ExpertBacking backing, bool peers, std::size_t promote) {
    Placement path;
    path.mode = mode;
    path.backing = backing;
    path.elastic = request.kv_grow && fp.supports_kv_grow() && devices.front().vmm_granularity_bytes;
    path.uses_tier = fp.supports_nvme_experts && mode == SpillMode::gpu;
    path.unit = path.elastic || path.uses_tier ? devices.front().vmm_granularity_bytes : 0;
    auto& p = path.fixed;
    p.resident.resize(devices.size());
    p.slots.resize(devices.size());
    auto available = std::min(request.moe_host_bytes.value_or(std::numeric_limits<std::size_t>::max()),
                              account(snapshot, pin).free_bytes);
    if (backing != ExpertBacking::none && backing != ExpertBacking::file_mmap && path.uses_tier) {
        std::size_t all_ram_need = 0;
        std::size_t nvme_stage = 0;
        for (std::size_t idx = 0; idx < fp.moe_layers.size(); ++idx) {
            const auto& layer = fp.moe_layers[idx];
            if (layer.resident_only || layer.experts == 1 || idx < promote || !layer.measure_tier) {
                continue;
            }
            const auto full_ram =
                layer.measure_tier(layer, 0, layer.experts, path.unit, host.page_bytes).pinned_bytes;
            all_ram_need = add(all_ram_need, full_ram);
            const auto stage_tier = layer.measure_tier(layer, 0, 0, path.unit, host.page_bytes);
            nvme_stage = std::max(nvme_stage, stage_tier.shared_pinned_stage_bytes);
        }
        if (all_ram_need > available) {
            if (nvme_stage > available) {
                path.valid = false;
                return path;
            }
            p.pinned_stage = nvme_stage;
            available -= nvme_stage;
        }
    }
    std::size_t i = 0;
    for (const auto& layer : fp.moe_layers) {
        const auto all = mul(layer.experts, layer.expert_slab_bytes);
        auto& lp = p.layers.emplace_back();
        lp.layer = layer.layer;
        const auto resident = [&](std::size_t card) {
            if (card) {
                lp.peer_device_id = devices[card].device_id;
                lp.peer_vram_slots = layer.experts;
            } else {
                lp.primary_vram_slots = layer.experts;
            }
            p.resident[card] = add(p.resident[card], all);
            p.slots[card] = checked::narrow<int>(add(p.slots[card], layer.experts));
            p.capacity.resident_experts = add(p.capacity.resident_experts, layer.experts);
        };
        if (peers && layer.supports_peer_vram && !layer.measure_tier) {
            for (std::size_t card = 1; card < devices.size(); ++card) {
                const auto& d = devices[card];
                if (!d.supports_p2p_to_primary ||
                    (!request.peer_gpu_ids.empty() &&
                     std::ranges::find(request.peer_gpu_ids, d.device_id) == request.peer_gpu_ids.end())) {
                    continue;
                }
                const auto total = add(p.resident[card], all);
                const auto gap = snapshot.limits[card].account.check(total, total);
                if (!gap.ownership_shortfall_bytes && !gap.physical_shortfall_bytes) {
                    resident(card);
                    break;
                }
            }
        }
        const auto index = i++;
        if (lp.peer_vram_slots) continue;
        if (backing == ExpertBacking::none || layer.resident_only || layer.experts == 1 || index < promote) {
            resident(0);
            continue;
        }
        lp.fetch_scratch_slots = path.uses_tier ? layer.fetch_slots : 0;
        const bool hybrid = mode == SpillMode::hybrid;
        const bool direct = path.elastic && !hybrid && !path.uses_tier;
        const int cap = layer.experts - (direct ? 0 : 1) - lp.fetch_scratch_slots;
        const auto issue = mul(layer.top_k, request.max_decode_m);
        const int floor = lp.fetch_scratch_slots ? 0 :
            hybrid ? std::max(1, std::min(cap, layer.top_k)) :
                     checked::narrow<int>(std::min<std::size_t>(std::max<std::size_t>(1, issue),
                                                               layer.experts - 1));
        if (cap < floor || cap < 0 || !layer.expert_slab_bytes) {
            path.valid = false;
            return path;
        }
        lp.primary_vram_slots = floor;
        lp.is_elastic = path.elastic && !path.uses_tier;
        lp.ram_slots = layer.experts;
        if (backing == ExpertBacking::file_mmap) {
            p.mapped = add(p.mapped, all);
        } else {
            const auto need = [&](int count) {
                return layer.measure_tier
                           ? layer.measure_tier(layer, floor, count, path.unit, host.page_bytes).pinned_bytes
                           : checked::round_up(mul(count, layer.expert_slab_bytes), host.page_bytes);
            };
            if (need(lp.ram_slots) > available && path.uses_tier) {
                const Interval span{0, layer.experts, true};
                lp.ram_slots = largest_fitting({&span, 1}, [&](int count) {
                    return need(count) <= available;
                }).value_or(0);
                lp.nvme_slots = layer.experts - lp.ram_slots;
            }
            const auto charge = need(lp.ram_slots);
            if (charge > available) {
                path.valid = false;
                return path;
            }
            p.host = add(p.host, charge);
            available -= charge;
        }
        path.index.push_back(index);
        path.cache.push_back({layer.layer, floor, cap, integer_weight(layer.slot_weight)});
    }
    return path;
}

Inventory measure(const Placement& path, const ModelFootprint& fp, std::span<const int> counts,
                  std::size_t page_bytes) {
    auto p = path.fixed;
    std::array<std::size_t, 6> misses{};
    for (std::size_t i = 0; i < path.index.size(); ++i) {
        const auto index = path.index[i];
        const auto& layer = fp.moe_layers[index];
        auto& lp = p.layers[index];
        const int floor = lp.primary_vram_slots;
        const int slots = counts[i];
        lp.primary_vram_slots = slots;
        const int fetch = lp.fetch_scratch_slots;
        const auto bytes = [&](int n) {
            if (layer.measure_tier) {
                const auto tier = layer.measure_tier(layer, n, lp.ram_slots, path.unit, page_bytes);
                p.stage = std::max(p.stage, tier.shared_stage_bytes);
                p.pinned_stage = std::max(p.pinned_stage, tier.shared_pinned_stage_bytes);
                return tier.device_bytes;
            }
            return plane_bytes(layer, n + fetch, path.unit);
        };
        const auto live = bytes(slots);
        const auto base = lp.is_elastic ? bytes(floor) : live;
        p.reserve = add(p.reserve, live - base);
        p.resident.front() = add(p.resident.front(), base);
        p.slots.front() = checked::narrow<int>(add(p.slots.front(), slots + fetch));
        p.capacity.resident_experts = add(p.capacity.resident_experts, slots);
        if (slots < layer.experts) p.capacity.is_fully_resident = false;
        p.capacity.min_cached_slots = i ? std::min(slots, p.capacity.min_cached_slots) : slots;
        p.disjoint = add(p.disjoint, mul(layer.experts - slots, layer.expert_slab_bytes));
        if (path.mode == SpillMode::hybrid) {
            const auto offloaded = layer.experts - (lp.is_elastic ? floor : slots);
            for (std::size_t j = 0; j < misses.size(); ++j) {
                misses[j] = std::max(misses[j], mul(offloaded, layer.plane_strides[j]));
            }
            const auto map = add(layer.experts, mul(256, layer.top_k));
            p.stage = add(p.stage, mul(map, sizeof(std::int32_t)));
        }
    }
    for (auto bytes : misses) p.stage = add(p.stage, mul(2, bytes));
    return p;
}

struct Policy {
    const draft::Placement* drafter = nullptr;
    VisionMode vision = VisionMode::off;
    PleIoPreference ple = PleIoPreference::auto_pick;
    bool host_embed = false;
    bool repack = false;
    std::size_t profile = 0;
    std::size_t dispatch = 0;
    std::size_t path = 0;
};

struct Search {
    std::span<const DeviceSnapshot> devices;
    const HostSnapshot& host;
    const ModelFootprint& fp;
    const PlanRequest& request;
    const Snapshot observed;
    Frontier frontier;
    MemoryPlan best;
    std::array<int, kv::k_format_count> maxima{};
    Fit refusal;
    bool minimum_only = false;

    Search(std::span<const DeviceSnapshot> d, const HostSnapshot& h,
           const ModelFootprint& f, const PlanRequest& r)
        : devices(d), host(h), fp(f), request(r), observed(observe(d, h, r)),
          frontier(observed, request.pressures) {
        minimum_only = std::ranges::any_of(request.pressures, [](auto& failure) {
            return !failure.shortfall_bytes;
        });
    }

    bool consider(const Policy& path, const Placement& placement, const Inventory& inventory,
                  kv::Format format, std::size_t priority, int context, int prefix,
                  bool eligible, bool optimize, PoolConfig* stable = nullptr) {
        const auto& device = devices.front();
        const auto primary = observed.limits.front().resource;
        const auto& draft = path.drafter;
        MemoryPlan plan;
        plan.fitted_ctx_tokens = context;
        plan.kv_layout = fp.kv_by_format[static_cast<std::size_t>(format)];
        auto& layout = plan.kv_layout;
        const bool growing = request.kv_grow && fp.supports_kv_grow() && device.vmm_granularity_bytes;
        layout.granularity_bytes = fp.uses_vmm(growing) ? device.vmm_granularity_bytes : 0;
        const auto pages = [&](int tokens) {
            return checked::narrow<int>(checked::ceil_div(tokens, layout.page_tokens));
        };
        plan.kv_reserved_pages = pages(context);
        const int prefill = std::min(context, std::max(1, request.preferred_prefill_tokens));
        const int minimum = std::max(prefill, request.kv_pool_floor_tokens);
        plan.kv_floor_pages = growing ? pages(std::min(context, minimum)) : plan.kv_reserved_pages;
        plan.kv_initial_mapped_pages = growing
            ? pages(std::min(context, std::max(minimum, k_kv_grow_steady_tokens)))
            : plan.kv_reserved_pages;
        const auto initial = extent(layout, plan.kv_initial_mapped_pages);
        const auto reserved = extent(layout, plan.kv_reserved_pages);
        plan.resolved_kv_format = format;
        plan.is_embed_host = path.host_embed;
        plan.vision_mode = path.vision;
        plan.dense_fp8_repack = path.repack;
        plan.dense_fp8_repack_bytes = path.repack ? fp.dense_fp8_repack_delta_bytes : 0;
        plan.resolved_ple_io = path.ple;
        plan.ple_host_ram_bytes = path.ple == PleIoPreference::ram ? fp.aux_mmap_bytes :
            path.ple == PleIoPreference::direct
                ? compute_direct_ple_cache_bytes(fp.aux_mmap_bytes, request.ple_cache_bytes, host.mem)
                : 0;
        plan.lm_head_q6 = request.lm_head_q6 && fp.lm_head_q6_bytes;
        plan.resolved_spill_mode = placement.mode;
        plan.has_spilled_experts = !placement.cache.empty();
        plan.expert_backing = placement.backing;
        plan.expert_ram_bytes = inventory.host;
        plan.runtime_pin_overhead_bytes = inventory.pinned_stage;
        plan.expert_mmap_bytes = inventory.mapped;
        plan.expert_disjoint_host_bytes = inventory.disjoint;
        plan.kv_elastic_reclaimable_bytes = inventory.reserve;
        plan.mem_bw_gbps = device.facts.mem_bw_gbps;
        if (draft) plan.drafter_placement = *draft;
        const auto draft_bytes = draft ? draft->device_bytes : fp.drafter.storage.minimum_bytes;
        const auto ring = draft ? draft->neural_slot_bytes : fp.drafter.neural_slot_bytes;
        const auto draft_weights = request.has_drafter ? draft_bytes : std::size_t{0};
        const auto target_weights = sum({fp.static_dense_bytes, path.host_embed ? 0 : fp.embed_bytes,
            plan.lm_head_q6 ? fp.lm_head_q6_bytes : fp.lm_head_bytes,
            path.vision == VisionMode::resident ? fp.vision_bytes : 0, fp.pruned_unembed_bytes,
            plan.dense_fp8_repack_bytes});
        const auto weights = add(target_weights, draft_weights);
        const auto pinned = [&](std::size_t bytes) { return checked::round_up(bytes, host.page_bytes); };
        const auto aux = sum({pinned(fp.aux_pinned_ram_bytes),
            path.host_embed ? fp.embed_host_bytes(host.page_bytes) : 0,
            draft ? pinned(draft->pinned_host_bytes) : 0, inventory.host, inventory.pinned_stage});
        if (fp.supports_tier_parking && request.kv_host_mode == tier::HostMode::fixed_bytes) {
            plan.host_kv_budget_bytes = pinned(request.kv_host_budget_bytes);
        }
        Choice choice;
        const auto dispatch = add(mul(path.path, 2), request.has_drafter ? 1 : 0);
        choice.id.path = add(mul(dispatch, std::size_t{1} << 32), placement.elastic ? 0 : prefix);
        choice.id.extension = checked::narrow<std::uint64_t>(prefix);
        choice.preference = {context, add(mul(priority, kv::k_format_count), path.profile), 0,
                             path.dispatch};
        auto& prepare = choice.prepare;
        host_charge(prepare, Phase::load, aux, true);
        host_charge(prepare, Phase::load, pinned(plan.ple_host_ram_bytes),
                    path.ple == PleIoPreference::ram);
        charge(prepare, Phase::load, file, add(inventory.mapped, fp.aux_mmap_bytes));
        charge(prepare, Phase::load, primary, target_weights);
        for (std::size_t i = 0; i < devices.size(); ++i) {
            charge(prepare, Phase::load, observed.limits[i].resource, inventory.resident[i]);
        }
        if (fp.lora_stage_bytes > 0) {
            charge(prepare, Phase::load, primary, fp.lora_stage_bytes);
            charge(prepare, Phase::load, primary, 0, fp.lora_stage_bytes);
        }
        if (draft_weights > 0) {
            charge(prepare, Phase::load, primary, draft_weights);
        }
        if (draft && draft->load_peak_bytes > draft->device_bytes) {
            const auto temp = draft->load_peak_bytes - draft->device_bytes;
            charge(prepare, Phase::load, primary, temp);
            charge(prepare, Phase::load, primary, 0, temp);
        }
        const auto fixed = prepare.size();
        const int active_target = request.is_max_batch_explicit ? request.max_batch_slots : 2;
        const auto score = [&](const PoolConfig& c, bool publish) {
            const auto count = std::min(active_target, c.max_slots);
            choice.preference.protected_work = {
                c.prefill_chunk_tokens, count, std::min(1, c.checkpoint_slots),
                c.max_spec_verify_rows, std::min(count, c.neural_slots),
                std::min(count, c.suffix_slots), c.initial_kv_pages};
            std::size_t key = context;
            for (const auto& [value, radix] : std::array{
                     std::pair{c.max_slots, 65}, std::pair{c.checkpoint_slots, 33},
                     std::pair{c.max_spec_verify_rows, 129}, std::pair{c.neural_slots, 65},
                     std::pair{c.suffix_slots, 65}}) {
                if (value >= radix) throw std::invalid_argument("invalid pool owner capability");
                key = add(mul(key, radix), value);
            }
            choice.id.preparation = key;
            choice.capacity = inventory.capacity;
            choice.capacity.active_slots = c.max_slots;
            choice.capacity.checkpoint_slots = c.checkpoint_slots;
            choice.base = choice.capacity;
            prepare.resize(fixed);
            const auto working = sum({fp.prefill.preferred_bytes, fp.decode_scratch_bytes,
                inventory.stage, mul(c.max_slots, fp.bytes_per_slot_state),
                mul(c.checkpoint_slots, fp.bytes_per_checkpoint),
                mul(std::max(0, c.neural_slots - 1), ring)});
            charge(prepare, Phase::prepare, primary, working);
            charge(prepare, Phase::prepare, primary, initial);
            host_charge(prepare, Phase::prepare, plan.host_kv_budget_bytes, true);
            auto& continuation = choice.protected_path;
            continuation.clear();
            charge(continuation, Phase::grow, primary, reserved - initial);
            if (path.vision == VisionMode::dynamic) {
                const auto need = fp.vision_dynamic_peak_bytes ? fp.vision_dynamic_peak_bytes : fp.vision_bytes;
                charge(continuation, Phase::prefill, primary, need);
                charge(continuation, Phase::release, primary, 0, need);
            }
            charge(continuation, Phase::shrink, primary, 0, reserved - initial);
            choice.fill.clear();
            choice.filled_path.clear();
            if (inventory.reserve) {
                choice.base.is_fully_resident = false;
                for (std::size_t i = 0; i < placement.cache.size(); ++i) {
                    const auto floor = placement.cache[i].floor_slots;
                    const auto live = inventory.layers[placement.index[i]].primary_vram_slots;
                    choice.base.resident_experts -= live - floor;
                    choice.base.min_cached_slots = std::min(floor, choice.base.min_cached_slots);
                }
                charge(choice.fill, Phase::fill, primary, inventory.reserve);
                charge(choice.filled_path, Phase::grow, primary, 0, inventory.reserve);
                choice.filled_path.insert(choice.filled_path.end(), continuation.begin(), continuation.end());
                charge(choice.filled_path, Phase::shrink, primary, inventory.reserve);
            }
            const auto fits = frontier.consider(choice, eligible && publish);
            if (!fits) {
                if (eligible) refusal = fits;
                return false;
            }
            if (!eligible || !publish || !frontier.winner() || frontier.winner()->id != choice.id) {
                return true;
            }
            plan.is_feasible = true;
            plan.pool = c;
            plan.has_spilled_experts = !inventory.capacity.is_fully_resident;
            plan.expert_layers = inventory.layers;
            plan.selected = choice;
            plan.observed = observed;
            plan.recommended_max_slots = c.max_slots;
            for (std::size_t i = 0; i < devices.size(); ++i) {
                auto& card = plan.cards.emplace_back();
                card.device_id = devices[i].device_id;
                const auto& projected = fits.projection.limits[i].account;
                card.vram_floor_bytes = projected.floor_bytes;
                card.estimated_free_vram_bytes = projected.free_bytes - projected.charged_bytes;
                if (devices[i].is_unified_memory) {
                    for (auto scope : {ram, commit}) {
                        const auto& shared = account(fits.projection, scope);
                        card.estimated_free_vram_bytes = std::min(card.estimated_free_vram_bytes,
                            shared.free_bytes - shared.charged_bytes);
                    }
                }
                card.expert_vram_bytes = add(inventory.resident[i], i ? 0 : inventory.reserve);
                card.expert_slots_total = inventory.slots[i];
                if (i) continue;
                card.static_weights_bytes = weights;
                card.kv_initial_mapped_bytes = initial;
                card.kv_reserved_bytes = reserved;
                card.scratch_and_graph_bytes = working;
            }
            if (!fp.supports_tier_parking) {
                plan.host_kv_disable_reason = "unsupported_model";
            } else if (request.kv_host_mode == tier::HostMode::disabled) {
                plan.host_kv_disable_reason = "user_disabled";
            } else if (request.kv_host_mode == tier::HostMode::auto_size) {
                const auto& pins = account(fits.projection, pin);
                plan.host_kv_budget_bytes = device.is_unified_memory ? 0 :
                    vram::auto_host_kv_budget_bytes(host.mem.total_bytes,
                        add(host.pinned_bytes, pins.charged_bytes), pins.free_bytes - pins.charged_bytes,
                        add(reserved, fp.bytes_per_checkpoint), host.page_bytes);
                if (!plan.host_kv_budget_bytes) {
                    plan.host_kv_disable_reason = device.is_unified_memory ? "unified_memory" :
                        "insufficient_free_ram";
                }
            }
            best = std::move(plan);
            return true;
        };
        PoolConfig pool{.max_slots = request.is_max_batch_explicit ? request.max_batch_slots : 1,
                        .reserved_kv_pages = plan.kv_reserved_pages,
                        .initial_kv_pages = plan.kv_initial_mapped_pages,
                        .checkpoint_slots = fp.has_slot_checkpoints ? 1 : 0,
                        .ctx_tokens = context,
                        .prefill_chunk_tokens = prefill};
        if (stable && stable->ctx_tokens) {
            pool = *stable;
        } else if (request.select_pool) {
            pool = request.select_pool(plan, [&](const auto& candidate) {
                if (minimum_only && (candidate.max_slots > 1 || candidate.checkpoint_slots > 0 ||
                                     candidate.max_spec_verify_rows > 0 || candidate.neural_slots > 1 ||
                                     candidate.suffix_slots > 1)) return false;
                return score(candidate, false);
            }, !optimize || stable);
            if (!pool.max_slots) return false;
        }
        const auto accepted = score(pool, optimize);
        if (accepted && stable) *stable = pool;
        return accepted;
    }

    void run(const Policy& variant, const Placement& placement, const CacheSchedule& schedule,
             const std::vector<kv::Format>& formats, const CtxLimit& target) {
        const int extras = checked::narrow<int>(schedule.extra_slots());
        const auto cache = [&](int n) {
            return measure(placement, fp, schedule.prefix(n), host.page_bytes);
        };
        const auto first = cache(0);
        const bool coupled = placement.mode == SpillMode::hybrid && !placement.elastic &&
            std::ranges::any_of(placement.index, [&](auto index) {
                return std::ranges::any_of(fp.moe_layers[index].plane_strides,
                                           [](auto stride) { return stride != 0; });
            });
        for (std::size_t rank = 0; rank < formats.size(); ++rank) {
            const auto format = formats[rank];
            auto& maximum = maxima[static_cast<std::size_t>(format)];
            const bool permitted = !rank || !request.is_kv_format_explicit;
            const auto profile = add(mul(rank, kv::k_format_count), variant.profile);
            const auto& winner = best.selected.preference;
            const bool competitive = permitted && (!best.is_feasible || best.fitted_ctx_tokens < target.tokens ||
                                                   profile <= winner.profile_order);
            if (!competitive && maximum == target.tokens) continue;
            Policy path = variant;
            path.path = add(mul(path.path, kv::k_format_count), rank);
            int begin = std::max(k_min_ctx_tokens, request.kv_pool_floor_tokens);
            if (!competitive) begin = std::max(begin, maximum + 1);
            if (target.mode == CtxMode::fixed && !request.pressures.empty()) begin = target.tokens;
            if (begin > target.tokens) continue;
            const auto check = [&](int context) {
                if (consider(path, placement, first, format, rank, context, 0, false, false)) return true;
                if (!coupled) return false;
                for (int n = 1; n <= extras; ++n) {
                    if (consider(path, placement, cache(n), format, rank, context, n, false, false)) return true;
                }
                return false;
            };
            const int end = minimum_only && target.mode == CtxMode::auto_fit ? begin : target.tokens;
            const Interval lengths{begin, end, true};
            const auto context = largest_fitting({&lengths, 1}, check);
            if (!context) continue;
            maximum = std::max(maximum, *context);
            if (!competitive || (target.mode == CtxMode::fixed && *context != target.tokens)) continue;
            if (best.is_feasible && (*context < best.fitted_ctx_tokens ||
                (*context == best.fitted_ctx_tokens && (profile > winner.profile_order ||
                 (profile == winner.profile_order && !request.select_pool &&
                  (variant.dispatch > winner.dispatch_order ||
                   (variant.dispatch == winner.dispatch_order && best.selected.capacity.is_fully_resident))))))) {
                continue;
            }
            PoolConfig stable{};
            const bool base = consider(path, placement, first, format, rank, *context, 0, true,
                                       true, coupled || !extras ? nullptr : &stable);
            if ((!base && !coupled) || !extras) continue;
            const Interval prefixes{1, extras, !coupled};
            const auto extra = largest_fitting({&prefixes, 1}, [&](int n) {
                return consider(path, placement, cache(n), format, rank, *context, n, true,
                                true, coupled ? nullptr : &stable);
            });
            if (request.select_pool && !coupled) {
                const int n = extra.value_or(0);
                consider(path, placement, cache(n), format, rank, *context, n, true, true);
            }
        }
    }

    MemoryPlan choose(kv::Format preferred) {
        auto target = request.context_limit(fp);
        std::vector<kv::Format> formats{preferred};
        for (std::size_t i = 0; i < kv::k_format_count; ++i) {
            if (static_cast<kv::Format>(i) != preferred && is_kv_supported(fp.kv_by_format[i])) {
                formats.push_back(static_cast<kv::Format>(i));
            }
        }
        const auto& primary = devices.front();
        if (request.dense_repack == DenseRepackMode::fp8 && !primary.facts.has_fp8) {
            best.reject_reason = "dense FP8 repack requires an FP8-capable GPU (sm_89+)";
            return best;
        }
        const auto spill = resolve_pre_spill_mode(primary, host, fp, request);
        std::vector<VisionMode> vision{request.vision_mode};
        if (!request.is_vision_explicit && request.vision_mode == VisionMode::resident) {
            if (fp.vision_dynamic_peak_bytes) vision.push_back(VisionMode::dynamic);
            vision.push_back(VisionMode::off);
        }
        std::vector<bool> repacks{request.dense_repack == DenseRepackMode::fp8 &&
                                  (fp.has_lowbit_gguf_dense || fp.has_gguf_quant_dense)};
        if (request.dense_repack == DenseRepackMode::auto_pick && primary.facts.has_fp8 &&
            fp.has_lowbit_gguf_dense && fp.dense_fp8_repack_delta_bytes) {
            repacks.insert(repacks.begin(), true);
        }
        std::vector<bool> embeddings{request.is_embed_host.value_or(false)};
        if (!request.is_embed_host && fp.supports_embed_host && fp.embed_bytes) {
            if (primary.is_unified_memory || fp.moe_layers.empty()) embeddings.push_back(true);
            else embeddings.insert(embeddings.begin(), true);
        }
        if (request.is_embed_host == true && !fp.supports_embed_host) {
            best.reject_reason = "model does not support host embeddings";
            return best;
        }
        std::vector<PleIoPreference> tables{request.ple_io};
        if (fp.aux_mmap_bytes && request.ple_io == PleIoPreference::auto_pick) {
            tables = {PleIoPreference::mmap};
            if (fp.supports_ple_ram && !primary.is_unified_memory) {
                tables.insert(tables.begin(), PleIoPreference::ram);
            }
        }
        if (fp.aux_mmap_bytes && request.ple_io == PleIoPreference::ram && !fp.supports_ple_ram) {
            best.reject_reason = "model does not support PLE RAM placement";
            return best;
        }
        std::vector<const draft::Placement*> drafts;
        if (request.has_drafter) {
            for (const auto& draft : fp.drafter.choices) {
                if (draft.device_bytes == 0 || draft.load_peak_bytes < draft.device_bytes ||
                    draft.max_neural_slots < 0) {
                    best.reject_reason = "invalid drafter placement";
                    return best;
                }
                drafts.push_back(&draft);
            }
        }
        if (drafts.empty()) drafts.push_back(nullptr);

        std::size_t identity = 0;
        const auto search = [&](const Placement& layout, std::size_t backing_order) {
            if (!layout.valid) return;
            const CacheSchedule schedule(layout.cache);
            std::size_t profile = 0;
            for (auto tower : vision) {
                for (auto* draft : drafts) {
                    std::size_t order = 0;
                    for (bool repack : repacks) {
                        for (bool embed : embeddings) {
                            for (auto table : tables) {
                                const auto dispatch = add(mul(order++, 3), backing_order);
                                Policy policy{draft, tower, table, embed, repack, profile, dispatch,
                                              identity++};
                                run(policy, layout, schedule, formats, target);
                            }
                        }
                    }
                    ++profile;
                }
            }
        };
        const auto examine = [&](bool peers) {
            search(place(observed, devices, host, fp, request, SpillMode::gpu,
                         ExpertBacking::none, peers, 0), 0);
            if (fp.moe_layers.empty() || !spill.reject_reason.empty()) return;
            if (best.is_feasible && best.selected.capacity.is_fully_resident &&
                best.fitted_ctx_tokens == target.tokens && !best.selected.preference.profile_order &&
                !best.selected.preference.dispatch_order && !request.select_pool &&
                std::ranges::all_of(formats, [&](auto fmt) {
                    return maxima[static_cast<std::size_t>(fmt)] == target.tokens;
                })) return;
            std::vector<SpillMode> modes{spill.mode};
            if (spill.mode == SpillMode::hybrid && request.spill_mode == SpillMode::auto_pick) {
                modes.push_back(SpillMode::gpu);
            }
            for (auto mode : modes) {
                const auto order = mode == spill.mode ? 0u : 1u;
                for (std::size_t promoted = 0; promoted < fp.moe_layers.size(); ++promoted) {
                    auto layout = place(observed, devices, host, fp, request, mode,
                                        ExpertBacking::pinned_ram, peers, promoted);
                    if (!layout.valid) continue;
                    search(layout, order);
                    if (!promoted || layout.cache.empty()) break;
                }
                if (mode == SpillMode::hybrid && fp.supports_mmap_experts) {
                    search(place(observed, devices, host, fp, request, mode,
                                 ExpertBacking::file_mmap, peers, 0), order);
                }
            }
        };
        examine(false);
        if (devices.size() > 1) examine(true);

        best.max_startable_ctx_by_fmt = maxima;
        best.refusal = refusal;
        if (!best.is_feasible) {
            if (!fp.moe_layers.empty() && !spill.reject_reason.empty()) {
                best.reject_reason = spill.reject_reason;
            } else {
                best.reject_reason = "insufficient memory for requested context and placement";
                best.reject_reason += format_kv_fit_hint(maxima, preferred, target.tokens);
            }
            return std::move(best);
        }
        if (best.has_spilled_experts && best.resolved_spill_mode == SpillMode::gpu) {
            best.spill_mode_fallback_reason = spill.fallback_reason;
        }
        const auto residency = summarize_residency(best, checked::narrow<int>(fp.moe_layers.size()),
                                                   fp.moe_layers.empty() ? 0 : fp.moe_layers.front().experts);
        best.resident_layers = residency.resident_layers;
        best.total_layers = residency.total_layers;
        best.resident_ratio = residency.resident_ratio;
        return std::move(best);
    }
};

}  // namespace

MemoryPlan plan_memory(std::span<const DeviceSnapshot> devices, const HostSnapshot& host,
                       const ModelFootprint& fp, const PlanRequest& request) {
    MemoryPlan result;
    result.reject_reason = validate_inputs(devices, fp, request);
    if (!result.reject_reason.empty()) return result;
    if (!host.page_bytes || (host.page_bytes & (host.page_bytes - 1))) {
        result.reject_reason = "invalid host page extent";
        return result;
    }
    const auto format = resolve_kv_format(fp, request, result.reject_reason);
    if (!format) return result;
    try {
        return Search(devices, host, fp, request).choose(*format);
    } catch (const std::overflow_error& e) {
        result.reject_reason = e.what();
        result.refusal.status = FitStatus::overflow;
    } catch (const std::invalid_argument& e) {
        result.reject_reason = e.what();
        result.refusal.status = FitStatus::invalid;
    }
    return result;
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
            {"adjustment", plan.is_feasible ? plan.adjustment : plan.reject_reason},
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
