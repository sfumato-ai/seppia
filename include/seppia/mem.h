#pragma once

#include "seppia/memory_cost.h"

#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/spec.h"
#include "seppia/types.h"
#include "seppia/weights.h"

#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::mem {

enum class ResourceKind : uint8_t {
    device,
    process,
    ram,
    pageable,
    file,
    commit,
    cgroup,
    pin,
    disk,
    descriptors,
    address,
    graph_keys,
};

struct Resource {
    ResourceKind kind = ResourceKind::device;
    int id = 0;
    bool operator==(const Resource&) const = default;
};

struct Shortfall {
    std::size_t physical_shortfall_bytes = 0;
    std::size_t ownership_shortfall_bytes = 0;
};

struct Account {
    std::size_t free_bytes = 0;
    std::size_t floor_bytes = 0;
    std::size_t owned_bytes = 0;
    std::optional<std::size_t> cap_bytes{};
    std::size_t pending_bytes = 0;
    std::size_t pending_owned_bytes = 0;
    std::size_t charged_bytes = 0;
    std::size_t returned_bytes = 0;
    std::size_t observed_used_bytes = 0;

    [[nodiscard]] Shortfall check(std::size_t physical_bytes, std::size_t ownership_bytes) const;
    [[nodiscard]] std::size_t headroom_bytes(std::size_t extra_floor_bytes = 0) const noexcept;
};

struct Limit {
    Resource resource;
    Account account;
    bool is_resolved = true;
    bool is_unified_memory = false;
};

constexpr bool applies(const Limit& source, Resource scope) noexcept {
    if (source.resource == scope) return true;
    if (source.resource.kind != ResourceKind::device) return false;
    if (scope.kind == ResourceKind::process) return source.resource.id == scope.id;
    return source.is_unified_memory && scope.id == 0 &&
           (scope.kind == ResourceKind::ram || scope.kind == ResourceKind::commit ||
            scope.kind == ResourceKind::cgroup);
}

enum class Phase : uint8_t {
    load,
    prepare,
    fill,
    prefill,
    decode,
    grow,
    shrink,
    restore,
    release,
};

struct Snapshot {
    std::vector<Limit> limits;
    uint64_t id = 0;
};

struct PhaseCost {
    Phase phase = Phase::load;
    uint64_t step = 0;
    Resource resource{};
    std::size_t acquire_bytes = 0;
    std::size_t return_bytes = 0;
};

enum class FitStatus : uint8_t { fits, exhausted, unresolved, invalid, overflow };

struct Fit {
    FitStatus status = FitStatus::unresolved;
    Phase phase = Phase::load;
    uint64_t step = 0;
    Resource resource{};
    std::size_t shortfall_bytes = 0;
    bool is_ownership = false;
    Snapshot projection{};

    explicit operator bool() const noexcept { return status == FitStatus::fits; }
};

[[nodiscard]] Fit simulate(const Snapshot& snapshot, std::span<const PhaseCost> costs);

inline constexpr std::size_t k_min_host_headroom_bytes = std::size_t{1} << 30;
inline constexpr std::size_t k_host_kv_runtime_pin_reserve_bytes = std::size_t{256} << 20;

constexpr std::optional<std::size_t> align_pin_bytes(std::size_t bytes,
                                                     std::size_t page_bytes) noexcept {
    const std::size_t aligned = align_pin_checked_bytes(bytes, page_bytes);
    if (aligned == 0) return std::nullopt;
    return aligned;
}

constexpr std::size_t pin_charge(std::size_t bytes, std::size_t page_bytes) noexcept {
    return bytes == 0 ? 0 : align_pin_bytes(bytes, page_bytes).value_or(k_size_max);
}

constexpr std::size_t mul_div_floor(std::size_t val, std::size_t num, std::size_t den) noexcept {
    if (den == 0 || val == 0 || num == 0) return 0;
    constexpr std::size_t k_max = (std::numeric_limits<std::size_t>::max)();
    const std::size_t q = val / den;
    const std::size_t r = val % den;
    if (q > k_max / num) return k_max;
    const std::size_t high = q * num;
    std::size_t rem_div = 0;
    if (r <= k_max / num) {
        rem_div = (r * num) / den;
    } else {
        std::size_t acc_q = 0;
        std::size_t acc_r = 0;
        std::size_t cur_q = 0;
        std::size_t cur_r = r;
        std::size_t m = num;
        while (m > 0) {
            if ((m & 1u) != 0u) {
                acc_q = sat_add(acc_q, cur_q);
                if (acc_r >= den - cur_r) {
                    acc_q = sat_add(acc_q, 1);
                    acc_r -= (den - cur_r);
                } else {
                    acc_r += cur_r;
                }
            }
            m >>= 1;
            if (m > 0) {
                cur_q = sat_add(cur_q, cur_q);
                if (cur_r >= den - cur_r) {
                    cur_q = sat_add(cur_q, 1);
                    cur_r -= (den - cur_r);
                } else {
                    cur_r += cur_r;
                }
            }
        }
        rem_div = acc_q;
    }
    return sat_add(high, rem_div);
}

constexpr std::size_t steady_floor_bytes(
    bool is_wddm, std::size_t vram_bytes,
    std::optional<std::size_t> explicit_reserve_bytes = std::nullopt) noexcept {
    VramProbeInput in{};
    in.total_vram_bytes = vram_bytes;
    in.is_wddm = is_wddm;
    in.has_explicit_reserve = explicit_reserve_bytes.has_value();
    in.explicit_reserve_bytes = explicit_reserve_bytes.value_or(0);
    return plan_headroom(in).steady_floor_bytes;
}

constexpr std::size_t startup_floor_bytes(
    bool is_wddm, std::size_t usable_free_bytes, std::size_t vram_bytes,
    std::optional<std::size_t> explicit_reserve_bytes = std::nullopt) noexcept {
    VramProbeInput in{};
    in.cuda_free_bytes = usable_free_bytes;
    in.total_vram_bytes = vram_bytes;
    in.is_wddm = is_wddm;
    in.has_explicit_reserve = explicit_reserve_bytes.has_value();
    in.explicit_reserve_bytes = explicit_reserve_bytes.value_or(0);
    return plan_headroom(in).startup_floor_bytes;
}

constexpr std::size_t usable_above_floor(std::size_t cuda_free_bytes, std::size_t nvml_free_bytes,
                                         bool has_nvml_free, std::size_t floor_bytes,
                                         bool is_wddm = false,
                                         bool is_unified_memory = false) noexcept {
    const std::size_t free_bytes = physical_free_vram_bytes(
        cuda_free_bytes, nvml_free_bytes, has_nvml_free, is_wddm, is_unified_memory);
    return sat_sub(free_bytes, floor_bytes);
}

constexpr std::size_t probe_host_budget(
    const HostMemInfo& mem, std::size_t pinned_bytes, std::size_t pin_limit_bytes,
    std::size_t min_pin_headroom_bytes, bool has_pin_limit_override, bool is_windows,
    bool is_wddm_host, bool is_unified_memory,
    std::optional<std::size_t> platform_pin_budget_bytes = std::nullopt) noexcept {
    PinBudgetInput in{};
    in.total_ram_bytes = mem.total_bytes;
    in.available_ram_bytes = mem.available_bytes;
    in.effective_available_ram_bytes = mem.effective_available_bytes();
    in.commit_available_bytes = mem.commit_available_bytes;
    in.pinned_bytes = pinned_bytes;
    in.pin_limit_bytes = pin_limit_bytes;
    in.pin_headroom_bytes = min_pin_headroom_bytes;
    in.has_pin_limit_override = has_pin_limit_override;
    in.is_windows = is_windows;
    in.is_wddm_host = is_wddm_host;
    in.is_unified_memory = is_unified_memory;
    in.has_platform_pin_budget = platform_pin_budget_bytes.has_value();
    in.platform_pin_budget_bytes = platform_pin_budget_bytes.value_or(0);
    return compute_pin_budget(in).usable_bytes;
}

constexpr std::size_t probe_host_budget(const HostMemInfo& mem, std::size_t pinned_bytes,
                                        std::size_t pin_limit_bytes,
                                        std::size_t min_pin_headroom_bytes,
                                        bool has_pin_limit_override, bool is_windows,
                                        bool is_unified_memory) noexcept {
    return probe_host_budget(mem, pinned_bytes, pin_limit_bytes, min_pin_headroom_bytes,
                             has_pin_limit_override, is_windows, is_windows, is_unified_memory,
                             std::nullopt);
}

constexpr std::size_t avail_pin_for_host_kv(std::size_t avail_pin_bytes) noexcept {
    const std::size_t reserve_bytes =
        (std::min)(avail_pin_bytes / 4, k_host_kv_runtime_pin_reserve_bytes);
    return sat_sub(avail_pin_bytes, reserve_bytes);
}

constexpr std::size_t auto_host_kv_budget_bytes(std::size_t total_ram_bytes,
                                                std::size_t pinned_bytes,
                                                std::size_t avail_pin_bytes,
                                                std::size_t full_snapshot_bytes,
                                                std::size_t page_bytes) noexcept {
    const std::size_t two_snap = sat_add(full_snapshot_bytes, full_snapshot_bytes);
    const std::size_t half_cap = sat_sub(total_ram_bytes / 2, pinned_bytes);
    const std::size_t capped = (std::min)(avail_pin_bytes, (std::max)(two_snap, half_cap));
    return page_bytes > 0 ? (capped / page_bytes) * page_bytes : capped;
}

constexpr std::size_t host_table_ram_headroom_bytes(const HostMemInfo& mem) noexcept {
    if (mem.total_bytes == 0) return 0;
    return clamp_size(mem.total_bytes / 8, std::size_t{1} << 30, std::size_t{4} << 30);
}

struct HostTableCacheChoice {
    std::size_t bytes = 0;
    std::size_t unclamped_bytes = 0;
    bool clamped = false;
};

constexpr HostTableCacheChoice plan_host_table_cache_bytes(
    std::size_t table_bytes, std::optional<std::size_t> requested,
    const HostMemInfo& mem) noexcept {
    constexpr std::size_t k_min_bytes = std::size_t{64} << 20;
    if (table_bytes == 0) return {};
    const std::size_t reserve_bytes = host_table_ram_headroom_bytes(mem);
    const std::size_t spare_bytes = sat_sub(mem.effective_available_bytes(), reserve_bytes);
    if (requested.has_value()) {
        if (*requested == 0) return {};
        const std::size_t want_bytes = (std::min)(*requested, table_bytes);
        if (mem.total_bytes > 0 && want_bytes > spare_bytes) {
            return {spare_bytes, want_bytes, true};
        }
        return {want_bytes, want_bytes, false};
    }
    if (mem.total_bytes == 0) return {};
    const std::size_t budget_bytes = (std::min)(spare_bytes / 4, table_bytes);
    return budget_bytes >= k_min_bytes ? HostTableCacheChoice{budget_bytes, budget_bytes, false}
                                       : HostTableCacheChoice{};
}

constexpr std::size_t pick_vram_park_bounce_bytes(std::size_t full_snapshot_bytes,
                                                  std::size_t vram_headroom_bytes) noexcept {
    if (full_snapshot_bytes == 0) return 0;
    constexpr std::size_t k_min_bounce_bytes = std::size_t{16} << 20;
    constexpr std::size_t k_max_bounce_bytes = std::size_t{64} << 20;
    const std::size_t cap_bytes =
        clamp_size(vram_headroom_bytes / 64, k_min_bounce_bytes, k_max_bounce_bytes);
    return (std::min)(full_snapshot_bytes, cap_bytes);
}

enum class Support : uint8_t {
    tested,
    untested,
};

enum class Preset : uint8_t {
    auto_pick,
    rtx_3090,
    rtx_4090,
    rtx_4090d,
    rtx_5090,
    none,
};

inline constexpr auto k_preset_names = std::to_array<std::pair<std::string_view, Preset>>({
    {"auto", Preset::auto_pick},
    {"3090", Preset::rtx_3090},
    {"4090", Preset::rtx_4090},
    {"4090d", Preset::rtx_4090d},
    {"5090", Preset::rtx_5090},
    {"none", Preset::none},
});
static_assert(k_preset_names.size() == static_cast<std::size_t>(Preset::none) + 1);

enum class CtxMode : uint8_t {
    fixed,
    auto_fit,
    auto_uncapped,
};

struct CtxLimit {
    CtxMode mode = CtxMode::fixed;
    int tokens = 65536;

    static constexpr CtxLimit auto_uncapped() noexcept {
        return CtxLimit{CtxMode::auto_uncapped, 0};
    }

    constexpr bool is_uncapped_auto() const noexcept {
        return mode == CtxMode::auto_uncapped;
    }

    constexpr bool is_auto() const noexcept {
        return mode == CtxMode::auto_fit || mode == CtxMode::auto_uncapped;
    }

    constexpr bool operator==(const CtxLimit&) const noexcept = default;
};

struct PathOverrides {
    std::optional<gpu::AttnPath> attn;
    std::optional<gpu::DenseM1Path> dense_m1;
    std::optional<gpu::DenseMmaPath> dense_mma;
    std::optional<gpu::MoeDownPath> moe_down;
    std::optional<gpu::MoeMmaPath> moe_mma;
    std::optional<gpu::PrefillGemmPath> prefill_gemm;
    std::optional<gpu::SlidingPrefillPath> sliding_prefill;
    std::optional<gpu::GatesRouterPath> gates_router;
    std::optional<bool> l2_evict_first;
    std::optional<bool> pdl;
};

struct Precision {
    weights::QuantFormat dense = weights::QuantFormat::bf16;
    weights::QuantFormat w13_expert = weights::QuantFormat::nvfp4;
    weights::QuantFormat w2_expert = weights::QuantFormat::nvfp4;
    kv::Format kv = kv::Format::int8;
    std::optional<weights::QuantFormat> vision;
    weights::Exl3DenseMode exl3_dense = weights::Exl3DenseMode::native;
    std::optional<weights::QuantFormat> draft;
    gpu::Paths paths{};
    bool is_moe = false;

    constexpr bool operator==(const Precision&) const noexcept = default;
};

enum class DenseRepackMode : uint8_t {
    auto_pick = 0,
    native = 1,
    fp8 = 2,
};

struct Overrides {
    std::optional<weights::QuantFormat> dense;
    DenseRepackMode dense_repack = DenseRepackMode::auto_pick;
    std::optional<weights::QuantFormat> draft;
    std::optional<kv::Format> kv;
    std::optional<weights::QuantFormat> vision;
    std::optional<weights::Exl3DenseMode> exl3_dense;
    std::optional<CtxLimit> ctx;
    std::optional<int> prefill_chunk_tokens;
    std::optional<spec::Kind> drafter;
    std::optional<bool> is_embed_host;
    gpu::VisionPreference vision_preference = gpu::VisionPreference::auto_pick;
    PathOverrides paths{};
};

struct Profile {
    Support support = Support::untested;
    Precision precision{};
    CtxLimit ctx{};
    int prefill_chunk_tokens = 2048;
    spec::Kind drafter = spec::Kind::none;
    bool is_embed_host = false;
    gpu::VisionMode vision_mode = gpu::VisionMode::resident;
};

Profile pick(const gpu::Facts& facts, Preset preset, const Overrides& overrides = {},
             const ModelConfig& model = {},
             std::optional<std::size_t> vram_budget_bytes = std::nullopt);
std::string describe(const Precision& p);

constexpr std::string_view name_of(Preset preset) noexcept {
    return lookup_name(k_preset_names, preset);
}
constexpr std::optional<Preset> parse(std::string_view s) noexcept {
    return lookup_value(k_preset_names, s);
}
constexpr std::string_view name_of_vision(std::optional<weights::QuantFormat> fmt) noexcept {
    return fmt.has_value() ? weights::name_of(*fmt) : "auto";
}

struct VisionQuant {
    std::optional<weights::QuantFormat> format;

    constexpr bool is_auto() const noexcept { return !format.has_value(); }
    constexpr bool operator==(const VisionQuant&) const noexcept = default;
};

constexpr std::optional<VisionQuant> parse_vision(std::string_view s) noexcept {
    if (s == "auto") return VisionQuant{std::nullopt};
    if (s == "w4a8") return VisionQuant{weights::QuantFormat::int4};
    const auto fmt = weights::parse_quant_format(s);
    if (!fmt.has_value() || !weights::has_cap(*fmt, weights::QuantCap::vision)) return std::nullopt;
    return VisionQuant{fmt};
}

}  // namespace seppia::mem
