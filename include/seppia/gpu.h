#pragma once

#include "seppia/draft.h"
#include "seppia/gpu_facts.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/types.h"
#include "seppia/weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::gpu {

enum class Support : uint8_t {
    tested,
    untested,
};

enum class Preset : uint8_t {
    auto_pick,
    rtx_3090,
    rtx_4090,
    rtx_5090,
    none,
};

inline constexpr auto k_preset_names = std::to_array<std::pair<std::string_view, Preset>>({
    {"auto", Preset::auto_pick},
    {"3090", Preset::rtx_3090},
    {"4090", Preset::rtx_4090},
    {"5090", Preset::rtx_5090},
    {"none", Preset::none},
});
static_assert(k_preset_names.size() == static_cast<std::size_t>(Preset::none) + 1);

inline constexpr auto k_vision_mode_names =
    std::to_array<std::pair<std::string_view, VisionMode>>({
        {"off", VisionMode::off},
        {"resident", VisionMode::resident},
        {"dynamic", VisionMode::dynamic},
    });

inline constexpr auto k_vision_preference_names =
    std::to_array<std::pair<std::string_view, VisionPreference>>({
        {"auto", VisionPreference::auto_pick},
        {"on", VisionPreference::enabled},
        {"resident", VisionPreference::resident},
        {"dynamic", VisionPreference::dynamic},
        {"off", VisionPreference::off},
    });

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
    std::optional<AttnPath> attn;
    std::optional<DenseM1Path> dense_m1;
    std::optional<DenseMmaPath> dense_mma;
    std::optional<MoeDownPath> moe_down;
    std::optional<MoeMmaPath> moe_mma;
    std::optional<PrefillGemmPath> prefill_gemm;
    std::optional<SlidingPrefillPath> sliding_prefill;
    std::optional<GatesRouterPath> gates_router;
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
    Paths paths{};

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
    std::optional<draft::Kind> drafter;
    std::optional<bool> is_embed_host;
    VisionPreference vision_preference = VisionPreference::auto_pick;
    PathOverrides paths{};
};

struct Profile {
    Support support = Support::untested;
    Precision precision{};
    CtxLimit ctx{};
    int prefill_chunk_tokens = 2048;
    draft::Kind drafter = draft::Kind::none;
    bool is_embed_host = false;
    VisionMode vision_mode = VisionMode::resident;
};

#if defined(SEPPIA_HAS_CUDA)
Facts read(int device_index = 0);
std::vector<std::string> device_pci_bus_ids();
#endif

bool is_supported(kv::Format fmt, const Facts& facts) noexcept;
bool is_supported(weights::QuantFormat fmt, weights::Role role, const Facts& facts) noexcept;
bool is_supported(const Paths& paths, const Facts& facts) noexcept;

Profile pick(const Facts& facts, Preset preset, const Overrides& overrides = {},
             const ModelConfig& model = {});
std::string format_cuda_version(int version);
inline std::string format_bandwidth(std::size_t mem_bw_gbps) {
    if (mem_bw_gbps == 0) return {};
    if (mem_bw_gbps >= 1000) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.1f TB/s", static_cast<double>(mem_bw_gbps) / 1000.0);
        return buf;
    }
    return std::to_string(mem_bw_gbps) + " GB/s";
}
std::string l2_hints_build_off_reason(int cuda_toolkit_version);
std::string l2_hints_off_reason(const Facts& facts);
std::string describe(const Precision& p);

constexpr std::string_view name_of(Preset preset) noexcept { return lookup_name(k_preset_names, preset); }
constexpr std::optional<Preset> parse(std::string_view s) noexcept { return lookup_value(k_preset_names, s); }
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
constexpr std::string_view name_of(VisionMode mode) noexcept { return lookup_name(k_vision_mode_names, mode); }
constexpr std::optional<VisionMode> parse_vision_mode(std::string_view s) noexcept {
    return lookup_value(k_vision_mode_names, s);
}
constexpr std::string_view name_of(VisionPreference pref) noexcept {
    return lookup_name(k_vision_preference_names, pref);
}
constexpr VisionPreference vision_preference_from_mode(VisionMode mode) noexcept {
    switch (mode) {
        case VisionMode::off: return VisionPreference::off;
        case VisionMode::resident: return VisionPreference::resident;
        case VisionMode::dynamic: return VisionPreference::dynamic;
    }
    return VisionPreference::off;
}

}  // namespace seppia::gpu
