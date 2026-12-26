#pragma once

#include "gpu/layout.h"
#include "models/common/model.h"
#include "models/common/vision/layout.h"

#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>

namespace seppia::gguf {
class File;
}

namespace seppia::text {
struct ChatDialect;
class ChatFormat;
}

namespace seppia::models {

struct JsonProbeView;

enum class EmbedResidency : uint8_t {
    vram = 0,
    mapped_host = 1,
    pinned_host = 2,
};

constexpr bool embed_needs_host_stage(EmbedResidency residency) noexcept {
    return residency == EmbedResidency::pinned_host;
}

struct FootprintProbeInput {
    std::filesystem::path model_path;
    std::optional<std::filesystem::path> vision_path;
    std::optional<std::filesystem::path> ple_path;
    std::optional<std::filesystem::path> drafter_path;
    std::vector<std::filesystem::path> extra_weights;
    std::vector<std::pair<std::filesystem::path, float>> loras;
    ModelConfig config{};
    gpu::Profile profile{};
    bool has_drafter = false;
    bool use_pruned_unembed = true;
    gpu::Facts facts{};
    bool supports_nvfp4_gemm = false;
    int drafter_vocab_override = 0;
    gpu::DenseRepackMode dense_repack = gpu::DenseRepackMode::auto_pick;
    std::optional<weights::Policy> weight_policy;
    std::optional<gpu::HostSnapshot> host;
    std::optional<std::size_t> vram_budget_bytes;
    bool host_draft_codebooks = false;
};

struct VisionSource {
    std::optional<std::filesystem::path> path;
    vision_host::Layout layout{};
};

using MakeRuntimeFn = std::unique_ptr<ModelRuntime> (*)(const RuntimeConfig&, edit::Plan);

struct FamilyCaps {
    bool has_runtime = false;
    draft::Kind default_drafter = draft::Kind::none;
    bool default_drafter_requires_mtp = false;
    bool supports_native_hybrid = false;
    bool supports_peer_vram_experts = false;
    bool supports_ablation = false;
    bool supports_vision_resident = false;
    bool supports_tier_parking = true;
    bool supports_per_layer_policy = false;
    bool supports_embed_policy = false;
    bool supports_quant_override_dir = false;
    int max_verify_nodes = 16;
    int max_dflash2_cascade_passes = 1;
    BatchSpec batch{};
    int expert_verify_chunk = 0;
};

static_assert(std::is_trivially_copyable_v<FamilyCaps>);
static_assert(!std::is_polymorphic_v<FamilyCaps>);

struct Family {
    ArchFamily id = ArchFamily::unknown;
    std::string_view name;
    bool (*matches_arch)(std::string_view lower_arch) noexcept = nullptr;
    ModelConfig (*default_config)() noexcept = nullptr;
    void (*parse_json)(const JsonProbeView& view, ModelConfig& cfg) = nullptr;
    void (*parse_gguf)(const gguf::File& file, std::string_view prefix, ModelConfig& cfg) = nullptr;
    const text::ChatDialect& (*chat_dialect)() noexcept = nullptr;
    gpu::ModelFootprint (*probe_footprint)(const FootprintProbeInput& in) = nullptr;
    bool (*matches_json)(const JsonProbeView& view) noexcept = nullptr;
    Sampling (*default_sampling)() = nullptr;
    FamilyCaps caps{};
    draft::Kind (*drafter_for_path)(const std::filesystem::path&) = nullptr;
    vision_host::Layout (*probe_vision)(const checkpoint::Bundle&, const FootprintProbeInput&) = nullptr;
    void (*configure)(Options&) = nullptr;
};

static_assert(std::is_trivially_copyable_v<Family>);
static_assert(!std::is_polymorphic_v<Family>);

std::span<const Family> families() noexcept;
const Family* find_family(ArchFamily id) noexcept;
const Family* probe_family(std::string_view arch_name) noexcept;
bool has_runtime(ArchFamily id) noexcept;

ArchFamily classify_arch(std::string_view name) noexcept;
DetectedModel detect_model(const std::filesystem::path& model_path);
std::optional<std::filesystem::path> discover_sidecar_drafter(
    ArchFamily family, const std::filesystem::path& model_path);
VisionSource resolve_vision(ArchFamily family, const FootprintProbeInput& in);
gpu::ModelFootprint probe_footprint(const DetectedModel& detected, const FootprintProbeInput& in,
                                    const VisionSource& vision);
gpu::ModelFootprint probe_footprint(const DetectedModel& detected, const FootprintProbeInput& in);
text::ChatFormat load_chat_format(const std::filesystem::path& model_path);

void register_factory(ArchFamily family, MakeRuntimeFn factory);

void validate_family_plan(ArchFamily family, const gpu::MemoryPlan& plan);
void validate_family_plan(ArchFamily family, const gpu::MemoryPlan& plan,
                          const weights::Policy& policy, weights::DenseFormat base_dense);

std::unique_ptr<ModelRuntime> open_model(const RuntimeConfig& cfg, edit::Plan edit_plan);

}
