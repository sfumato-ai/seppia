#pragma once

#include "mem/layout.h"
#include "models/common/model.h"
#include "vision/layout.h"

#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>

namespace seppia::weights::gguf {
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

struct DraftFootprint {
    std::size_t bytes = 0;
    std::size_t headroom_bytes = 0;
    std::size_t neural_slot_bytes = 0;
    int max_neural_slots = 0;
    int tap_count = 0;
};
static_assert(std::is_trivially_copyable_v<DraftFootprint>);

using DraftFootprintProbeFn = std::optional<DraftFootprint> (*)(
    const std::filesystem::path& drafter_path, weights::QuantFormat weight_fmt,
    bool use_strips_shortlist, int vocab_override, int target_vocab, int ctx_tokens);

struct FootprintProbeInput {
    std::filesystem::path model_path;
    std::optional<std::filesystem::path> vision_path;
    std::optional<std::filesystem::path> host_table_path;
    std::optional<std::filesystem::path> drafter_path;
    std::optional<DraftFootprint> draft_footprint;
    DraftFootprintProbeFn probe_draft_footprint = nullptr;
    std::vector<std::filesystem::path> extra_weights;
    std::vector<lora::File> loras;
    ModelConfig config{};
    gpu::Profile profile{};
    bool has_drafter = false;
    bool use_pruned_unembed = true;
    gpu::Facts facts{};
    bool supports_nvfp4_gemm = false;
    int drafter_vocab_override = 0;
    int drafter_tap_count = 0;
    gpu::DenseRepackMode dense_repack = gpu::DenseRepackMode::auto_pick;
    std::optional<weights::Policy> weight_policy;
    std::optional<gpu::HostSnapshot> host;
    std::optional<std::size_t> vram_budget_bytes;
};

struct VisionSource {
    std::optional<std::filesystem::path> path;
    vision::Layout layout{};
};

using MakeRuntimeFn = std::unique_ptr<Model> (*)(const RuntimeConfig&, weights::edit::Plan);

struct Family {
    ArchFamily id = ArchFamily::unknown;
    std::string_view name;
    bool (*matches_arch)(std::string_view lower_arch) noexcept = nullptr;
    ModelConfig (*default_config)() noexcept = nullptr;
    void (*parse_json)(const JsonProbeView& view, ModelConfig& cfg) = nullptr;
    void (*parse_gguf)(const weights::gguf::File& file, std::string_view prefix, ModelConfig& cfg) = nullptr;
    const text::ChatDialect& (*chat_dialect)() noexcept = nullptr;
    gpu::ModelFootprint (*probe_footprint)(const FootprintProbeInput& in) = nullptr;
    bool (*matches_json)(const JsonProbeView& view) noexcept = nullptr;
    Sampling (*default_sampling)() = nullptr;
    FamilyCaps caps{};
    draft::Kind (*drafter_for_path)(const std::filesystem::path&) = nullptr;
    vision::Layout (*probe_vision)(const weights::checkpoint::Bundle&, const FootprintProbeInput&) = nullptr;
};

static_assert(std::is_trivially_copyable_v<Family>);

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
                          const weights::Policy& policy, weights::QuantFormat base_dense);

std::unique_ptr<Model> open_model(const RuntimeConfig& cfg, weights::edit::Plan edit_plan);

}
