#pragma once

#include "engine/sources.h"
#include "mem/plan.h"
#include "models/common/registry.h"
#include "seppia/engine.h"
#include "spec/dflash2/config.h"
#include "spec/plan/timing.h"
#include "weights/edit.h"

#include <cstddef>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::engine {

inline constexpr std::size_t k_max_vram_budget_bytes = std::size_t{1024} << 30;
inline constexpr std::size_t k_max_ram_budget_bytes = std::size_t{16384} << 30;
inline constexpr std::size_t k_max_disk_budget_bytes = std::size_t{65536} << 30;

struct ResolvedOptions {
    Options options{};
    mem::Profile profile{};
    weights::Policy weight_policy{};
    spec::SpecMode spec_mode = spec::SpecMode::auto_pick;
};

struct PathWithScale {
    std::filesystem::path path;
    float scale = 1.0f;
    bool has_scale = false;
};

bool is_off_token(std::string_view spec);
std::filesystem::path default_kv_disk_dir();
PathWithScale parse_scale_suffix(std::string_view key, std::string_view raw,
                                 bool require_scale = false);

void apply_quant_spec(std::string_view key, std::string_view raw, mem::Overrides& overrides);
mem::CtxLimit parse_ctx_limit(std::string_view spec);
void parse_host_budget(std::string_view spec, tier::Settings& tier);
void parse_kv_resident(std::string_view key, std::string_view spec,
                       gpu::KvResidentMode& mode_out, int& tokens_out);
std::size_t parse_disk_budget(std::string_view key, std::string_view spec);
std::optional<int> parse_checkpoint_slots(std::string_view key, std::string_view spec);
std::size_t parse_vram_budget(std::string_view key, std::string_view spec);
std::size_t parse_vram_reserve(std::string_view key, std::string_view spec);
std::optional<std::size_t> parse_moe_host(std::string_view key, std::string_view spec);
std::vector<int> parse_peer_gpus(std::string_view key, std::string_view spec);
std::pair<int, std::size_t> parse_plan_reclaim(std::string_view key, std::string_view spec);
void parse_vision_spec(std::string_view key, std::string_view spec,
                       gpu::VisionPreference& pref_out,
                       std::optional<std::filesystem::path>& path_out);
PleIoPreference parse_ple_io(std::string_view key, std::string_view spec);
std::optional<std::size_t> parse_ple_cache(std::string_view key, std::string_view spec);
weights::edit::ControlVector parse_control_vector_item(std::string_view key, std::string_view raw,
                                                       bool require_scale = false);
void append_control_vectors(std::string_view key, std::string_view spec,
                            std::vector<weights::edit::ControlVector>& out,
                            bool require_scale = false);
std::pair<int, int> parse_control_layer_range(std::string_view key, std::string_view spec);

Options options_from_env(Options base = {});
void validate_options(const Options& options);
ResolvedOptions resolve_options(const Options& options, const gpu::Facts& facts,
                                const ModelConfig& model = {});
weights::Policy resolve_weight_policy(const Options& options, weights::QuantFormat base_dense,
                                      bool is_embed_host, const ModelConfig& model = {});
std::optional<std::filesystem::path> discover_drafter_path(const ResolvedOptions& resolved,
                                                           const models::DetectedModel& detected,
                                                           bool has_drafter,
                                                           bool has_native_mtp = false);
models::FootprintProbeInput make_footprint_probe_input(const ResolvedOptions& resolved,
                                                       const models::DetectedModel& detected,
                                                       bool has_drafter);

struct DrafterResolution {
    spec::Kind kind = spec::Kind::none;
    std::string off_reason;

    bool uses_native_loader(bool has_dflash2_path) const noexcept {
        return kind == spec::Kind::mtp || kind == spec::Kind::dspark ||
               (kind == spec::Kind::hybrid && !has_dflash2_path);
    }
};

DrafterResolution resolve_drafter(const ResolvedOptions& resolved,
                                  const models::DetectedModel& detected,
                                  const spec::Settings& draft_settings, bool has_dflash2_path,
                                  bool has_native_mtp = true, bool has_shared_embed = true,
                                  bool dropped_for_vram = false);

mem::PlanRequest make_plan_request(const ResolvedOptions& resolved, bool has_drafter);

struct PlanHardware {
    std::vector<mem::DeviceSnapshot> devices;
    mem::HostSnapshot host{};
    bool vmm_supported = true;
    spec::dflash2::MeasurePlacementsFn measure_drafter = nullptr;
    std::span<const mem::Pressure> pressures{};

    uint64_t snapshot_id() const noexcept;
};

struct PlannedMemory {
    Sources sources{};
    mem::MemoryPlan plan{};
    mem::ModelFootprint footprint{};
    weights::edit::ParsedPlan edit{};
    ResolvedOptions resolved{};
    models::DetectedModel detected{};
    gpu::Facts facts{};
    bool vmm_supported = false;
    bool drafter_dropped_for_vram = false;
    bool has_dflash2_path = false;
    bool drafter_required = false;
    bool drafter_measurement_deferred = false;
    bool reduced_draft_format = false;

    bool has_drafter() const noexcept { return resolved.profile.drafter != spec::Kind::none; }
};

PlannedMemory plan_model_memory(const Options& options, models::DetectedModel detected,
                                   const PlanHardware& hardware, bool enable_spec = true);
models::RuntimeConfig plan_runtime_config(const PlannedMemory& selection,
                                          bool allow_pruned_unembed,
                                          bool enable_multi_shape = false);
DrafterResolution validate_runtime_drafter(const PlannedMemory& selection,
                                           bool has_native_mtp, bool has_shared_embed);

spec::AutoSpecPlan plan_auto_spec(const ResolvedOptions& resolved,
                                  const models::DetectedModel& detected,
                                  const DrafterResolution& choice, int dflash2_block_size = 0);

}  // namespace seppia::engine
