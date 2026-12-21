#pragma once

#include "models/common/registry.h"
#include "models/common/spec/auto_budget.h"
#include "seppia/engine.h"
#include "seppia/memory_plan.h"

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia {

struct ResolvedOptions {
    Options options{};
    gpu::Profile profile{};
    weights::Policy weight_policy{};
};

gpu::CtxLimit parse_ctx_limit(std::string_view spec);
void parse_host_budget(std::string_view spec, tier::Settings& tier);
std::optional<int> parse_checkpoint_slots(std::string_view key, std::string_view spec);
std::size_t parse_vram_budget(std::string_view key, std::string_view spec);
std::size_t parse_vram_reserve(std::string_view key, std::string_view spec);
std::optional<std::size_t> parse_moe_host(std::string_view key, std::string_view spec);
std::vector<int> parse_peer_gpus(std::string_view key, std::string_view spec);
std::pair<int, std::size_t> parse_plan_reclaim(std::string_view key, std::string_view spec);
void parse_vision_spec(std::string_view key, std::string_view spec,
                       std::optional<gpu::VisionMode>& mode_out,
                       std::optional<std::filesystem::path>& path_out);
PleIoPreference parse_ple_io(std::string_view key, std::string_view spec);
std::optional<std::size_t> parse_ple_cache(std::string_view key, std::string_view spec);
edit::ControlVector parse_control_vector_item(std::string_view key, std::string_view raw,
                                              bool require_scale = false);
void append_control_vectors(std::string_view key, std::string_view spec,
                            std::vector<edit::ControlVector>& out, bool require_scale = false);
std::pair<int, int> parse_control_layer_range(std::string_view key, std::string_view spec);

Options options_from_env(Options base = {});
void validate_options(const Options& options);
ResolvedOptions resolve_options(const Options& options, const gpu::Facts& facts,
                                const ModelConfig& model = {});
models::FootprintProbeInput build_footprint_probe_input(const ResolvedOptions& resolved,
                                                        const models::DetectedModel& detected,
                                                        bool has_drafter);
bool has_attachable_drafter(const ResolvedOptions& resolved, const models::DetectedModel& detected,
                            const models::FootprintProbeInput& probe_in,
                            const gpu::ModelFootprint& footprint) noexcept;
draft::Kind resolve_drafter_kind(const ResolvedOptions& resolved,
                                 const models::DetectedModel& detected,
                                 const draft::Settings& draft_settings, bool has_dflash2_path,
                                 bool has_native_mtp = true, bool has_shared_embed = true);
gpu::PlanRequest build_plan_request(const ResolvedOptions& resolved, bool has_drafter);

struct AutoSpecContext {
    gpu::Facts facts{};
    ModelConfig model{};
    gpu::ResidencySummary residency{};
    draft::Kind drafter_kind = draft::Kind::none;
    std::optional<std::filesystem::path> dflash2_path;
    bool has_dflash2_path = false;
    bool is_spill_active = false;
    std::size_t avail_vram_bytes = 0;
    std::size_t vram_headroom_bytes = 0;
    int draft_ctx_tokens = 0;
    std::string* probe_warning = nullptr;
    models::ArchFamily family = models::ArchFamily::unknown;
    std::size_t drafter_budgeted_bytes = 0;
};

draft::AutoSpecPlan plan_auto_spec(const ResolvedOptions& resolved, const gpu::MemoryPlan& plan,
                                   const AutoSpecContext& ctx);

}  // namespace seppia
