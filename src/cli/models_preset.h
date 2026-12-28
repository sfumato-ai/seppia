#pragma once

#include "cli/args.h"
#include "cli/sampling_defaults.h"
#include "seppia/tier.h"
#include "serve/router.h"

#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::cli {

struct PresetEntry {
    std::string key;
    std::string value;
};

struct PresetSection {
    std::string name;
    std::vector<PresetEntry> entries;
};

struct PresetFile {
    PresetSection global;
    std::vector<PresetSection> models;
};

struct PresetModel {
    std::string id;
    std::string model;
    std::vector<int> cards;
    std::vector<std::string> tokens;
};

struct PresetPlan {
    std::vector<PresetModel> models;
    std::string load_on_startup;
    std::optional<tier::CacheIsolation> cache_isolation;
};

struct ResolvedSampling {
    sampling::Defaults model;
    Sampling values;
    bool cli = false;
};

struct HudTarget {
    std::string model_id;
    int device_index = 0;
    std::optional<LiveStats> live;
};

PresetFile parse_preset_ini(std::string_view text);
PresetFile load_preset_file(const std::filesystem::path& path);
PresetPlan resolve_preset(const PresetFile& file, const ArgParser& cli);
std::vector<std::string> strip_catalog_args(int argc, char** argv);
ResolvedSampling resolve_sampling(const ArgParser& ap, const ServeFlags& f, const Options& opts);
void apply_zdr(Options& opts);
serve::ModelSpec parse_model_cli_spec(std::string_view raw, const ArgParser& ap,
                                      const ServeFlags& f, const Options& base_opts);
std::vector<serve::ModelSpec> load_models_config_file(const std::string& path_str,
                                                      const ArgParser& ap, const ServeFlags& f,
                                                      const Options& base_opts);
std::vector<serve::ModelSpec> plan_preset_specs(const PresetPlan& plan, const ArgParser& cli,
                                                const std::vector<std::string>& cli_tokens,
                                                bool zdr);
HudTarget pick_hud_target(std::span<const serve::ModelSnapshot> snaps,
                          std::string_view fallback_id, int fallback_device);

}  // namespace seppia::cli
