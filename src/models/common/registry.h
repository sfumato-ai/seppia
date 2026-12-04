#pragma once

#include "models/common/model.h"

#include <filesystem>
#include <memory>
#include <string_view>

namespace seppia::models {

using RuntimeFactory = std::unique_ptr<ModelRuntime> (*)(const RuntimeConfig&, edit::Plan);

ArchFamily classify_arch(std::string_view name) noexcept;
DetectedModel detect_model(const std::filesystem::path& model_path);

void register_factory(ArchFamily family, RuntimeFactory factory);
bool has_factory(ArchFamily family) noexcept;

std::unique_ptr<ModelRuntime> open_model(const RuntimeConfig& cfg, edit::Plan edit_plan);

}
