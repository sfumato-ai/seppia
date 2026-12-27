#pragma once

#include "models/common/registry.h"
#include "models/muse_glimmer/arch.h"
#include "models/muse_glimmer/vision_layout.h"

#include <filesystem>
#include <string_view>

namespace seppia::checkpoint {
class Bundle;
}

namespace seppia::gguf {
class File;
}

namespace seppia::models::muse_glimmer {

const Family& family() noexcept;

ArchParams parse_arch_json(const JsonProbeView& view);

ArchParams parse_arch_gguf(const gguf::File& file, std::string_view prefix);

ArchParams load_arch_params(const std::filesystem::path& model_path);

VisionConfig parse_vision_config(const checkpoint::Bundle& bundle,
                                 const std::filesystem::path& model_path = {});

VisionConfig parse_vision_config(const std::filesystem::path& vision_path,
                                 const std::filesystem::path& model_path = {});

}  // namespace seppia::models::muse_glimmer
