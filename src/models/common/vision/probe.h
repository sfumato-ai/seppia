#pragma once

#include "seppia/model_config.h"
#include "models/common/vision/layout.h"

#include <filesystem>
#include <optional>

namespace seppia::weights::gguf {
class File;
}  // namespace seppia::weights::gguf

namespace seppia::models {
struct FootprintProbeInput;
}

namespace seppia::models::vision {

vision_host::Layout probe_merger(const weights::checkpoint::Bundle& bundle, const FootprintProbeInput& in);

int mmproj_out_hidden_size(const weights::gguf::File& file) noexcept;
bool is_compatible_mmproj(const weights::gguf::File& file, const ModelConfig& model_cfg) noexcept;
std::optional<std::filesystem::path> find_compatible_mmproj(
    const std::filesystem::path& model_path, const ModelConfig& model_cfg);

}  // namespace seppia::models::vision
