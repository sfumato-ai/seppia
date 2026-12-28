#pragma once

#include "seppia/model_config.h"
#include "vision/layout.h"

#include <filesystem>
#include <optional>

namespace seppia::weights::gguf {
class File;
}  // namespace seppia::weights::gguf

namespace seppia::vision {

Layout probe_merger(const weights::checkpoint::Bundle& bundle, int llm_hidden,
                    std::optional<weights::QuantFormat> quant_override, bool has_fp8);

int mmproj_out_hidden_size(const weights::gguf::File& file) noexcept;
bool is_compatible_mmproj(const weights::gguf::File& file, const ModelConfig& model_cfg) noexcept;
std::optional<std::filesystem::path> find_compatible_mmproj(
    const std::filesystem::path& model_path, const ModelConfig& model_cfg);

}  // namespace seppia::vision
