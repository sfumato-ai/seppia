#pragma once

#include "weights/io/gguf.h"
#include "models/common/registry.h"
#include "models/nemochonk/arch.h"

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace seppia::models::nemochonk {

ArchConfig parse_arch_json(const JsonProbeView& view);

ArchConfig parse_arch_gguf(const weights::gguf::File& file, std::string_view pfx);

void parse_vision_gguf_metadata(const weights::gguf::File& file, VisionConfig& vision) noexcept;

bool has_vision_weights(const std::filesystem::path& path);

std::optional<std::filesystem::path> find_mmproj_gguf(const std::filesystem::path& model_path,
                                                      const ModelConfig* model_cfg = nullptr);

ArchConfig load_arch_config(const std::filesystem::path& model_path);

bool is_nemochonk_mtp_checkpoint(const std::filesystem::path& path);
std::optional<std::string> mtp_projection_stem(const weights::checkpoint::Bundle& bundle, int trunk_blocks);

const Family& family() noexcept;

}  // namespace seppia::models::nemochonk
