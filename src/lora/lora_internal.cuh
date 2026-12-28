#pragma once

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>

namespace seppia::weights::safetensors {
class File;
}

namespace seppia::lora::detail {

inline constexpr std::size_t k_align_bytes = 256;
inline constexpr std::size_t k_blas_ws_bytes = std::size_t{4} << 20;

struct AdapterConfig {
    std::optional<double> lora_alpha;
    bool use_rslora = false;
    std::unordered_map<std::string, double> alpha_pattern;
};

std::optional<double> metadata_alpha(const weights::safetensors::File& map,
                                     const std::filesystem::path& path);
double read_alpha_checked(const weights::safetensors::File& map, const std::filesystem::path& path,
                          std::string_view name);
AdapterConfig read_adapter_config(const std::filesystem::path& weights_path);
std::optional<double> config_alpha_for(const AdapterConfig& cfg, std::string_view stem) noexcept;

}  // namespace seppia::lora::detail
