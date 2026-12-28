#pragma once

#include "seppia/model_config.h"
#include "seppia/weights.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::weights {

struct LayerOverrides {
    std::vector<std::optional<QuantFormat>> dense;
    std::vector<std::optional<QuantFormat>> wproj;
    std::vector<std::optional<QuantFormat>> wo;
    std::optional<QuantFormat> head;
    std::optional<QuantFormat> embed;
    std::optional<std::filesystem::path> quant_override_dir;

    int num_layers() const noexcept { return static_cast<int>(dense.size()); }
};

struct Policy {
    std::vector<QuantFormat> wproj;
    std::vector<QuantFormat> wo;
    std::vector<QuantFormat> w13_expert;
    std::vector<QuantFormat> w2_expert;
    QuantFormat head = QuantFormat::bf16;
    QuantFormat embed = QuantFormat::bf16;
    bool is_embed_host = false;
    bool dense_fp8_repack = false;
    std::optional<std::filesystem::path> quant_override_dir;

    int num_layers() const noexcept { return static_cast<int>(wproj.size()); }
    bool operator==(const Policy&) const = default;
};

void validate_overrides_syntax(std::string_view spec);
LayerOverrides parse_overrides(std::string_view spec,
                               const ModelConfig& cfg = ModelConfig::inkling2_mini());

Policy resolve(QuantFormat base_dense, bool is_embed_host, const LayerOverrides& overrides,
               const ModelConfig& cfg = ModelConfig::inkling2_mini());
std::string summarize(const Policy& policy);
uint64_t hash(const Policy& policy) noexcept;

constexpr bool can_repack_dense_to_fp8(Storage st) noexcept {
    return st == Storage::bf16 || st == Storage::f16 || st == Storage::f32 ||
           st == Storage::q8_0;
}

constexpr bool can_repack_dense_to_fp8(QuantFormat fmt) noexcept {
    return fmt == QuantFormat::bf16 || fmt == QuantFormat::q8_0;
}

}  // namespace seppia::weights
