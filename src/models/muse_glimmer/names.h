#pragma once

#include "weights/io/checkpoint.h"
#include "lora/lora.h"
#include "models/muse_glimmer/arch.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>

namespace seppia::models::muse_glimmer {

enum class HfNormLayout : uint8_t {
    canonical = 0,
    legacy = 1,
};

enum class NormRole : uint8_t {
    none = 0,
    pre_attn,
    post_attn,
    pre_ffn,
    post_ffn,
    final_norm,
    q_norm,
    k_norm,
};

struct MappedKey {
    std::string canonical;
    int layer_idx = -1;
    NormRole norm_role = NormRole::none;
    bool is_scale = false;
    bool is_input_scale = false;
    bool is_vision = false;
    bool is_ignored = false;
};

constexpr bool is_centered_hf_norm(NormRole role) noexcept {
    switch (role) {
        case NormRole::pre_attn:
        case NormRole::post_attn:
        case NormRole::pre_ffn:
        case NormRole::post_ffn:
            return true;
        case NormRole::none:
        case NormRole::final_norm:
        case NormRole::q_norm:
        case NormRole::k_norm:
            return false;
    }
    return false;
}

constexpr float norm_eps_for(NormRole role, const ArchParams& params) noexcept {
    switch (role) {
        case NormRole::post_attn:
        case NormRole::post_ffn:
            return params.post_norm_eps;
        case NormRole::none:
        case NormRole::pre_attn:
        case NormRole::pre_ffn:
        case NormRole::final_norm:
        case NormRole::q_norm:
        case NormRole::k_norm:
            return params.rms_norm_eps;
    }
    return params.rms_norm_eps;
}

bool is_ignored_key(std::string_view key) noexcept;

bool is_vision_key(std::string_view key) noexcept;

HfNormLayout detect_hf_norm_layout(std::span<const std::string_view> keys) noexcept;

std::optional<MappedKey> map_key(std::string_view key, const ArchParams& params,
                                 std::optional<HfNormLayout> layout_override = std::nullopt);

std::unordered_map<std::string, std::string> build_safetensors_key_map(
    std::span<const std::string_view> keys, const ArchParams& params);

std::string gguf_block_key(int layer_idx, std::string_view suffix);

bool can_fuse_parts(const weights::checkpoint::Bundle& bundle, std::span<const std::string> names,
                    bool check_input_scale);

struct WeightNames {
    bool gguf = false;
    bool has_vision = false;
    bool fuse_qkvg = true;
    bool fuse_gate_up = true;

    WeightNames(const weights::checkpoint::Bundle& bundle, const ArchParams& arch);
    std::string resolve(std::string_view hf, std::string_view gguf_name) const;
    std::string layer(int index, std::string_view hf_suffix, std::string_view gguf_suffix) const;

  private:
    std::unordered_map<std::string, std::string> keys_;
};

lora::Stack open_adapters(const ArchParams& arch, const WeightNames& names,
                          std::span<const lora::File> files);

}  // namespace seppia::models::muse_glimmer
