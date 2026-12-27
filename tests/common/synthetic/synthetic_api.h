#pragma once

#include "models/common/model.h"
#include "models/common/registry.h"
#include "seppia/draft.h"
#include "seppia/kv.h"
#include "text/chat.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::test::synthetic {

inline constexpr std::size_t k_max_synthetic_vram_bytes = 450ull * 1024ull * 1024ull;
inline constexpr int k_min_synthetic_hidden = 256;
inline constexpr int k_min_synthetic_vocab = 1024;
inline constexpr int k_min_synthetic_layers = 2;
inline constexpr int k_min_long_prompt_tokens = 512;

struct Geometry {
    int hidden = k_min_synthetic_hidden;
    int vocab_size = k_min_synthetic_vocab;
    int shortlist_size = 256;
    int num_layers = k_min_synthetic_layers;
    int num_visits = k_min_synthetic_layers;
    int q_heads = 4;
    int kv_heads = 2;
    int head_dim = 64;
    int inter_size = 512;
    int experts = 0;
    int top_k = 0;
    int min_long_prompt_tokens = k_min_long_prompt_tokens;
    std::size_t max_vram_bytes = k_max_synthetic_vram_bytes;

    constexpr bool meets_floor() const noexcept {
        return hidden >= k_min_synthetic_hidden && (hidden % 256) == 0 &&
               vocab_size >= k_min_synthetic_vocab && num_layers >= k_min_synthetic_layers &&
               num_visits >= num_layers && q_heads > 0 && kv_heads > 0 && head_dim > 0 &&
               min_long_prompt_tokens >= k_min_long_prompt_tokens &&
               max_vram_bytes > 0 && max_vram_bytes <= k_max_synthetic_vram_bytes;
    }
};

struct BuildOptions {
    bool with_native_drafter = true;
    bool with_quantized_drafter = false;
    bool with_lora = true;
    bool with_vision = true;
    uint64_t seed = 0x5E991A0042ULL;
};

struct CheckpointPaths {
    std::filesystem::path model_path;
    std::optional<std::filesystem::path> drafter_path;
    std::optional<std::filesystem::path> dflash2_drafter_path;
    std::optional<std::filesystem::path> quantized_drafter_path;
    draft::Kind quantized_drafter_kind = draft::Kind::none;
    std::optional<std::filesystem::path> lora_a_path;
    std::optional<std::filesystem::path> lora_b_path;
    std::optional<std::filesystem::path> vision_path;
    std::optional<std::filesystem::path> ple_path;
    int32_t image_placeholder_token_id = -1;
    int32_t eos_token_id = 0;
    std::vector<int32_t> prompt_seed_tokens;
};

struct ChatSamples {
    std::string chat_template;
    std::vector<std::string> special_tokens;
    std::string think_commentary_tool_raw;
    std::string no_think_tool_raw;
    std::string expected_tool_name;
    std::string expected_tool_arg_val;
    std::string expected_think_substr;
    std::string expected_commentary_substr;
    std::string mismatched_recipient_xml_raw;
    bool has_recipient_xml_binding = false;
};

struct SyntheticFamily {
    models::ArchFamily id = models::ArchFamily::unknown;
    std::string_view name;
    bool ready = false;
    Geometry (*geometry)() noexcept = nullptr;
    CheckpointPaths (*write_checkpoint)(const std::filesystem::path& out_dir,
                                        const BuildOptions& opts) = nullptr;
    ChatSamples (*chat_samples)() = nullptr;
    int max_observe_rows = 32;
};

std::span<const SyntheticFamily> registered_families() noexcept;
const SyntheticFamily* find_family(models::ArchFamily id) noexcept;

std::vector<kv::Format> supported_kv_formats(const models::FamilyCaps& caps);
std::vector<kv::Format> unsupported_kv_formats(const models::FamilyCaps& caps);
std::vector<draft::Kind> supported_drafters(const models::FamilyCaps& caps);
std::vector<draft::Kind> unsupported_drafters(const models::FamilyCaps& caps);

text::ChatFormat build_chat_format(const SyntheticFamily& sf);
std::vector<int32_t> make_prompt_tokens(const CheckpointPaths& cp, int vocab_size, int count,
                                        uint64_t seed);

}  // namespace seppia::test::synthetic
