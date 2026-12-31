#pragma once

#include "lora/lora.h"
#include "weights/io/checkpoint.h"
#include "weights/io/gguf.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::models {

bool parse_layer_index_prefix(std::string_view key, std::string_view prefix, int& out_idx,
                              std::string_view& out_rest) noexcept;

inline std::string gguf_block_key(int block_idx, std::string_view suffix) {
    return "blk." + std::to_string(block_idx) + "." + std::string(suffix);
}

struct WeightSuffixSplit {
    std::string_view stem;
    std::string_view suffix;
    bool is_scale = false;
    bool is_input_scale = false;
};

std::optional<WeightSuffixSplit> split_weight_suffix(std::string_view name) noexcept;

bool can_fuse_dense_parts(const weights::checkpoint::Bundle& bundle,
                          std::span<const std::string> names, bool check_input_scale);

struct AliasPairSpec {
    std::string_view gguf_alias;
    std::string_view hf_alias;
    std::string_view gguf_leaf;
    std::string_view hf_leaf;
    std::string_view fused_gguf = {};
    int fused_row_offset = 0;
    std::uint32_t layer_mask_bit = 0;
    int fused_rows = 0;
};

struct ExpertAliasSpec {
    std::string_view alias;
    std::string_view leaf;
};

void append_lora_alias_pairs(lora::AliasTable& table, std::span<const AliasPairSpec> specs);
void append_lora_expert_aliases(lora::AliasTable& table, std::span<const ExpertAliasSpec> specs);
void append_present_linear(std::vector<lora::Linear>& out,
                           const weights::checkpoint::Bundle& bundle, bool is_gguf,
                           std::string name, int rows, int cols);

std::vector<std::uint8_t> parse_gguf_u8_flag_array(const weights::gguf::File& file,
                                                   std::string_view prefix,
                                                   std::string_view suffix, int expected_len,
                                                   std::string_view family_label);

}  // namespace seppia::models
