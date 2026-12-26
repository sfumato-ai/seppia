#pragma once

#include "core/checkpoint.h"
#include "lora/lora.h"
#include "seppia/model_config.h"

#include <cstddef>
#include <string>
#include <string_view>

namespace seppia::models::qwen4 {

inline constexpr std::size_t k_lora_fold_scratch_bytes = std::size_t{32} << 20;

bool has_hf_linear(const checkpoint::Bundle& bundle, std::string_view weight_name);
std::string detect_hf_prefix(const checkpoint::Bundle& bundle);
lora::Stack open_adapters(const checkpoint::Bundle& bundle, const ModelConfig& model,
                          lora::AdapterFiles files, bool embed_host,
                          lora::Apply apply = lora::Apply::fold);

}  // namespace seppia::models::qwen4
