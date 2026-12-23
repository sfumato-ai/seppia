#pragma once

#include "core/checkpoint.h"
#include "lora/lora.h"
#include "seppia/model_config.h"

#include <cstddef>
#include <string>
#include <string_view>

namespace seppia::models::qwen35 {

inline constexpr std::size_t k_lora_fold_scratch_bytes = std::size_t{16} << 20;

std::string detect_hf_prefix(const checkpoint::Bundle& bundle);
lora::Stack open_adapters(const checkpoint::Bundle& bundle, const ModelConfig& model,
                          lora::AdapterFiles files, bool embed_host);

}  // namespace seppia::models::qwen35
