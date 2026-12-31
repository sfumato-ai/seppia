#pragma once

#include "weights/io/checkpoint.h"
#include "lora/lora.h"
#include "seppia/model_config.h"

#include <cstddef>
#include <string>
#include <string_view>

namespace seppia::models::qwen4 {

inline constexpr std::size_t k_lora_fold_scratch_bytes = std::size_t{32} << 20;

bool has_hf_linear(const weights::checkpoint::Bundle& bundle, std::string_view weight_name);
lora::Stack open_adapters(const weights::checkpoint::Bundle& bundle, const ModelConfig& model,
                          std::span<const lora::File> files, bool embed_host, bool is_dynamic = false);

}  // namespace seppia::models::qwen4
