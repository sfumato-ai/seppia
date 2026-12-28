#pragma once

#include "weights/io/checkpoint.h"
#include "lora/lora.h"
#include "seppia/model_config.h"

#include <cstddef>

namespace seppia::models::qwen35 {

inline constexpr std::size_t k_lora_fold_scratch_bytes = std::size_t{16} << 20;

lora::Stack open_adapters(const weights::checkpoint::Bundle& bundle, const ModelConfig& model,
                          std::span<const lora::File> files, bool embed_host);

}  // namespace seppia::models::qwen35
