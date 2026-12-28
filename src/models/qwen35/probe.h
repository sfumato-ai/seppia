#pragma once

#include "models/common/registry.h"

namespace seppia::models::qwen35 {

const Family& family() noexcept;
draft::Kind native_drafter(const weights::checkpoint::Bundle& bundle, const ModelConfig& model);

}  // namespace seppia::models::qwen35
