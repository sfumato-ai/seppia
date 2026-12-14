#pragma once

#include "seppia/engine.h"

#include <cstdint>
#include <span>

namespace seppia::models {

TokenLogprob compute_token_logprob(const float* row, int vocab, std::span<const int32_t> tokens,
                                   int k);

}  // namespace seppia::models
