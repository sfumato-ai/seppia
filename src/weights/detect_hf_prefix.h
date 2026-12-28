#pragma once

#include "weights/io/checkpoint.h"

#include <string>

namespace seppia::weights {

std::string detect_hf_prefix(const checkpoint::Bundle& bundle);

}  // namespace seppia::weights
