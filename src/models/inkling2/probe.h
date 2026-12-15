#pragma once

#include "core/gguf.h"
#include "models/common/registry.h"

namespace seppia::models::inkling2 {

const Family& family() noexcept;
void validate_gguf_metadata(const gguf::File& file);

}
