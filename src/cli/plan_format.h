#pragma once

#include "mem/layout.h"

#include <string>

namespace seppia::cli {

std::string format_plan(const gpu::MemoryPlan& plan, bool as_json = false);

}  // namespace seppia::cli
