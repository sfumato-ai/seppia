#pragma once

#include "mem/plan.h"

#include <string>

namespace seppia::cli {

std::string format_plan(const mem::MemoryPlan& plan, bool as_json = false);

}  // namespace seppia::cli
