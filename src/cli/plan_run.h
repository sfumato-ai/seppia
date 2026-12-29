#pragma once

#include "engine/options.h"

#include <functional>
#include <iostream>

namespace seppia::cli {

using seppia::engine::PlanHardware;
using PlanHardwareProbe = std::function<PlanHardware(const Options&)>;

int run_plan_options(const Options& options, bool as_json, const PlanHardwareProbe& probe_hw,
                     std::ostream& out = std::cout, std::ostream& err = std::cerr);

int run_plan(int argc, char** argv, PlanHardwareProbe probe_hw, std::ostream& out = std::cout,
             std::ostream& err = std::cerr);

}  // namespace seppia::cli
