#pragma once

#include "engine/options.h"
#include "mem/plan.h"
#include "models/common/model.h"
#include "models/common/registry.h"

namespace seppia::engine {

void register_builtin_models();

PlanHardware probe_live_hardware(const Options& options);
PlannedMemory plan_engine_memory(const Options& options, bool enable_spec,
                                    std::span<const mem::Pressure> pressures = {});

}  // namespace seppia::engine
