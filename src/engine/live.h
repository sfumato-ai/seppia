#pragma once

#include "engine/options.h"
#include "models/common/model.h"
#include "models/common/registry.h"
#include "gpu/layout.h"

namespace seppia {

void register_builtin_models();

inline namespace v084 {

models::RuntimeConfig make_runtime_config(const MemoryPlanResult& selection,
                                          bool allow_pruned_unembed, bool enable_multi_shape = false);
PlanHardware probe_live_hardware(const Options& options);
MemoryPlanResult plan_engine_memory(const Options& options, bool enable_spec,
                                    std::span<const gpu::Pressure> pressures = {});

}  // namespace v084

}  // namespace seppia
