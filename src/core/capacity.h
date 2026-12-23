#pragma once

#include "core/admission.h"

#include <cstddef>
#include <optional>

namespace seppia::cuda {

std::optional<std::size_t> nvml_free_bytes(int device);
std::optional<std::size_t> process_usage_bytes(int device);
admission::Ledger& memory_ledger();
std::optional<admission::Reading> observe_memory(const admission::Limit& limit);
std::size_t refresh_host_memory();

}  // namespace seppia::cuda
