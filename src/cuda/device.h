#pragma once

#include "mem/layout.h"
#include "seppia/gpu.h"

namespace seppia::cuda::detail {
bool l2_hints_enabled() noexcept;
int cuda_toolkit_version() noexcept;
}  // namespace seppia::cuda::detail

namespace seppia::cuda {
inline bool l2_hints_enabled() noexcept { return detail::l2_hints_enabled(); }
inline int cuda_toolkit_version() noexcept { return detail::cuda_toolkit_version(); }
}  // namespace seppia::cuda
