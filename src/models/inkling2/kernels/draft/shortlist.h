#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace seppia::kernels::draft {

inline constexpr std::size_t k_shortlist_capacity = 65536;

std::span<const uint32_t> shortlist_ranks() noexcept;

}  // namespace seppia::kernels::draft
