#pragma once

#include "kernels/moe/spill_ring.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>

namespace seppia::test::dma_hazard {

void launch_clock_delay(uint64_t cycles, uint64_t* sink_dev, Stream stream);

void launch_fill_pattern(uint32_t* dst_dev, std::size_t count, uint32_t seed, Stream stream);

void launch_ring_doorbell(kernels::moe::MoeBell* bell_dev, uint32_t ticket, uint32_t meta,
                          uint64_t max_wait_cycles, uint32_t* observed_done_dev, Stream stream);

}  // namespace seppia::test::dma_hazard
