#pragma once

#include "seppia/weights.h"

#include <span>

namespace seppia::weights {

struct MoeS8tcHostJob {
    void* data = nullptr;
    int experts = 0;
    int rows = 0;
    int cols = 0;
    QuantFormat format = QuantFormat::iq4_xs;
};

void repack_moe_s8tc_host_inplace(void* data, int experts, int rows, int cols, QuantFormat format);

void repack_moe_s8tc_host_batch(std::span<const MoeS8tcHostJob> jobs);

}  // namespace seppia::weights
