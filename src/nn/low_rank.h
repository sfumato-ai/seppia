#pragma once

#include "nn/ctx.h"
#include "nn/tensor.h"
#include "seppia/gpu_facts.h"
#include "seppia/weights.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <span>

namespace seppia::nn {

struct LowRank {
    weights::Dense down{};
    weights::Dense up{};
};

struct LowRankRows {
    std::size_t index = 0;
    int row_begin = 0;
    int rows = 0;
    const float* row_scales = nullptr;
};

void add_low_rank(Ctx& c, std::span<const LowRank> adapters, std::span<const LowRankRows> parts,
                  Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> y, const float* unit_scales,
                  const gpu::Facts& facts, const gpu::Paths& paths);

}  // namespace seppia::nn
