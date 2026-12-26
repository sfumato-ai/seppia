#pragma once

#include "kernels/common/route_work.h"
#include "seppia/types.h"

#include <cstdint>

struct __nv_bfloat16;

namespace seppia::kernels::mul1 {

struct Matrix {
    const uint32_t* trellis = nullptr;
    const uint16_t* suh = nullptr;
    const uint16_t* svh = nullptr;
    int inputs = 0;
    int outputs = 0;
    int tile_words = 0;
};

struct Routing {
    const int32_t* expert_ids = nullptr;
    int input_repeat = 1;
    const routing::RouteWork* grouped = nullptr;
    bool match_decode = false;
};

void expand8(const Matrix& matrix, int output_rows, __nv_bfloat16* output, Stream stream);

void project(const Matrix& matrix, const __nv_bfloat16* x, int rows, const Routing& routing,
             uint16_t* rotated, float* sums, __nv_bfloat16* output, int relu2_width, Stream stream);

}  // namespace seppia::kernels::mul1
