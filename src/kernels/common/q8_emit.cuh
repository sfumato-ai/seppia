#pragma once

#include "kernels/common/convert.cuh"
#include "kernels/common/numerics.cuh"

#include <cstddef>
#include <cstdint>

namespace seppia::kernels {

__device__ __forceinline__ void emit_q8_warp32_f32(float v, int32_t* q8_qs_out, float2* q8_ds_out,
                                                   std::size_t blk, int lane) {
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const bool valid = valid_quant_amax(amax);
    const float d = valid ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_d = valid ? (127.0f / amax) : 0.0f;
    const int32_t q = valid ? max(-127, min(127, __float2int_rn(v * inv_d))) : 0;
    int32_t sum_q = q;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
    }
    const uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
    const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
    const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
    const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b1, 2);
    if ((lane & 3) == 0) {
        q8_qs_out[blk * 8u + static_cast<std::size_t>(lane >> 2)] =
            static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if (lane == 0) {
        q8_ds_out[blk] = make_float2(d, d * static_cast<float>(sum_q));
    }
}

__device__ __forceinline__ void emit_q8_warp32(uint16_t bf_bits, int32_t* q8_qs_out,
                                               float2* q8_ds_out, std::size_t blk, int lane) {
    emit_q8_warp32_f32(bf16_bits_to_f32(bf_bits), q8_qs_out, q8_ds_out, blk, lane);
}

}  // namespace seppia::kernels
