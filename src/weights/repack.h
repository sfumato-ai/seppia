#pragma once

#include "seppia/weights.h"

#include <cstdint>
#include <span>

namespace seppia::weights {

struct MoeS8tcJob {
    void* data = nullptr;
    int experts = 0;
    int rows = 0;
    int cols = 0;
    QuantFormat format = QuantFormat::iq4_xs;
};

void repack_moe_s8tc_inplace(void* data, int experts, int rows, int cols, QuantFormat format);

void repack_moe_s8tc_batch(std::span<const MoeS8tcJob> jobs);

void repack_mxfp4_even_odd_to_split_half(const uint8_t* raw_u8, const uint8_t* scale_e8m0,
                                         void* dst_blocks, int rows, int cols);

void repack_mxfp4_hf_to_ggml(std::span<const uint8_t> hf_codes, std::span<const uint8_t> hf_scales,
                             std::span<uint8_t> ggml_blocks, int rows, int cols);

void repack_mxfp4_row_to_col_g32(const uint8_t* src_row_major, uint8_t* dst_col_g32, int hidden,
                                 int inter);

void repack_mxfp4_even_odd_to_col_g32(const uint8_t* raw_u8, const uint8_t* raw_sc,
                                      uint8_t* dst_col_g32, int hidden, int inter);

void repack_mxfp4_experts_col_g32_inplace(uint8_t* base, int experts, int hidden, int inter,
                                          int threads = 1);

}  // namespace seppia::weights
