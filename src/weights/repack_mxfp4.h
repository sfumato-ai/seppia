#pragma once

#include <cstdint>
#include <span>

namespace seppia::weights {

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
