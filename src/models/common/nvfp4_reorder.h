#pragma once

#include "core/host/convert.h"
#include "seppia/weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace seppia::model {

inline constexpr int k_nvfp4_ggml_block_elems = 64;
inline constexpr int k_nvfp4_subblock_elems = 16;

struct BlockNvfp4Ggml {
    uint8_t d[4];
    uint8_t qs[32];
};
static_assert(sizeof(BlockNvfp4Ggml) == 36);

inline constexpr std::array<float, 16> k_e2m1_values = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline constexpr std::array<int8_t, 16> k_mxfp4_values = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

inline constexpr std::array<int8_t, 16> k_iq4nl_values = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1,    13,   25,  38,  53,  69,  89,  113,
};

using seppia::f16_to_f32;
float ue4m3_to_f32(uint8_t bits) noexcept;
float e4m3fn_to_f32(uint8_t bits) noexcept;
float e8m0_to_f32_half(uint8_t bits) noexcept;

void reorder_nvfp4_row(const void* ggml_blocks, int cols, uint8_t* out_codes, uint8_t* out_scales);
void reorder_nvfp4_matrix(const void* ggml_data, int rows, int cols, uint8_t* out_codes, uint8_t* out_scales);
void reorder_nvfp4_gate_up_experts(const void* ggml_data, int experts, int inter, int hidden,
                                   uint8_t* out_codes, uint8_t* out_scales);
void reorder_nvfp4_down_experts(const void* ggml_data, int experts, int hidden, int inter,
                                uint8_t* out_codes, uint8_t* out_scales);
void resolve_nvfp4_factors(std::span<const float> gguf_scale, int experts, std::span<float> out_factors);

void dequant_row_f32(weights::Storage type, const void* src, int cols, float* out, float global_scale = 1.0f);
void dequant_nvfp4_native_row_f32(const uint8_t* codes, const uint8_t* scales, int cols, float* out,
                                  float global_scale = 1.0f);

}  // namespace seppia::model
