#pragma once

#include "seppia/gpu_facts.h"
#include "seppia/types.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::dense {

bool supports_small_gemm_hc_mix(const weights::Dense& down_w, const weights::Dense& up_w, int m,
                                int silu_rows, int tail_rows, int groups, int group_dim) noexcept;

std::size_t small_gemm_hc_mix_scratch_bytes(int m, int hc_dim, int down_rows,
                                            int silu_rows) noexcept;

void small_gemm_hc_mix(const void* xn_bf16, int m, int hc_dim, const weights::Dense& down_w,
                       const weights::Dense& up_w, int silu_rows, int tail_rows, int groups,
                       int group_dim, float pre_scale, float tail_scale, float* tail_out,
                       void* out_bf16, void* tap_out, std::size_t tap_row_elems,
                       std::size_t tap_col_offset, void* ws, std::size_t ws_bytes,
                       const gpu::Facts& facts, const gpu::Paths& paths, Stream stream,
                       int q8_out_slot = -1);

bool supports_bf16_row1_dot(const weights::Dense& w) noexcept;

void bf16_row1_dot(const void* x_bf16, int m, const weights::Dense& w, void* out_bf16,
                   Stream stream);

}  // namespace seppia::kernels::dense
