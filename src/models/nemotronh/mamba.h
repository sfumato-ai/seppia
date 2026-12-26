#pragma once

#include <type_traits>

struct __nv_bfloat16;

namespace seppia::nn {
struct Ctx;
}

namespace seppia::models::nemotronh {

inline constexpr int k_mamba_heads = 64;
inline constexpr int k_mamba_head_dim = 64;
inline constexpr int k_mamba_groups = 8;
inline constexpr int k_mamba_state_dim = 128;
inline constexpr int k_mamba_output_cols = k_mamba_heads * k_mamba_head_dim;
inline constexpr int k_mamba_conv_cols = k_mamba_output_cols + 2 * k_mamba_groups * k_mamba_state_dim;
inline constexpr int k_mamba_projection_cols =
    (k_mamba_output_cols + k_mamba_conv_cols + k_mamba_heads + 127) & ~127;
inline constexpr int k_mamba_history_elems = 3 * k_mamba_conv_cols;
inline constexpr int k_mamba_temporal_elems = k_mamba_output_cols * k_mamba_state_dim;

struct MambaWeights {
    const __nv_bfloat16* conv = nullptr;
    const __nv_bfloat16* bias = nullptr;
    const __nv_bfloat16* a_log = nullptr;
    const __nv_bfloat16* d = nullptr;
    const __nv_bfloat16* dt_bias = nullptr;
    const __nv_bfloat16* norm = nullptr;
};

struct MambaState {
    __nv_bfloat16* history = nullptr;
    float* temporal = nullptr;
};

static_assert(std::is_trivially_copyable_v<MambaWeights>);
static_assert(std::is_trivially_copyable_v<MambaState>);

void mamba(nn::Ctx& c, const MambaWeights& w, MambaState state,
           const __nv_bfloat16* projected, __nv_bfloat16* out, int rows);

}  // namespace seppia::models::nemotronh
