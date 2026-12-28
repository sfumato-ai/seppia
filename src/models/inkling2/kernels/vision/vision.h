#pragma once

#include "models/inkling2/arch.h"
#include "seppia/gpu_facts.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::vision {

inline constexpr int k_layers = 23;
inline constexpr int k_hidden = 1024;
inline constexpr int k_heads = 16;
inline constexpr int k_head_dim = 64;
inline constexpr int k_patch_px = 20;
inline constexpr int k_tile_px = 40;
inline constexpr int k_patch_dim = 1200;
inline constexpr int k_pos_grid = 32;
inline constexpr int k_mlp_dim = 4096;
inline constexpr int k_merged = 4096;
inline constexpr int k_rope_freqs = 16;
inline constexpr int k_token_chunk = 2048;
inline constexpr int k_merge_n_chunk = 1024;
inline constexpr int k_weight_group = 128;
inline constexpr float k_ln_eps = 1e-5f;

struct BlasScratch {
    void* workspace = nullptr;
    std::size_t workspace_bytes = 0;
    gpu::PrefillGemmPath gemm_path = gpu::PrefillGemmPath::heuristic;
    int sms = 0;
};

struct AttentionWeights {
    const float* ln_w = nullptr;
    const float* ln_b = nullptr;
    const void* wqkv = nullptr;
    const float* wqkv_scale = nullptr;
    const float* bqkv = nullptr;
    const void* wo = nullptr;
    const float* wo_scale = nullptr;
    const float* bo = nullptr;
    const float* ls_gamma = nullptr;
    const float* inv_freq = nullptr;
};

struct AttentionScratch {
    uint16_t* xb_bf16 = nullptr;
    uint16_t* w_bf16 = nullptr;
    float* gemm_f32 = nullptr;
    uint16_t* q_bf16 = nullptr;
    uint16_t* k_bf16 = nullptr;
    uint16_t* v_bf16 = nullptr;
};

struct MlpWeights {
    const float* ln_w = nullptr;
    const float* ln_b = nullptr;
    const void* fc = nullptr;
    const float* fc_scale = nullptr;
    const float* bfc = nullptr;
    const void* proj = nullptr;
    const float* proj_scale = nullptr;
    const float* bproj = nullptr;
    const float* ls_gamma = nullptr;
};

struct MlpScratch {
    uint16_t* xb_bf16 = nullptr;
    uint16_t* w_bf16 = nullptr;
    float* gemm_f32 = nullptr;
    uint16_t* act_bf16 = nullptr;
};

struct MergeWeights {
    const void* proj_in = nullptr;
    const float* proj_in_scale = nullptr;
    const void* proj_out = nullptr;
    const float* proj_out_scale = nullptr;
};

struct MergeScratch {
    uint16_t* in_bf16 = nullptr;
    uint16_t* w_bf16 = nullptr;
    float* gemm_f32 = nullptr;
    uint16_t* mid_bf16 = nullptr;
};

static_assert(std::is_trivially_copyable_v<BlasScratch>);
static_assert(std::is_trivially_copyable_v<AttentionWeights>);
static_assert(std::is_trivially_copyable_v<AttentionScratch>);
static_assert(std::is_trivially_copyable_v<MlpWeights>);
static_assert(std::is_trivially_copyable_v<MlpScratch>);
static_assert(std::is_trivially_copyable_v<MergeWeights>);
static_assert(std::is_trivially_copyable_v<MergeScratch>);

void patchify(const uint8_t* rgb, int height, int width, int rows, int cols, uint16_t* out_bf16,
              int out_rows, Stream stream);

void embed_assemble(
    const float* patches_f32, const float* pos_table_f32, const float* cls_f32, int rows, int cols,
    float* h_f32, int out_rows, Stream stream,
    const models::inkling2::VisionArch& arch = models::inkling2::VisionArch::production());

void layernorm(
    const float* x_f32, const float* w_f32, const float* b_f32, int rows, void* out, bool out_fp32,
    Stream stream,
    const models::inkling2::VisionArch& arch = models::inkling2::VisionArch::production());

void dequant_weights(const void* w_q, const float* scales, int rows, int cols,
                     weights::QuantFormat fmt, uint16_t* out_bf16, Stream stream);

void qkv_post(
    const float* qkv_f32, const float* bias_f32, const float* inv_freq_f32, int rows, int cols,
    int token_base, int token_count, int seq_padded, uint16_t* q_bf16, uint16_t* k_bf16,
    uint16_t* v_bf16, Stream stream,
    const models::inkling2::VisionArch& arch = models::inkling2::VisionArch::production());

void flash_attention(
    const uint16_t* q_bf16, const uint16_t* k_bf16, const uint16_t* v_bf16, int seq_valid,
    int seq_padded, uint16_t* out_bf16, Stream stream,
    const models::inkling2::VisionArch& arch = models::inkling2::VisionArch::production());

void bias_act(const float* x_f32, const float* bias_f32, int rows, int cols, bool gelu,
              uint16_t* out_bf16, Stream stream);

void bias_scale_residual(
    const float* y_f32, const float* bias_f32, const float* gamma_f32, int rows, float* h_f32,
    Stream stream,
    const models::inkling2::VisionArch& arch = models::inkling2::VisionArch::production());

void merge_rows(
    const float* h_f32, int tiles, int tile_base, int count, uint16_t* out_bf16, Stream stream,
    const models::inkling2::VisionArch& arch = models::inkling2::VisionArch::production());

void gemm_bf16(const uint16_t* x_bf16, int ldx, const uint16_t* w_bf16, int ldw, void* y, int ldy,
               bool y_f32, int m, int n, int k, const BlasScratch& blas, Stream stream);

void attention_block(
    float* h_f32, int rows, int cols, int seq_padded, weights::QuantFormat fmt,
    const AttentionWeights& weights, const AttentionScratch& scratch, const BlasScratch& blas,
    Stream stream,
    const models::inkling2::VisionArch& arch = models::inkling2::VisionArch::production());

void mlp_block(
    float* h_f32, int seq_padded, weights::QuantFormat fmt, const MlpWeights& weights,
    const MlpScratch& scratch, const BlasScratch& blas, Stream stream,
    const models::inkling2::VisionArch& arch = models::inkling2::VisionArch::production());

void merge_project(
    const float* h_f32, int tiles, int tiles_padded, weights::QuantFormat fmt,
    const MergeWeights& weights, const MergeScratch& scratch, uint16_t* out_bf16,
    const BlasScratch& blas, Stream stream,
    const models::inkling2::VisionArch& arch = models::inkling2::VisionArch::production());

}  // namespace seppia::kernels::vision
