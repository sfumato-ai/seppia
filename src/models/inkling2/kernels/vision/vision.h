#pragma once

#include "models/inkling2/arch.h"
#include "seppia/gpu_facts.h"
#include "seppia/types.h"
#include "vision/kernels.h"

#include <cstddef>
#include <cstdint>

namespace seppia::models::inkling2::kernels {

using seppia::vision::kernels::AttentionScratch;
using seppia::vision::kernels::AttentionWeights;
using seppia::vision::kernels::BlasScratch;
using seppia::vision::kernels::gemm_bf16;
using seppia::vision::kernels::MergeScratch;
using seppia::vision::kernels::MergeWeights;
using seppia::vision::kernels::MlpScratch;
using seppia::vision::kernels::MlpWeights;

inline constexpr int k_vis_layers = 23;
inline constexpr int k_vis_hidden = 1024;
inline constexpr int k_vis_heads = 16;
inline constexpr int k_vis_head_dim = 64;
inline constexpr int k_vis_patch_px = 20;
inline constexpr int k_vis_patch_dim = 1200;
inline constexpr int k_vis_pos_grid = 32;
inline constexpr int k_vis_mlp_dim = 4096;
inline constexpr int k_vis_merged = 4096;
inline constexpr int k_vis_rope_freqs = 16;
inline constexpr int k_vis_token_chunk = 2048;
inline constexpr int k_vis_merge_n_chunk = 1024;
inline constexpr int k_vis_weight_group = 128;
inline constexpr float k_vis_ln_eps = 1e-5f;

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

}  // namespace seppia::models::inkling2::kernels
