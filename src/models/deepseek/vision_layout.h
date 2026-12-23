#pragma once

#include "models/common/vision/layout.h"
#include "models/deepseek/probe.h"

namespace seppia::models::deepseek {

struct VisionLayerLayout {
    std::size_t ln1_w = 0;
    std::size_t ln2_w = 0;
    std::size_t wqkv = 0;
    std::size_t wo = 0;
    std::size_t w_gate_up = 0;
    std::size_t w_down = 0;
};

struct VisionEpilogueLayout {
    std::size_t post_ln_w = 0;
    std::size_t aligner_fc1 = 0;
    std::size_t aligner_fc2 = 0;
    std::size_t img_start = 0;
    std::size_t img_newline = 0;
    std::size_t img_end = 0;
};

struct VisionLayout : vision_host::TowerLayout {
    vision_host::TowerDims dims{};
    VisionLayerLayout layer_off{};
    VisionEpilogueLayout epi_off{};
};

inline VisionLayout plan_vision_weights(const VisionConfig& cfg, int llm_hidden) {
    if (cfg.num_layers <= 0 || cfg.hidden_size <= 0 || cfg.intermediate_size <= 0 ||
        cfg.num_heads <= 0 || cfg.hidden_size % cfg.num_heads != 0 ||
        cfg.head_dim != cfg.hidden_size / cfg.num_heads || cfg.merge_size != k_vit_merge_size) {
        throw std::invalid_argument("deepseek: unsupported vision geometry");
    }
    VisionLayout out{};
    out.dims = vision_host::tower_dims(cfg.hidden_size, cfg.intermediate_size, cfg.patch_size,
                                       cfg.merge_size, llm_hidden);
    const auto& [d, inter, patch_in, merge_in, llm_d] = out.dims;
    Bump pro_b;
    (void)vision_host::alloc_off(pro_b, vision_host::product(vision_host::product(d, patch_in), 2));
    out.prologue_bytes = pro_b.used_bytes();

    Bump lay_b;
    out.layer_off.ln1_w = vision_host::alloc_off(lay_b, d * sizeof(float));
    out.layer_off.ln2_w = vision_host::alloc_off(lay_b, d * sizeof(float));
    out.layer_off.wqkv = vision_host::alloc_off(lay_b, vision_host::product(vision_host::product(d, d), 6));
    out.layer_off.wo = vision_host::alloc_off(lay_b, vision_host::product(vision_host::product(d, d), 2));
    out.layer_off.w_gate_up = vision_host::alloc_off(lay_b, vision_host::product(vision_host::product(inter, d), 4));
    out.layer_off.w_down = vision_host::alloc_off(lay_b, vision_host::product(vision_host::product(d, inter), 2));
    out.layer_stride_bytes = lay_b.used_bytes();

    Bump ep_b;
    out.epi_off.post_ln_w = vision_host::alloc_off(ep_b, d * sizeof(float));
    out.epi_off.aligner_fc1 = vision_host::alloc_off(ep_b, vision_host::product(vision_host::product(llm_d, merge_in), 2));
    out.epi_off.aligner_fc2 = vision_host::alloc_off(ep_b, vision_host::product(vision_host::product(llm_d, llm_d), 2));
    out.epi_off.img_start = vision_host::alloc_off(ep_b, llm_d * sizeof(uint16_t));
    out.epi_off.img_newline = vision_host::alloc_off(ep_b, llm_d * sizeof(uint16_t));
    out.epi_off.img_end = vision_host::alloc_off(ep_b, llm_d * sizeof(uint16_t));
    out.epilogue_bytes = ep_b.used_bytes();
    out.finalize(cfg.num_layers);

    return out;
}

struct VisionImagePlan {
    vision_host::ImageMemory memory{};
    int grid_h = 0;
    int grid_w = 0;
    int llm_h = 0;
    int llm_w = 0;
    int n_patches = 0;
    int merged_tokens = 0;
    std::size_t rgb = 0;
    std::size_t stage = 0;
    std::size_t blas = 0;
    std::size_t patches = 0;
    std::size_t hpos = 0;
    std::size_t wpos = 0;
    std::size_t x = 0;
    std::size_t xn = 0;
    std::size_t qkv = 0;
    std::size_t attention = 0;
    std::size_t gate_up = 0;
    std::size_t activation = 0;
    std::size_t merged = 0;
    std::size_t fc1 = 0;
    std::size_t fc2 = 0;
};

inline VisionImagePlan plan_vision_image(const VisionConfig& cfg, int llm_hidden,
                                         std::size_t stage_bytes, int height, int width) {
    namespace vh = vision_host;
    const auto rgb = vh::area(height, width, 3);
    const int patch = vh::dimension(cfg.patch_size);
    const int merge = vh::dimension(cfg.merge_size);
    const int d = cfg.hidden_size;
    const int inter = cfg.intermediate_size;
    VisionImagePlan p{};
    p.grid_h = 1 + (height - 1) / patch;
    p.grid_w = 1 + (width - 1) / patch;
    p.llm_h = 1 + (p.grid_h - 1) / merge;
    p.llm_w = 1 + (p.grid_w - 1) / merge;
    p.n_patches = vh::area(p.grid_h, p.grid_w);
    p.merged_tokens = vh::area(p.llm_h, p.llm_w);
    const auto tokens = vh::dimension(vh::sum(vh::area(p.llm_h, p.llm_w + 1), 2));
    p.memory.output_bytes = vh::embedding_bytes(tokens, llm_hidden);

    Bump work = Bump::measure();
    const auto alloc = [&](std::size_t bytes) { return vh::alloc_off(work, bytes); };
    const auto matrix = [&](int rows, int cols) { return alloc(vh::embedding_bytes(rows, cols)); };
    p.rgb = alloc(rgb);
    if (stage_bytes) p.stage = alloc(stage_bytes);
    p.blas = alloc(vh::k_blas_ws_bytes);
    p.patches = matrix(p.n_patches, vh::area(patch, patch, 3));
    p.hpos = alloc(vh::product(p.n_patches, sizeof(int32_t)));
    p.wpos = alloc(vh::product(p.n_patches, sizeof(int32_t)));
    p.x = matrix(p.n_patches, d);
    p.xn = matrix(p.n_patches, d);
    p.qkv = matrix(p.n_patches, vh::area(3, d));
    p.attention = matrix(p.n_patches, d);
    p.gate_up = matrix(p.n_patches, vh::area(2, inter));
    p.activation = matrix(p.n_patches, inter);
    p.merged = matrix(p.merged_tokens, vh::area(merge, merge, d));
    p.fc1 = matrix(p.merged_tokens, llm_hidden);
    p.fc2 = matrix(p.merged_tokens, llm_hidden);
    p.memory.temporary_bytes = work.used_bytes(vh::k_align_bytes);
    return p;
}

}  // namespace seppia::models::deepseek
