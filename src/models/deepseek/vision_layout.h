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

}  // namespace seppia::models::deepseek
