#pragma once

#include "models/common/vision/layout.h"
#include "models/nemochonk/arch.h"

namespace seppia::models::nemochonk {

struct VisionLayerOffsets {
    std::size_t ln1_w = 0;
    std::size_t ln2_w = 0;
    std::size_t wq = 0;
    std::size_t wk = 0;
    std::size_t wv = 0;
    std::size_t wo = 0;
    std::size_t w_gate = 0;
    std::size_t w_up = 0;
    std::size_t w_down = 0;
};

struct VisionEpilogueOffsets {
    std::size_t pre_mm_norm_w = 0;
    std::size_t patch_merge_w = 0;
    std::size_t adapter_in_w = 0;
    std::size_t adapter_out_w = 0;
};

struct VisionLayout : vision_host::TowerLayout {
    vision_host::TowerDims dims{};
    std::size_t ln_pre_off = 0;
    VisionLayerOffsets layer_off{};
    VisionEpilogueOffsets epi_off{};
};

inline VisionLayout plan_vision_weights(const VisionConfig& cfg, int llm_hidden) {
    validate_vision_config(cfg);
    const int tile = vision_host::area(cfg.patch_size, cfg.spatial_merge);
    const auto side = static_cast<std::size_t>(cfg.max_image_size / tile);
    if (side > 0) (void)vision_host::dimension(vision_host::product(side, side + 1));

    VisionLayout out{};
    out.dims = vision_host::tower_dims(cfg.hidden, cfg.ffn_hidden, cfg.patch_size,
                                       cfg.spatial_merge, llm_hidden);
    const auto& [d, inter, patch_in, merge_in, llm_d] = out.dims;
    Bump pro_b;
    (void)vision_host::alloc_off(pro_b, vision_host::product(vision_host::product(d, patch_in), 2));
    out.ln_pre_off = vision_host::alloc_off(pro_b, d * sizeof(float));
    out.prologue_bytes = pro_b.used_bytes();

    Bump lay_b;
    out.layer_off.ln1_w = vision_host::alloc_off(lay_b, d * sizeof(float));
    out.layer_off.ln2_w = vision_host::alloc_off(lay_b, d * sizeof(float));
    out.layer_off.wq = vision_host::alloc_off(lay_b, vision_host::product(vision_host::product(d, d), 2));
    out.layer_off.wk = vision_host::alloc_off(lay_b, vision_host::product(vision_host::product(d, d), 2));
    out.layer_off.wv = vision_host::alloc_off(lay_b, vision_host::product(vision_host::product(d, d), 2));
    out.layer_off.wo = vision_host::alloc_off(lay_b, vision_host::product(vision_host::product(d, d), 2));
    out.layer_off.w_gate = vision_host::alloc_off(lay_b, vision_host::product(vision_host::product(inter, d), 2));
    out.layer_off.w_up = vision_host::alloc_off(lay_b, vision_host::product(vision_host::product(inter, d), 2));
    out.layer_off.w_down = vision_host::alloc_off(lay_b, vision_host::product(vision_host::product(d, inter), 2));
    out.layer_stride_bytes = lay_b.used_bytes();

    Bump ep_b;
    out.epi_off.pre_mm_norm_w = vision_host::alloc_off(ep_b, d * sizeof(float));
    out.epi_off.patch_merge_w = vision_host::alloc_off(ep_b, vision_host::product(vision_host::product(d, merge_in), 2));
    out.epi_off.adapter_in_w = vision_host::alloc_off(ep_b, vision_host::product(vision_host::product(llm_d, d), 2));
    out.epi_off.adapter_out_w = vision_host::alloc_off(ep_b, vision_host::product(vision_host::product(llm_d, llm_d), 2));
    out.epilogue_bytes = ep_b.used_bytes();
    out.finalize(cfg.num_layers);

    return out;
}

}  // namespace seppia::models::nemochonk
