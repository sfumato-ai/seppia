#pragma once

#include "weights/io/gguf.h"
#include "models/common/registry.h"
#include "models/nemochonk/arch.h"
#include "vision/layout.h"

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace seppia::models::nemochonk {

ArchConfig parse_arch_json(const JsonProbeView& view);

ArchConfig parse_arch_gguf(const weights::gguf::File& file, std::string_view pfx);

void parse_vision_gguf_metadata(const weights::gguf::File& file, VisionConfig& vision) noexcept;

bool has_vision_weights(const std::filesystem::path& path);

std::optional<std::filesystem::path> find_mmproj_gguf(const std::filesystem::path& model_path,
                                                      const ModelConfig* model_cfg = nullptr);

ArchConfig load_arch_config(const std::filesystem::path& model_path);

bool is_nemochonk_mtp_checkpoint(const std::filesystem::path& path);
std::optional<std::string> mtp_projection_stem(const weights::checkpoint::Bundle& bundle, int trunk_blocks);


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

struct VisionLayout {
    vision::TowerLayout tower{};
    vision::TowerDims dims{};
    std::size_t ln_pre_off = 0;
    VisionLayerOffsets layer_off{};
    VisionEpilogueOffsets epi_off{};
};

inline VisionLayout plan_vision_weights(const VisionConfig& cfg, int llm_hidden) {
    validate_vision_config(cfg);
    const int tile = vision::area(cfg.patch_size, cfg.spatial_merge);
    const auto side = static_cast<std::size_t>(cfg.max_image_size / tile);
    if (side > 0) (void)vision::dimension(vision::product(side, side + 1));

    VisionLayout out{};
    out.dims = vision::tower_dims(cfg.hidden, cfg.ffn_hidden, cfg.patch_size,
                                  cfg.spatial_merge, llm_hidden);
    const auto& [d, inter, patch_in, merge_in, llm_d] = out.dims;
    Bump pro_b;
    (void)vision::alloc_off(pro_b, vision::product(vision::product(d, patch_in), 2));
    out.ln_pre_off = vision::alloc_off(pro_b, d * sizeof(float));
    out.tower.prologue_bytes = pro_b.used_bytes();

    Bump lay_b;
    out.layer_off.ln1_w = vision::alloc_off(lay_b, d * sizeof(float));
    out.layer_off.ln2_w = vision::alloc_off(lay_b, d * sizeof(float));
    out.layer_off.wq = vision::alloc_off(lay_b, vision::product(vision::product(d, d), 2));
    out.layer_off.wk = vision::alloc_off(lay_b, vision::product(vision::product(d, d), 2));
    out.layer_off.wv = vision::alloc_off(lay_b, vision::product(vision::product(d, d), 2));
    out.layer_off.wo = vision::alloc_off(lay_b, vision::product(vision::product(d, d), 2));
    out.layer_off.w_gate = vision::alloc_off(lay_b, vision::product(vision::product(inter, d), 2));
    out.layer_off.w_up = vision::alloc_off(lay_b, vision::product(vision::product(inter, d), 2));
    out.layer_off.w_down = vision::alloc_off(lay_b, vision::product(vision::product(d, inter), 2));
    out.tower.layer_stride_bytes = lay_b.used_bytes();

    Bump ep_b;
    out.epi_off.pre_mm_norm_w = vision::alloc_off(ep_b, d * sizeof(float));
    out.epi_off.patch_merge_w = vision::alloc_off(ep_b, vision::product(vision::product(d, merge_in), 2));
    out.epi_off.adapter_in_w = vision::alloc_off(ep_b, vision::product(vision::product(llm_d, d), 2));
    out.epi_off.adapter_out_w = vision::alloc_off(ep_b, vision::product(vision::product(llm_d, llm_d), 2));
    out.tower.epilogue_bytes = ep_b.used_bytes();
    out.tower.finalize(cfg.num_layers);

    return out;
}

const Family& family() noexcept;

}  // namespace seppia::models::nemochonk
