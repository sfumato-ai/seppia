#pragma once

#include "models/common/registry.h"
#include "models/muse_glimmer/arch.h"
#include "seppia/weights.h"
#include "vision/layout.h"

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::weights::checkpoint {
class Bundle;
}

namespace seppia::weights::gguf {
class File;
}

namespace seppia::models::muse_glimmer {

struct VisionConfig {
    int num_layers = k_vision_layers;
    int hidden = k_vision_hidden;
    int heads = k_vision_heads;
    int head_dim = k_vision_head_dim;
    int inter_size = k_vision_inter_size;
    int patch_size = k_vision_patch_size;
    int merge_size = k_vision_merge_size;
    int pos_emb_size = k_vision_pos_emb_size;
    int window_patches = k_vision_pos_emb_size;
    int max_tokens = k_vision_max_tokens;
    int adapter_dim = 4096;
    float rope_theta = k_vision_rope_theta;
    float norm_eps = k_vision_norm_eps;
};

struct VisionLinearSlot {
    std::size_t data_off = 0;
    std::size_t scales_off = 0;
    std::size_t bias_off = 0;
    int rows = 0;
    int cols = 0;
    weights::QuantFormat format = weights::QuantFormat::bf16;
    float global_scale = 1.0f;
    bool has_scales = false;
    bool has_bias = false;

    weights::Dense bind(const std::byte* base) const noexcept {
        weights::Dense d{};
        d.data = base + data_off;
        d.scales = has_scales ? (base + scales_off) : nullptr;
        d.rows = rows;
        d.cols = cols;
        d.format = format;
        d.global_scale = global_scale;
        if (format == weights::QuantFormat::nvfp4) {
            d.act.decode = weights::ActMode::a16;
            d.act.prefill = weights::ActMode::a16;
        }
        return d;
    }
};

struct VisionLayerOffsets {
    std::size_t ln1_w = 0;
    std::size_t ln1_b = 0;
    std::size_t ln2_w = 0;
    std::size_t ln2_b = 0;
    VisionLinearSlot wq{};
    VisionLinearSlot wk{};
    VisionLinearSlot wv{};
    VisionLinearSlot wqkv{};
    bool has_fused_qkv = false;
    VisionLinearSlot wo{};
    VisionLinearSlot fc1{};
    VisionLinearSlot fc2{};
    std::size_t layer_off = 0;
    std::size_t layer_bytes = 0;
};

struct VisionLayout {
    vision::TowerLayout tower{};
    VisionLinearSlot patch_w{};
    std::size_t pos_table_off = 0;
    std::size_t ln_pre_w_off = 0;
    std::size_t ln_pre_b_off = 0;

    std::vector<VisionLayerOffsets> layers;

    std::size_t ln_post_w_off = 0;
    std::size_t ln_post_b_off = 0;
    VisionLinearSlot adapter_fc1{};
    VisionLinearSlot adapter_fc2{};
    VisionLinearSlot vision_proj{};

    constexpr vision::Layout footprint() const noexcept {
        return {tower.total_bytes, tower.stage().total_bytes, std::nullopt};
    }
};

struct ResolvedLinear {
    std::string weight_name;
    std::string scale_name;
    std::string scale2_name;
    std::string bias_name;
    weights::QuantFormat format = weights::QuantFormat::bf16;
    bool invert_global = false;
    bool is_mxfp8 = false;
    bool is_raw_quant = false;
    bool is_q8_0_split = false;
    bool has_bias = false;
    std::size_t data_bytes = 0;
    std::size_t scales_bytes = 0;
    std::size_t bias_bytes = 0;
    int rows = 0;
    int cols = 0;
};

struct VisionLayerPlan {
    ResolvedLinear wq;
    ResolvedLinear wk;
    ResolvedLinear wv;
    ResolvedLinear wo;
    ResolvedLinear fc1;
    ResolvedLinear fc2;
};

struct VisionWeightPlan {
    VisionLayout layout{};
    std::vector<VisionLayerPlan> plans;
    ResolvedLinear ep_fc1, ep_fc2, ep_proj;
};

VisionWeightPlan plan_vision_weights(const weights::checkpoint::Bundle& bundle,
                                     const VisionConfig& cfg, int llm_hidden);

const Family& family() noexcept;

ArchParams parse_arch_json(const JsonProbeView& view);

ArchParams parse_arch_gguf(const weights::gguf::File& file, std::string_view prefix);

ArchParams load_arch_params(const std::filesystem::path& model_path);

VisionConfig parse_vision_config(const weights::checkpoint::Bundle& bundle,
                                 const std::filesystem::path& model_path = {});

VisionConfig parse_vision_config(const std::filesystem::path& vision_path,
                                 const std::filesystem::path& model_path = {});

}  // namespace seppia::models::muse_glimmer
