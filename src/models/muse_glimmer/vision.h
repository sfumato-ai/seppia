#pragma once

#include "core/memory.h"
#include "models/common/vision.h"
#include "models/muse_glimmer/arch.h"
#include "nn/ctx.h"
#include "seppia/engine.h"
#include "seppia/gpu_facts.h"
#include "seppia/types.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <vector>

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

constexpr image::GridSpec vision_grid_spec(const VisionConfig& cfg = {}) noexcept {
    image::GridSpec gs{};
    gs.tile_px = cfg.patch_size * cfg.merge_size;
    gs.row_extra_tokens = 0;
    gs.image_extra_tokens = 0;
    gs.min_pixels = gs.tile_px * gs.tile_px;
    gs.max_tokens = cfg.max_tokens;
    gs.max_side_px = 0;
    gs.resize_policy = image::ResizePolicy::smart_resize_deferred;
    gs.alpha_bg = image::AlphaBg::white;
    return gs;
}

bool has_vision_weights(const std::filesystem::path& path);
std::optional<std::filesystem::path> find_vision_weights(const std::filesystem::path& model_path);

struct EncodedVisionImage {
    cuda::DeviceBuffer embeddings;
    int merged_h = 0;
    int merged_w = 0;
    int total_tokens = 0;
};

struct VisionLinearSlot {
    std::size_t data_off = 0;
    std::size_t scales_off = 0;
    std::size_t bias_off = 0;
    int rows = 0;
    int cols = 0;
    weights::DenseFormat format = weights::DenseFormat::bf16;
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
        if (format == weights::DenseFormat::nvfp4) {
            d.nvfp4_act_mode = weights::Nvfp4ActMode::a16_only;
        }
        return d;
    }

    const __nv_bfloat16* bias(const std::byte* base) const noexcept {
        return has_bias ? reinterpret_cast<const __nv_bfloat16*>(base + bias_off) : nullptr;
    }
};

class VisionEncoder {
  public:
    VisionEncoder(const std::filesystem::path& path, const VisionConfig& cfg, int llm_hidden,
                  const gpu::Facts& facts, const gpu::Paths& paths, Stream stream,
                  bool allow_resident);
    ~VisionEncoder() noexcept = default;

    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    const VisionConfig& config() const noexcept { return cfg_; }
    bool is_resident() const noexcept { return storage_.is_resident(); }
    std::size_t scratch_capacity_bytes() const noexcept { return scratch_buf_.bytes(); }

    EncodedVisionImage encode(const uint8_t* rgb, int height_px, int width_px);

    void release_scratch() noexcept {
        scratch_buf_.reset();
        stage_buf_.reset();
    }

  private:
    struct LayerDesc {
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

    void run_forward(nn::Ctx& c, std::span<const float> rgb_norm_host, int grid_h, int grid_w,
                     __nv_bfloat16* out_dev, const vision_host::StageBuffer& stage);

    VisionConfig cfg_{};
    int llm_hidden_ = k_default_hidden;
    bool interleaved_rope_ = false;
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    Stream stream_ = nullptr;

    vision_host::WeightStorage storage_;
    vision_host::LayerStreamer streamer_;

    std::size_t prologue_off_ = 0;
    std::size_t prologue_bytes_ = 0;
    VisionLinearSlot patch_w_{};
    std::size_t pos_table_off_ = 0;
    std::size_t ln_pre_w_off_ = 0;
    std::size_t ln_pre_b_off_ = 0;

    std::size_t layers_off_ = 0;
    std::vector<LayerDesc> layers_;
    std::size_t max_layer_bytes_ = 0;

    std::size_t epilogue_off_ = 0;
    std::size_t epilogue_bytes_ = 0;
    std::size_t ln_post_w_off_ = 0;
    std::size_t ln_post_b_off_ = 0;
    VisionLinearSlot adapter_fc1_{};
    VisionLinearSlot adapter_fc2_{};
    VisionLinearSlot vision_proj_{};

    cuda::DeviceBuffer scratch_buf_;
    cuda::DeviceBuffer stage_buf_;
};

}  // namespace seppia::models::muse_glimmer
