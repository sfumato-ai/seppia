#pragma once

#include "cuda/buffer.h"
#include "models/common/vision.h"
#include "models/muse_glimmer/vision_layout.h"
#include "nn/ctx.h"
#include "seppia/engine.h"
#include "seppia/gpu_facts.h"
#include "seppia/types.h"
#include "seppia/weights.h"
#include "weights/tile_layout.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <vector>

namespace seppia::models::muse_glimmer {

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

struct EncodedVisionImage {
    cuda::DeviceBuffer embeddings;
    int merged_h = 0;
    int merged_w = 0;
    int total_tokens = 0;
};

class VisionEncoder {
  public:
    VisionEncoder(const std::filesystem::path& path, const VisionConfig& cfg, int llm_hidden,
                  const gpu::Facts& facts, const gpu::Paths& paths, Stream stream,
                  bool allow_resident,
                  std::optional<vision_host::Layout> grant = std::nullopt);
    ~VisionEncoder() noexcept = default;

    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    const VisionConfig& config() const noexcept { return cfg_; }
    bool is_resident() const noexcept { return storage_.is_resident(); }
    std::size_t scratch_capacity_bytes() const noexcept { return scratch_buf_.bytes(); }

    vision_host::ImageMemory measure_image(int height_px, int width_px);
    EncodedVisionImage encode(const uint8_t* rgb, int height_px, int width_px,
                              weights::Q8WorkspaceView q8_ws = {});

    void release_scratch() noexcept {
        scratch_buf_.reset();
        stage_buf_.reset();
    }

  private:
    vision_host::ImageMemory measure_grid(const vision_host::EncodeGrid& grid);
    void run_forward(nn::Ctx& c, std::span<const float> rgb_norm_host,
                     const vision_host::EncodeGrid& grid, Bf16* out_dev,
                     const vision_host::StageBuffer& stage);

    VisionConfig cfg_{};
    int llm_hidden_ = k_default_hidden;
    bool interleaved_rope_ = false;
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    Stream stream_ = nullptr;

    vision_host::WeightStorage storage_;
    vision_host::LayerStreamer streamer_;

    VisionLayout layout_{};
    cuda::DeviceBuffer scratch_buf_;
    cuda::DeviceBuffer stage_buf_;
};

}  // namespace seppia::models::muse_glimmer
