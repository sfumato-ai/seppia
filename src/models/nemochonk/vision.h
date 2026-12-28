#pragma once

#include "cuda/buffer.h"
#include "models/common/vision.h"
#include "models/nemochonk/vision_layout.h"
#include "models/nemochonk/arch.h"
#include "seppia/gpu_facts.h"
#include "seppia/types.h"
#include "weights/tile_layout.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>

namespace seppia::nn {
struct Ctx;
}  // namespace seppia::nn

namespace seppia::models::nemochonk {

struct EncodedVisionImage {
    cuda::DeviceBuffer patch_embeddings;
    int merged_h = 0;
    int merged_w = 0;
    int total_tokens = 0;
};

class VisionEncoder {
  public:
    VisionEncoder(const std::filesystem::path& path, const VisionConfig& vcfg, int llm_hidden,
                  const gpu::Facts& facts, const gpu::Paths& paths, Stream stream,
                  bool allow_resident = false,
                  std::optional<vision_host::Layout> grant = std::nullopt);

    vision_host::ImageMemory measure_image(int height_px, int width_px) const;
    EncodedVisionImage encode(const uint8_t* rgb, int height_px, int width_px,
                              weights::Q8WorkspaceView q8_ws = {});

    bool is_resident() const noexcept { return storage_.is_resident(); }
    const VisionConfig& config() const noexcept { return cfg_; }
    std::size_t host_bytes() const noexcept { return storage_.is_resident() ? 0 : layout_.total_bytes; }
    void release_scratch() noexcept { streamer_.drain(); }

  private:
    vision_host::ImageMemory measure_grid(const vision_host::EncodeGrid& grid) const;
    void run_encode_pass(nn::Ctx& c, const vision_host::EncodeGrid& grid, const float* resized_rgb,
                         std::size_t resized_elems, void* out_dev,
                         vision_host::LayerStreamer* streamer) const;
    VisionConfig cfg_{};
    int llm_hidden_ = k_hidden;
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    Stream stream_ = nullptr;
    vision_host::WeightStorage storage_;
    vision_host::LayerStreamer streamer_;
    VisionLayout layout_{};
};

}  // namespace seppia::models::nemochonk
