#pragma once

#include "cuda/buffer.h"
#include "vision/encode.h"
#include "models/nemochonk/probe.h"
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

class VisionEncoder {
  public:
    VisionEncoder(const std::filesystem::path& path, const VisionConfig& vcfg, int llm_hidden,
                  const gpu::Facts& facts, const gpu::Paths& paths, Stream stream,
                  bool allow_resident = false,
                  std::optional<vision::Layout> grant = std::nullopt);

    vision::ImageMemory measure_image(int height_px, int width_px) const;
    vision::EncodedImage encode(const uint8_t* rgb, int height_px, int width_px,
                                weights::Q8WorkspaceView q8_ws = {});

    bool is_resident() const noexcept { return storage_.is_resident(); }
    const VisionConfig& config() const noexcept { return cfg_; }
    std::size_t host_bytes() const noexcept {
        return storage_.is_resident() ? 0 : layout_.tower.total_bytes;
    }
    void release_scratch() noexcept { streamer_.drain(); }

  private:
    vision::ImageMemory measure_grid(const vision::EncodeGrid& grid) const;
    void run_encode_pass(nn::Ctx& c, const vision::EncodeGrid& grid, const float* resized_rgb,
                         std::size_t resized_elems, void* out_dev,
                         vision::LayerStreamer* streamer) const;
    VisionConfig cfg_{};
    int llm_hidden_ = k_hidden;
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    Stream stream_ = nullptr;
    vision::WeightStorage storage_;
    vision::LayerStreamer streamer_;
    VisionLayout layout_{};
};

}  // namespace seppia::models::nemochonk
