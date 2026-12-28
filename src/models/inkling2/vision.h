#pragma once

#include "cuda/buffer.h"
#include "models/common/vision.h"
#include "models/inkling2/vision_layout.h"
#include "seppia/gpu_facts.h"
#include "seppia/types.h"
#include "weights/tile_layout.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>

namespace seppia::nn {
struct Ctx;
}

namespace seppia::models::inkling2 {

struct VisionWeights {
    VisionArch arch = VisionArch::production();
    vision_host::WeightStorage storage;
    std::array<float, kernels::vision::k_rope_freqs> inv_freq{};
    VisionLayout layout{};
};

class VisionEncoder {
  public:
    VisionEncoder(const std::filesystem::path& path, const gpu::Facts& facts,
                  const gpu::Paths& paths, std::optional<weights::QuantFormat> fmt, Stream stream,
                  bool allow_resident = false,
                  std::optional<vision_host::Layout> grant = std::nullopt,
                  int llm_hidden = k_hidden);

    cuda::DeviceBuffer encode(const uint8_t* rgb, int height_px, int width_px,
                              weights::Q8WorkspaceView q8_ws = {});

    vision_host::ImageMemory measure_image(int height_px, int width_px) const;

  private:
    std::size_t emit_encode_pass(nn::Ctx& c, const uint8_t* rgb_src, int height_px, int width_px,
                          uint16_t* out_dev, vision_host::LayerStreamer* streamer) const;

    Stream stream_ = nullptr;
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    VisionWeights weights_;
    vision_host::LayerStreamer streamer_;
};

}
