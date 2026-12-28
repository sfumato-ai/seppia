#pragma once

#include "cuda/buffer.h"
#include "seppia/gpu_facts.h"
#include "seppia/types.h"
#include "vision/config.h"
#include "vision/encode.h"
#include "vision/kernels.h"
#include "vision/layout.h"
#include "weights/tile_layout.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>

namespace seppia::nn {
struct Ctx;
}

namespace seppia::vision {

struct VitMergerWeights {
    Config config{};
    WeightStorage storage;
    std::array<float, kernels::k_rope_freqs> inv_freq{};
    VitMergerLayout layout{};
    bool is_resident() const noexcept { return storage.is_resident(); }
};

class VitMergerEncoder {
  public:
    VitMergerEncoder(const std::filesystem::path& path, const gpu::Facts& facts,
                     const gpu::Paths& paths, std::optional<weights::QuantFormat> fmt,
                     Stream stream, bool allow_resident = false,
                     Config cfg = Config::standard_27l(),
                     std::optional<Layout> grant = std::nullopt);

    cuda::DeviceBuffer encode(const uint8_t* rgb, int height_px, int width_px,
                              weights::Q8WorkspaceView q8_ws = {});
    ImageMemory measure_image(int height_px, int width_px) const;
    void release_scratch() noexcept;

    weights::QuantFormat format() const noexcept { return weights_.layout.tower.format; }
    const Config& config() const noexcept { return weights_.config; }
    bool is_resident() const noexcept { return weights_.is_resident(); }
    std::size_t host_bytes() const noexcept {
        return weights_.is_resident() ? 0 : weights_.layout.tower.total_bytes;
    }
    [[maybe_unused]] double last_encode_ms() const noexcept { return last_encode_ms_; }

  private:
    std::size_t emit_encode_pass(nn::Ctx& c, const uint8_t* rgb_src, int height_px, int width_px,
                                 uint16_t* out_dev, LayerStreamer* streamer) const;

    Stream stream_ = nullptr;
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    VitMergerWeights weights_;
    LayerStreamer streamer_;
    cuda::DeviceBuffer work_;
    cuda::PinnedHost rgb_stage_;
    double last_encode_ms_ = 0.0;
};

}  // namespace seppia::vision
