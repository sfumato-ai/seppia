#pragma once

#include "cuda/buffer.h"
#include "models/common/vision/vit_merger_layout.h"
#include "models/common/vision.h"
#include "seppia/gpu_facts.h"
#include "seppia/types.h"
#include "weights/tile_layout.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <type_traits>

namespace seppia::nn {
struct Ctx;
}

namespace seppia::models::vision {

struct VitMergerConfig {
    int layers = vision_kernels::k_layers;
    int hidden = vision_kernels::k_hidden;
    int heads = vision_kernels::k_heads;
    int head_dim = vision_kernels::k_head_dim;
    int patch_px = vision_kernels::k_patch_px;
    int merge_size = vision_kernels::k_tile_px / vision_kernels::k_patch_px;
    int mlp_dim = vision_kernels::k_mlp_dim;
    int llm_hidden = vision_kernels::k_llm_hidden;
    int pos_grid = vision_kernels::k_pos_grid;
    float rope_theta = vision_kernels::k_rope_theta;

    static constexpr VitMergerConfig standard_27l() noexcept { return {}; }
    constexpr bool operator==(const VitMergerConfig&) const noexcept = default;
};

static_assert(std::is_trivially_copyable_v<VitMergerConfig>);
static_assert(!std::is_polymorphic_v<VitMergerConfig>);

struct VitMergerWeights {
    VitMergerConfig config{};
    vision_host::WeightStorage storage;
    std::array<float, vision_kernels::k_rope_freqs> inv_freq{};
    VitMergerLayout layout{};
    bool is_resident() const noexcept { return storage.is_resident(); }
};

class VitMergerEncoder {
  public:
    VitMergerEncoder(const std::filesystem::path& path, const gpu::Facts& facts,
                     const gpu::Paths& paths, std::optional<weights::QuantFormat> fmt,
                     Stream stream, bool allow_resident = false,
                     VitMergerConfig cfg = VitMergerConfig::standard_27l(),
                     std::optional<vision_host::Layout> grant = std::nullopt);

    cuda::DeviceBuffer encode(const uint8_t* rgb, int height_px, int width_px,
                              weights::Q8WorkspaceView q8_ws = {});
    vision_host::ImageMemory measure_image(int height_px, int width_px) const;
    void release_scratch() noexcept;

    weights::QuantFormat format() const noexcept { return weights_.layout.format; }
    const VitMergerConfig& config() const noexcept { return weights_.config; }
    bool is_resident() const noexcept { return weights_.is_resident(); }
    std::size_t host_bytes() const noexcept {
        return weights_.is_resident() ? 0 : weights_.layout.total_bytes;
    }
    double last_encode_ms() const noexcept { return last_encode_ms_; }

  private:
    std::size_t emit_encode_pass(nn::Ctx& c, const uint8_t* rgb_src, int height_px, int width_px,
                          uint16_t* out_dev, vision_host::LayerStreamer* streamer) const;

    Stream stream_ = nullptr;
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    VitMergerWeights weights_;
    vision_host::LayerStreamer streamer_;
    cuda::DeviceBuffer work_;
    cuda::PinnedHost rgb_stage_;
    double last_encode_ms_ = 0.0;
};

}  // namespace seppia::models::vision
