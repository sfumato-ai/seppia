#pragma once

#include "core/memory.h"
#include "models/common/vision.h"
#include "models/inkling2/kernels/vision/vision.h"
#include "seppia/gpu_facts.h"
#include "seppia/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>

namespace seppia::nn {
struct Ctx;
}

namespace seppia::models::inkling2 {

struct VisionPrologueOffsets {
    std::size_t patch_w = 0;
    std::size_t pos = 0;
    std::size_t cls = 0;
    std::size_t ln_pre_w = 0;
    std::size_t ln_pre_b = 0;
};

struct VisionLayerOffsets {
    std::size_t ln1_w = 0;
    std::size_t ln1_b = 0;
    std::size_t ln2_w = 0;
    std::size_t ln2_b = 0;
    std::size_t ls1 = 0;
    std::size_t ls2 = 0;
    std::size_t bqkv = 0;
    std::size_t bo = 0;
    std::size_t bfc = 0;
    std::size_t bproj = 0;
    std::size_t wqkv = 0;
    std::size_t wqkv_scale = 0;
    std::size_t wo = 0;
    std::size_t wo_scale = 0;
    std::size_t fc = 0;
    std::size_t fc_scale = 0;
    std::size_t proj = 0;
    std::size_t proj_scale = 0;
};

struct VisionEpilogueOffsets {
    std::size_t proj_in = 0;
    std::size_t proj_in_scale = 0;
    std::size_t proj_out = 0;
    std::size_t proj_out_scale = 0;
};

struct VisionWeights {
    gpu::VisionFormat format = gpu::VisionFormat::bf16;
    vision_host::WeightStorage storage;
    std::array<float, kernels::vision::k_rope_freqs> inv_freq{};
    VisionPrologueOffsets prologue{};
    VisionLayerOffsets layer{};
    VisionEpilogueOffsets epilogue{};
    std::size_t prologue_off = 0;
    std::size_t prologue_bytes = 0;
    std::size_t layers_off = 0;
    std::size_t layer_stride_bytes = 0;
    std::size_t epilogue_off = 0;
    std::size_t epilogue_bytes = 0;
    std::size_t host_bytes = 0;
};

bool has_vision_weights(const std::filesystem::path& path);

class VisionEncoder {
  public:
    VisionEncoder(const std::filesystem::path& path, const gpu::Facts& facts,
                  const gpu::Paths& paths, gpu::VisionFormat fmt, Stream stream);

    cuda::DeviceBuffer encode(const uint8_t* rgb, int height_px, int width_px);

    std::size_t measure_encode_scratch_bytes(int height_px, int width_px) const;

    static constexpr int padded_tokens(int tokens) noexcept {
        return (tokens + 15) / 16 * 16;
    }

  private:
    void emit_encode_pass(nn::Ctx& c, const uint8_t* rgb_src, int height_px, int width_px,
                          uint16_t* out_dev, vision_host::LayerStreamer* streamer) const;

    Stream stream_ = nullptr;
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    VisionWeights weights_;
    vision_host::LayerStreamer streamer_;
};

}
