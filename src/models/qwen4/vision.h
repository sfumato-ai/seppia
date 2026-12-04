#pragma once

#include "core/cuda/memory.h"
#include "core/cuda/stream.h"
#include "models/qwen4/kernels/vision/vision.h"
#include "seppia/gpu_facts.h"
#include "seppia/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <vector>

namespace seppia::models::qwen4 {

struct VisionPrologueOffsets {
    std::size_t patch_w = 0;
    std::size_t patch_b = 0;
    std::size_t pos = 0;
};

struct VisionLayerOffsets {
    std::size_t ln1_w = 0;
    std::size_t ln1_b = 0;
    std::size_t ln2_w = 0;
    std::size_t ln2_b = 0;
    std::size_t bqkv = 0;
    std::size_t bo = 0;
    std::size_t bfc = 0;
    std::size_t bproj = 0;
    std::size_t wqkv = 0;
    std::size_t wqkv_scale = 0;
    std::size_t wqkv_row_scale = 0;
    std::size_t wqkv_inv_row_scale = 0;
    std::size_t wo = 0;
    std::size_t wo_scale = 0;
    std::size_t wo_row_scale = 0;
    std::size_t wo_inv_row_scale = 0;
    std::size_t fc = 0;
    std::size_t fc_scale = 0;
    std::size_t fc_row_scale = 0;
    std::size_t fc_inv_row_scale = 0;
    std::size_t proj = 0;
    std::size_t proj_scale = 0;
    std::size_t proj_row_scale = 0;
    std::size_t proj_inv_row_scale = 0;
};

struct VisionEpilogueOffsets {
    std::size_t post_ln_w = 0;
    std::size_t post_ln_b = 0;
    std::size_t proj_in = 0;
    std::size_t proj_in_scale = 0;
    std::size_t proj_in_row_scale = 0;
    std::size_t proj_in_inv_row_scale = 0;
    std::size_t proj_in_bias = 0;
    std::size_t proj_out = 0;
    std::size_t proj_out_scale = 0;
    std::size_t proj_out_row_scale = 0;
    std::size_t proj_out_inv_row_scale = 0;
    std::size_t proj_out_bias = 0;
};

struct VisionWeights {
    gpu::VisionFormat format = gpu::VisionFormat::int8;
    cuda::PinnedHost host_pinned;
    std::vector<std::byte> host_fallback;
    cuda::DeviceBuffer device_resident;
    std::array<float, vk::k_rope_freqs> inv_freq{};
    VisionPrologueOffsets prologue{};
    VisionLayerOffsets layer{};
    VisionEpilogueOffsets epilogue{};
    std::size_t prologue_off = 0;
    std::size_t prologue_bytes = 0;
    std::size_t layers_off = 0;
    std::size_t layer_stride_bytes = 0;
    std::size_t epilogue_off = 0;
    std::size_t epilogue_bytes = 0;
    std::size_t total_bytes = 0;

    const std::byte* host_base() const noexcept {
        return host_pinned ? static_cast<const std::byte*>(host_pinned.data())
                           : host_fallback.data();
    }

    bool is_resident() const noexcept { return static_cast<bool>(device_resident); }
};

bool has_vision_weights(const std::filesystem::path& path);

std::optional<std::filesystem::path> find_vision_weights(const std::filesystem::path& model_path);

class VisionEncoder {
  public:
    VisionEncoder(const std::filesystem::path& path, const gpu::Facts& facts,
                  const gpu::Paths& paths, gpu::VisionFormat fmt, Stream stream,
                  bool allow_resident = false);

    cuda::DeviceBuffer encode(const uint8_t* rgb, int height_px, int width_px);

    gpu::VisionFormat format() const noexcept { return weights_.format; }
    bool is_resident() const noexcept { return weights_.is_resident(); }
    std::size_t host_bytes() const noexcept { return weights_.is_resident() ? 0 : weights_.total_bytes; }
    std::size_t resident_vram_bytes() const noexcept { return weights_.device_resident.bytes(); }
    double last_encode_ms() const noexcept { return last_encode_ms_; }

    static constexpr int padded_tokens(int tokens) noexcept {
        return (tokens + 15) / 16 * 16;
    }

  private:
    Stream stream_ = nullptr;
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    VisionWeights weights_;
    cuda::OwnedStream copy_stream_;
    std::array<cuda::Event, 2> h2d_done_;
    std::array<cuda::Event, 2> compute_done_;
    double last_encode_ms_ = 0.0;
};

}  // namespace seppia::models::qwen4
