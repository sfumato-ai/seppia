#pragma once

#include "core/memory.h"
#include "models/common/vision/kernels.h"
#include "models/common/vision.h"
#include "seppia/gpu_facts.h"
#include "seppia/types.h"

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

struct VisionPrologueOffsets {
    std::size_t patch_w = 0;
    std::size_t patch_b = 0;
    std::size_t pos = 0;
    std::size_t inv_freq = 0;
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

struct VitMergerWeights {
    gpu::VisionFormat format = gpu::VisionFormat::int8;
    VitMergerConfig config{};
    vision_host::WeightStorage storage;
    std::array<float, vision_kernels::k_rope_freqs> inv_freq{};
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

    bool is_resident() const noexcept { return storage.is_resident(); }
};

bool has_vision_weights(const std::filesystem::path& path);

std::optional<std::filesystem::path> find_vision_weights(const std::filesystem::path& model_path);

class VitMergerEncoder {
  public:
    VitMergerEncoder(const std::filesystem::path& path, const gpu::Facts& facts,
                     const gpu::Paths& paths, gpu::VisionFormat fmt, Stream stream,
                     bool allow_resident = false,
                     VitMergerConfig cfg = VitMergerConfig::standard_27l());

    cuda::DeviceBuffer encode(const uint8_t* rgb, int height_px, int width_px);
    std::size_t measure_encode_scratch_bytes(int height_px, int width_px) const;

    gpu::VisionFormat format() const noexcept { return weights_.format; }
    const VitMergerConfig& config() const noexcept { return weights_.config; }
    bool is_resident() const noexcept { return weights_.is_resident(); }
    std::size_t host_bytes() const noexcept {
        return weights_.is_resident() ? 0 : weights_.total_bytes;
    }
    double last_encode_ms() const noexcept { return last_encode_ms_; }

    static constexpr int padded_tokens(int tokens) noexcept {
        return (tokens + 15) / 16 * 16;
    }

  private:
    void emit_encode_pass(nn::Ctx& c, const uint8_t* rgb_src, int height_px, int width_px,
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
