#pragma once

#include "models/common/vision/layout.h"
#include "models/inkling2/kernels/vision/vision.h"

#include <cstddef>
#include <cstdint>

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

struct VisionLayout : vision_host::TowerLayout {
    VisionPrologueOffsets prologue{};
    VisionLayerOffsets layer{};
    VisionEpilogueOffsets epilogue{};
};

inline VisionLayout plan_vision_weights(gpu::VisionFormat format) {
    VisionLayout w{};
    if (format == gpu::VisionFormat::int4 || format == gpu::VisionFormat::mxfp8 ||
        format == gpu::VisionFormat::nvfp4) {
        throw std::invalid_argument(
            "inkling2 vision does not support int4/mxfp8/nvfp4; use int8, fp8, or bf16");
    }
    w.format = format;
    const bool has_scales = (w.format != gpu::VisionFormat::bf16);
    constexpr std::size_t k_h = kernels::vision::k_hidden;

    {
        Bump b = Bump::measure();
        w.prologue.patch_w = vision_host::alloc_off(b, k_h * kernels::vision::k_patch_dim * sizeof(uint16_t));
        w.prologue.pos = vision_host::alloc_off(
            b, static_cast<std::size_t>(kernels::vision::k_pos_grid) * kernels::vision::k_pos_grid * k_h * sizeof(float));
        w.prologue.cls = vision_host::alloc_off(b, k_h * sizeof(float));
        w.prologue.ln_pre_w = vision_host::alloc_off(b, k_h * sizeof(float));
        w.prologue.ln_pre_b = vision_host::alloc_off(b, k_h * sizeof(float));
        w.prologue_bytes = b.used_bytes(vision_host::k_align_bytes);
    }
    {
        Bump b = Bump::measure();
        auto f32 = [&](std::size_t n) { return vision_host::alloc_off(b, n * sizeof(float)); };
        auto mat = [&](std::size_t rows, std::size_t cols) {
            return vision_host::alloc_off(b, vision_host::matrix_bytes(rows, cols, w.format));
        };
        w.layer.ln1_w = f32(k_h);
        w.layer.ln1_b = f32(k_h);
        w.layer.ln2_w = f32(k_h);
        w.layer.ln2_b = f32(k_h);
        w.layer.ls1 = f32(k_h);
        w.layer.ls2 = f32(k_h);
        w.layer.bqkv = f32(3 * k_h);
        w.layer.bo = f32(k_h);
        w.layer.bfc = f32(kernels::vision::k_mlp_dim);
        w.layer.bproj = f32(k_h);
        w.layer.wqkv = mat(3 * k_h, k_h);
        w.layer.wo = mat(k_h, k_h);
        w.layer.fc = mat(kernels::vision::k_mlp_dim, k_h);
        w.layer.proj = mat(k_h, kernels::vision::k_mlp_dim);
        if (has_scales) {
            constexpr std::size_t k_gh = k_h / kernels::vision::k_weight_group;
            constexpr std::size_t k_gm = kernels::vision::k_mlp_dim / kernels::vision::k_weight_group;
            w.layer.wqkv_scale = f32(3 * k_h * k_gh);
            w.layer.wo_scale = f32(k_h * k_gh);
            w.layer.fc_scale = f32(kernels::vision::k_mlp_dim * k_gh);
            w.layer.proj_scale = f32(k_h * k_gm);
        }
        w.layer_stride_bytes = b.used_bytes(vision_host::k_align_bytes);
    }
    {
        Bump b = Bump::measure();
        w.epilogue.proj_in =
            vision_host::alloc_off(b, vision_host::matrix_bytes(kernels::vision::k_merged, kernels::vision::k_merged, w.format));
        w.epilogue.proj_out =
            vision_host::alloc_off(b, vision_host::matrix_bytes(k_hidden, kernels::vision::k_merged, w.format));
        if (has_scales) {
            constexpr std::size_t k_gm = kernels::vision::k_merged / kernels::vision::k_weight_group;
            w.epilogue.proj_in_scale =
                vision_host::alloc_off(b, std::size_t(kernels::vision::k_merged) * k_gm * sizeof(float));
            w.epilogue.proj_out_scale =
                vision_host::alloc_off(b, std::size_t(k_hidden) * k_gm * sizeof(float));
        }
        w.epilogue_bytes = b.used_bytes(vision_host::k_align_bytes);
    }

    w.finalize(kernels::vision::k_layers);
    return w;
}

}  // namespace seppia::models::inkling2
