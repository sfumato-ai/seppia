#pragma once

#include "models/common/vision/layout.h"
#include "models/common/vision/kernels.h"

#include <cstddef>
#include <cstdint>

namespace seppia::models::vision {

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

struct VitMergerLayout : vision_host::TowerLayout {
    VisionPrologueOffsets prologue{};
    VisionLayerOffsets layer{};
    VisionEpilogueOffsets epilogue{};
};

constexpr bool fmt_has_group_scales(weights::QuantFormat fmt) noexcept {
    return fmt == weights::QuantFormat::int8 || fmt == weights::QuantFormat::int4 ||
           fmt == weights::QuantFormat::mxfp8 || fmt == weights::QuantFormat::nvfp4;
}

constexpr bool fmt_has_row_scales(weights::QuantFormat fmt) noexcept {
    return fmt == weights::QuantFormat::fp8 || fmt == weights::QuantFormat::mxfp8 ||
           fmt == weights::QuantFormat::nvfp4 || fmt == weights::QuantFormat::int4;
}

constexpr bool fmt_has_inv_row_scales(weights::QuantFormat fmt) noexcept {
    return fmt == weights::QuantFormat::mxfp8 || fmt == weights::QuantFormat::nvfp4 ||
           fmt == weights::QuantFormat::int4;
}

constexpr std::size_t group_scale_bytes(std::size_t rows, std::size_t cols, weights::QuantFormat fmt) noexcept {
    if (fmt == weights::QuantFormat::int8) return rows * (cols / vision_kernels::k_weight_group) * sizeof(float);
    if (fmt == weights::QuantFormat::int4) return rows * (cols / vision_kernels::k_int4_group) * sizeof(float);
    if (fmt == weights::QuantFormat::mxfp8) return rows * (cols / vision_kernels::k_mxfp8_group);
    if (fmt == weights::QuantFormat::nvfp4) return rows * (cols / vision_kernels::k_nvfp4_group);
    return 0;
}

inline VitMergerLayout plan_vision_weights(weights::QuantFormat format) {
    VitMergerLayout w{};
    w.format = format;
    const bool has_scales = fmt_has_group_scales(w.format);
    const bool has_row_scales = fmt_has_row_scales(w.format);
    const bool has_inv_row_scales = fmt_has_inv_row_scales(w.format);
    constexpr std::size_t k_h = vision_kernels::k_hidden;

    {
        Bump b = Bump::measure();
        w.prologue.patch_w = vision_host::alloc_off(b, k_h * vision_kernels::k_patch_dim * sizeof(uint16_t));
        w.prologue.patch_b = vision_host::alloc_off(b, k_h * sizeof(float));
        w.prologue.pos = vision_host::alloc_off(
            b, static_cast<std::size_t>(vision_kernels::k_pos_grid) * vision_kernels::k_pos_grid * k_h * sizeof(float));
        w.prologue.inv_freq = vision_host::alloc_off(b, vision_kernels::k_rope_freqs * sizeof(float));
        w.prologue_bytes = b.used_bytes(vision_host::k_align_bytes);
    }
    auto plan_mat_fields = [&](Bump& b, std::size_t rows, std::size_t cols, std::size_t& mw,
                               std::size_t& ms, std::size_t& mrs, std::size_t& mirs) {
        mw = vision_host::alloc_off(b, vision_host::matrix_bytes(rows, cols, w.format));
        ms = has_scales ? vision_host::alloc_off(b, group_scale_bytes(rows, cols, w.format)) : 0;
        mrs = has_row_scales ? vision_host::alloc_off(b, rows * sizeof(float)) : 0;
        mirs = has_inv_row_scales ? vision_host::alloc_off(b, rows * sizeof(float)) : 0;
    };
    {
        Bump b = Bump::measure();
        auto f32 = [&](std::size_t n) { return vision_host::alloc_off(b, n * sizeof(float)); };
        w.layer.ln1_w = f32(k_h);
        w.layer.ln1_b = f32(k_h);
        w.layer.ln2_w = f32(k_h);
        w.layer.ln2_b = f32(k_h);
        w.layer.bqkv = f32(3 * k_h);
        w.layer.bo = f32(k_h);
        w.layer.bfc = f32(vision_kernels::k_mlp_dim_pad);
        w.layer.bproj = f32(k_h);
        plan_mat_fields(b, 3 * k_h, k_h, w.layer.wqkv, w.layer.wqkv_scale, w.layer.wqkv_row_scale,
                        w.layer.wqkv_inv_row_scale);
        plan_mat_fields(b, k_h, k_h, w.layer.wo, w.layer.wo_scale, w.layer.wo_row_scale,
                        w.layer.wo_inv_row_scale);
        plan_mat_fields(b, vision_kernels::k_mlp_dim_pad, k_h, w.layer.fc, w.layer.fc_scale,
                        w.layer.fc_row_scale, w.layer.fc_inv_row_scale);
        plan_mat_fields(b, k_h, vision_kernels::k_mlp_dim_pad, w.layer.proj, w.layer.proj_scale,
                        w.layer.proj_row_scale, w.layer.proj_inv_row_scale);
        w.layer_stride_bytes = b.used_bytes(vision_host::k_align_bytes);
    }
    {
        Bump b = Bump::measure();
        auto f32 = [&](std::size_t n) { return vision_host::alloc_off(b, n * sizeof(float)); };
        w.epilogue.post_ln_w = f32(k_h);
        w.epilogue.post_ln_b = f32(k_h);
        plan_mat_fields(b, vision_kernels::k_merged, vision_kernels::k_merged, w.epilogue.proj_in, w.epilogue.proj_in_scale,
                        w.epilogue.proj_in_row_scale, w.epilogue.proj_in_inv_row_scale);
        w.epilogue.proj_in_bias = f32(vision_kernels::k_merged);
        plan_mat_fields(b, vision_kernels::k_llm_hidden, vision_kernels::k_merged, w.epilogue.proj_out,
                        w.epilogue.proj_out_scale, w.epilogue.proj_out_row_scale,
                        w.epilogue.proj_out_inv_row_scale);
        w.epilogue.proj_out_bias = f32(vision_kernels::k_llm_hidden);
        w.epilogue_bytes = b.used_bytes(vision_host::k_align_bytes);
    }

    w.finalize(vision_kernels::k_layers);
    return w;
}

inline bool has_merger(const weights::checkpoint::Bundle& bundle, int hidden) {
    return hidden == vision_kernels::k_llm_hidden &&
           vision_host::find_first(bundle, {"model.visual.patch_embed.proj.weight",
                                            "visual.patch_embed.proj.weight", "v.patch_embd.weight"}) &&
           vision_host::has_projection(bundle, {"model.visual.merger.linear_fc2.weight",
                                                "visual.merger.linear_fc2.weight", "mm.2.weight"},
                                       hidden, vision_kernels::k_merged);
}

}  // namespace seppia::models::vision
