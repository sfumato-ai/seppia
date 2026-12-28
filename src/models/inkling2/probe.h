#pragma once

#include "models/common/registry.h"
#include "models/inkling2/arch.h"
#include "models/inkling2/kernels/vision/vision.h"
#include "vision/layout.h"
#include "weights/io/checkpoint.h"
#include "weights/io/gguf.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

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

struct VisionLayout {
    vision::TowerLayout tower{};
    VisionArch arch{};
    VisionPrologueOffsets prologue{};
    VisionLayerOffsets layer{};
    VisionEpilogueOffsets epilogue{};
};

inline std::optional<VisionArch> detect_vision_arch(const weights::checkpoint::Bundle& bundle,
                                                    int expected_llm_hidden = 0) {
    const weights::checkpoint::TensorInfo* patch = vision::find_first(
        bundle, {"model.visual.backbone.embeddings.patch_embedding.weight", "v.patch_embd.weight"});
    const weights::checkpoint::TensorInfo* proj_out = vision::find_first(
        bundle, {"model.visual.proj_out.weight", "mm.proj_out.weight", "mm.2.weight"});
    if (patch == nullptr || proj_out == nullptr) return std::nullopt;

    auto mat_dims = [](const weights::checkpoint::TensorInfo& t) -> std::pair<int, int> {
        const auto s = weights::squeeze_trailing_ones(t.shape, 2);
        if (s.size() < 2) return {0, 0};
        if (t.source_container == weights::Container::gguf) {
            int64_t cols = 1;
            for (std::size_t i = 0; i + 1 < s.size(); ++i) cols *= s[i];
            return {static_cast<int>(s.back()), static_cast<int>(cols)};
        }
        int64_t cols = 1;
        for (std::size_t i = 1; i < s.size(); ++i) cols *= s[i];
        return {static_cast<int>(s[0]), static_cast<int>(cols)};
    };

    const auto [v_hidden, v_patch_dim] = mat_dims(*patch);
    const auto [llm_h, v_merged] = mat_dims(*proj_out);
    if (v_hidden <= 0 || v_patch_dim <= 0 || llm_h <= 0 || v_merged != 4 * v_hidden) {
        return std::nullopt;
    }
    if (expected_llm_hidden > 0 && llm_h != expected_llm_hidden) return std::nullopt;

    VisionArch va = VisionArch::production();
    va.hidden = v_hidden;
    va.patch_dim = v_patch_dim;
    va.merged = v_merged;
    va.llm_hidden = llm_h;
    va.head_dim = kernels::k_vis_head_dim;
    if (va.hidden % va.head_dim != 0) return std::nullopt;
    va.heads = va.hidden / va.head_dim;

    const weights::checkpoint::TensorInfo* fc0 = vision::find_first(
        bundle, {"model.visual.backbone.layers.0.mlp.c_fc.weight", "v.blk.0.ffn_up.weight"});
    if (fc0 == nullptr) return std::nullopt;
    const auto [mlp_dim, fc_in] = mat_dims(*fc0);
    if (mlp_dim <= 0 || fc_in != va.hidden) return std::nullopt;
    va.mlp_dim = mlp_dim;

    int n_layers = 0;
    while (n_layers < 64) {
        const std::string sp =
            "model.visual.backbone.layers." + std::to_string(n_layers) + ".ln_1.weight";
        const std::string gp = "v.blk." + std::to_string(n_layers) + ".ln1.weight";
        if (bundle.find(sp) == nullptr && bundle.find(gp) == nullptr) break;
        ++n_layers;
    }
    if (n_layers <= 0) return std::nullopt;
    va.layers = n_layers;

    const weights::checkpoint::TensorInfo* pos = vision::find_first(
        bundle, {"model.visual.backbone.embeddings.position_embedding", "v.position_embd.weight",
                 "v.position_embd"});
    if (pos == nullptr) return std::nullopt;
    int64_t pos_elems = 1;
    for (int64_t d : pos->shape) pos_elems *= d;
    if (pos_elems <= 0 || (pos_elems % va.hidden) != 0) return std::nullopt;
    const int64_t grid_sq = pos_elems / va.hidden;
    const int grid = static_cast<int>(std::llround(std::sqrt(static_cast<double>(grid_sq))));
    if (static_cast<int64_t>(grid) * grid != grid_sq || grid <= 0) return std::nullopt;
    va.pos_grid = grid;
    va.weight_group = (va.hidden % kernels::k_vis_weight_group == 0 &&
                       va.mlp_dim % kernels::k_vis_weight_group == 0 &&
                       va.merged % kernels::k_vis_weight_group == 0)
                          ? kernels::k_vis_weight_group
                          : std::min(va.hidden, 64);
    return va;
}

inline VisionLayout plan_vision_weights(weights::QuantFormat format,
                                        const VisionArch& va = VisionArch::production()) {
    VisionLayout w{};
    if (format == weights::QuantFormat::int4 || format == weights::QuantFormat::mxfp8 ||
        format == weights::QuantFormat::nvfp4) {
        throw std::invalid_argument(
            "inkling2 vision does not support int4/mxfp8/nvfp4; use int8, fp8, or bf16");
    }
    w.arch = va;
    w.tower.format = format;
    const bool has_scales = (w.tower.format != weights::QuantFormat::bf16);
    const std::size_t h = static_cast<std::size_t>(va.hidden);
    const std::size_t mlp_d = static_cast<std::size_t>(va.mlp_dim);
    const std::size_t merged_d = static_cast<std::size_t>(va.merged);
    const std::size_t llm_h = static_cast<std::size_t>(va.llm_hidden);
    const std::size_t wg = static_cast<std::size_t>(va.weight_group);

    {
        Bump b = Bump::measure();
        w.prologue.patch_w =
            vision::alloc_off(b, h * static_cast<std::size_t>(va.patch_dim) * sizeof(uint16_t));
        w.prologue.pos = vision::alloc_off(
            b, static_cast<std::size_t>(va.pos_grid) * static_cast<std::size_t>(va.pos_grid) * h *
                   sizeof(float));
        w.prologue.cls = vision::alloc_off(b, h * sizeof(float));
        w.prologue.ln_pre_w = vision::alloc_off(b, h * sizeof(float));
        w.prologue.ln_pre_b = vision::alloc_off(b, h * sizeof(float));
        w.tower.prologue_bytes = b.used_bytes(vision::k_align_bytes);
    }
    {
        Bump b = Bump::measure();
        auto f32 = [&](std::size_t n) { return vision::alloc_off(b, n * sizeof(float)); };
        auto mat = [&](std::size_t rows, std::size_t cols) {
            return vision::alloc_off(b, vision::matrix_bytes(rows, cols, w.tower.format));
        };
        w.layer.ln1_w = f32(h);
        w.layer.ln1_b = f32(h);
        w.layer.ln2_w = f32(h);
        w.layer.ln2_b = f32(h);
        w.layer.ls1 = f32(h);
        w.layer.ls2 = f32(h);
        w.layer.bqkv = f32(3 * h);
        w.layer.bo = f32(h);
        w.layer.bfc = f32(mlp_d);
        w.layer.bproj = f32(h);
        w.layer.wqkv = mat(3 * h, h);
        w.layer.wo = mat(h, h);
        w.layer.fc = mat(mlp_d, h);
        w.layer.proj = mat(h, mlp_d);
        if (has_scales) {
            const std::size_t gh = h / wg;
            const std::size_t gm = mlp_d / wg;
            w.layer.wqkv_scale = f32(3 * h * gh);
            w.layer.wo_scale = f32(h * gh);
            w.layer.fc_scale = f32(mlp_d * gh);
            w.layer.proj_scale = f32(h * gm);
        }
        w.tower.layer_stride_bytes = b.used_bytes(vision::k_align_bytes);
    }
    {
        Bump b = Bump::measure();
        w.epilogue.proj_in =
            vision::alloc_off(b, vision::matrix_bytes(merged_d, merged_d, w.tower.format));
        w.epilogue.proj_out =
            vision::alloc_off(b, vision::matrix_bytes(llm_h, merged_d, w.tower.format));
        if (has_scales) {
            const std::size_t gm = merged_d / wg;
            w.epilogue.proj_in_scale = vision::alloc_off(b, merged_d * gm * sizeof(float));
            w.epilogue.proj_out_scale = vision::alloc_off(b, llm_h * gm * sizeof(float));
        }
        w.tower.epilogue_bytes = b.used_bytes(vision::k_align_bytes);
    }

    w.tower.finalize(va.layers);
    return w;
}

const Family& family() noexcept;
void validate_gguf_metadata(const weights::gguf::File& file);

}  // namespace seppia::models::inkling2
