#pragma once

#include "seppia/weights.h"
#include "models/common/expert_tier_plan.h"
#include "weights/layout.h"
#include "models/deepseek/names.h"
#include "seppia/model_config.h"

namespace seppia::models::deepseek {

struct LayerExpertMeta {
    const weights::checkpoint::TensorInfo* w13_ti = nullptr;
    const weights::checkpoint::TensorInfo* w1_ti = nullptr;
    const weights::checkpoint::TensorInfo* w3_ti = nullptr;
    const weights::checkpoint::TensorInfo* w2_ti = nullptr;
    const weights::checkpoint::TensorInfo* w13_scale_ti = nullptr;
    const weights::checkpoint::TensorInfo* w13_factor_ti = nullptr;
    const weights::checkpoint::TensorInfo* w2_scale_ti = nullptr;
    const weights::checkpoint::TensorInfo* w2_factor_ti = nullptr;
    weights::QuantFormat w13_fmt = weights::QuantFormat::bf16;
    weights::QuantFormat w2_fmt = weights::QuantFormat::bf16;
    mem::LayerExpertFootprint layout{};
};

inline LayerExpertMeta inspect_layer_experts(const weights::checkpoint::Bundle& b, const LayerTensorMap& tm,
                                             const ModelConfig& cfg, int layer) {
    using S = weights::Storage;
    using F = weights::QuantFormat;
    const int experts = cfg.experts;
    const int inter = cfg.inter_size;
    const int hidden = cfg.hidden;
    SEPPIA_CHECK(experts > 0 && cfg.top_k > 0 && cfg.top_k <= experts && inter > 0 && hidden > 0,
                 "deepseek: invalid expert geometry");
    LayerExpertMeta meta{};
    auto& layout = meta.layout;
    layout.layer = layer;
    layout.experts = experts;
    layout.top_k = cfg.top_k;
    layout.supports_peer_vram = false;
    layout.measure_tier = measure_expert_tier;
    auto& strides = layout.plane_strides;
    const auto projection = [&](int plane, const weights::checkpoint::TensorInfo& src, int rows, int cols,
                                const weights::checkpoint::TensorInfo* scale,
                                const weights::checkpoint::TensorInfo* factor) {
        const auto storage = src.storage;
        const auto packed = storage == S::u8;
        weights::check_tensor(src, {experts, rows, packed ? cols / 2 : cols});
        auto& payload = strides[plane];
        auto& scales = strides[plane + 1];
        auto& factors = strides[plane + 2];
        payload = checked::add(payload, src.bytes / experts);
        if (storage == S::nvfp4_ggml) {
            SEPPIA_CHECK(!scale && (!factor || (weights::is_float_storage(factor->storage) &&
                             (factor->numel() == 1 || factor->numel() == static_cast<std::size_t>(experts)))),
                         "deepseek: invalid GGUF NVFP4 expert scales");
            payload -= checked::mul(rows, cols / 16);
            scales = checked::add(scales, checked::mul(rows, cols / 16));
            factors = sizeof(float);
            layout.resident_only = true;
            return F::nvfp4;
        }
        if (packed) {
            const int block = factor ? 16 : 32;
            SEPPIA_CHECK(scale && cols % block == 0 &&
                             (factor ? scale->storage == S::fp8_e4m3 || scale->storage == S::u8
                                     : weights::is_e8m0_scale_storage(scale->storage)),
                         "deepseek: invalid packed expert scales");
            weights::check_tensor(*scale, {experts, rows, cols / block});
            layout.resident_only = true;
            if (!factor) {
                payload = checked::add(payload, scale->bytes / experts);
                return F::mxfp4;
            }
            SEPPIA_CHECK(weights::is_float_storage(factor->storage) &&
                             factor->numel() == static_cast<std::size_t>(experts),
                         "deepseek: expected one NVFP4 factor per expert");
            scales = scale->bytes / experts;
            factors = sizeof(float);
            return F::nvfp4;
        }
        SEPPIA_CHECK(!factor, "deepseek: unexpected expert factor for " + src.name);
        if (storage == S::fp8_e4m3 && scale) {
            SEPPIA_CHECK(scale->storage == S::f32 &&
                             (weights::tensor_shape_matches(*scale, {experts, rows}) ||
                              weights::tensor_shape_matches(*scale, {experts, rows, 1})),
                         "deepseek: expected FP8 row scales for " + src.name);
            layout.resident_only = true;
            scales = checked::mul(rows, sizeof(float));
            return F::fp8;
        }
        if (storage == S::fp8_e8m0) {
            SEPPIA_CHECK(scale && weights::is_e8m0_scale_storage(scale->storage) &&
                             rows % 32 == 0 && cols % 32 == 0,
                         "deepseek: invalid MXFP8 expert scales");
            weights::check_tensor(*scale, {experts, rows / 32, cols / 32});
            layout.resident_only = true;
            scales = scale->bytes / experts;
            return F::mxfp8_block32;
        }
        SEPPIA_CHECK(!scale, "deepseek: unexpected expert scale for " + src.name);
        if (storage == S::fp8_e4m3) return F::fp8;
        const auto fmt = weights::storage_to_quant_format(storage);
        SEPPIA_CHECK(fmt.has_value(), "deepseek: unsupported expert storage for " + src.name);
        return *fmt;
    };
    if (!tm.experts_w13_packed.empty()) {
        meta.w13_ti = &b.require(tm.experts_w13_packed);
        meta.w13_scale_ti = b.find(tm.experts_w13_scale);
        meta.w13_factor_ti = b.find(tm.experts_w13_factor);
        meta.w13_fmt = projection(0, *meta.w13_ti, weights::add_matrix_rows(inter, inter), hidden,
                                  meta.w13_scale_ti, meta.w13_factor_ti);
    } else {
        SEPPIA_CHECK(!tm.experts_w1_packed.empty() && !tm.experts_w3_packed.empty(),
                     "deepseek: missing gate or up experts");
        meta.w1_ti = &b.require(tm.experts_w1_packed);
        meta.w3_ti = &b.require(tm.experts_w3_packed);
        SEPPIA_CHECK(meta.w1_ti->storage == meta.w3_ti->storage &&
                         tm.experts_w1_scale.empty() && tm.experts_w3_scale.empty(),
                     "deepseek: incompatible split gate/up expert planes");
        meta.w13_fmt = projection(0, *meta.w1_ti, inter, hidden, nullptr, b.find(tm.experts_w1_factor));
        projection(0, *meta.w3_ti, inter, hidden, nullptr, b.find(tm.experts_w3_factor));
    }
    SEPPIA_CHECK(!tm.experts_w2_packed.empty(), "deepseek: missing down experts");
    meta.w2_ti = &b.require(tm.experts_w2_packed);
    meta.w2_scale_ti = b.find(tm.experts_w2_scale);
    meta.w2_factor_ti = b.find(tm.experts_w2_factor);
    meta.w2_fmt = projection(3, *meta.w2_ti, hidden, inter, meta.w2_scale_ti, meta.w2_factor_ti);
    for (const auto stride : strides) {
        layout.expert_slab_bytes = checked::add(layout.expert_slab_bytes, stride);
    }
    const weights::Expert ex{.w13_format = meta.w13_fmt, .w2_format = meta.w2_fmt,
                             .gate_up = weights::GateUpLayout::split};
    const weights::MoeShape shape{.hidden = hidden, .inter = inter, .experts = experts,
                                  .top_k = cfg.top_k, .softcap_act = false};
    const auto rows = seppia::kernels::moe::decode_chunk_limit(ex, shape);
    const auto slots = checked::narrow<int>(checked::mul(rows, cfg.top_k));
    if (slots >= experts) layout.resident_only = true;
    if (!layout.resident_only) layout.fetch_slots = slots;
    return meta;
}

inline mem::LayerExpertPlan expert_binding(const mem::MemoryPlan& plan,
                                            const mem::LayerExpertFootprint& layer,
                                            std::size_t layer_count) {
    if (!plan.is_feasible && plan.expert_layers.empty() && plan.cards.empty()) {
        return {.layer = layer.layer, .primary_vram_slots = layer.experts};
    }
    SEPPIA_CHECK(plan.is_feasible && plan.expert_layers.size() == layer_count,
                 "deepseek: missing expert placement");
    const auto& lp = plan.expert_layers.at(checked::narrow<std::size_t>(layer.layer));
    SEPPIA_CHECK(lp.layer == layer.layer && lp.peer_device_id == -1 && lp.peer_vram_slots == 0 &&
                     !lp.is_elastic, "deepseek: incompatible expert placement");
    if (lp.primary_vram_slots == layer.experts) {
        SEPPIA_CHECK(!lp.ram_slots && !lp.nvme_slots && !lp.fetch_scratch_slots,
                     "deepseek: unexpected tier for resident experts");
    } else {
        SEPPIA_CHECK(!layer.resident_only && layer.fetch_slots > 0 &&
                         lp.fetch_scratch_slots == layer.fetch_slots && lp.primary_vram_slots >= 0 &&
                         lp.primary_vram_slots < layer.experts - layer.fetch_slots &&
                         lp.ram_slots >= 0 && lp.ram_slots <= layer.experts &&
                         lp.nvme_slots == layer.experts - lp.ram_slots,
                     "deepseek: incompatible expert tier geometry");
    }
    return lp;
}

}  // namespace seppia::models::deepseek
