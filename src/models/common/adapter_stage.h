#pragma once

#include "lora/fold_layout.h"
#include "lora/lora.h"
#include "weights/exl3.h"
#include "weights/nvfp4_reorder.h"
#include "weights/layout.h"

#include <cstdint>
#include <string>
#include <string_view>

namespace seppia::models {

inline std::size_t quantized_fold_source(const weights::checkpoint::TensorInfo& src, int rows,
                                         int cols) {
    using S = weights::Storage;
    if (src.storage == S::nvfp4_ggml) {
        const auto chunk = weights::nvfp4_chunk(rows, cols);
        return weights::DensePlanes{chunk.codes, chunk.scales}.reserved_bytes();
    }
    const auto bytes = weights::storage_bytes(src.storage, checked::narrow<std::size_t>(cols),
                                              checked::narrow<std::size_t>(rows));
    SEPPIA_CHECK(bytes && *bytes && weights::storage_to_quant_format(src.storage),
                 "unsupported LoRA base " + src.name);
    const auto split = src.storage == S::q8_0 ? weights::split_q8_planes(rows, cols).payload_bytes() : 0;
    return weights::DensePlanes{*bytes, split}.reserved_bytes();
}

inline lora::FoldLayout projection_fold_stage(const weights::checkpoint::Bundle& bundle,
                                              const lora::Stack& stack, std::string_view key,
                                              int rows, int cols, std::size_t scratch) {
    using S = weights::Storage;
    const auto* target = lora::active_linear(stack, key);
    SEPPIA_CHECK(target && target->rows == rows && target->cols == cols && cols % 32 == 0,
                 "invalid LoRA projection shape for " + std::string(key));
    auto layout = lora::fold_layout(stack, key, scratch);
    layout.bf16_bytes = checked::mul(weights::matrix_elements(rows, cols), sizeof(uint16_t));
    const auto stem = lora::strip_weight_suffix(key);
    const auto* src = bundle.find(key);
    if (!src || src->storage == S::u8) {
        if (const auto nv = weights::probe_nvfp4_dense(bundle, stem)) {
            const auto payload = weights::read_nvfp4_dense_source(bundle, *nv, rows, cols);
            layout.raw_bytes =
                weights::DensePlanes{payload.packed.bytes, payload.scales.bytes}.reserved_bytes();
        } else {
            const std::string s(stem);
            weights::exl3_dense_layout(bundle, stem, rows, cols);
            const weights::DensePlanes packed{bundle.require(s + ".trellis").bytes,
                                              bundle.require(s + ".suh").bytes,
                                              bundle.require(s + ".svh").bytes};
            layout.raw_bytes = packed.reserved_bytes();
        }
    } else if (src->storage == S::fp8_e4m3) {
        const auto fp8 = weights::probe_fp8_dense(bundle, *src, rows, cols);
        SEPPIA_CHECK(fp8, "missing FP8 LoRA scales for " + src->name);
        const auto scales =
            checked::mul(weights::fp8_scale_count(fp8->format, rows, cols), sizeof(float));
        layout.raw_bytes = weights::DensePlanes{src->bytes, scales}.reserved_bytes();
    } else {
        weights::check_tensor(*src, {rows, cols});
        if (!weights::is_float_storage(src->storage)) {
            layout.raw_bytes = quantized_fold_source(*src, rows, cols);
        }
    }
    return layout;
}

}  // namespace seppia::models
