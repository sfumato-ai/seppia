#pragma once

#include "lora/fold_layout.h"
#include "models/common/exl3_host.h"
#include "models/common/nvfp4_reorder.h"
#include "models/common/weight_layout.h"

namespace seppia::model {

inline std::size_t quantized_fold_source(const checkpoint::TensorInfo& src, int rows, int cols) {
    using S = weights::Storage;
    if (src.storage == S::nvfp4_ggml) {
        const auto chunk = nvfp4_chunk(rows, cols);
        return DensePlanes{chunk.codes, chunk.scales}.reserved_bytes();
    }
    const auto bytes = weights::storage_bytes(src.storage, checked::narrow<std::size_t>(cols),
                                               checked::narrow<std::size_t>(rows));
    SEPPIA_CHECK(bytes && *bytes && storage_to_dense(src.storage),
                 "unsupported LoRA base " + src.name);
    const auto split = src.storage == S::q8_0 ? split_q8_planes(rows, cols).payload_bytes() : 0;
    return DensePlanes{*bytes, split}.reserved_bytes();
}

inline lora::FoldLayout projection_fold_stage(const checkpoint::Bundle& bundle,
                                               const lora::Stack& stack, std::string_view key,
                                               int rows, int cols, std::size_t scratch) {
    using S = weights::Storage;
    const auto* target = lora::active_linear(stack, lora::Apply::fold, key);
    SEPPIA_CHECK(target && target->rows == rows && target->cols == cols && cols % 32 == 0,
                 "invalid LoRA projection shape for " + std::string(key));
    auto layout = lora::fold_layout(stack, lora::Apply::fold, key, scratch);
    layout.bf16_bytes = checked::mul(matrix_elements(rows, cols), sizeof(uint16_t));
    const auto stem = lora::strip_weight_suffix(key);
    const auto* src = bundle.find(key);
    if (!src || src->storage == S::u8) {
        if (const auto nv = detect_nvfp4_dense(bundle, stem)) {
            const auto payload = read_nvfp4_dense_source(bundle, *nv, rows, cols);
            layout.raw_bytes = DensePlanes{payload.packed.bytes, payload.scales.bytes}.reserved_bytes();
        } else {
            const std::string s(stem);
            exl3_dense_layout(bundle, stem, rows, cols);
            const DensePlanes packed{bundle.require(s + ".trellis").bytes,
                                     bundle.require(s + ".suh").bytes,
                                     bundle.require(s + ".svh").bytes};
            layout.raw_bytes = packed.reserved_bytes();
        }
    } else if (src->storage == S::fp8_e4m3) {
        const auto fp8 = detect_fp8_dense(bundle, *src, rows, cols);
        SEPPIA_CHECK(fp8, "missing FP8 LoRA scales for " + src->name);
        const auto scales = checked::mul(fp8_scale_count(fp8->format, rows, cols), sizeof(float));
        layout.raw_bytes = DensePlanes{src->bytes, scales}.reserved_bytes();
    } else {
        check_tensor(*src, {rows, cols});
        if (!weights::is_float_storage(src->storage)) {
            layout.raw_bytes = quantized_fold_source(*src, rows, cols);
        }
    }
    return layout;
}

}  // namespace seppia::model
