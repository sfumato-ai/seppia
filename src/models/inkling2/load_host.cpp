#include "models/inkling2/load_host.h"

#include "core/check.h"
#include "core/checked.h"
#include "weights/nvfp4_reorder.h"
#include "weights/weight_layout.h"
#include "models/inkling2/prompt.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <variant>

namespace seppia::models::inkling2 {
namespace {

using seppia::model::TensorRole;
using seppia::model::gguf_name;
using seppia::model::safetensors_name;

std::string tensor_name(const weights::checkpoint::Bundle& bundle, TensorRole role, int layer,
                        const ArchParams& arch) {
    return bundle.container() == weights::Container::gguf ? gguf_name(role, layer, arch)
                                                          : safetensors_name(role, layer, arch);
}

bool is_gguf_conv_shape(std::span<const int64_t> raw_shape, int channels, int conv_k) noexcept {
    const std::span<const int64_t> shape = weights::squeeze_trailing_ones(raw_shape, 2);
    if (shape.size() == 2) return shape[0] == conv_k && shape[1] == channels;
    if (shape.size() == 3) return shape[0] == conv_k && shape[1] == 1 && shape[2] == channels;
    return false;
}

std::string describe_dims(std::span<const int64_t> shape) {
    std::string out = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) out += ", ";
        out += std::to_string(shape[i]);
    }
    out.push_back(']');
    return out;
}

}  // namespace

ArchParams resolve_arch(const weights::checkpoint::Bundle& bundle, const ModelConfig& cfg) {
    std::vector<bool> swa_pattern;
    int block_layers_override = 0;
    int32_t img_placeholder_override = -1;
    if (const weights::gguf::File* file = bundle.gguf()) {
        const std::string arch_str(file->kv_string("general.architecture").value_or(""));
        const std::string pfx = arch_str.empty() ? std::string() : arch_str + ".";
        if (const auto bl = file->kv_i64(pfx + "attn_res.block_size");
            bl.has_value() && *bl > 0) {
            block_layers_override = static_cast<int>(*bl);
        }
        if (const weights::gguf::Array* arr = file->kv_array(pfx + "attention.sliding_window_pattern")) {
            if (const auto* bits = std::get_if<std::vector<bool>>(&arr->data)) {
                swa_pattern = *bits;
            }
        }
        if (const auto* toks = file->kv_string_array("tokenizer.ggml.tokens")) {
            for (std::size_t i = 0; i < toks->size(); ++i) {
                if ((*toks)[i] == k_image_placeholder) {
                    img_placeholder_override = static_cast<int32_t>(i);
                    break;
                }
            }
        }
    }
    return ArchParams::from_config(cfg, swa_pattern, block_layers_override,
                                   img_placeholder_override);
}

EmbeddingShape embedding_shape(const weights::checkpoint::TensorInfo& src, const ArchParams& arch) {
    const auto row = weights::storage_bytes(src.storage, static_cast<std::size_t>(arch.hidden));
    SEPPIA_CHECK(row && *row && src.bytes % *row == 0, "weights: invalid embed block size");
    return {*row, checked::narrow<int>(src.bytes / *row)};
}

lora::Stack open_adapters(const weights::checkpoint::Bundle& bundle, int embed_rows,
                          lora::AdapterFiles files, const ArchParams& arch) {
    std::string arch_str;
    if (const auto* file = bundle.gguf()) {
        arch_str = file->kv_string("general.architecture").value_or("");
    }
    const lora::AliasTable aliases = lora_aliases(std::move(arch_str), arch);
    return lora::open_folded(files, lora_linears(embed_rows, arch), &aliases);
}

const weights::checkpoint::TensorInfo* find_tensor(const weights::checkpoint::Bundle& bundle, TensorRole role,
                                          int layer, const ArchParams& arch) {
    return bundle.find(tensor_name(bundle, role, layer, arch));
}

const weights::checkpoint::TensorInfo& require_tensor(const weights::checkpoint::Bundle& bundle, TensorRole role,
                                             int layer, const ArchParams& arch) {
    return bundle.require(tensor_name(bundle, role, layer, arch));
}

std::vector<float> read_role_f32(const weights::checkpoint::Bundle& bundle, TensorRole role, int layer,
                                 const ArchParams& arch) {
    return seppia::weights::read_tensor_f32(bundle, require_tensor(bundle, role, layer, arch));
}

std::vector<float> read_rel_proj_f32(const weights::checkpoint::Bundle& bundle, int layer,
                                     const ArchParams& arch) {
    const weights::checkpoint::TensorInfo& t = require_tensor(bundle, TensorRole::attn_rel_proj, layer, arch);
    const bool is_gguf = t.source_container == weights::Container::gguf;
    if (is_gguf) {
        const std::span<const int64_t> shape = weights::squeeze_trailing_ones(t.shape, 2);
        SEPPIA_CHECK(shape.size() == 2 && shape[0] == arch.d_rel && shape[1] == arch.rel_extent,
                     "inkling2 gguf: unexpected shape " + describe_dims(t.shape) + " for " +
                         t.name + " (expected [" + std::to_string(arch.d_rel) + ", " +
                         std::to_string(arch.rel_extent) + "])");
    }
    const std::vector<float> vals = seppia::weights::read_tensor_f32(bundle, t);
    const std::size_t expected =
        static_cast<std::size_t>(arch.d_rel) * static_cast<std::size_t>(arch.rel_extent);
    SEPPIA_CHECK(vals.size() == expected,
                 "inkling2 load: attn_rel_proj numel mismatch for " + t.name);
    if (!is_gguf) return vals;

    std::vector<float> out(expected);
    for (int d = 0; d < arch.rel_extent; ++d) {
        const auto du = static_cast<std::size_t>(d);
        for (int c = 0; c < arch.d_rel; ++c) {
            const auto cu = static_cast<std::size_t>(c);
            out[cu * static_cast<std::size_t>(arch.rel_extent) + du] =
                vals[du * static_cast<std::size_t>(arch.d_rel) + cu];
        }
    }
    return out;
}

std::vector<float> read_sconv_static_f32(const weights::checkpoint::Bundle& bundle, TensorRole role,
                                         int layer, const ArchParams& arch) {
    SEPPIA_CHECK((role == TensorRole::attn_k_sconv_static ||
                  role == TensorRole::attn_v_sconv_static) &&
                     arch.is_full_layer(layer),
                 "inkling2 load: read_sconv_static_f32 expects full-layer k/v static role");
    const weights::checkpoint::TensorInfo& t = require_tensor(bundle, role, layer, arch);
    const bool is_gguf = t.source_container == weights::Container::gguf;
    const int kv_dim = arch.kv_dim();
    if (is_gguf) {
        SEPPIA_CHECK(is_gguf_conv_shape(t.shape, kv_dim, arch.conv_k),
                     "inkling2 gguf: unexpected shape " + describe_dims(t.shape) +
                         " for full-layer conv " + t.name);
    }
    const std::vector<float> vals = seppia::weights::read_tensor_f32(bundle, t);
    const std::size_t expected =
        static_cast<std::size_t>(arch.conv_k) * static_cast<std::size_t>(kv_dim);
    SEPPIA_CHECK(vals.size() == expected,
                 "inkling2 load: sconv static numel mismatch for " + t.name);
    if (!is_gguf) return vals;

    std::vector<float> out(expected);
    for (int lag = 0; lag < arch.conv_k; ++lag) {
        const auto lu = static_cast<std::size_t>(lag);
        const auto src_k = static_cast<std::size_t>(arch.conv_k - 1 - lag);
        for (int c = 0; c < kv_dim; ++c) {
            const auto cu = static_cast<std::size_t>(c);
            out[lu * static_cast<std::size_t>(kv_dim) + cu] =
                vals[cu * static_cast<std::size_t>(arch.conv_k) + src_k];
        }
    }
    return out;
}

std::vector<float> read_sconv_weight_f32(const weights::checkpoint::Bundle& bundle, TensorRole role,
                                         int layer, int expected_channels, const ArchParams& arch) {
    SEPPIA_CHECK(expected_channels > 0, "inkling2 load: expected_channels must be positive");
    const weights::checkpoint::TensorInfo& t = require_tensor(bundle, role, layer, arch);
    if (t.source_container == weights::Container::gguf) {
        SEPPIA_CHECK(is_gguf_conv_shape(t.shape, expected_channels, arch.conv_k),
                     "inkling2 gguf: unexpected conv shape " + describe_dims(t.shape) + " for " +
                         t.name);
    }
    const std::vector<float> vals = seppia::weights::read_tensor_f32(bundle, t);
    const std::size_t expected =
        static_cast<std::size_t>(expected_channels) * static_cast<std::size_t>(arch.conv_k);
    SEPPIA_CHECK(vals.size() == expected, "inkling2 load: conv numel mismatch for " + t.name);
    return vals;
}

std::vector<float> read_message_queries_f32(const weights::checkpoint::Bundle& bundle,
                                            const ArchParams& arch) {
    const std::size_t loop_layers = static_cast<std::size_t>(arch.loop_layer_count());
    const std::size_t row = static_cast<std::size_t>(arch.hidden);
    std::vector<float> mq(loop_layers * 4u * row);

    if (bundle.container() == weights::Container::gguf) {
        for (std::size_t i = 0; i < loop_layers; ++i) {
            const int layer = arch.loop_start + static_cast<int>(i);
            const weights::checkpoint::TensorInfo& t =
                require_tensor(bundle, TensorRole::loop_msg_query, layer, arch);
            const std::span<const int64_t> shape = weights::squeeze_trailing_ones(t.shape, 2);
            SEPPIA_CHECK(shape.size() == 2 && shape[0] == arch.hidden && shape[1] == 4,
                         "inkling2 gguf: unexpected shape " + describe_dims(t.shape) + " for " +
                             t.name);
            const std::vector<float> vals = seppia::weights::read_tensor_f32(bundle, t);
            SEPPIA_CHECK(vals.size() == 4u * row,
                         "inkling2 gguf: loop_msg_query numel mismatch for " + t.name);
            std::copy(vals.begin(), vals.end(),
                      mq.begin() + static_cast<std::ptrdiff_t>(i * 4u * row));
        }
        return mq;
    }

    const std::vector<float> queries =
        bundle.read_f32(require_tensor(bundle, TensorRole::loop_cross_pass_queries, -1, arch).name);
    const std::vector<float> kv_queries = bundle.read_f32(
        require_tensor(bundle, TensorRole::loop_cross_pass_kv_queries, -1, arch).name);
    const std::size_t expected = loop_layers * 2u * row;
    SEPPIA_CHECK(queries.size() == expected && kv_queries.size() == expected,
                 "weights: cross-pass message queries shape mismatch");
    for (std::size_t i = 0; i < loop_layers; ++i) {
        const float* rows[4] = {
            &queries[(2u * i) * row],
            &kv_queries[(2u * i) * row],
            &kv_queries[(2u * i + 1u) * row],
            &queries[(2u * i + 1u) * row],
        };
        for (std::size_t j = 0; j < 4u; ++j) {
            std::copy(rows[j], rows[j] + row,
                      mq.begin() + static_cast<std::ptrdiff_t>((i * 4u + j) * row));
        }
    }
    return mq;
}

bool can_fuse_wproj_segments(const weights::checkpoint::Bundle& bundle,
                             std::span<const weights::checkpoint::TensorInfo* const> segs) {
    if (segs.empty() || segs[0] == nullptr) return false;
    const weights::Storage first_st = segs[0]->storage;
    if (weights::is_float_storage(first_st)) return false;
    for (std::size_t i = 1; i < segs.size(); ++i) {
        if (segs[i] == nullptr || segs[i]->storage != first_st) return false;
    }
    if (first_st == weights::Storage::nvfp4_ggml) {
        const float s0 = weights::read_gguf_nvfp4_dense_scale(bundle, segs[0]->name);
        for (std::size_t i = 1; i < segs.size(); ++i) {
            if (weights::read_gguf_nvfp4_dense_scale(bundle, segs[i]->name) != s0) return false;
        }
    }
    return true;
}

}  // namespace seppia::models::inkling2
