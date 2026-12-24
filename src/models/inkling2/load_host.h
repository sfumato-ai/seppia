#pragma once

#include "core/checkpoint.h"
#include "models/inkling2/arch.h"
#include "models/inkling2/names.h"

#include <span>
#include <string_view>
#include <vector>

namespace seppia::models::inkling2 {

struct EmbeddingShape {
    std::size_t row_bytes;
    int rows;
};

EmbeddingShape embedding_shape(const checkpoint::TensorInfo& src);
lora::Stack open_adapters(const checkpoint::Bundle& bundle, int embed_rows, lora::AdapterFiles files);

const checkpoint::TensorInfo* find_tensor(const checkpoint::Bundle& bundle,
                                          seppia::model::TensorRole role, int layer = -1);
const checkpoint::TensorInfo& require_tensor(const checkpoint::Bundle& bundle,
                                             seppia::model::TensorRole role, int layer = -1);

std::vector<float> read_role_f32(const checkpoint::Bundle& bundle,
                                 seppia::model::TensorRole role, int layer = -1);
std::vector<float> read_rel_proj_f32(const checkpoint::Bundle& bundle, int layer);
std::vector<float> read_sconv_static_f32(const checkpoint::Bundle& bundle,
                                         seppia::model::TensorRole role, int layer);
std::vector<float> read_sconv_weight_f32(const checkpoint::Bundle& bundle,
                                         seppia::model::TensorRole role, int layer,
                                         int expected_channels);
std::vector<float> read_message_queries_f32(const checkpoint::Bundle& bundle);
bool can_fuse_wproj_segments(const checkpoint::Bundle& bundle,
                             std::span<const checkpoint::TensorInfo* const> segs);

}  // namespace seppia::models::inkling2
