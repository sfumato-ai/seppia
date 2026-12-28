#pragma once

#include "weights/io/checkpoint.h"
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

ArchParams resolve_arch(const weights::checkpoint::Bundle& bundle, const ModelConfig& cfg);

EmbeddingShape embedding_shape(const weights::checkpoint::TensorInfo& src,
                               const ArchParams& arch = ArchParams::production());
lora::Stack open_adapters(const weights::checkpoint::Bundle& bundle, int embed_rows,
                          std::span<const lora::File> files,
                          const ArchParams& arch = ArchParams::production());

const weights::checkpoint::TensorInfo* find_tensor(const weights::checkpoint::Bundle& bundle,
                                          seppia::model::TensorRole role, int layer = -1,
                                          const ArchParams& arch = ArchParams::production());
const weights::checkpoint::TensorInfo& require_tensor(const weights::checkpoint::Bundle& bundle,
                                             seppia::model::TensorRole role, int layer = -1,
                                             const ArchParams& arch = ArchParams::production());

std::vector<float> read_role_f32(const weights::checkpoint::Bundle& bundle,
                                 seppia::model::TensorRole role, int layer = -1,
                                 const ArchParams& arch = ArchParams::production());
std::vector<float> read_rel_proj_f32(const weights::checkpoint::Bundle& bundle, int layer,
                                     const ArchParams& arch = ArchParams::production());
std::vector<float> read_sconv_static_f32(const weights::checkpoint::Bundle& bundle,
                                         seppia::model::TensorRole role, int layer,
                                         const ArchParams& arch = ArchParams::production());
std::vector<float> read_sconv_weight_f32(const weights::checkpoint::Bundle& bundle,
                                         seppia::model::TensorRole role, int layer,
                                         int expected_channels,
                                         const ArchParams& arch = ArchParams::production());
std::vector<float> read_message_queries_f32(const weights::checkpoint::Bundle& bundle,
                                            const ArchParams& arch = ArchParams::production());
bool can_fuse_wproj_segments(const weights::checkpoint::Bundle& bundle,
                             std::span<const weights::checkpoint::TensorInfo* const> segs);

}  // namespace seppia::models::inkling2
