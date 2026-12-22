#pragma once

#include "core/checkpoint.h"
#include "models/inkling2/arch.h"
#include "models/inkling2/names.h"

#include <span>
#include <string_view>
#include <vector>

namespace seppia::models::inkling2 {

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
