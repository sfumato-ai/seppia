#pragma once

#include "core/checkpoint.h"
#include "models/qwen4/tp_plan.h"
#include "seppia/model_config.h"

#include <cstdint>
#include <string>

namespace seppia::models::qwen4 {

// layout: gathers the rows (and input columns of row-parallel projections) one rank keeps out
// of a GGUF tensor and swaps them into the bundle; absent tensors are skipped.
void gather_tensor(checkpoint::Bundle& bundle, const std::string& name, std::int64_t rows,
                   const Spans& row_spans, const Spans& col_spans = {});

// layout: rewrites every split tensor of a Qwen4 GGUF bundle to `shard`; routed experts, norms,
// hyper-connections, router, embedding and lm_head stay whole.
void apply_tp_shard(checkpoint::Bundle& bundle, const TpGeometry& g, const TpShard& shard,
                    int num_layers);

ModelConfig tp_local_config(const ModelConfig& global, const TpShard& shard) noexcept;

}  // namespace seppia::models::qwen4
