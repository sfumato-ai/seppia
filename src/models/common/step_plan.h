#pragma once

#include "kernels/common/tree_spec.h"
#include "nn/batch.h"

#include <cstdint>
#include <span>

namespace seppia::models {

struct BatchStepPlan {
    int exec_rows = 1;
    int capture_slots = 1;
    bool use_batch_tree = false;
    bool use_device_trees = false;
    bool use_device_drafts = false;
    nn::BatchRequest effective_req{};
};

BatchStepPlan plan_batch_step(const nn::BatchRequest& req, int max_slots, int max_logits_rows,
                              bool supports_batch_trees, bool supports_device_drafts,
                              std::span<const uint8_t> row_buckets = {}) noexcept;

bool fill_batch_step_host_inputs(const BatchStepPlan& plan, int32_t* host_tokens,
                                 kernels::TreeSpec* host_trees, int max_tree_nodes) noexcept;

}  // namespace seppia::models
