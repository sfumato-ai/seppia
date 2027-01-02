#include "models/common/step_plan.h"

#include "mem/pool.h"

#include <algorithm>

namespace seppia::models {

BatchStepPlan plan_batch_step(const nn::BatchRequest& req, int max_slots, int max_logits_rows,
                              bool supports_batch_trees, bool supports_device_drafts,
                              std::span<const uint8_t> row_buckets) noexcept {
    const int req_rows =
        req.verify_bucket_rows > 0
            ? req.verify_bucket_rows
            : std::max({req.total_rows, req.active_slots, req.bucket_slots, 1});
    const int clamped = std::max(1, req_rows);
    int exec_rows = 0;
    if (!row_buckets.empty()) {
        exec_rows = static_cast<int>(row_buckets.back());
        for (uint8_t bucket_rows : row_buckets) {
            if (static_cast<int>(bucket_rows) >= clamped) {
                exec_rows = static_cast<int>(bucket_rows);
                break;
            }
        }
    } else {
        exec_rows = mem::pick_verify_bucket_rows(clamped);
    }
    if (max_logits_rows > 0) exec_rows = std::min(exec_rows, max_logits_rows);
    const int req_slots = std::max({1, req.active_slots, req.bucket_slots});
    const int capture_slots =
        std::min(exec_rows, mem::pick_slot_bucket(req_slots, std::max(1, max_slots)));
    const bool use_batch_tree = req.has_batch_trees() && supports_batch_trees &&
                                capture_slots <= kernels::k_max_batch_tree_slots;
    const bool use_device_trees =
        use_batch_tree && req.dev_drafts.use_trees && req.dev_drafts.slot_trees_dev != nullptr;
    const bool use_device_drafts = !use_batch_tree && supports_device_drafts &&
                                   req.dev_drafts.tokens_dev != nullptr &&
                                   req.dev_drafts.stride_tokens > 0;

    BatchStepPlan plan{};
    plan.exec_rows = exec_rows;
    plan.capture_slots = capture_slots;
    plan.use_batch_tree = use_batch_tree;
    plan.use_device_trees = use_device_trees;
    plan.use_device_drafts = use_device_drafts;
    plan.effective_req = req;
    plan.effective_req.bucket_slots = capture_slots;
    plan.effective_req.verify_bucket_rows = req.is_spec_verify() ? exec_rows : 0;
    return plan;
}

bool fill_batch_step_host_inputs(const BatchStepPlan& plan, int32_t* host_tokens,
                                 kernels::TreeSpec* host_trees, int max_tree_nodes) noexcept {
    const nn::BatchRequest& req = plan.effective_req;
    if (host_tokens != nullptr && plan.exec_rows > 0) {
        std::fill_n(host_tokens, plan.exec_rows, 0);
        for (int b = 0; b < req.active_slots; ++b) {
            const nn::SlotInput& slot = req.slots[static_cast<std::size_t>(b)];
            const int off = slot.offset_rows;
            if (slot.slot_id < 0 || off < 0 || off >= plan.exec_rows) continue;
            host_tokens[off] = slot.token_id;
            const int draft_base = off - b;
            if (plan.use_batch_tree && static_cast<std::size_t>(b) < req.slot_trees.size()) {
                const kernels::TreeSpec& tree_spec = req.slot_trees[static_cast<std::size_t>(b)];
                const int node_count = std::min(tree_spec.num_nodes, 1 + std::max(0, slot.draft_tokens));
                for (int j = 1; j < node_count && off + j < plan.exec_rows; ++j) {
                    host_tokens[off + j] = tree_spec.tokens[j];
                }
            } else if (!(plan.use_device_drafts &&
                         static_cast<std::size_t>(b) < req.dev_drafts.slot_src_idx.size() &&
                         req.dev_drafts.slot_src_idx[static_cast<std::size_t>(b)] >= 0) &&
                       !req.draft_token_ids.empty() && slot.draft_tokens > 0) {
                for (int d = 0; d < slot.draft_tokens; ++d) {
                    const int row = off + 1 + d;
                    const int src = draft_base + d;
                    if (row >= 0 && row < plan.exec_rows && src >= 0 &&
                        static_cast<std::size_t>(src) < req.draft_token_ids.size()) {
                        host_tokens[row] = req.draft_token_ids[static_cast<std::size_t>(src)];
                    }
                }
            }
        }
    }

    if (!plan.use_batch_tree || host_trees == nullptr) return false;
    bool any_missing_dev = false;
    if (plan.use_device_trees) {
        for (int b = 0; b < plan.capture_slots; ++b) {
            if (req.dev_drafts.slot_src_idx[static_cast<std::size_t>(b)] < 0) {
                any_missing_dev = true;
                break;
            }
        }
    }
    if (plan.use_device_trees && req.slot_trees.empty() && !any_missing_dev) return false;

    const int tree_cap = std::clamp(max_tree_nodes, 1, kernels::k_max_tree_nodes);
    for (int b = 0; b < plan.capture_slots; ++b) {
        if (b < req.active_slots && static_cast<std::size_t>(b) < req.slot_trees.size()) {
            kernels::TreeSpec tree_spec = req.slot_trees[static_cast<std::size_t>(b)];
            tree_spec.tokens[0] = req.slots[static_cast<std::size_t>(b)].token_id;
            host_trees[b] = tree_spec;
        } else if (b < req.active_slots) {
            const nn::SlotInput& slot = req.slots[static_cast<std::size_t>(b)];
            const int nodes = std::clamp(1 + std::max(0, slot.draft_tokens), 1, tree_cap);
            kernels::TreeSpec linear = kernels::make_linear_tree_spec(nodes);
            linear.tokens[0] = slot.token_id;
            const int draft_base = slot.offset_rows - b;
            for (int j = 1; j < nodes; ++j) {
                const int src = draft_base + j - 1;
                linear.tokens[j] =
                    (src >= 0 && static_cast<std::size_t>(src) < req.draft_token_ids.size())
                        ? req.draft_token_ids[static_cast<std::size_t>(src)]
                        : 0;
            }
            host_trees[b] = linear;
        } else {
            host_trees[b] = kernels::make_linear_tree_spec(1);
        }
    }
    return true;
}

}  // namespace seppia::models
