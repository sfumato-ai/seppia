#pragma once

#include "seppia/draft.h"
#include "seppia/weights.h"

#include <cstddef>
#include <string>

namespace seppia::draft {

struct AutoSpecInput {
    double mem_bw_gbps = 0.0;
    double pcie_bw_gbps = 25.0;
    std::size_t vram_total_bytes = 0;
    std::size_t vram_headroom_bytes = 0;

    int num_experts = 0;
    int top_k = 0;
    std::size_t expert_bytes = 0;
    std::size_t dense_bytes = 0;
    double resident_ratio = 1.0;
    bool is_spill_active = false;

    Kind drafter_kind = Kind::none;
    bool has_dflash2_checkpoint = false;
    int checkpoint_block_size = 8;
    int max_dflash2_cascade_passes = 1;
    int model_max_verify_nodes = 16;
    int model_max_mtp_depth = 3;
    std::size_t drafter_bf16_bytes = 0;
    std::size_t drafter_int8_bytes = 0;
    std::size_t drafter_budgeted_bytes = 0;
    weights::DenseFormat preferred_format = weights::DenseFormat::bf16;

    bool drafter_kind_explicit = false;
    bool weight_format_explicit = false;
    weights::DenseFormat explicit_weight_format = weights::DenseFormat::bf16;
    bool max_tokens_explicit = false;
    int explicit_max_tokens = 0;
    std::string off_reason;
};

struct AutoSpecPlan {
    int max_verify_nodes = 8;
    int initial_mtp_depth = 2;
    weights::DenseFormat drafter_format = weights::DenseFormat::bf16;
    bool is_auto = true;
    std::string summary_label;
};

weights::DenseFormat resolve_auto_drafter_format(const AutoSpecInput& in) noexcept;

std::string format_auto_spec_summary(const AutoSpecInput& in, const AutoSpecPlan& plan);

AutoSpecPlan solve_auto_spec_budget(const AutoSpecInput& in);

}  // namespace seppia::draft
