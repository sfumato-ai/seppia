#pragma once

#include "seppia/draft.h"
#include "seppia/weights.h"

#include <span>
#include <string>

namespace seppia::draft {

struct AutoSpecInput {
    Kind drafter_kind = Kind::none;
    bool has_dflash2_checkpoint = false;
    int checkpoint_block_size = 8;
    int max_dflash2_cascade_passes = 1;
    bool allow_tree = true;
    int model_max_verify_nodes = 16;
    int model_max_mtp_depth = 3;
    weights::DenseFormat drafter_format = weights::DenseFormat::bf16;

    bool drafter_kind_explicit = false;
    bool weight_format_explicit = false;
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

std::span<const weights::DenseFormat> dflash2_formats(weights::DenseFormat preferred,
                                                      bool explicit_format) noexcept;

std::string format_auto_spec_summary(const AutoSpecInput& in, const AutoSpecPlan& plan);

AutoSpecPlan solve_auto_spec_budget(const AutoSpecInput& in);

}  // namespace seppia::draft
