#pragma once

#include "seppia/draft.h"
#include "seppia/weights.h"

#include <cstddef>
#include <string>

namespace seppia::draft {

struct AutoSpecCalibration {
    double skew_alpha = 0.86;
    double spill_cache_beta = 2.95;
    double pcie_spill_weight = 0.35;
    double expert_dispatch_ms = 0.015;
    double dense_tok_slope = 0.006;
    double linear_accept_p = 0.64;
    double tree8_bonus_tokens = 0.22;
    double cascade_pass2_p = 0.54;
    double cascade_draft_ratio = 0.65;
    double mtp_accept_p = 0.58;
    double mtp_step_overhead_ms = 0.55;
    double dflash_base_overhead_ms = 0.85;
};

inline constexpr AutoSpecCalibration k_default_auto_spec_calibration{};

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
    int model_max_verify_nodes = 16;
    int model_max_mtp_depth = 3;
    std::size_t drafter_bf16_bytes = 0;
    std::size_t drafter_int8_bytes = 0;
    weights::DenseFormat preferred_format = weights::DenseFormat::bf16;

    bool drafter_kind_explicit = false;
    bool weight_format_explicit = false;
    weights::DenseFormat explicit_weight_format = weights::DenseFormat::bf16;
    bool max_tokens_explicit = false;
    int explicit_max_tokens = 0;
};

struct AutoSpecPlan {
    int max_verify_nodes = 8;
    int initial_mtp_depth = 2;
    weights::DenseFormat drafter_format = weights::DenseFormat::bf16;
    bool is_auto = true;
    std::string summary_label;
};

double expected_unique_experts(int num_experts, int top_k, int verify_nodes,
                               double skew_alpha = k_default_auto_spec_calibration.skew_alpha) noexcept;

double estimate_verify_step_ms(
    const AutoSpecInput& in, int verify_nodes,
    const AutoSpecCalibration& cal = k_default_auto_spec_calibration) noexcept;

weights::DenseFormat resolve_auto_drafter_format(const AutoSpecInput& in) noexcept;

std::string format_auto_spec_summary(const AutoSpecInput& in, const AutoSpecPlan& plan);

AutoSpecPlan solve_auto_spec_budget(
    const AutoSpecInput& in, const AutoSpecCalibration& cal = k_default_auto_spec_calibration);

}  // namespace seppia::draft
