#include "models/common/spec/auto_budget.h"

#include "models/common/dflash2_config.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <string_view>

namespace seppia::draft {
namespace {

constexpr std::size_t k_vram_safety_margin_bytes = std::size_t{256} << 20;
constexpr double k_default_bw_gbps = 900.0;
constexpr double k_default_pcie_gbps = 25.0;
constexpr double k_bytes_per_gb = 1e9;

double geom_expected_tokens(double p, int draft_tokens) noexcept {
    if (draft_tokens <= 0) return 1.0;
    const double pc = std::clamp(p, 0.0, 0.99);
    double sum = 1.0;
    double pow_p = 1.0;
    for (int i = 0; i < draft_tokens; ++i) {
        pow_p *= pc;
        sum += pow_p;
    }
    return sum;
}

double effective_resident_ratio(const AutoSpecInput& in) noexcept {
    if (in.num_experts <= 1 || in.top_k <= 0) return 1.0;
    if (!in.is_spill_active && in.resident_ratio >= 0.999) return 1.0;
    return std::clamp(in.resident_ratio, 0.0, 1.0);
}

double estimate_dflash_overhead_ms(const AutoSpecInput& in, weights::DenseFormat fmt,
                                   const AutoSpecCalibration& cal) noexcept {
    const double bw = in.mem_bw_gbps > 0.0 ? in.mem_bw_gbps : k_default_bw_gbps;
    std::size_t est_bytes = in.drafter_int8_bytes;
    if (fmt == weights::DenseFormat::bf16 && in.drafter_bf16_bytes > 0) {
        est_bytes = in.drafter_bf16_bytes;
    } else if (fmt == weights::DenseFormat::int4 && in.drafter_int8_bytes > 0) {
        est_bytes = in.drafter_int8_bytes / 2u;
    }
    if (est_bytes == 0) est_bytes = std::size_t{512} << 20;
    const double draft_read_ms =
        (static_cast<double>(est_bytes) / k_bytes_per_gb) / std::max(100.0, bw) * 1000.0;
    return cal.dflash_base_overhead_ms + draft_read_ms;
}

double expected_dflash_tokens(int verify_nodes, int checkpoint_block_size,
                              const AutoSpecCalibration& cal) noexcept {
    if (verify_nodes <= 1) return 1.0;
    const int blk = std::max(2, checkpoint_block_size);
    const int single_pass_cap = std::min(verify_nodes, blk);
    const double base_lin = geom_expected_tokens(cal.linear_accept_p, single_pass_cap - 1);
    const bool uses_tree8 = (blk >= 8 && verify_nodes >= 8);
    double exp_tok = uses_tree8 ? (base_lin + cal.tree8_bonus_tokens) : base_lin;
    if (verify_nodes > blk) {
        const int extra = verify_nodes - blk;
        const double reach = std::pow(std::clamp(cal.linear_accept_p, 0.0, 0.99),
                                      static_cast<double>(blk - 1));
        double p2 = reach;
        for (int i = 0; i < extra; ++i) {
            p2 *= std::clamp(cal.cascade_pass2_p, 0.0, 0.99);
            exp_tok += p2;
        }
    }
    return exp_tok;
}

std::string_view short_format_name(weights::DenseFormat fmt, bool is_mtp) noexcept {
    if (is_mtp && (fmt == weights::DenseFormat::int4 || fmt == weights::DenseFormat::nvfp4)) {
        return "q4";
    }
    return weights::name_of(fmt);
}

}  // namespace

double expected_unique_experts(int num_experts, int top_k, int verify_nodes,
                               double skew_alpha) noexcept {
    if (num_experts <= 1 || top_k <= 0) return 0.0;
    const int k = std::clamp(top_k, 1, num_experts);
    if (verify_nodes <= 1) return static_cast<double>(k);
    const double alpha = std::clamp(skew_alpha, 0.20, 1.0);
    const double t_eff = 1.0 + std::pow(static_cast<double>(verify_nodes - 1), alpha);
    const double miss_prob = 1.0 - static_cast<double>(k) / static_cast<double>(num_experts);
    if (miss_prob <= 0.0) return static_cast<double>(num_experts);
    return static_cast<double>(num_experts) * (1.0 - std::pow(miss_prob, t_eff));
}

double estimate_verify_step_ms(const AutoSpecInput& in, int verify_nodes,
                               const AutoSpecCalibration& cal) noexcept {
    const int t = std::max(1, verify_nodes);
    const double bw_hbm = in.mem_bw_gbps > 0.0 ? std::max(100.0, in.mem_bw_gbps) : k_default_bw_gbps;
    const double bw_pcie =
        in.pcie_bw_gbps > 0.0 ? std::max(4.0, in.pcie_bw_gbps) : k_default_pcie_gbps;
    const double dense_gb = static_cast<double>(in.dense_bytes) / k_bytes_per_gb;
    const double exp_gb = static_cast<double>(in.expert_bytes) / k_bytes_per_gb;

    const double r = effective_resident_ratio(in);
    const double e_uniq = expected_unique_experts(in.num_experts, in.top_k, t, cal.skew_alpha);
    const double moe_hbm_gb = r * e_uniq * exp_gb;

    double moe_pcie_gb = 0.0;
    if (r < 0.999 && exp_gb > 0.0) {
        const double miss_frac = std::pow(1.0 - r, std::max(0.5, cal.spill_cache_beta));
        moe_pcie_gb = cal.pcie_spill_weight * miss_frac * e_uniq * exp_gb;
    }

    const double dense_eff_gb = dense_gb * (1.0 + cal.dense_tok_slope * static_cast<double>(t - 1));
    const double hbm_ms = ((dense_eff_gb + moe_hbm_gb) / bw_hbm) * 1000.0;
    const double pcie_ms = (moe_pcie_gb / bw_pcie) * 1000.0;
    const double dispatch_ms = e_uniq * cal.expert_dispatch_ms;
    return std::max(0.05, hbm_ms + pcie_ms + dispatch_ms);
}

weights::DenseFormat resolve_auto_drafter_format(const AutoSpecInput& in) noexcept {
    if (in.weight_format_explicit) return in.explicit_weight_format;
    const bool is_dflash2 =
        in.drafter_kind == Kind::dflash2 ||
        (in.drafter_kind == Kind::hybrid && in.has_dflash2_checkpoint);
    if (is_dflash2) {
        const bool spilled = in.is_spill_active || effective_resident_ratio(in) < 0.999;
        if (in.drafter_bf16_bytes > 0 || in.drafter_int8_bytes > 0) {
            return dflash2::pick_auto_dflash2_format(
                in.vram_headroom_bytes + k_vram_safety_margin_bytes, k_vram_safety_margin_bytes,
                in.drafter_bf16_bytes, in.drafter_int8_bytes, spilled, in.preferred_format);
        }
        if (spilled) return weights::DenseFormat::int4;
        if (in.vram_headroom_bytes > (std::size_t{2560} << 20) &&
            in.preferred_format == weights::DenseFormat::bf16) {
            return weights::DenseFormat::bf16;
        }
        if (in.vram_headroom_bytes > (std::size_t{900} << 20)) {
            return weights::DenseFormat::int8;
        }
        return weights::DenseFormat::int4;
    }
    if (in.drafter_kind == Kind::mtp ||
        (in.drafter_kind == Kind::hybrid && !in.has_dflash2_checkpoint)) {
        return weights::DenseFormat::int4;
    }
    return in.preferred_format;
}

std::string format_auto_spec_summary(const AutoSpecInput& in, const AutoSpecPlan& plan) {
    const char* const mode_tag = plan.is_auto ? "auto" : "user";
    if (in.drafter_kind == Kind::none) return {};
    if (in.drafter_kind == Kind::suffix) {
        return std::string("Suffix (") + mode_tag + ")";
    }
    const bool is_dflash2 =
        in.drafter_kind == Kind::dflash2 ||
        (in.drafter_kind == Kind::hybrid && in.has_dflash2_checkpoint);
    if (is_dflash2) {
        const bool tree = (in.checkpoint_block_size >= 8 && plan.max_verify_nodes >= 8);
        std::string out = tree ? "Tree-DFlash2 (" : "DFlash2 (";
        out.append(short_format_name(plan.drafter_format, false));
        out.append(" · T<=");
        out.append(std::to_string(plan.max_verify_nodes));
        out.push_back(' ');
        out.append(mode_tag);
        out.push_back(')');
        if (in.drafter_kind == Kind::hybrid) out.append(" + Suffix");
        return out;
    }
    if (in.drafter_kind == Kind::mtp ||
        (in.drafter_kind == Kind::hybrid && !in.has_dflash2_checkpoint)) {
        std::string out =
            (in.drafter_kind == Kind::hybrid) ? "Adaptive MTP-" : "MTP-";
        out.append(std::to_string(std::max(1, plan.initial_mtp_depth)));
        out.append(" (");
        out.append(short_format_name(plan.drafter_format, true));
        out.append(" · ");
        out.append(mode_tag);
        out.push_back(')');
        if (in.drafter_kind == Kind::hybrid) out.append(" + Suffix");
        return out;
    }
    std::string out(name_of(in.drafter_kind));
    out.append(" (");
    out.append(mode_tag);
    out.push_back(')');
    return out;
}

AutoSpecPlan solve_auto_spec_budget(const AutoSpecInput& in, const AutoSpecCalibration& cal) {
    AutoSpecPlan plan{};
    plan.is_auto =
        !in.drafter_kind_explicit && !in.weight_format_explicit && !in.max_tokens_explicit;
    plan.drafter_format = resolve_auto_drafter_format(in);

    if (in.drafter_kind == Kind::none) {
        plan.max_verify_nodes = 1;
        plan.initial_mtp_depth = 0;
        plan.summary_label = format_auto_spec_summary(in, plan);
        return plan;
    }

    const int model_cap = std::clamp(in.model_max_verify_nodes > 0 ? in.model_max_verify_nodes : 16,
                                     2, 16);
    const int mtp_cap = std::clamp(in.model_max_mtp_depth > 0 ? in.model_max_mtp_depth : 3, 1, 4);

    const bool is_dflash2 =
        in.drafter_kind == Kind::dflash2 ||
        (in.drafter_kind == Kind::hybrid && in.has_dflash2_checkpoint);
    const bool is_mtp =
        in.drafter_kind == Kind::mtp ||
        (in.drafter_kind == Kind::hybrid && !in.has_dflash2_checkpoint);

    if (is_dflash2) {
        const int blk = std::clamp(in.checkpoint_block_size > 0 ? in.checkpoint_block_size : 8, 2, 16);
        const int upper_t = std::min(model_cap, std::max(blk, 8));
        if (in.max_tokens_explicit && in.explicit_max_tokens > 0) {
            plan.max_verify_nodes = std::clamp(in.explicit_max_tokens + 1, 2, model_cap);
        } else {
            const double draft_ms = estimate_dflash_overhead_ms(in, plan.drafter_format, cal);
            constexpr std::array<int, 8> k_candidates = {2, 3, 4, 5, 6, 8, 12, 16};
            int best_t = std::min(8, upper_t);
            double best_tps = -1.0;
            const bool is_spilled = in.is_spill_active || effective_resident_ratio(in) < 0.999;
            for (int t : k_candidates) {
                if (t > model_cap) continue;
                if (t > blk && (in.num_experts > 1 || is_spilled || blk < 8)) continue;
                const double extra_draft = (t > blk) ? (draft_ms * cal.cascade_draft_ratio) : 0.0;
                const double total_ms = estimate_verify_step_ms(in, t, cal) + draft_ms + extra_draft;
                const double exp_tok = expected_dflash_tokens(t, blk, cal);
                const double tps = exp_tok / std::max(0.05, total_ms);
                if (tps > best_tps) {
                    best_tps = tps;
                    best_t = t;
                }
            }
            if (in.vram_total_bytes > 0 && in.vram_total_bytes <= (std::size_t{16} << 30) &&
                in.num_experts > 1 && best_t > 6) {
                best_t = 6;
            }
            plan.max_verify_nodes = std::clamp(best_t, 2, model_cap);
        }
        plan.initial_mtp_depth = 0;
        plan.summary_label = format_auto_spec_summary(in, plan);
        return plan;
    }

    if (is_mtp) {
        if (in.max_tokens_explicit && in.explicit_max_tokens > 0) {
            plan.initial_mtp_depth = std::clamp(in.explicit_max_tokens, 1, mtp_cap);
        } else {
            const double bw_scale =
                k_default_bw_gbps /
                std::max(200.0, in.mem_bw_gbps > 0.0 ? in.mem_bw_gbps : k_default_bw_gbps);
            const double mtp_step_ms = cal.mtp_step_overhead_ms * bw_scale;
            int best_kd = std::min(2, mtp_cap);
            double best_tps = -1.0;
            for (int kd = 1; kd <= mtp_cap; ++kd) {
                const double verify_ms = estimate_verify_step_ms(in, kd + 1, cal);
                const double total_ms = verify_ms + static_cast<double>(kd) * mtp_step_ms;
                const double exp_tok = geom_expected_tokens(cal.mtp_accept_p, kd);
                const double tps = exp_tok / std::max(0.05, total_ms);
                if (tps > best_tps) {
                    best_tps = tps;
                    best_kd = kd;
                }
            }
            plan.initial_mtp_depth = best_kd;
        }
        const int adaptive_cap =
            (!in.max_tokens_explicit && plan.initial_mtp_depth >= 2) ? mtp_cap : plan.initial_mtp_depth;
        plan.max_verify_nodes = std::clamp(adaptive_cap + 1, 2, model_cap);
        plan.summary_label = format_auto_spec_summary(in, plan);
        return plan;
    }

    plan.max_verify_nodes =
        (in.max_tokens_explicit && in.explicit_max_tokens > 0)
            ? std::clamp(in.explicit_max_tokens + 1, 2, model_cap)
            : model_cap;
    plan.initial_mtp_depth = 0;
    plan.summary_label = format_auto_spec_summary(in, plan);
    return plan;
}

}  // namespace seppia::draft
