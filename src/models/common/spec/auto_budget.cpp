#include "models/common/spec/auto_budget.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>

namespace seppia::draft {
namespace {

constexpr std::size_t k_drafter_fit_margin_bytes = std::size_t{256} << 20;
constexpr std::size_t k_drafter_scratch_margin_bytes = std::size_t{64} << 20;
constexpr std::size_t k_fallback_bf16_bytes = std::size_t{1792} << 20;
constexpr std::size_t k_fallback_int8_bytes = std::size_t{640} << 20;

std::string_view short_format_name(weights::DenseFormat fmt, bool is_mtp) noexcept {
    if (is_mtp && (fmt == weights::DenseFormat::int4 || fmt == weights::DenseFormat::nvfp4)) {
        return "q4";
    }
    return weights::name_of(fmt);
}

}  // namespace

weights::DenseFormat resolve_auto_drafter_format(const AutoSpecInput& in) noexcept {
    if (in.weight_format_explicit) return in.explicit_weight_format;
    const bool is_dflash2 =
        in.drafter_kind == Kind::dflash2 ||
        (in.drafter_kind == Kind::hybrid && in.has_dflash2_checkpoint);
    if (is_dflash2) {
        const auto fits = [&](std::size_t weight_bytes, std::size_t margin_bytes) noexcept {
            return weight_bytes > 0 && in.vram_headroom_bytes >= weight_bytes &&
                   (in.vram_headroom_bytes - weight_bytes) >= margin_bytes;
        };
        const std::size_t bf16_bytes =
            in.drafter_bf16_bytes > 0 ? in.drafter_bf16_bytes : k_fallback_bf16_bytes;
        const std::size_t int8_bytes =
            in.drafter_int8_bytes > 0 ? in.drafter_int8_bytes : k_fallback_int8_bytes;
        const std::size_t int8_margin =
            in.drafter_budgeted_bytes > 0 ? k_drafter_scratch_margin_bytes
                                          : k_drafter_fit_margin_bytes;
        if (in.preferred_format == weights::DenseFormat::bf16 &&
            fits(bf16_bytes, k_drafter_fit_margin_bytes)) {
            return weights::DenseFormat::bf16;
        }
        if (in.preferred_format != weights::DenseFormat::int4 && fits(int8_bytes, int8_margin)) {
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
    if (in.drafter_kind == Kind::none) {
        if (!in.off_reason.empty()) {
            return "off (" + in.off_reason + ")";
        }
        return {};
    }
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
        std::string out = (in.drafter_kind == Kind::hybrid) ? "Adaptive MTP-" : "MTP-";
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

AutoSpecPlan solve_auto_spec_budget(const AutoSpecInput& in) {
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

    const int model_cap =
        std::clamp(in.model_max_verify_nodes > 0 ? in.model_max_verify_nodes : 16, 2, 16);
    const int mtp_cap =
        std::clamp(in.model_max_mtp_depth > 0 ? in.model_max_mtp_depth : 3, 1, model_cap - 1);

    const bool is_dflash2 =
        in.drafter_kind == Kind::dflash2 ||
        (in.drafter_kind == Kind::hybrid && in.has_dflash2_checkpoint);
    const bool is_mtp =
        in.drafter_kind == Kind::mtp ||
        (in.drafter_kind == Kind::hybrid && !in.has_dflash2_checkpoint);

    if (is_dflash2) {
        const int blk =
            std::clamp(in.checkpoint_block_size > 0 ? in.checkpoint_block_size : 8, 2, 16);
        if (in.max_tokens_explicit && in.explicit_max_tokens > 0) {
            plan.max_verify_nodes = std::clamp(in.explicit_max_tokens + 1, 2, model_cap);
        } else {
            const int passes = std::max(1, in.max_dflash2_cascade_passes);
            plan.max_verify_nodes =
                std::clamp(std::min(blk * passes, model_cap), 2, model_cap);
        }
        plan.initial_mtp_depth = 0;
        plan.summary_label = format_auto_spec_summary(in, plan);
        return plan;
    }

    if (is_mtp) {
        if (in.max_tokens_explicit && in.explicit_max_tokens > 0) {
            plan.initial_mtp_depth = std::clamp(in.explicit_max_tokens, 1, mtp_cap);
            plan.max_verify_nodes = std::clamp(plan.initial_mtp_depth + 1, 2, model_cap);
        } else {
            plan.initial_mtp_depth = std::min(2, mtp_cap);
            plan.max_verify_nodes = std::clamp(mtp_cap + 1, 2, model_cap);
        }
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
