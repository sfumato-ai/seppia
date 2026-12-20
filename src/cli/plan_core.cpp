#include "cli/plan_core.h"

#include "cli/args.h"
#include "engine/options.h"
#include "models/common/dflash2_config.h"
#include "models/common/registry.h"

#include <exception>
#include <string>

namespace seppia::cli {
namespace {

draft::Kind default_drafter_for_family(const models::DetectedModel& detected) noexcept {
    switch (detected.family) {
        case models::ArchFamily::inkling2:
            return draft::Kind::dspark;
        case models::ArchFamily::qwen35:
            return detected.config.has_mtp ? draft::Kind::hybrid : draft::Kind::none;
        case models::ArchFamily::qwen4:
        case models::ArchFamily::nemochonk:
            return detected.config.has_mtp ? draft::Kind::mtp : draft::Kind::none;
        case models::ArchFamily::deepseek:
            return detected.config.has_mtp ? draft::Kind::dspark : draft::Kind::none;
        case models::ArchFamily::qwen3:
        case models::ArchFamily::llama:
        case models::ArchFamily::gemma:
        case models::ArchFamily::unknown:
            return draft::Kind::none;
    }
    return draft::Kind::none;
}

draft::Kind resolve_plan_drafter_kind(const ResolvedOptions& resolved,
                                      const models::DetectedModel& detected,
                                      bool has_dflash2_path) noexcept {
    const std::optional<draft::Kind> requested = resolved.options.overrides.drafter;
    draft::Kind kind = requested.value_or(resolved.profile.drafter);
    if (!requested.has_value() && kind != draft::Kind::none) {
        if (has_dflash2_path) {
            kind = resolved.options.drafter.has_dflash2_suffix ? draft::Kind::hybrid
                                                               : draft::Kind::dflash2;
        } else {
            const draft::Kind family_default = default_drafter_for_family(detected);
            if (family_default != draft::Kind::none) {
                kind = family_default;
            } else if (kind == draft::Kind::dspark || kind == draft::Kind::hybrid ||
                       kind == draft::Kind::mtp) {
                kind = draft::Kind::none;
            }
        }
    }
    if (resolved.options.drafter.suffix_corpus_path.has_value() &&
        (kind == draft::Kind::dflash2 || kind == draft::Kind::dspark ||
         kind == draft::Kind::mtp)) {
        kind = draft::Kind::hybrid;
    }
    return kind;
}

gpu::SpecPlanSummary build_spec_plan_summary(const PlanHardware& hw,
                                             const models::DetectedModel& detected,
                                             const ResolvedOptions& resolved,
                                             const models::FootprintProbeInput& probe_in,
                                             const gpu::MemoryPlan& plan,
                                             const gpu::ResidencySummary& residency) {
    const bool has_dflash2_path =
        probe_in.drafter_path.has_value() && dflash2::is_dflash2_checkpoint(*probe_in.drafter_path);
    const draft::Kind drafter_kind =
        resolve_plan_drafter_kind(resolved, detected, has_dflash2_path);
    gpu::Facts facts = hw.devices[0].facts;
    if (hw.devices[0].total_vram_bytes > 0) facts.vram_bytes = hw.devices[0].total_vram_bytes;
    const std::size_t avail_vram = hw.devices[0].cuda_free_bytes > 0
                                       ? hw.devices[0].cuda_free_bytes
                                       : facts.vram_bytes;
    const std::size_t vram_headroom =
        !plan.cards.empty() ? plan.cards[0].estimated_free_vram_bytes : std::size_t{0};

    const AutoSpecContext spec_ctx{
        .facts = facts,
        .model = detected.config,
        .residency = residency,
        .drafter_kind = drafter_kind,
        .dflash2_path = probe_in.drafter_path,
        .has_dflash2_path = has_dflash2_path,
        .is_spill_active = plan.has_spilled_experts,
        .avail_vram_bytes = avail_vram,
        .vram_headroom_bytes = vram_headroom,
        .draft_ctx_tokens = plan.fitted_ctx_tokens,
        .probe_warning = nullptr,
    };
    const draft::AutoSpecPlan spec = plan_auto_spec(resolved, plan, spec_ctx);
    return gpu::SpecPlanSummary{
        .is_auto = spec.is_auto,
        .kind = drafter_kind,
        .max_verify_nodes = spec.max_verify_nodes,
        .initial_mtp_depth = spec.initial_mtp_depth,
        .drafter_format = spec.drafter_format,
        .label = spec.summary_label,
    };
}

}  // namespace

int run_plan_options(const Options& options, bool as_json, const PlanHardwareProbe& probe_hw,
                     std::ostream& out, std::ostream& err) {
    try {
        validate_options(options);
        if (options.model_path.empty()) {
            err << "seppia plan: error: MODEL path is required\n";
            return 2;
        }
        if (!probe_hw) {
            err << "seppia plan: error: hardware probe unavailable\n";
            return 2;
        }
        const PlanHardware hw = probe_hw(options);
        if (hw.devices.empty()) {
            err << "seppia plan: error: no GPU devices detected\n";
            return 2;
        }
        const models::DetectedModel detected = models::detect_model(options.model_path);
        const ResolvedOptions resolved =
            resolve_options(options, hw.devices[0].facts, detected.config);
        const bool has_drafter = resolved.profile.drafter != draft::Kind::none;
        models::FootprintProbeInput probe_in =
            build_footprint_probe_input(resolved, detected, has_drafter);
        probe_in.facts = hw.devices[0].facts;
        const gpu::ModelFootprint footprint = models::probe_footprint(detected, probe_in);
        const bool eff_drafter =
            has_drafter && has_attachable_drafter(resolved, detected, probe_in, footprint);
        gpu::PlanRequest req = build_plan_request(resolved, eff_drafter);
        if (req.kv_grow && !hw.vmm_supported) req.kv_grow = false;
        gpu::MemoryPlan plan = gpu::plan_memory(hw.devices, hw.host, footprint, req);
        plan.mem_bw_gbps = hw.devices[0].facts.mem_bw_gbps;
        if (plan.is_feasible) {
            const gpu::ResidencySummary residency =
                gpu::summarize_residency(plan, detected.config.num_layers, detected.config.experts);
            plan.resident_layers = residency.resident_layers;
            plan.total_layers = residency.total_layers;
            plan.resident_ratio = residency.resident_ratio;
            plan.spec_plan =
                build_spec_plan_summary(hw, detected, resolved, probe_in, plan, residency);
        } else {
            plan.resident_layers = 0;
            plan.total_layers = 0;
            plan.resident_ratio = 0.0;
        }
        out << gpu::format_plan(plan, as_json) << "\n";
        if (!plan.is_feasible) {
            if (!as_json) err << "seppia plan: infeasible: " << plan.reject_reason << "\n";
            return 2;
        }
        return 0;
    } catch (const std::exception& e) {
        err << "seppia plan: error: " << e.what() << "\n";
        return 2;
    }
}

int run_plan(int argc, char** argv, PlanHardwareProbe probe_hw, std::ostream& out,
             std::ostream& err) {
    EngineFlags ef;
    bool as_json = false;
    ArgParser ap("seppia plan",
                 "Dry-run GPU/RAM/NVMe memory planner (reads checkpoint headers only).");
    add_engine_flags(ap, ef);
    ap.section("plan options");
    ap.flag("--json", "emit machine-readable JSON memory plan", &as_json);
    try {
        ap.parse_or_throw(argc, argv);
    } catch (const HelpRequested& h) {
        out << ap.help(h.all);
        return 0;
    } catch (const ArgError& e) {
        err << ap.usage() << "seppia plan: error: " << e.what() << "\n";
        return 2;
    }
    try {
        const Options opt = build_engine_options(ap, ef);
        return run_plan_options(opt, as_json, probe_hw, out, err);
    } catch (const std::exception& e) {
        err << "seppia plan: error: " << e.what() << "\n";
        return 2;
    }
}

}  // namespace seppia::cli
