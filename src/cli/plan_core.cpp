#include "cli/plan_core.h"

#include "cli/args.h"
#include "engine/options.h"
#include "models/common/dflash2_config.h"
#include "models/common/registry.h"
#include "seppia/vram.h"

#include <exception>
#include <string>

namespace seppia::cli {
namespace {

gpu::SpecPlanSummary build_spec_plan_summary(const PlanHardware& hw,
                                             const models::DetectedModel& detected,
                                             const ResolvedOptions& resolved,
                                             const models::FootprintProbeInput& probe_in,
                                             const gpu::ModelFootprint& footprint,
                                             const gpu::MemoryPlan& plan,
                                             const gpu::ResidencySummary& residency,
                                             bool has_drafter, bool drafter_dropped_for_vram) {
    draft::Settings draft_settings = resolved.options.drafter;
    if (!draft_settings.weights_path.has_value() && probe_in.drafter_path.has_value()) {
        draft_settings.weights_path = probe_in.drafter_path;
    }
    const bool has_dflash2_path =
        draft_settings.weights_path.has_value() &&
        dflash2::is_dflash2_checkpoint(*draft_settings.weights_path);
    const bool has_native_mtp =
        detected.config.has_mtp || detected.config.num_nextn_predict_layers > 0;
    const DrafterResolution drafter_res = resolve_drafter(
        resolved, detected, draft_settings, has_dflash2_path, has_native_mtp, true,
        drafter_dropped_for_vram);
    const draft::Kind drafter_kind = drafter_res.kind;
    gpu::Facts facts = hw.devices[0].facts;
    if (hw.devices[0].total_vram_bytes > 0) facts.vram_bytes = hw.devices[0].total_vram_bytes;
    const std::size_t avail_vram = hw.devices[0].cuda_free_bytes > 0
                                       ? hw.devices[0].cuda_free_bytes
                                       : facts.vram_bytes;
    const std::size_t vram_headroom = vram::sat_add(
        !plan.cards.empty()
            ? vram::sat_sub(plan.cards[0].estimated_free_vram_bytes, plan.cards[0].vram_floor_bytes)
            : std::size_t{0},
        has_drafter ? footprint.drafter_bytes : std::size_t{0});

    const AutoSpecContext spec_ctx{
        .facts = facts,
        .model = detected.config,
        .residency = residency,
        .drafter_kind = drafter_kind,
        .dflash2_path = draft_settings.weights_path,
        .has_dflash2_path = has_dflash2_path,
        .is_spill_active = plan.has_spilled_experts,
        .avail_vram_bytes = avail_vram,
        .vram_headroom_bytes = vram_headroom,
        .draft_ctx_tokens = plan.fitted_ctx_tokens,
        .probe_warning = nullptr,
        .family = detected.family,
        .drafter_budgeted_bytes = has_drafter ? footprint.drafter_bytes : std::size_t{0},
        .drafter_off_reason = drafter_res.off_reason,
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
        if (!models::has_runtime(detected.family)) {
            const std::string label = detected.arch_name.empty()
                                          ? std::string(models::name_of(detected.family))
                                          : detected.arch_name;
            err << "seppia plan: error: unsupported model architecture '" << label << "'\n";
            return 2;
        }
        const ResolvedOptions resolved =
            resolve_options(options, hw.devices[0].facts, detected.config);
        const MemoryPlanResult mem =
            plan_model_memory(resolved, detected, hw.devices, hw.host, hw.vmm_supported, true);
        models::validate_family_plan(detected.family, mem.plan, resolved.weight_policy,
                                     resolved.profile.precision.dense);
        gpu::MemoryPlan plan = mem.plan;
        plan.mem_bw_gbps = hw.devices[0].facts.mem_bw_gbps;
        if (plan.is_feasible) {
            const gpu::ResidencySummary residency =
                gpu::summarize_residency(plan, detected.config.num_layers, detected.config.experts);
            plan.resident_layers = residency.resident_layers;
            plan.total_layers = residency.total_layers;
            plan.resident_ratio = residency.resident_ratio;
            plan.spec_plan = build_spec_plan_summary(
                hw, detected, resolved, mem.probe_in, mem.footprint, plan, residency,
                mem.has_drafter, mem.drafter_dropped_for_vram);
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
