#include "cli/plan_format.h"

#include "core/os.h"
#include "core/parse.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <string>
#include <utility>

namespace seppia::cli {
namespace {

nlohmann::ordered_json layout_record(const gpu::MemoryPlan& plan, std::string_view stage,
                                     uint64_t generation) {
    using Json = nlohmann::ordered_json;
    const gpu::PoolConfig& pool = plan.pool;
    Json shape{{"ctx_tokens", pool.ctx_tokens},
               {"kv_format", kv::name_of(plan.resolved_kv_format)},
               {"prefill_chunk_tokens", pool.prefill_chunk_tokens},
               {"pool_slots", pool.max_slots},
               {"checkpoint_slots", pool.checkpoint_slots},
               {"verify_rows", pool.max_spec_verify_rows},
               {"neural_slots", pool.neural_slots},
               {"suffix_slots", pool.suffix_slots},
               {"mapped_pages", pool.initial_kv_pages},
               {"reserved_pages", pool.reserved_kv_pages},
               {"expert_slots", Json::array()},
               {"fetch_slots", Json::array()},
               {"layer_ids", Json::array()},
               {"vram_budget_bytes",
                plan.vram_budget_bytes ? Json(*plan.vram_budget_bytes) : Json(nullptr)}};
    for (const gpu::LayerExpertPlan& layer : plan.expert_layers) {
        shape["layer_ids"].push_back(layer.layer);
        shape["expert_slots"].push_back(layer.primary_vram_slots);
        shape["fetch_slots"].push_back(layer.fetch_scratch_slots);
    }
    return {{"stage", stage},
            {"generation", generation},
            {"source_id", os::hex_u64(plan.source_id)},
            {"snapshot_id", plan.snapshot_id},
            {"shape", std::move(shape)},
            {"adjustment", plan.is_feasible ? plan.adjustment : plan.reject_reason},
            {"completion",
             plan.has_unresolved_costs ? "unresolved" : (generation ? "acquired" : "preview")}};
}

}  // namespace

std::string format_plan(const gpu::MemoryPlan& plan, bool as_json) {
    using gpu::CardAllocation;
    using gpu::LayerExpertPlan;
    using gpu::SpecPlanSummary;
    using parse::format_gib;
    using parse::format_mib;

    if (as_json) {
        nlohmann::ordered_json json;
        json["is_feasible"] = plan.is_feasible;
        json["layout_v1"] = layout_record(plan, "preview", 0);
        if (plan.drafter_placement) {
            const draft::Placement& draft = *plan.drafter_placement;
            json["drafter_placement"] = {{"format", weights::name_of(draft.format)},
                                         {"codebook_format", weights::name_of(draft.codebook_format)},
                                         {"host_codebooks", draft.host_codebooks},
                                         {"compact_tier", draft.compact_tier},
                                         {"full_ring_cap", draft.full_ring_cap},
                                         {"device_bytes", draft.device_bytes},
                                         {"load_peak_bytes", draft.load_peak_bytes},
                                         {"pinned_host_bytes", draft.pinned_host_bytes},
                                         {"neural_slot_bytes", draft.neural_slot_bytes},
                                         {"max_neural_slots", draft.max_neural_slots}};
        }
        json["reject_reason"] = plan.reject_reason;
        json["resolved_kv_format"] = kv::name_of(plan.resolved_kv_format);
        json["is_embed_host"] = plan.is_embed_host;
        json["dense_fp8_repack"] = plan.dense_fp8_repack;
        json["dense_fp8_repack_bytes"] = plan.dense_fp8_repack_bytes;
        json["vision_mode"] = gpu::name_of(plan.vision_mode);
        json["fitted_ctx_tokens"] = plan.fitted_ctx_tokens;
        json["mem_bw_gbps"] = plan.mem_bw_gbps;
        int elastic_layers = 0;
        for (const LayerExpertPlan& layer : plan.expert_layers) {
            if (layer.is_elastic) ++elastic_layers;
        }
        json["resident_layers"] = plan.resident_layers;
        json["total_layers"] = plan.total_layers;
        json["resident_ratio"] = plan.resident_ratio;
        json["elastic_layers"] = elastic_layers;
        json["expert_ram_bytes"] = plan.expert_ram_bytes;
        json["expert_mmap_bytes"] = plan.expert_mmap_bytes;
        json["expert_disjoint_host_bytes"] = plan.expert_disjoint_host_bytes;
        json["expert_backing"] = gpu::name_of(plan.expert_backing);
        json["lm_head_q6"] = plan.lm_head_q6;
        json["resolved_ple_io"] = seppia::name_of(plan.resolved_ple_io);
        json["ple_host_ram_bytes"] = plan.ple_host_ram_bytes;
        json["kv_reserved_pages"] = plan.kv_reserved_pages;
        json["kv_initial_mapped_pages"] = plan.kv_initial_mapped_pages;
        json["kv_floor_pages"] = plan.kv_floor_pages;
        json["resident_pages"] = plan.resident_pages;
        json["kv_resident_disable_reason"] = gpu::name_of(plan.kv_resident_disable_reason);
        json["kv_elastic_reclaimable_bytes"] = plan.kv_elastic_reclaimable_bytes;
        json["checkpoint_slots"] = plan.pool.checkpoint_slots;
        json["recommended_max_slots"] = plan.recommended_max_slots;
        json["host_kv_budget_bytes"] = plan.host_kv_budget_bytes;
        json["host_kv_disable_reason"] = gpu::name_of(plan.host_kv_disable_reason);
        json["is_wddm"] = plan.is_wddm;
        json["vmm_ram_parking"] = plan.vmm_ram_parking;
        json["host_pin_limit_bytes"] = plan.host_pin_limit_bytes;
        json["runtime_pin_overhead_bytes"] = plan.runtime_pin_overhead_bytes;
        json["resolved_spill_mode"] = seppia::name_of(plan.resolved_spill_mode);
        json["has_spilled_experts"] = plan.has_spilled_experts;
        json["spill_mode_fallback_reason"] = plan.spill_mode_fallback_reason;

        if (plan.spec_plan) {
            const SpecPlanSummary& spec = *plan.spec_plan;
            json["spec"] = {{"kind", std::string(draft::name_of(spec.kind))},
                            {"is_auto", spec.is_auto},
                            {"max_verify_nodes", spec.max_verify_nodes},
                            {"initial_mtp_depth", spec.initial_mtp_depth},
                            {"drafter_format", std::string(weights::name_of(spec.drafter_format))},
                            {"summary", spec.label}};
        }

        nlohmann::ordered_json cards_json = nlohmann::ordered_json::array();
        for (const CardAllocation& card : plan.cards) {
            cards_json.push_back({{"device_id", card.device_id},
                                  {"vram_floor_bytes", card.vram_floor_bytes},
                                  {"static_weights_bytes", card.static_weights_bytes},
                                  {"expert_vram_bytes", card.expert_vram_bytes},
                                  {"kv_reserved_bytes", card.kv_reserved_bytes},
                                  {"kv_initial_mapped_bytes", card.kv_initial_mapped_bytes},
                                  {"scratch_and_graph_bytes", card.scratch_and_graph_bytes},
                                  {"estimated_free_vram_bytes", card.estimated_free_vram_bytes},
                                  {"expert_slots_total", card.expert_slots_total}});
        }
        json["cards"] = std::move(cards_json);

        nlohmann::ordered_json layers_json = nlohmann::ordered_json::array();
        for (const LayerExpertPlan& layer : plan.expert_layers) {
            layers_json.push_back({{"layer", layer.layer},
                                   {"fetch_scratch_slots", layer.fetch_scratch_slots},
                                   {"primary_vram_slots", layer.primary_vram_slots},
                                   {"peer_device_id", layer.peer_device_id},
                                   {"peer_vram_slots", layer.peer_vram_slots},
                                   {"ram_slots", layer.ram_slots},
                                   {"nvme_slots", layer.nvme_slots},
                                   {"is_elastic", layer.is_elastic}});
        }
        json["expert_layers"] = std::move(layers_json);

        nlohmann::ordered_json max_ctx_json = nlohmann::ordered_json::object();
        for (std::size_t idx = 0; idx < kv::k_format_count; ++idx) {
            max_ctx_json[std::string(kv::name_of(static_cast<kv::Format>(idx)))] =
                plan.max_startable_ctx_by_fmt[idx];
        }
        json["max_startable_ctx_by_fmt"] = std::move(max_ctx_json);
        return json.dump(2);
    }

    std::string out;
    out += "GPU Memory Plan: ";
    out += plan.is_feasible ? "FEASIBLE\n" : ("INFEASIBLE (" + plan.reject_reason + ")\n");
    out += (plan.is_feasible ? "  kv_format=" : "  requested_kv_format=") +
           std::string(kv::name_of(plan.resolved_kv_format)) +
           " ctx=" + std::to_string(plan.fitted_ctx_tokens) +
           " embed_host=" + (plan.is_embed_host ? "on" : "off") +
           " dense_fp8_repack=" + (plan.dense_fp8_repack ? "on" : "off") +
           " vision=" + std::string(gpu::name_of(plan.vision_mode)) +
           " rec_max_slots=" + std::to_string(plan.recommended_max_slots);
    if (!plan.is_feasible && plan.refusal.shortfall_bytes > 0) {
        out += " shortfall=" + format_mib(plan.refusal.shortfall_bytes) + " MiB";
    }
    if (plan.lm_head_q6) out += " lm_head_q6=on";
    if (plan.uses_kv_resident()) out += " kv_resident=" + std::to_string(plan.resident_pages) + "p";
    if (plan.has_spilled_experts) {
        out += " spill_mode=" + std::string(seppia::name_of(plan.resolved_spill_mode)) +
               " expert_backing=" + std::string(gpu::name_of(plan.expert_backing));
        if (!plan.spill_mode_fallback_reason.empty()) {
            out += " (" + plan.spill_mode_fallback_reason + ")";
        }
    }
    out += "\n";
    if (plan.total_layers > 0) {
        out += "  residency: ";
        if (plan.has_spilled_experts) {
            char pct_buf[32];
            std::snprintf(pct_buf, sizeof(pct_buf), "%.1f%%", plan.resident_ratio * 100.0);
            out += "spilled (" + std::to_string(plan.resident_layers) + "/" +
                   std::to_string(plan.total_layers) + " VRAM, " + pct_buf + ")";
        } else {
            out += "resident (" + std::to_string(plan.resident_layers) + "/" +
                   std::to_string(plan.total_layers) + ")";
        }
        if (plan.is_embed_host) out += ", embed_host=on";
        out += "\n";
    }
    if (plan.spec_plan) {
        const SpecPlanSummary& spec = *plan.spec_plan;
        out += "  spec: ";
        if (!spec.label.empty()) {
            out += parse::normalize_display_glyphs(spec.label, false);
        } else if (spec.kind == draft::Kind::none) {
            out += spec.is_auto ? "off" : "off (user)";
        } else {
            out += std::string(draft::name_of(spec.kind));
        }
        out += "\n";
    }
    out += "  host_ram: expert_pinned=" + format_gib(plan.expert_ram_bytes) + " GiB";
    if (plan.expert_mmap_bytes > 0) {
        out += ", expert_mmap=" + format_gib(plan.expert_mmap_bytes) +
               " GiB (disjoint_off_gpu=" + format_gib(plan.expert_disjoint_host_bytes) + " GiB)";
    }
    out += ", kv_budget=" + format_gib(plan.host_kv_budget_bytes) + " GiB";
    const std::string_view host_disable = gpu::name_of(plan.host_kv_disable_reason);
    if (plan.host_kv_budget_bytes == 0 && !host_disable.empty()) {
        out += " (";
        out += host_disable;
        out += ")";
    }
    if (plan.resolved_ple_io != seppia::PleIoPreference::auto_pick || plan.ple_host_ram_bytes > 0) {
        out += ", ple=" + format_gib(plan.ple_host_ram_bytes) + " GiB (" +
               std::string(seppia::name_of(plan.resolved_ple_io)) + ")";
    }
    out += "\n";
    const std::string bandwidth_str = gpu::format_bandwidth(plan.mem_bw_gbps);
    for (std::size_t idx = 0; idx < plan.cards.size(); ++idx) {
        const CardAllocation& card = plan.cards[idx];
        out += "  gpu[" + std::to_string(card.device_id) + "]: static=" +
               format_gib(card.static_weights_bytes) + " GiB, experts=" +
               format_gib(card.expert_vram_bytes) + " GiB (" +
               std::to_string(card.expert_slots_total) + " slots), kv_init=" +
               format_mib(card.kv_initial_mapped_bytes) + " MiB (res=" +
               format_mib(card.kv_reserved_bytes) + " MiB), scratch=" +
               format_mib(card.scratch_and_graph_bytes) + " MiB, floor=" +
               format_mib(card.vram_floor_bytes) + " MiB, est_free=" +
               format_gib(card.estimated_free_vram_bytes) + " GiB";
        if (idx == 0 && !bandwidth_str.empty()) out += ", bw=" + bandwidth_str;
        out += "\n";
    }
    return out;
}

}  // namespace seppia::cli
