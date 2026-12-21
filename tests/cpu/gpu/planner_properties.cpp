#include "engine/options.h"
#include "engine/plan.h"
#include "models/common/dflash2_config.h"
#include "models/common/elastic_vmm_host.h"
#include "models/common/spec/auto_budget.h"
#include "models/common/spec/policy.h"
#include "plan_fixtures.h"
#include "seppia/gpu.h"
#include "seppia/memory_plan.h"
#include "seppia/vram.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <exception>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test_fixtures;

struct InvariantBucket {
    std::string id;
    std::size_t checked = 0;
    std::size_t failed = 0;
    std::vector<std::string> samples;

    void record(bool ok, const std::string& detail = {}) {
        ++checked;
        if (!ok) {
            ++failed;
            if (samples.size() < 4 && !detail.empty()) samples.push_back(detail);
        }
    }
};

struct AuditReport {
    std::deque<InvariantBucket> buckets;

    InvariantBucket& bucket(const std::string& id) {
        for (auto& b : buckets) {
            if (b.id == id) return b;
        }
        buckets.push_back(InvariantBucket{.id = id});
        return buckets.back();
    }

    std::size_t print_and_count_failures() const {
        std::size_t total_checks = 0;
        std::size_t total_fails = 0;
        std::size_t failing_buckets = 0;
        std::printf("\n=== PLANNER PROPERTIES (A1) SCORECARD ===\n");
        for (const auto& b : buckets) {
            total_checks += b.checked;
            total_fails += b.failed;
            if (b.failed > 0) ++failing_buckets;
            std::printf("[%s] %-44s checked=%7zu failed=%6zu\n",
                        b.failed == 0 ? "PASS" : "FAIL", b.id.c_str(), b.checked, b.failed);
            for (const auto& s : b.samples) std::printf("       -> %s\n", s.c_str());
        }
        std::printf("TOTAL: checks=%zu failed=%zu failing_invariants=%zu/%zu\n",
                    total_checks, total_fails, failing_buckets, buckets.size());
        return total_fails;
    }
};

int format_rank(weights::DenseFormat f) noexcept {
    switch (f) {
        case weights::DenseFormat::bf16: return 3;
        case weights::DenseFormat::fp8:
        case weights::DenseFormat::mxfp8:
        case weights::DenseFormat::int8: return 2;
        case weights::DenseFormat::nvfp4:
        case weights::DenseFormat::int4: return 1;
        default: return 0;
    }
}

int count_elastic_layers(const gpu::MemoryPlan& mp, const gpu::ModelFootprint& fp) noexcept {
    int n = 0;
    for (std::size_t i = 0; i < mp.expert_layers.size() && i < fp.moe_layers.size(); ++i) {
        if (mp.expert_layers[i].primary_vram_slots >= fp.moe_layers[i].experts &&
            mp.expert_layers[i].ram_slots > 0) {
            ++n;
        }
    }
    return n;
}

void check_conservation(AuditReport& r, const gpu::MemoryPlan& plan,
                        std::span<const gpu::DeviceSnapshot> devs,
                        const gpu::HostSnapshot& host, const gpu::ModelFootprint& fp,
                        const char* tag) {
    auto& b_cons = r.bucket("A1_byte_conservation_and_bounds");
    if (!plan.is_feasible) {
        b_cons.record(!plan.reject_reason.empty(), std::string(tag) + ": empty reject_reason");
        return;
    }
    bool ok = (plan.cards.size() == devs.size()) &&
              (plan.fitted_ctx_tokens >= 16) &&
              (plan.kv_initial_mapped_pages <= plan.kv_reserved_pages) &&
              (plan.kv_initial_mapped_pages >= 1);

    const std::size_t pin_cap = vram::probe_host_budget(
        host.mem, host.pinned_bytes, host.pin_limit_bytes, host.pin_headroom_bytes,
        host.has_pin_limit_override, host.is_windows, devs[0].is_unified_memory);
    const std::size_t total_host_pin = vram::sat_add(
        vram::sat_add(plan.is_embed_host ? fp.embed_bytes : std::size_t{0},
                      fp.aux_pinned_ram_bytes),
        vram::sat_add(plan.expert_ram_bytes,
                      vram::sat_add(plan.ple_host_ram_bytes, plan.host_kv_budget_bytes)));
    if (!devs[0].is_unified_memory && total_host_pin > pin_cap) ok = false;

    for (std::size_t c = 0; c < devs.size(); ++c) {
        const gpu::CardAllocation& ca = plan.cards[c];
        const gpu::DeviceSnapshot& d = devs[c];
        const std::size_t card_used = vram::sat_add(
            vram::sat_add(ca.static_weights_bytes, ca.expert_vram_bytes),
            vram::sat_add(ca.kv_initial_mapped_bytes, ca.scratch_and_graph_bytes));
        if (card_used > d.total_vram_bytes) ok = false;
    }
    b_cons.record(ok, std::string(tag) + ": conservation invariant violated");
}

void audit_vram_monotonicity_and_pareto(AuditReport& r) {
    auto& b_mono = r.bucket("A1_vram_monotonicity_and_pareto");
    const std::array<ModelFixture, 4> fixtures = {
        make_qwen4_iq4xs(), make_qwen36_nvfp4(), make_nemochonk_q4kxl(), make_tiny_4b_vision()};
    const gpu::HostSnapshot host64 = make_host(64, 48, false);

    for (const ModelFixture& fx : fixtures) {
        for (gpu::CtxMode mode : {gpu::CtxMode::fixed, gpu::CtxMode::auto_fit}) {
            const int target_ctx = (mode == gpu::CtxMode::fixed) ? 262144 : 512000;
            bool prev_feasible = false;
            int prev_ctx = 0;
            double prev_res = 0.0;
            for (std::size_t vram_gib = 12; vram_gib <= 96; vram_gib += 2) {
                const gpu::DeviceSnapshot dev = make_device(
                    0, vram_gib, vram_gib * 1024u - 512u, 8, 9, 128, 1008, false, false);
                gpu::PlanRequest req{};
                req.ctx = gpu::CtxLimit{mode, target_ctx};
                req.kv_format = kv::Format::fp8;
                req.is_kv_format_explicit = true;
                req.kv_grow = true;
                req.is_embed_host = true;
                req.vision_mode = gpu::VisionMode::off;
                req.dense_repack = gpu::DenseRepackMode::native;
                req.max_batch_slots = 1;
                req.is_max_batch_explicit = true;
                req.max_decode_m = 8;

                const gpu::MemoryPlan mp = gpu::plan_memory(std::span(&dev, 1), host64, fx.fp, req);
                check_conservation(r, mp, std::span(&dev, 1), host64, fx.fp, fx.name);
                if (prev_feasible) {
                    const double cur_res =
                        gpu::summarize_residency(mp, fx.cfg.num_layers, fx.cfg.experts).resident_ratio;
                    bool ok = mp.is_feasible;
                    if (ok) {
                        if (mode == gpu::CtxMode::fixed || std::abs(cur_res - prev_res) < 1e-6) {
                            ok = (mp.fitted_ctx_tokens >= prev_ctx) && (cur_res + 1e-9 >= prev_res);
                        } else {
                            ok = !(mp.fitted_ctx_tokens < prev_ctx && cur_res < prev_res);
                        }
                    }
                    std::ostringstream os;
                    os << fx.name << " mode=" << static_cast<int>(mode) << " vram=" << vram_gib
                       << "G feas=" << mp.is_feasible << " ctx=" << mp.fitted_ctx_tokens
                       << "(prev " << prev_ctx << ") res=" << cur_res << "(prev " << prev_res << ")";
                    b_mono.record(ok, os.str());
                }
                if (mp.is_feasible) {
                    prev_feasible = true;
                    prev_ctx = mp.fitted_ctx_tokens;
                    prev_res =
                        gpu::summarize_residency(mp, fx.cfg.num_layers, fx.cfg.experts).resident_ratio;
                }
            }
        }
    }
}

void audit_elastic_full_spread_and_post_1m_residency(AuditReport& r) {
    auto& b_spread = r.bucket("A1_472_elastic_spreads_all_40_layers");
    auto& b_res = r.bucket("A1_471_post_1m_residency_ge_60pct");
    auto& b_ram_mono = r.bucket("A1_elastic_spread_monotonic_in_ram");
    auto& b_kv_starve = r.bucket("A1_463_host_ram_kv_anti_starvation");
    auto& b_pool = r.bucket("A1_tight_22g_batch3_pool_protection");
    auto& b_fp8_4090 = r.bucket("A1_dense_fp8_repack_24g_4090");

    const ModelFixture q4 = make_qwen4_iq4xs();
    const gpu::HostSnapshot host64 = make_host(64, 48, false);

    for (std::size_t vram_gib : {std::size_t{22}, std::size_t{24}}) {
        for (kv::Format fmt : {kv::Format::fp8, kv::Format::seal4, kv::Format::seal2}) {
            const gpu::DeviceSnapshot dev = make_gpu_by_vram(vram_gib);
            gpu::PlanRequest req{};
            req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 1048576};
            req.kv_format = fmt;
            req.is_kv_format_explicit = true;
            req.kv_grow = true;
            req.is_embed_host = true;
            req.has_drafter = true;
            req.dense_repack = gpu::DenseRepackMode::native;
            req.max_decode_m = 8;

            const gpu::MemoryPlan mp = gpu::plan_memory(std::span(&dev, 1), host64, q4.fp, req);
            check_conservation(r, mp, std::span(&dev, 1), host64, q4.fp, "qwen4_elastic");
            if (mp.is_feasible && !mp.has_spilled_experts) {
                const int el = count_elastic_layers(mp, q4.fp);
                if (el > 0) {
                    const auto pj = nlohmann::json::parse(gpu::format_plan(mp, true));
                    const bool json_match = pj.at("elastic_layers").get<int>() == el &&
                                            pj.at("expert_layers").size() == mp.expert_layers.size();
                    std::ostringstream os;
                    os << "Qwen4 " << vram_gib << "G kv=" << kv::name_of(fmt)
                       << " elastic_layers=" << el << "/40 json_match=" << json_match;
                    b_spread.record(el == 40 && json_match, os.str());

                    const auto& kvf = q4.fp.kv_by_format[static_cast<std::size_t>(fmt)];
                    const std::size_t full_kv_bytes =
                        (std::size_t{1048576} / static_cast<std::size_t>(kvf.page_tokens)) *
                        kvf.bytes_per_page;
                    const std::size_t free_boot = vram::sat_sub(
                        mp.cards[0].estimated_free_vram_bytes, mp.cards[0].vram_floor_bytes);
                    const std::size_t deficit = vram::sat_sub(full_kv_bytes, free_boot);
                    if (deficit > 0) {
                        std::vector<model::MoePlaneSpec> specs;
                        for (int i = 0; i < el; ++i) {
                            specs.push_back(model::MoePlaneSpec{
                                .mapped_bytes = std::size_t{256} * q4.fp.moe_layers[0].expert_slab_bytes,
                                .stride_bytes = q4.fp.moe_layers[0].expert_slab_bytes,
                                .granularity_bytes = 2 * k_mib,
                                .fetch_scratch_slots = 0,
                                .max_slots = 256,
                            });
                        }
                        const int next_slots = model::plan_moe_shrink_slots(specs, 256, 64, deficit);
                        const double kept_pct = 100.0 * static_cast<double>(next_slots) / 256.0;
                        const std::size_t total_expert_bytes =
                            static_cast<std::size_t>(el) * std::size_t{256} *
                            q4.fp.moe_layers[0].expert_slab_bytes;
                        const double physical_opt_pct =
                            100.0 *
                            static_cast<double>(vram::sat_sub(total_expert_bytes, deficit)) /
                            static_cast<double>(total_expert_bytes);
                        const double min_expected_pct =
                            (fmt == kv::Format::fp8) ? (physical_opt_pct - 2.0) : 60.0;
                        std::ostringstream os2;
                        os2 << "Qwen4 " << vram_gib << "G kv=" << kv::name_of(fmt)
                            << " el=" << el << "/40 next_slots=" << next_slots << "/256 ("
                            << kept_pct << "% vs opt=" << physical_opt_pct << "%)";
                        b_res.record(kept_pct >= min_expected_pct, os2.str());
                    }
                }
            }
        }
    }

    for (kv::Format fmt : {kv::Format::seal4, kv::Format::fp8}) {
        int prev_el = -1;
        for (std::size_t ram_gib : {std::size_t{24}, std::size_t{32}, std::size_t{48},
                                    std::size_t{64}, std::size_t{96}}) {
            const gpu::DeviceSnapshot dev = make_gpu_by_vram(24);
            const gpu::HostSnapshot host = make_host(ram_gib, ram_gib - 4, false);
            gpu::PlanRequest req{};
            req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 1048576};
            req.kv_format = fmt;
            req.is_kv_format_explicit = true;
            req.kv_grow = true;
            req.is_embed_host = true;
            const gpu::MemoryPlan mp = gpu::plan_memory(std::span(&dev, 1), host, q4.fp, req);
            if (mp.is_feasible && !mp.has_spilled_experts) {
                const int el = count_elastic_layers(mp, q4.fp);
                if (prev_el >= 0) {
                    std::ostringstream os;
                    os << "kv=" << kv::name_of(fmt) << " ram=" << ram_gib
                       << "G elastic dropped " << prev_el << " -> " << el;
                    b_ram_mono.record(el >= prev_el, os.str());
                }
                prev_el = el;
            }
        }
    }

    for (std::size_t ram_gib : {std::size_t{32}, std::size_t{40}, std::size_t{46}}) {
        const gpu::HostSnapshot host = make_host(ram_gib, ram_gib - 4, false);
        const gpu::DeviceSnapshot dev24 = make_gpu_by_vram(24);
        gpu::PlanRequest req{};
        req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 1048576};
        req.kv_format = kv::Format::seal4;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.is_embed_host = true;
        req.kv_host_mode = tier::HostMode::auto_size;
        req.dense_repack = gpu::DenseRepackMode::native;
        const gpu::MemoryPlan mp = gpu::plan_memory(std::span(&dev24, 1), host, q4.fp, req);
        std::ostringstream os;
        os << "ram=" << ram_gib << "G feas=" << mp.is_feasible
           << " host_kv_mib=" << (mp.host_kv_budget_bytes / k_mib);
        b_kv_starve.record(mp.is_feasible && mp.host_kv_budget_bytes >= k_gib, os.str());
    }

    {
        const gpu::DeviceSnapshot dev22 = make_gpu_by_vram(22);
        gpu::PlanRequest tight_req{};
        tight_req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 262144};
        tight_req.kv_format = kv::Format::seal4;
        tight_req.is_kv_format_explicit = true;
        tight_req.kv_grow = true;
        tight_req.is_embed_host = true;
        tight_req.max_batch_slots = 3;
        tight_req.is_max_batch_explicit = true;
        tight_req.dense_repack = gpu::DenseRepackMode::native;
        tight_req.max_decode_m = 8;

        const gpu::MemoryPlan mp = gpu::plan_memory(std::span(&dev22, 1), host64, q4.fp, tight_req);
        bool ok = mp.is_feasible && !mp.has_spilled_experts && mp.checkpoint_slots >= 1;
        if (ok) {
            const gpu::KvFormatFootprint& kvf =
                q4.fp.kv_by_format[static_cast<std::size_t>(mp.resolved_kv_format)];
            models::BatchSpec bspec{};
            bspec.max_slots = 8;
            bspec.recommended_max_slots = std::min(8, mp.recommended_max_slots);
            bspec.page_tokens = kvf.page_tokens;
            bspec.kv_page_bytes = kvf.bytes_per_page;
            bspec.max_kv_pages = mp.kv_reserved_pages;
            bspec.slot_state_bytes = q4.fp.bytes_per_slot_state;
            bspec.checkpoint_slots = 4;
            bspec.checkpoint_bytes = q4.fp.bytes_per_checkpoint;
            bspec.max_spec_verify_rows = 32;
            bspec.spec_verify_row_bytes = 2 * k_mib;

            plan::PoolPlanInput pin{};
            pin.spec = bspec;
            pin.requested_max_batch_slots = 3;
            pin.target_ctx_tokens = mp.fitted_ctx_tokens;
            pin.free_vram_bytes = vram::sat_add(mp.cards[0].estimated_free_vram_bytes,
                                                mp.cards[0].kv_initial_mapped_bytes);
            pin.vram_reserve_bytes = mp.cards[0].vram_floor_bytes;
            pin.host_ram_available_bytes = host64.mem.available_bytes;
            pin.kv_grow = true;
            pin.kv_initial_mapped_pages = mp.kv_initial_mapped_pages;
            pin.kv_elastic_reclaimable_bytes = mp.kv_elastic_reclaimable_bytes;
            pin.kv_grow_overhead_bytes = gpu::kv_grow_overhead_bytes(
                mp.cards[0].kv_reserved_bytes, mp.cards[0].kv_initial_mapped_bytes,
                mp.kv_vmm_rounding_bytes);
            const plan::PoolPlanResult pres = plan::pool(pin);
            ok = (pres.pool.max_slots == 3 && pres.pool.checkpoint_slots >= 1);
        }
        b_pool.record(ok, "22GB max_batch=3 collapsed pool slots/checkpoints or spilled");
    }

    {
        const ModelFixture small = make_tiny_4b_vision();
        const gpu::DeviceSnapshot dev4090 = make_gpu_by_vram(24);
        gpu::PlanRequest req{};
        req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 32768};
        req.kv_format = kv::Format::fp8;
        req.kv_grow = true;
        const gpu::MemoryPlan mp = gpu::plan_memory(std::span(&dev4090, 1), host64, small.fp, req);
        b_fp8_4090.record(mp.is_feasible && mp.dense_fp8_repack,
                          "24GB 4090 small GGUF blocked dense_fp8_repack");
    }
}

void audit_auto_spec_budget_and_mle(AuditReport& r) {
    using namespace seppia::draft;
    auto& b_q4_t8 = r.bucket("A1_471_resident_qwen4_dflash2_int8_T8");
    auto& b_mtp6 = r.bucket("A1_calibrated_mtp_allows_depth_6");
    auto& b_mle_1m = r.bucket("A1_mle_depth_no_262k_hard_zero");
    auto& b_mono_res = r.bucket("A1_auto_budget_monotonic_residency");
    auto& b_mono_hd = r.bucket("A1_auto_budget_monotonic_headroom");
    auto& b_mono_vram = r.bucket("A1_auto_budget_monotonic_vram");
    auto& b_ring_cliff = r.bucket("A1_dflash2_ring_no_48gib_cliff");
    auto& b_16g_cliff = r.bucket("A1_no_16gib_resident_magic_cliff");
    auto& b_outliers = r.bucket("A1_auto_budget_2000_outlier_fuzz");

    struct GpuCase { const char* name; std::size_t vram_gb; double bw; std::size_t hd_mb; };
    const std::array<GpuCase, 6> gpus = {{
        {"3090_22gb", 22, 936.0, 1400},
        {"3090_24gb", 24, 936.0, 2200},
        {"4090_24gb", 24, 1008.0, 2400},
        {"5090_32gb", 32, 1792.0, 9000},
        {"48gb_ada", 48, 864.0, 24000},
        {"pro6000_96", 96, 1792.0, 68000},
    }};
    for (const auto& g : gpus) {
        for (std::size_t dense_mb : {1800u, 2200u, 2600u}) {
            for (std::size_t exp_mb : {60u, 68u, 80u}) {
                AutoSpecInput in{};
                in.mem_bw_gbps = g.bw;
                in.pcie_bw_gbps = 25.0;
                in.vram_total_bytes = g.vram_gb * k_gib;
                in.vram_headroom_bytes = g.hd_mb * k_mib;
                in.num_experts = 256;
                in.top_k = 8;
                in.expert_bytes = exp_mb * k_mib;
                in.dense_bytes = dense_mb * k_mib;
                in.resident_ratio = 1.0;
                in.drafter_kind = Kind::hybrid;
                in.has_dflash2_checkpoint = true;
                in.checkpoint_block_size = 8;
                in.model_max_verify_nodes = 16;
                in.drafter_bf16_bytes = 1758 * k_mib;
                in.drafter_int8_bytes = 626 * k_mib;
                in.preferred_format = weights::DenseFormat::int8;
                const AutoSpecPlan p = solve_auto_spec_budget(in);
                std::ostringstream os;
                os << g.name << " dense=" << dense_mb << "M -> fmt="
                   << weights::name_of(p.drafter_format) << " T=" << p.max_verify_nodes;
                b_q4_t8.record(p.max_verify_nodes >= 8 && p.drafter_format != weights::DenseFormat::int4,
                               os.str());
            }
        }
    }

    for (double res : {0.25, 0.50, 1.00}) {
        for (double bw : {936.0, 1008.0, 1792.0}) {
            AutoSpecInput in{};
            in.mem_bw_gbps = bw;
            in.pcie_bw_gbps = 25.0;
            in.vram_total_bytes = (res < 0.99 ? 24 : 96) * k_gib;
            in.num_experts = 512;
            in.top_k = 10;
            in.expert_bytes = 100 * k_mib;
            in.dense_bytes = 3200 * k_mib;
            in.resident_ratio = res;
            in.is_spill_active = (res < 0.999);
            in.drafter_kind = Kind::hybrid;
            in.has_dflash2_checkpoint = false;
            in.model_max_verify_nodes = 8;
            in.model_max_mtp_depth = 6;
            const AutoSpecPlan p = solve_auto_spec_budget(in);
            std::ostringstream os;
            os << "res=" << res << " bw=" << bw << " -> init=" << p.initial_mtp_depth
               << " max_verify=" << p.max_verify_nodes << " (want >=7)";
            b_mtp6.record(p.max_verify_nodes >= 7, os.str());
        }
    }

    {
        MleDepthController mle{};
        mle.set_initial_depth(3);
        for (int i = 0; i < 12; ++i) mle.observe(6, 6);
        for (int64_t ctx : {int64_t{4096}, int64_t{131072}, int64_t{262144}, int64_t{700000},
                            int64_t{1048576}}) {
            const int d = mle.choose_depth(6, 1, ctx, false);
            std::ostringstream os;
            os << "MleDepthController ctx=" << ctx << " returned depth=" << d << " (want >=4)";
            b_mle_1m.record(d >= 4, os.str());
        }
    }

    for (int E : {0, 128, 256, 512}) {
        const int K = (E == 0) ? 0 : (E == 512 ? 10 : 8);
        for (int blk : {4, 8, 16}) {
            int prev_t = 0;
            for (double res : {0.10, 0.25, 0.50, 0.75, 0.95, 1.00}) {
                AutoSpecInput in{};
                in.mem_bw_gbps = 1008.0;
                in.vram_total_bytes = 48 * k_gib;
                in.vram_headroom_bytes = 8 * k_gib;
                in.num_experts = E;
                in.top_k = K;
                in.expert_bytes = E > 0 ? 70 * k_mib : 0;
                in.dense_bytes = E > 0 ? 2500 * k_mib : 14 * k_gib;
                in.resident_ratio = res;
                in.is_spill_active = (E > 1 && res < 0.999);
                in.drafter_kind = Kind::hybrid;
                in.has_dflash2_checkpoint = true;
                in.checkpoint_block_size = blk;
                in.model_max_verify_nodes = 16;
                in.drafter_bf16_bytes = 1758 * k_mib;
                in.drafter_int8_bytes = 626 * k_mib;
                in.preferred_format = weights::DenseFormat::bf16;
                const AutoSpecPlan p = solve_auto_spec_budget(in);
                if (prev_t > 0) {
                    std::ostringstream os;
                    os << "E=" << E << " blk=" << blk << " res=" << res
                       << " dropped T " << prev_t << " -> " << p.max_verify_nodes;
                    b_mono_res.record(p.max_verify_nodes >= prev_t, os.str());
                }
                prev_t = p.max_verify_nodes;
            }

            int prev_rank = -1;
            for (std::size_t hd_mb : {0u, 300u, 700u, 1500u, 2200u, 8000u}) {
                AutoSpecInput in{};
                in.mem_bw_gbps = 1008.0;
                in.vram_total_bytes = 24 * k_gib;
                in.vram_headroom_bytes = hd_mb * k_mib;
                in.num_experts = E;
                in.top_k = K;
                in.expert_bytes = E > 0 ? 68 * k_mib : 0;
                in.dense_bytes = E > 0 ? 2400 * k_mib : 10 * k_gib;
                in.resident_ratio = 1.0;
                in.drafter_kind = Kind::hybrid;
                in.has_dflash2_checkpoint = true;
                in.checkpoint_block_size = blk;
                in.model_max_verify_nodes = 16;
                in.drafter_bf16_bytes = 1758 * k_mib;
                in.drafter_int8_bytes = 626 * k_mib;
                in.preferred_format = weights::DenseFormat::bf16;
                const int rk = format_rank(solve_auto_spec_budget(in).drafter_format);
                if (prev_rank >= 0) b_mono_hd.record(rk >= prev_rank, "headroom non-monotonic");
                prev_rank = rk;
            }

            int prev_vt = 0;
            for (std::size_t v_gb = 12; v_gb <= 96; v_gb += 4) {
                AutoSpecInput in{};
                in.mem_bw_gbps = 900.0;
                in.vram_total_bytes = v_gb * k_gib;
                in.vram_headroom_bytes = 4 * k_gib;
                in.num_experts = E;
                in.top_k = K;
                in.expert_bytes = E > 0 ? 68 * k_mib : 0;
                in.dense_bytes = E > 0 ? 2400 * k_mib : 10 * k_gib;
                in.resident_ratio = 1.0;
                in.drafter_kind = Kind::hybrid;
                in.has_dflash2_checkpoint = true;
                in.checkpoint_block_size = blk;
                in.model_max_verify_nodes = 16;
                in.drafter_bf16_bytes = 1758 * k_mib;
                in.drafter_int8_bytes = 626 * k_mib;
                in.preferred_format = weights::DenseFormat::int8;
                const AutoSpecPlan p = solve_auto_spec_budget(in);
                if (prev_vt > 0) {
                    std::ostringstream os;
                    os << "E=" << E << " vram=" << v_gb << "G dropped T " << prev_vt << " -> "
                       << p.max_verify_nodes;
                    b_mono_vram.record(p.max_verify_nodes >= prev_vt, os.str());
                }
                prev_vt = p.max_verify_nodes;
                if (v_gb == 16 && E == 128 && blk == 8) {
                    AutoSpecInput in20 = in;
                    in20.vram_total_bytes = 20 * k_gib;
                    const AutoSpecPlan p20 = solve_auto_spec_budget(in20);
                    std::ostringstream os;
                    os << "16GB T=" << p.max_verify_nodes << " vs 20GB T=" << p20.max_verify_nodes;
                    b_16g_cliff.record(p.max_verify_nodes == p20.max_verify_nodes, os.str());
                }
            }
        }
    }

    for (std::size_t free_gb : {24u, 32u, 40u, 47u, 48u, 64u}) {
        const int cap = dflash2::default_full_ring_cap(free_gb * k_gib);
        std::ostringstream os;
        os << "free_vram=" << free_gb << "GiB -> default_full_ring_cap=" << cap;
        b_ring_cliff.record(cap == 0 || cap >= 65536, os.str());
    }

    std::mt19937 rng(42);
    for (int i = 0; i < 2000; ++i) {
        AutoSpecInput in{};
        in.mem_bw_gbps = (i % 10 == 0) ? 0.0 : (i % 17 == 0 ? -50.0 : static_cast<double>(rng() % 5000));
        in.pcie_bw_gbps = (i % 11 == 0) ? 0.0 : static_cast<double>(rng() % 128);
        in.vram_total_bytes = static_cast<std::size_t>(rng() % 256) * k_gib;
        in.vram_headroom_bytes = static_cast<std::size_t>(rng() % 64) * k_gib;
        in.num_experts = static_cast<int>(rng() % 1025);
        in.top_k = in.num_experts > 0 ? static_cast<int>(rng() % static_cast<unsigned>(in.num_experts + 2)) : 0;
        in.expert_bytes = static_cast<std::size_t>(rng() % 256) * k_mib;
        in.dense_bytes = static_cast<std::size_t>(rng() % 64) * k_gib;
        in.resident_ratio = static_cast<double>(static_cast<int>(rng() % 140) - 20) / 100.0;
        in.is_spill_active = (rng() & 1u) != 0;
        const std::array<Kind, 5> kinds = {Kind::none, Kind::suffix, Kind::mtp, Kind::dflash2, Kind::hybrid};
        in.drafter_kind = kinds[rng() % kinds.size()];
        in.has_dflash2_checkpoint = (rng() & 1u) != 0;
        in.checkpoint_block_size = static_cast<int>(rng() % 33);
        in.model_max_verify_nodes = static_cast<int>(rng() % 33);
        in.model_max_mtp_depth = static_cast<int>(rng() % 12);
        const AutoSpecPlan p = solve_auto_spec_budget(in);
        b_outliers.record(p.max_verify_nodes >= 1 && p.max_verify_nodes <= 16 &&
                          p.initial_mtp_depth >= 0 && p.initial_mtp_depth <= 16,
                          "outlier solve_auto_spec_budget out of bounds");
    }
}

void audit_wddm_profile_dual_gpu_and_outliers(AuditReport& r) {
    auto& b_wddm = r.bucket("A1_wddm_nvml_shared_vram_clamp");
    auto& b_dual = r.bucket("A1_asymmetric_dual_gpu_peer");
    auto& b_prof_ctx = r.bucket("A1_gpu_profile_auto_ctx_monotonic");
    auto& b_prof_vis = r.bucket("A1_24g_profile_keeps_vision_on_small");
    auto& b_out = r.bucket("A1_extreme_model_outliers_512g_2m");

    const ModelFixture q4 = make_qwen4_iq4xs();
    const gpu::HostSnapshot win_host = make_host(64, 48, true, 32);
    const gpu::DeviceSnapshot wddm_trap =
        make_device(0, 24, 23 * 1024, 8, 9, 128, 1008, true, false, true, 14 * 1024);
    gpu::PlanRequest wddm_req{};
    wddm_req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 65536};
    wddm_req.kv_format = kv::Format::fp8;
    wddm_req.is_kv_format_explicit = true;
    wddm_req.kv_grow = true;
    wddm_req.is_embed_host = true;
    const gpu::MemoryPlan mp_wddm =
        gpu::plan_memory(std::span(&wddm_trap, 1), win_host, q4.fp, wddm_req);
    check_conservation(r, mp_wddm, std::span(&wddm_trap, 1), win_host, q4.fp, "wddm_trap");
    b_wddm.record(mp_wddm.is_feasible && mp_wddm.has_spilled_experts,
                  "WDDM nvml_free=14G < cuda_free=23G did not clamp & spill");

    const std::array<gpu::DeviceSnapshot, 2> dual_asym = {
        make_device(0, 24, 23 * 1024, 8, 9, 128, 1008, false, false, false, 0, false),
        make_device(1, 8, 7 * 1024, 8, 9, 48, 448, false, false, false, 0, true),
    };
    const gpu::HostSnapshot host64 = make_host(64, 48, false);
    const gpu::MemoryPlan mp_dual = gpu::plan_memory(dual_asym, host64, q4.fp, wddm_req);
    check_conservation(r, mp_dual, dual_asym, host64, q4.fp, "dual_asym");
    b_dual.record(mp_dual.is_feasible, "asymmetric 24G+8G dual-GPU plan infeasible");

    const ModelFixture tiny_vis = make_tiny_4b_vision();
    int prev_cap = 0;
    for (std::size_t vram_gib : {std::size_t{16}, std::size_t{24}, std::size_t{32},
                                 std::size_t{48}, std::size_t{64}, std::size_t{96},
                                 std::size_t{128}}) {
        const gpu::DeviceSnapshot d = make_gpu_by_vram(vram_gib);
        const gpu::Profile pr = gpu::pick(d.facts, gpu::Preset::auto_pick, {}, tiny_vis.cfg);
        if (prev_cap > 0) {
            std::ostringstream os;
            os << "vram=" << vram_gib << "G auto_fit ctx=" << pr.ctx.tokens
               << " < smaller GPU " << prev_cap;
            b_prof_ctx.record(pr.ctx.tokens >= prev_cap, os.str());
        }
        prev_cap = pr.ctx.tokens;
        if (vram_gib == 24) {
            b_prof_vis.record(pr.vision_mode != gpu::VisionMode::off,
                              "24GB gpu::pick forced vision_mode=off on 4B resident vision model");
        }
    }

    const gpu::HostSnapshot host512 = make_host(512, 480, false);
    const gpu::DeviceSnapshot dev192 = make_gpu_by_vram(192);
    for (const ModelFixture& out_fx :
         {make_1layer_outlier(), make_1024expert_outlier(), make_2m_ctx_outlier(),
          make_deepseek_v41_flash(), make_muse_glimmer_bf16()}) {
        gpu::PlanRequest oreq{};
        oreq.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, out_fx.cfg.max_position_embeddings > 0
                                                          ? out_fx.cfg.max_position_embeddings
                                                          : 65536};
        oreq.kv_format = kv::Format::fp8;
        oreq.is_kv_format_explicit = true;
        oreq.kv_grow = true;
        const gpu::MemoryPlan mp = gpu::plan_memory(std::span(&dev192, 1), host512, out_fx.fp, oreq);
        check_conservation(r, mp, std::span(&dev192, 1), host512, out_fx.fp, out_fx.name);
        b_out.record(mp.is_feasible, std::string(out_fx.name) + " infeasible on 192G/512G");
    }
}

void audit_v26_arch_wddm_multigpu_and_ckpt_ladder(AuditReport& r) {
    auto& b_arch = r.bucket("A1_v26_sm80_sm87_16g_12g_sm121_matrix");
    auto& b_wddm4 = r.bucket("A1_v26_wddm_4bracket_and_uma_vmm_off");
    auto& b_mgpu = r.bucket("A1_v26_multigpu_n2_n4_peer_matrix");
    auto& b_ckpt = r.bucket("A1_v26_475_single_slot_ckpt_ladder");

    const ModelFixture q4 = make_qwen4_iq4xs();
    const ModelFixture nc = make_nemochonk_q4kxl();
    const ModelFixture tiny = make_tiny_4b_vision();
    const gpu::HostSnapshot host64 = make_host(64, 48, false);

    const std::array<std::pair<const char*, gpu::DeviceSnapshot>, 6> arch_devs{{
        {"sm80_a100_40g", make_device(0, 40, 39 * 1024, 8, 0, 108, 1555, false, false)},
        {"sm80_a100_80g", make_device(0, 80, 79 * 1024, 8, 0, 108, 2039, false, false)},
        {"sm87_orin_64g_uma", make_device(0, 64, 56 * 1024, 8, 7, 16, 204, false, true)},
        {"sm120_5080_16g", make_device(0, 16, 15 * 1024, 12, 0, 84, 960, false, false)},
        {"sm89_4070_12g", make_device(0, 12, 11 * 1024, 8, 9, 46, 504, false, false)},
        {"sm121_dgx_spark_128g_uma", make_device(0, 128, 116 * 1024, 12, 1, 48, 273, false, true)},
    }};

    for (const auto& [name, dev] : arch_devs) {
        const gpu::HostSnapshot h = dev.is_unified_memory ? make_host(128, 100, false) : host64;
        for (const ModelFixture* fx : {&q4, &tiny}) {
            gpu::PlanRequest req{};
            req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 65536};
            req.kv_format = kv::Format::fp8;
            req.is_kv_format_explicit = true;
            req.kv_grow = true;
            req.is_embed_host = true;
            const gpu::MemoryPlan mp = gpu::plan_memory(std::span(&dev, 1), h, fx->fp, req);
            check_conservation(r, mp, std::span(&dev, 1), h, fx->fp, name);
            b_arch.record(mp.is_feasible, std::string(name) + "/" + fx->name + " infeasible");
        }
    }

    const gpu::HostSnapshot win_host = make_host(64, 48, true, 32);
    for (std::size_t vgib : {std::size_t{6}, std::size_t{8}, std::size_t{10}, std::size_t{12},
                             std::size_t{16}, std::size_t{20}, std::size_t{24}}) {
        const gpu::DeviceSnapshot d_wddm =
            make_device(0, vgib, vgib * 1024u - 512u, 8, 9, 60, 504, true, false);
        gpu::PlanRequest req{};
        req.ctx = gpu::CtxLimit{gpu::CtxMode::auto_fit, 65536};
        req.kv_format = kv::Format::fp8;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.is_embed_host = true;
        const gpu::MemoryPlan mp = gpu::plan_memory(std::span(&d_wddm, 1), win_host, tiny.fp, req);
        check_conservation(r, mp, std::span(&d_wddm, 1), win_host, tiny.fp, "wddm_bracket");
        b_wddm4.record(mp.is_feasible || !mp.reject_reason.empty(),
                       "wddm bracket " + std::to_string(vgib) + "G missing reject reason");
    }
    {
        gpu::DeviceSnapshot d_wddm_uma =
            make_device(0, 32, 28 * 1024, 12, 1, 48, 256, true, true);
        gpu::PlanRequest req{};
        req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 65536};
        req.kv_format = kv::Format::fp8;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        const gpu::MemoryPlan mp =
            gpu::plan_memory(std::span(&d_wddm_uma, 1), win_host, tiny.fp, req);
        check_conservation(r, mp, std::span(&d_wddm_uma, 1), win_host, tiny.fp, "wddm_uma");
        b_wddm4.record(mp.is_feasible, "wddm+uma 32G tiny model infeasible");
    }
    {
        gpu::DeviceSnapshot d_novmm = make_device(0, 24, 23 * 1024, 8, 9, 128, 1008, false, false);
        gpu::ModelFootprint fp_novmm = q4.fp;
        fp_novmm.supports_kv_grow = false;
        gpu::PlanRequest req_on{};
        req_on.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 131072};
        req_on.kv_format = kv::Format::fp8;
        req_on.is_kv_format_explicit = true;
        req_on.kv_grow = true;
        const gpu::MemoryPlan mp_on =
            gpu::plan_memory(std::span(&d_novmm, 1), host64, fp_novmm, req_on);
        check_conservation(r, mp_on, std::span(&d_novmm, 1), host64, fp_novmm, "novmm_grow_on");

        gpu::PlanRequest req_off = req_on;
        req_off.kv_grow = false;
        const gpu::MemoryPlan mp_off =
            gpu::plan_memory(std::span(&d_novmm, 1), host64, fp_novmm, req_off);
        check_conservation(r, mp_off, std::span(&d_novmm, 1), host64, fp_novmm, "novmm_grow_off");
        b_wddm4.record(mp_off.is_feasible && mp_off.kv_initial_mapped_pages == mp_off.kv_reserved_pages,
                       "vmm_supported=false kv_grow=off should map full reserved KV");
    }

    {
        gpu::PlanRequest mreq{};
        mreq.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 131072};
        mreq.kv_format = kv::Format::fp8;
        mreq.is_kv_format_explicit = true;
        mreq.kv_grow = true;
        mreq.is_embed_host = true;

        const std::array<gpu::DeviceSnapshot, 2> sym2 = {
            make_device(0, 24, 23 * 1024, 8, 9, 128, 1008, false, false, false, 0, true),
            make_device(1, 24, 23 * 1024, 8, 9, 128, 1008, false, false, false, 0, true),
        };
        const auto mp_sym2 = gpu::plan_memory(sym2, host64, nc.fp, mreq);
        check_conservation(r, mp_sym2, sym2, host64, nc.fp, "mgpu_sym2");
        b_mgpu.record(mp_sym2.is_feasible, "sym 2x24G infeasible");

        const std::array<gpu::DeviceSnapshot, 3> asym3 = {
            make_device(0, 24, 23 * 1024, 8, 9, 128, 1008, false, false, false, 0, true),
            make_device(1, 12, 11 * 1024, 8, 9, 46, 504, false, false, false, 0, true),
            make_device(2, 8, 7 * 1024, 8, 6, 38, 360, false, false, false, 0, false),
        };
        const auto mp_asym3 = gpu::plan_memory(asym3, host64, nc.fp, mreq);
        check_conservation(r, mp_asym3, asym3, host64, nc.fp, "mgpu_asym3");
        b_mgpu.record(mp_asym3.is_feasible, "asym 24+12+8G infeasible");

        const std::array<gpu::DeviceSnapshot, 2> zero_peer = {
            make_device(0, 24, 23 * 1024, 8, 9, 128, 1008, false, false, false, 0, true),
            make_device(1, 24, 0, 8, 9, 128, 1008, false, false, false, 0, true),
        };
        const auto mp_zp = gpu::plan_memory(zero_peer, host64, q4.fp, mreq);
        check_conservation(r, mp_zp, zero_peer, host64, q4.fp, "mgpu_zero_peer");
        b_mgpu.record(mp_zp.is_feasible && mp_zp.cards[1].expert_vram_bytes == 0,
                      "0-free peer must not receive expert VRAM placement");

        const std::array<gpu::DeviceSnapshot, 4> mixed4 = {
            make_device(0, 32, 31 * 1024, 12, 0, 170, 1792, false, false, false, 0, true),
            make_device(1, 24, 23 * 1024, 8, 9, 128, 1008, false, false, false, 0, false),
            make_device(2, 24, 23 * 1024, 8, 6, 82, 936, false, false, false, 0, false),
            make_device(3, 16, 15 * 1024, 12, 0, 84, 960, false, false, false, 0, true),
        };
        gpu::PlanRequest reclaim_req = mreq;
        reclaim_req.reclaim_bytes = {{0, std::size_t{2} << 30}, {1, std::size_t{1} << 30}};
        const auto mp_m4 = gpu::plan_memory(mixed4, host64, nc.fp, reclaim_req);
        check_conservation(r, mp_m4, mixed4, host64, nc.fp, "mgpu_mixed4");
        b_mgpu.record(mp_m4.is_feasible, "mixed-CC 4-GPU plan infeasible");
    }

    for (const ModelFixture* fx : {&q4, &nc}) {
        const gpu::DeviceSnapshot dev4090 = make_gpu_by_vram(24);
        gpu::PlanRequest req{};
        req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 65536};
        req.kv_format = kv::Format::fp8;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.max_batch_slots = 1;
        const gpu::MemoryPlan mp = gpu::plan_memory(std::span(&dev4090, 1), host64, fx->fp, req);

        plan::PoolPlanInput pin{};
        pin.spec.branch_mode = models::BranchMode::checkpointed;
        pin.spec.page_tokens = 16;
        pin.spec.max_slots = 64;
        pin.spec.recommended_max_slots = std::max(1, mp.recommended_max_slots);
        pin.spec.kv_page_bytes =
            fx->fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)].bytes_per_page;
        pin.spec.slot_state_bytes = fx->fp.bytes_per_slot_state;
        pin.spec.checkpoint_bytes = fx->fp.bytes_per_checkpoint;
        pin.requested_max_batch_slots = 1;
        pin.target_ctx_tokens = 65536;
        pin.free_vram_bytes = std::size_t{4} << 30;
        pin.host_ram_available_bytes = std::size_t{32} << 30;
        pin.kv_grow = true;
        pin.kv_initial_mapped_pages = mp.kv_initial_mapped_pages;
        pin.requested_checkpoint_slots = 0;
        const plan::PoolPlanResult pres = plan::pool(pin);
        std::ostringstream os;
        os << fx->name << " max_batch=1 pool.max_slots=" << pres.pool.max_slots
           << " pool.checkpoint_slots=" << pres.pool.checkpoint_slots;
        b_ckpt.record(mp.is_feasible && pres.pool.checkpoint_slots >= 2, os.str());
    }

    {
        const gpu::DeviceSnapshot dev4090 = make_gpu_by_vram(24);
        gpu::PlanRequest req{};
        req.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, 512000};
        req.kv_format = kv::Format::fp8;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.is_embed_host = true;
        req.max_batch_slots = 64;
        const gpu::MemoryPlan mp = gpu::plan_memory(std::span(&dev4090, 1), host64, q4.fp, req);

        const gpu::KvFormatFootprint& kvf =
            q4.fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)];
        plan::PoolPlanInput pin{};
        pin.spec.branch_mode = models::BranchMode::checkpointed;
        pin.spec.page_tokens = kvf.page_tokens;
        pin.spec.max_slots = 64;
        pin.spec.recommended_max_slots = std::max(1, mp.recommended_max_slots);
        pin.spec.kv_page_bytes = kvf.bytes_per_page;
        pin.spec.slot_state_bytes = 48 * k_mib;
        pin.spec.checkpoint_slots = 32;
        pin.spec.checkpoint_bytes = 48 * k_mib;
        pin.spec.max_spec_verify_rows = 64;
        pin.spec.spec_verify_row_bytes = 2 * k_mib;
        pin.requested_max_batch_slots = 0;
        pin.target_ctx_tokens = mp.fitted_ctx_tokens;
        pin.free_vram_bytes = std::size_t{1850} << 20;
        pin.host_ram_available_bytes = std::size_t{32} << 30;
        pin.kv_grow = true;
        pin.kv_initial_mapped_pages = mp.kv_initial_mapped_pages;
        pin.kv_elastic_reclaimable_bytes = mp.kv_elastic_reclaimable_bytes;
        const plan::PoolPlanResult pres = plan::pool(pin);
        std::ostringstream os;
        os << "Qwen4 4090 auto elastic pool slots=" << pres.pool.max_slots
           << " ckpt=" << pres.pool.checkpoint_slots;
        b_ckpt.record(mp.is_feasible && pres.pool.max_slots >= 4 && pres.pool.max_slots <= 8 &&
                          pres.pool.checkpoint_slots == 2,
                      os.str());
    }
}

}  // namespace

int main() {
    return seppia::test::run("planner_properties", [] {
        AuditReport report;
        audit_vram_monotonicity_and_pareto(report);
        audit_elastic_full_spread_and_post_1m_residency(report);
        audit_auto_spec_budget_and_mle(report);
        audit_wddm_profile_dual_gpu_and_outliers(report);
        audit_v26_arch_wddm_multigpu_and_ckpt_ladder(report);
        const std::size_t failures = report.print_and_count_failures();
        SEPPIA_TEST_EQ(failures, std::size_t{0});
    });
}
