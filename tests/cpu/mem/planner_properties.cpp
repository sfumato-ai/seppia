#include "weights/io/safetensors.h"
#include "engine/options.h"
#include "engine/schedule.h"
#include "pool_case.h"
#include "spec/dflash2/config.h"
#include "models/common/elastic_plan.h"
#include "models/common/registry.h"
#include "spec/gate.h"
#include "spec/gate.h"
#include "plan_fixtures.h"
#include "seppia/gpu.h"
#include "mem/plan.h"
#include "mem/plan.h"
#include "seppia/mem.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <exception>
#include <fstream>
#include <limits>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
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

    void merge(const AuditReport& other) {
        for (const auto& ob : other.buckets) {
            auto& dst = bucket(ob.id);
            dst.checked += ob.checked;
            dst.failed += ob.failed;
            for (const auto& s : ob.samples) {
                if (dst.samples.size() < 4) dst.samples.push_back(s);
            }
        }
    }

    std::size_t print_and_count_failures() const {
        std::size_t total_checks = 0;
        std::size_t total_fails = 0;
        std::size_t failing_buckets = 0;
        std::printf("\n=== PLANNER PROPERTIES (A1) SCORECARD ===\n");
        for (const auto& b : buckets) {
            total_checks += b.checked;
            total_fails += b.failed + (b.checked == 0 ? 1u : 0u);
            if (b.failed > 0 || !b.checked) ++failing_buckets;
            std::printf("[%s] %-44s checked=%7zu failed=%6zu\n",
                        b.failed == 0 && b.checked > 0 ? "PASS" : "FAIL", b.id.c_str(), b.checked, b.failed);
            for (const auto& s : b.samples) std::printf("       -> %s\n", s.c_str());
        }
        std::printf("TOTAL: checks=%zu failed=%zu failing_invariants=%zu/%zu\n",
                    total_checks, total_fails, failing_buckets, buckets.size());
        return total_fails;
    }
};

int format_rank(weights::QuantFormat f) noexcept {
    switch (f) {
        case weights::QuantFormat::bf16: return 3;
        case weights::QuantFormat::fp8:
        case weights::QuantFormat::mxfp8:
        case weights::QuantFormat::int8: return 2;
        case weights::QuantFormat::nvfp4:
        case weights::QuantFormat::int4: return 1;
        default: return 0;
    }
}

int count_elastic_layers(const mem::MemoryPlan& mp, const mem::ModelFootprint& fp) noexcept {
    int n = 0;
    for (std::size_t i = 0; i < mp.expert_layers.size() && i < fp.moe_layers.size(); ++i) {
        if (mp.expert_layers[i].primary_vram_slots >= fp.moe_layers[i].experts &&
            mp.expert_layers[i].ram_slots > 0) {
            ++n;
        }
    }
    return n;
}

void check_conservation(AuditReport& r, const mem::MemoryPlan& plan,
                        std::span<const mem::DeviceSnapshot> devs,
                        const mem::HostSnapshot& host, const mem::ModelFootprint& fp,
                        const char* tag) {
    auto& b_cons = r.bucket("A1_byte_conservation_and_bounds");
    if (!plan.is_feasible) {
        b_cons.record(!plan.reject_reason.empty(), std::string(tag) + ": empty reject_reason");
        return;
    }
    if (devs.empty() || plan.cards.size() != devs.size()) {
        b_cons.record(false, std::string(tag) + ": device count mismatch");
        return;
    }
    bool ok = (plan.pool.kv.ctx_tokens >= 16) &&
              (plan.pool.kv.initial_mapped_pages <= plan.pool.kv.reserved_pages) &&
              (plan.pool.kv.initial_mapped_pages >= 1);

    const std::size_t pin_cap = mem::probe_host_budget(
        host.mem, host.pinned_bytes, host.pin_limit_bytes, host.pin_headroom_bytes,
        host.has_pin_limit_override, host.is_windows, devs[0].is_unified_memory);
    const std::size_t total_host_pin = mem::sat_add(
        mem::sat_add(plan.is_embed_host ? fp.embed_bytes : std::size_t{0},
                      fp.aux_pinned_ram_bytes),
        mem::sat_add(plan.expert_ram_bytes,
                      mem::sat_add(plan.ple_host_ram_bytes, plan.host_kv_budget_bytes)));
    if (!devs[0].is_unified_memory && total_host_pin > pin_cap) ok = false;

    for (std::size_t c = 0; c < devs.size(); ++c) {
        const mem::CardAllocation& ca = plan.cards[c];
        const mem::DeviceSnapshot& d = devs[c];
        const std::size_t card_used = mem::sat_add(
            mem::sat_add(ca.static_weights_bytes, ca.expert_vram_bytes),
            mem::sat_add(ca.kv_initial_mapped_bytes, ca.scratch_and_graph_bytes));
        if (card_used > d.total_vram_bytes) ok = false;
    }
    b_cons.record(ok, std::string(tag) + ": conservation invariant violated");
}

void audit_vram_monotonicity_and_pareto(AuditReport& r) {
    auto& b_mono = r.bucket("A1_vram_monotonicity_and_pareto");
    const std::array<ModelFixture, 4> fixtures = {
        make_qwen4_iq4xs(), make_qwen36_nvfp4(), make_nemochonk_q4kxl(), make_tiny_4b_vision()};
    const mem::HostSnapshot host64 = make_host(64, 48, false);

    for (const ModelFixture& fx : fixtures) {
        for (mem::CtxMode mode : {mem::CtxMode::fixed, mem::CtxMode::auto_fit}) {
            const int target_ctx = (mode == mem::CtxMode::fixed) ? 262144 : 512000;
            bool prev_feasible = false;
            int prev_ctx = 0;
            double prev_res = 0.0;
            for (std::size_t vram_gib = 12; vram_gib <= 96; vram_gib += 2) {
                const mem::DeviceSnapshot dev = make_device(
                    0, vram_gib, vram_gib * 1024u - 512u, 8, 9, 128, 1008, false, false);
                mem::PlanRequest req{};
                req.ctx = mem::CtxLimit{mode, target_ctx};
                req.kv_format = kv::Format::fp8;
                req.is_kv_format_explicit = true;
                req.kv_grow = true;
                req.is_embed_host = true;
                req.vision_preference = gpu::VisionPreference::off;
                req.dense_repack = mem::DenseRepackMode::native;
                req.max_batch_slots = 1;
                req.is_max_batch_explicit = true;
                req.max_decode_m = 8;

                const mem::MemoryPlan mp = mem::plan(std::span(&dev, 1), host64, fx.fp, req);
                check_conservation(r, mp, std::span(&dev, 1), host64, fx.fp, fx.name);
                if (prev_feasible) {
                    const double cur_res =
                        mem::summarize_residency(mp, fx.cfg.num_layers, fx.cfg.experts).resident_ratio;
                    bool ok = mp.is_feasible;
                    if (ok) {
                        if (mode == mem::CtxMode::fixed || std::abs(cur_res - prev_res) < 1e-6) {
                            ok = (mp.pool.kv.ctx_tokens >= prev_ctx) && (cur_res + 1e-9 >= prev_res);
                        } else {
                            ok = !(mp.pool.kv.ctx_tokens < prev_ctx && cur_res < prev_res);
                        }
                    }
                    std::ostringstream os;
                    os << fx.name << " mode=" << static_cast<int>(mode) << " vram=" << vram_gib
                       << "G feas=" << mp.is_feasible << " ctx=" << mp.pool.kv.ctx_tokens
                       << "(prev " << prev_ctx << ") res=" << cur_res << "(prev " << prev_res << ")";
                    b_mono.record(ok, os.str());
                }
                if (mp.is_feasible) {
                    prev_feasible = true;
                    prev_ctx = mp.pool.kv.ctx_tokens;
                    prev_res =
                        mem::summarize_residency(mp, fx.cfg.num_layers, fx.cfg.experts).resident_ratio;
                }
            }
        }
    }
}

void audit_elastic_full_spread_and_post_1m_residency(AuditReport& r) {
    auto& b_spread = r.bucket("A1_472_elastic_spreads_all_40_layers");
    auto& b_res = r.bucket("A1_471_post_1m_residency_ge_60pct");
    auto& b_ram_mono = r.bucket("A1_elastic_spread_monotonic_in_ram");
    auto& b_kv_starve = r.bucket("host_ram_kv_anti_starvation");
    auto& b_pool = r.bucket("A1_tight_22g_batch3_pool_protection");
    auto& b_fp8_4090 = r.bucket("A1_dense_fp8_repack_24g_4090");

    const ModelFixture q4 = make_qwen4_iq4xs();
    const mem::HostSnapshot host64 = make_host(64, 48, false);

    for (std::size_t vram_gib : {std::size_t{22}, std::size_t{24}}) {
        for (kv::Format fmt : {kv::Format::fp8, kv::Format::seal4, kv::Format::seal2}) {
            auto dev = make_gpu_by_vram(vram_gib);
            dev.vmm_granularity_bytes = 2 * k_mib;
            mem::PlanRequest req{};
            req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 1048576};
            req.kv_format = fmt;
            req.is_kv_format_explicit = true;
            req.kv_grow = true;
            req.is_embed_host = true;
            req.has_drafter = true;
            req.dense_repack = mem::DenseRepackMode::native;
            req.max_decode_m = 8;

            const mem::MemoryPlan mp = mem::plan(std::span(&dev, 1), host64, q4.fp, req);
            check_conservation(r, mp, std::span(&dev, 1), host64, q4.fp, "qwen4_elastic");
            if (mp.is_feasible && !mp.has_spilled_experts) {
                const int el = count_elastic_layers(mp, q4.fp);
                if (el > 0) {
                    const auto pj = nlohmann::json::parse(mem::format_plan(mp, true));
                    const bool json_match = pj.at("elastic_layers").get<int>() == el &&
                                            pj.at("expert_layers").size() == mp.expert_layers.size();
                    std::ostringstream os;
                    os << "Qwen4 " << vram_gib << "G kv=" << kv::name_of(fmt)
                       << " elastic_layers=" << el << "/40 json_match=" << json_match;
                    b_spread.record(el == 40 && json_match, os.str());

                    const auto& kvf = q4.fp.kv_by_format[static_cast<std::size_t>(fmt)];
                    const std::size_t full_kv_bytes =
                        (std::size_t{1048576} / static_cast<std::size_t>(kvf.page_tokens)) *
                        kvf.bytes_per_page();
                    const std::size_t free_boot = mem::sat_sub(
                        mp.cards[0].estimated_free_vram_bytes, mp.cards[0].vram_floor_bytes);
                    const std::size_t deficit = mem::sat_sub(full_kv_bytes, free_boot);
                    if (deficit > 0) {
                        std::vector<std::vector<std::size_t>> chunk_storage;
                        std::vector<moe::PlaneSpec> specs;
                        std::vector<mem::CacheLayer> layers;
                        std::vector<int> live;
                        chunk_storage.reserve(static_cast<std::size_t>(el));
                        const std::size_t mapped_per_layer =
                            math::align_up(std::size_t{256} * q4.fp.moe_layers[0].expert_slab_bytes,
                                           2 * k_mib);
                        for (int i = 0; i < el; ++i) {
                            chunk_storage.emplace_back(mapped_per_layer / (2 * k_mib), 2 * k_mib);
                            specs.push_back(moe::PlaneSpec{
                                .mapped_bytes = mapped_per_layer,
                                .stride_bytes = q4.fp.moe_layers[0].expert_slab_bytes,
                                .granularity_bytes = 2 * k_mib,
                                .fetch_scratch_slots = 0,
                                .max_slots = 256,
                                .chunks = chunk_storage.back(),
                                .layer_index = static_cast<std::size_t>(i),
                            });
                            layers.push_back({i, 64, 256, 1});
                            live.push_back(256);
                        }
                        const models::KvPlaneSpec kv_spec{
                            .mapped_bytes = 0,
                            .page_stride_bytes = deficit,
                            .granularity_bytes = 2 * k_mib,
                            .reserved_bytes = std::numeric_limits<std::size_t>::max(),
                        };
                        models::ElasticRequest step_in{};
                        step_in.current_mapped_pages = 0;
                        step_in.target_pages = 1;
                        step_in.init_mapped_pages = 0;
                        step_in.max_pages = 1;
                        step_in.layers = layers;
                        step_in.live = live;
                        const std::size_t total_expert_bytes =
                            static_cast<std::size_t>(el) * std::size_t{256} *
                            q4.fp.moe_layers[0].expert_slab_bytes;
                        step_in.budget = mem::Snapshot{{mem::Limit{
                            .resource = {mem::ResourceKind::device, 0},
                            .account = {.free_bytes = 0,
                                        .floor_bytes = 0,
                                        .owned_bytes = total_expert_bytes},
                        }}};
                        const auto step =
                            models::plan_elastic_step(step_in, std::span(&kv_spec, 1), specs);
                        const int next_slots =
                            step.counts.empty()
                                ? 64
                                : *std::min_element(step.counts.begin(), step.counts.end());
                        const double kept_pct = 100.0 * static_cast<double>(next_slots) / 256.0;
                        const double physical_opt_pct =
                            100.0 *
                            static_cast<double>(mem::sat_sub(total_expert_bytes, deficit)) /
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
            auto dev = make_gpu_by_vram(24);
            dev.vmm_granularity_bytes = 2 * k_mib;
            const mem::HostSnapshot host = make_host(ram_gib, ram_gib - 4, false);
            mem::PlanRequest req{};
            req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 1048576};
            req.kv_format = fmt;
            req.is_kv_format_explicit = true;
            req.kv_grow = true;
            req.is_embed_host = true;
            const mem::MemoryPlan mp = mem::plan(std::span(&dev, 1), host, q4.fp, req);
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
        const mem::HostSnapshot host = make_host(ram_gib, ram_gib - 4, false);
        const mem::DeviceSnapshot dev24 = make_gpu_by_vram(24);
        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 1048576};
        req.kv_format = kv::Format::seal4;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.is_embed_host = true;
        req.kv_host_mode = tier::HostMode::auto_size;
        req.dense_repack = mem::DenseRepackMode::native;
        const mem::MemoryPlan mp = mem::plan(std::span(&dev24, 1), host, q4.fp, req);
        std::ostringstream os;
        os << "ram=" << ram_gib << "G feas=" << mp.is_feasible
           << " host_kv_mib=" << (mp.host_kv_budget_bytes / k_mib);
        b_kv_starve.record(mp.is_feasible && mp.host_kv_budget_bytes >= k_gib, os.str());
    }

    {
        const mem::DeviceSnapshot dev22 = make_gpu_by_vram(22);
        mem::PlanRequest tight_req{};
        tight_req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 262144};
        tight_req.kv_format = kv::Format::seal4;
        tight_req.is_kv_format_explicit = true;
        tight_req.kv_grow = true;
        tight_req.is_embed_host = true;
        tight_req.max_batch_slots = 3;
        tight_req.is_max_batch_explicit = true;
        tight_req.dense_repack = mem::DenseRepackMode::native;
        tight_req.max_decode_m = 8;

        const mem::MemoryPlan mp = mem::plan(std::span(&dev22, 1), host64, q4.fp, tight_req);
        bool ok = mp.is_feasible && !mp.has_spilled_experts && mp.pool.checkpoint_slots >= 1;
        if (ok) {
            const mem::KvFormatFootprint& kvf =
                q4.fp.kv_by_format[static_cast<std::size_t>(mp.resolved_kv_format)];
            nn::BatchSpec bspec{};
            bspec.max_slots = 8;
            bspec.recommended_max_slots = std::min(8, mp.recommended_max_slots);
            bspec.page_tokens = kvf.page_tokens;
            bspec.kv_page_bytes = kvf.bytes_per_page();
            bspec.max_kv_pages = mp.pool.kv.reserved_pages;
            bspec.slot_state_bytes = q4.fp.bytes_per_slot_state;
            bspec.checkpoint_slots = 4;
            bspec.checkpoint_bytes = q4.fp.bytes_per_checkpoint;
            bspec.max_spec_verify_rows = 32;
            bspec.spec_verify_row_bytes = 2 * k_mib;

            testing::PoolCase pin{};
            pin.spec = bspec;
            pin.requested_max_batch_slots = 3;
            pin.target_ctx_tokens = mp.pool.kv.ctx_tokens;
            const auto& card = mp.cards.front();
            pin.free_vram_bytes = dev22.cuda_free_bytes - card.static_weights_bytes -
                                  card.expert_vram_bytes;
            pin.vram_reserve_bytes = card.vram_floor_bytes + q4.fp.decode_scratch_bytes +
                                     q4.fp.prefill.minimum_bytes + q4.fp.bytes_per_slot_state;
            pin.host_ram_available_bytes = host64.mem.available_bytes;
            pin.kv_grow = true;
            pin.kv_initial_mapped_pages = mp.pool.kv.initial_mapped_pages;
            pin.returned_at_growth = mp.kv_elastic_reclaimable_bytes;
            pin.kv_layout = mp.kv_layout;
            const auto pres = testing::resolve(pin);
            const auto& pool = pres;
            const auto peak = pin.vram_reserve_bytes + card.kv_reserved_bytes +
                              static_cast<std::size_t>(pool.max_slots - 1) * bspec.slot_state_bytes +
                              static_cast<std::size_t>(pool.checkpoint_slots) * bspec.checkpoint_bytes;
            ok = pool.max_slots == 3 && pool.checkpoint_slots >= 1 &&
                 peak <= pin.free_vram_bytes + pin.returned_at_growth;
        }
        b_pool.record(ok, "22GB max_batch=3 collapsed pool slots/checkpoints or spilled");
    }

    {
        const ModelFixture small = make_tiny_4b_vision();
        auto dev4090 = make_gpu_by_vram(24);
        dev4090.vmm_granularity_bytes = 2 * k_mib;
        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 32768};
        req.kv_format = kv::Format::fp8;
        req.kv_grow = true;
        const mem::MemoryPlan mp = mem::plan(std::span(&dev4090, 1), host64, small.fp, req);
        b_fp8_4090.record(mp.is_feasible && mp.dense_fp8_repack,
                          "24GB 4090 small GGUF blocked dense_fp8_repack");
    }
}

void audit_auto_spec_budget_and_mle(AuditReport& r) {
    using namespace seppia::spec;
    auto& b_q4_t8 = r.bucket("A1_471_resident_qwen4_dflash2_int8_T8");
    auto& b_mtp6 = r.bucket("A1_calibrated_mtp_allows_depth_6");
    auto& b_mle_1m = r.bucket("A1_mle_depth_no_262k_hard_zero");
    auto& b_mono_res = r.bucket("A1_auto_budget_monotonic_residency");
    auto& b_mono_hd = r.bucket("A1_auto_budget_monotonic_headroom");
    auto& b_mono_vram = r.bucket("A1_auto_budget_monotonic_vram");
    auto& b_ring_cliff = r.bucket("A1_dflash2_ring_no_48gib_cliff");
    auto& b_16g_cliff = r.bucket("A1_no_16gib_resident_magic_cliff");
    auto& b_outliers = r.bucket("A1_auto_budget_2000_outlier_fuzz");

    const auto host = make_host(128, 112);
    const auto cfg = make_dflash2_config();
    const auto run = [&](const mem::DeviceSnapshot& card, mem::ModelFootprint fp,
                         weights::QuantFormat preference, int block) {
        fp.drafter = {};
        for (const auto format : spec::dflash2_formats(preference, false)) {
            const auto bytes = spec::dflash2::estimate_dflash2_vram_bytes(cfg, format, 2048, false);
            fp.drafter.choices.push_back({.format = format, .device_bytes = bytes,
                                          .load_peak_bytes = bytes});
        }
        mem::PlanRequest req{};
        req.has_drafter = true;
        req.max_decode_m = 8;
        req.ctx = {mem::CtxMode::fixed, 2048};
        const auto plan = mem::plan(std::span(&card, 1), host, fp, req);
        if (!plan.is_feasible) return spec::AutoSpecPlan{.max_verify_nodes = 0};
        const auto& choice = plan.drafter_placement.value();
        return spec::plan_auto_spec_budget({.drafter_kind = Kind::hybrid,
                                       .has_dflash2_checkpoint = true,
                                       .checkpoint_block_size = block,
                                       .drafter_format = choice.format});
    };

    for (const auto& dev : {make_device(0, 22, 22000, 8, 6, 82, 936),
                            make_device(0, 24, 24000, 8, 6, 82, 936), make_gpu_by_vram(24),
                            make_gpu_by_vram(32), make_gpu_by_vram(48), make_gpu_by_vram(96)}) {
        for (std::size_t dense_mb : {1800u, 2200u, 2600u}) {
            for (std::size_t exp_mb : {60u, 68u, 80u}) {
                auto fp = make_qwen4_iq4xs().fp;
                fp.static_dense_bytes = dense_mb * k_mib;
                for (auto& layer : fp.moe_layers) {
                    layer.expert_slab_bytes = exp_mb * k_mib / fp.moe_layers.size();
                }
                const auto p = run(dev, fp, weights::QuantFormat::int8, 8);
                b_q4_t8.record(p.max_verify_nodes >= 8 && p.drafter_format == weights::QuantFormat::int8,
                               "Qwen4 INT8/T8 placement regressed");
            }
        }
    }

    for (int cap : {7, 8, 16}) {
        for (int depth : {6, 7, 8}) {
            const auto p = spec::plan_auto_spec_budget({.drafter_kind = Kind::hybrid,
                                                   .model_max_verify_nodes = cap,
                                                   .model_max_mtp_depth = depth,
                                                   .drafter_format = weights::QuantFormat::int4});
            b_mtp6.record(p.max_verify_nodes == std::min(cap, depth + 1),
                          "MTP depth limited below available verify width");
        }
    }

    {
        spec::MleDepthEstimator mle{};
        mle.set_initial_depth(3);
        for (int i = 0; i < 12; ++i) mle.observe(6, 6);
        for (int64_t ctx : {int64_t{4096}, int64_t{131072}, int64_t{262144}, int64_t{700000},
                            int64_t{1048576}}) {
            const int d = mle.pick_depth(6, 1, ctx, false);
            std::ostringstream os;
            os << "spec::MleDepthEstimator ctx=" << ctx << " returned depth=" << d << " (want >=4)";
            b_mle_1m.record(d >= 4, os.str());
        }
    }

    for (int experts : {0, 128, 256, 512}) {
        auto fp = make_qwen4_iq4xs().fp;
        if (experts == 0) fp.moe_layers.clear();
        for (auto& layer : fp.moe_layers) {
            layer.experts = experts;
            layer.top_k = experts == 512 ? 10 : 8;
        }
        for (int block : {4, 8, 16}) {
            int prev_width = 0;
            for (int percent : {10, 25, 50, 75, 95, 100}) {
                auto card = make_gpu_by_vram(96);
                card.cuda_free_bytes = card.total_vram_bytes * static_cast<std::size_t>(percent) / 100u;
                const auto p = run(card, fp, weights::QuantFormat::bf16, block);
                if (prev_width > 0) {
                    b_mono_res.record(p.max_verify_nodes >= prev_width, "verify width fell as residency grew");
                }
                prev_width = p.max_verify_nodes;
            }

            int prev_rank = -1;
            for (std::size_t free_mib = 1024; free_mib <= 23552; free_mib += 256) {
                auto card = make_gpu_by_vram(24);
                card.cuda_free_bytes = free_mib * k_mib;
                const auto p = run(card, fp, weights::QuantFormat::bf16, block);
                const int rank = p.max_verify_nodes == 0 ? 0 : format_rank(p.drafter_format);
                if (prev_rank >= 0) b_mono_hd.record(rank >= prev_rank, "headroom non-monotonic");
                prev_rank = rank;
            }
            b_mono_hd.record(prev_rank == 3, "no feasible BF16 placement in headroom sweep");

            prev_width = 0;
            for (std::size_t gib = 12; gib <= 96; gib += 4) {
                const auto p = run(make_gpu_by_vram(gib), fp, weights::QuantFormat::int8, block);
                if (gib > 12) {
                    b_mono_vram.record(p.max_verify_nodes >= prev_width, "VRAM increase reduced width");
                }
                if (gib == 20 && experts == 128 && block == 8) {
                    b_16g_cliff.record(prev_width == 8 && p.max_verify_nodes == prev_width,
                                       "16GB and 20GB should both support T8");
                }
                prev_width = p.max_verify_nodes;
            }
        }
    }

    for (std::size_t free_gb : {24u, 32u, 40u, 47u, 48u, 64u}) {
        const int cap = spec::dflash2::default_full_ring_cap(free_gb * k_gib);
        std::ostringstream os;
        os << "free_vram=" << free_gb << "GiB -> default_full_ring_cap=" << cap;
        b_ring_cliff.record(cap == 0 || cap >= 65536, os.str());
    }

    std::mt19937 rng(42);
    for (int i = 0; i < 2000; ++i) {
        spec::AutoSpecInput in{};
        in.max_tokens_explicit = (rng() & 1u) != 0;
        in.explicit_max_tokens = i % 10 == 0 ? std::numeric_limits<int>::max()
                                             : static_cast<int>(rng() % 64) - 16;
        in.max_dflash2_cascade_passes = i % 11 == 0 ? std::numeric_limits<int>::max()
                                                    : static_cast<int>(rng() % 8) - 2;
        const std::array<Kind, 5> kinds = {Kind::none, Kind::suffix, Kind::mtp, Kind::dflash2, Kind::hybrid};
        in.drafter_kind = kinds[rng() % kinds.size()];
        in.has_dflash2_checkpoint = (rng() & 1u) != 0;
        in.checkpoint_block_size = static_cast<int>(rng() % 33);
        in.model_max_verify_nodes = static_cast<int>(rng() % 33);
        in.model_max_mtp_depth = static_cast<int>(rng() % 12);
        const spec::AutoSpecPlan p = spec::plan_auto_spec_budget(in);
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
    const mem::HostSnapshot win_host = make_host(64, 48, true, 32);
    const mem::DeviceSnapshot wddm_trap =
        make_device(0, 24, 23 * 1024, 8, 9, 128, 1008, true, false, true, 14 * 1024);
    mem::PlanRequest wddm_req{};
    wddm_req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 65536};
    wddm_req.kv_format = kv::Format::fp8;
    wddm_req.is_kv_format_explicit = true;
    wddm_req.kv_grow = true;
    wddm_req.is_embed_host = true;
    const mem::MemoryPlan mp_wddm =
        mem::plan(std::span(&wddm_trap, 1), win_host, q4.fp, wddm_req);
    check_conservation(r, mp_wddm, std::span(&wddm_trap, 1), win_host, q4.fp, "wddm_trap");
    b_wddm.record(mp_wddm.is_feasible && mp_wddm.has_spilled_experts,
                  "WDDM nvml_free=14G < cuda_free=23G did not clamp & spill");

    const std::array<mem::DeviceSnapshot, 2> dual_asym = {
        make_device(0, 24, 23 * 1024, 8, 9, 128, 1008, false, false, false, 0, false),
        make_device(1, 8, 7 * 1024, 8, 9, 48, 448, false, false, false, 0, true),
    };
    const mem::HostSnapshot host64 = make_host(64, 48, false);
    const mem::MemoryPlan mp_dual = mem::plan(dual_asym, host64, q4.fp, wddm_req);
    check_conservation(r, mp_dual, dual_asym, host64, q4.fp, "dual_asym");
    b_dual.record(mp_dual.is_feasible, "asymmetric 24G+8G dual-GPU plan infeasible");

    const ModelFixture tiny_vis = make_tiny_4b_vision();
    int prev_cap = 0;
    for (std::size_t vram_gib : {std::size_t{16}, std::size_t{24}, std::size_t{32},
                                 std::size_t{48}, std::size_t{64}, std::size_t{96},
                                 std::size_t{128}}) {
        const mem::DeviceSnapshot d = make_gpu_by_vram(vram_gib);
        const mem::Profile pr = mem::pick(d.facts, mem::Preset::auto_pick, {}, tiny_vis.cfg);
        mem::PlanRequest cap_req{};
        cap_req.ctx = pr.ctx;
        const int eff_cap = cap_req.context_limit(tiny_vis.fp, d.facts.vram_bytes).tokens;
        if (prev_cap > 0) {
            std::ostringstream os;
            os << "vram=" << vram_gib << "G auto_fit ctx=" << eff_cap
               << " < smaller GPU " << prev_cap;
            b_prof_ctx.record(eff_cap >= prev_cap, os.str());
        }
        prev_cap = eff_cap;
        if (vram_gib == 24) {
            b_prof_vis.record(pr.vision_mode != gpu::VisionMode::off,
                              "24GB mem::pick forced vision_mode=off on 4B resident vision model");
        }
    }

    const mem::HostSnapshot host512 = make_host(512, 480, false);
    const mem::DeviceSnapshot dev192 = make_gpu_by_vram(192);
    for (const ModelFixture& out_fx :
         {make_1layer_outlier(), make_1024expert_outlier(), make_2m_ctx_outlier(),
          make_deepseek_v41_flash(), make_muse_glimmer_bf16()}) {
        mem::PlanRequest oreq{};
        oreq.ctx = mem::CtxLimit{mem::CtxMode::fixed, out_fx.cfg.max_position_embeddings > 0
                                                          ? out_fx.cfg.max_position_embeddings
                                                          : 65536};
        oreq.kv_format = kv::Format::fp8;
        oreq.is_kv_format_explicit = true;
        oreq.kv_grow = true;
        const mem::MemoryPlan mp = mem::plan(std::span(&dev192, 1), host512, out_fx.fp, oreq);
        check_conservation(r, mp, std::span(&dev192, 1), host512, out_fx.fp, out_fx.name);
        b_out.record(mp.is_feasible, std::string(out_fx.name) + " infeasible on 192G/512G");
    }
}

void audit_arch_wddm_multigpu_and_ckpt_ladder(AuditReport& r) {
    auto& b_arch = r.bucket("sm80_sm87_16g_12g_sm121_matrix");
    auto& b_wddm4 = r.bucket("wddm_4bracket_and_uma_vmm_off");
    auto& b_mgpu = r.bucket("multigpu_n2_n4_peer_matrix");
    auto& b_ckpt = r.bucket("single_slot_ckpt_ladder");

    const ModelFixture q4 = make_qwen4_iq4xs();
    const ModelFixture nc = make_nemochonk_q4kxl();
    const ModelFixture tiny = make_tiny_4b_vision();
    const mem::HostSnapshot host64 = make_host(64, 48, false);

    const std::array<std::pair<const char*, mem::DeviceSnapshot>, 6> arch_devs{{
        {"sm80_a100_40g", make_device(0, 40, 39 * 1024, 8, 0, 108, 1555, false, false)},
        {"sm80_a100_80g", make_device(0, 80, 79 * 1024, 8, 0, 108, 2039, false, false)},
        {"sm87_orin_64g_uma", make_device(0, 64, 56 * 1024, 8, 7, 16, 204, false, true)},
        {"sm120_5080_16g", make_device(0, 16, 15 * 1024, 12, 0, 84, 960, false, false)},
        {"sm89_4070_12g", make_device(0, 12, 11 * 1024, 8, 9, 46, 504, false, false)},
        {"sm121_dgx_spark_128g_uma", make_device(0, 128, 116 * 1024, 12, 1, 48, 273, false, true)},
    }};

    for (const auto& [name, dev] : arch_devs) {
        const mem::HostSnapshot h = dev.is_unified_memory ? make_host(128, 100, false) : host64;
        for (const ModelFixture* fx : {&q4, &tiny}) {
            mem::PlanRequest req{};
            req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 65536};
            req.kv_format = kv::Format::fp8;
            req.is_kv_format_explicit = true;
            req.kv_grow = true;
            req.is_embed_host = true;
            const mem::MemoryPlan mp = mem::plan(std::span(&dev, 1), h, fx->fp, req);
            check_conservation(r, mp, std::span(&dev, 1), h, fx->fp, name);
            b_arch.record(mp.is_feasible, std::string(name) + "/" + fx->name + " infeasible");
        }
    }

    const mem::HostSnapshot win_host = make_host(64, 48, true, 32);
    for (std::size_t vgib : {std::size_t{6}, std::size_t{8}, std::size_t{10}, std::size_t{12},
                             std::size_t{16}, std::size_t{20}, std::size_t{24}}) {
        const mem::DeviceSnapshot d_wddm =
            make_device(0, vgib, vgib * 1024u - 512u, 8, 9, 60, 504, true, false);
        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::auto_fit, 65536};
        req.kv_format = kv::Format::fp8;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.is_embed_host = true;
        const mem::MemoryPlan mp = mem::plan(std::span(&d_wddm, 1), win_host, tiny.fp, req);
        check_conservation(r, mp, std::span(&d_wddm, 1), win_host, tiny.fp, "wddm_bracket");
        b_wddm4.record(mp.is_feasible || !mp.reject_reason.empty(),
                       "wddm bracket " + std::to_string(vgib) + "G missing reject reason");
    }
    {
        mem::DeviceSnapshot d_wddm_uma =
            make_device(0, 32, 28 * 1024, 12, 1, 48, 256, true, true);
        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 65536};
        req.kv_format = kv::Format::fp8;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        const mem::MemoryPlan mp =
            mem::plan(std::span(&d_wddm_uma, 1), win_host, tiny.fp, req);
        check_conservation(r, mp, std::span(&d_wddm_uma, 1), win_host, tiny.fp, "wddm_uma");
        b_wddm4.record(mp.is_feasible, "wddm+uma 32G tiny model infeasible");
    }
    {
        mem::DeviceSnapshot d_novmm = make_device(0, 24, 23 * 1024, 8, 9, 128, 1008, false, false);
        mem::ModelFootprint fp_novmm = q4.fp;
        fp_novmm.kv_backing = mem::KvBacking::linear;
        mem::PlanRequest req_on{};
        req_on.ctx = mem::CtxLimit{mem::CtxMode::fixed, 131072};
        req_on.kv_format = kv::Format::fp8;
        req_on.is_kv_format_explicit = true;
        req_on.kv_grow = true;
        const mem::MemoryPlan mp_on =
            mem::plan(std::span(&d_novmm, 1), host64, fp_novmm, req_on);
        check_conservation(r, mp_on, std::span(&d_novmm, 1), host64, fp_novmm, "novmm_grow_on");

        mem::PlanRequest req_off = req_on;
        req_off.kv_grow = false;
        const mem::MemoryPlan mp_off =
            mem::plan(std::span(&d_novmm, 1), host64, fp_novmm, req_off);
        check_conservation(r, mp_off, std::span(&d_novmm, 1), host64, fp_novmm, "novmm_grow_off");
        b_wddm4.record(mp_off.is_feasible && mp_off.pool.kv.initial_mapped_pages == mp_off.pool.kv.reserved_pages,
                       "vmm_supported=false kv_grow=off should map full reserved KV");
    }

    {
        mem::PlanRequest mreq{};
        mreq.ctx = mem::CtxLimit{mem::CtxMode::fixed, 131072};
        mreq.kv_format = kv::Format::fp8;
        mreq.is_kv_format_explicit = true;
        mreq.kv_grow = true;
        mreq.is_embed_host = true;

        const std::array<mem::DeviceSnapshot, 2> sym2 = {
            make_device(0, 24, 23 * 1024, 8, 9, 128, 1008, false, false, false, 0, true),
            make_device(1, 24, 23 * 1024, 8, 9, 128, 1008, false, false, false, 0, true),
        };
        const auto mp_sym2 = mem::plan(sym2, host64, nc.fp, mreq);
        check_conservation(r, mp_sym2, sym2, host64, nc.fp, "mgpu_sym2");
        b_mgpu.record(mp_sym2.is_feasible, "sym 2x24G infeasible");

        const std::array<mem::DeviceSnapshot, 3> asym3 = {
            make_device(0, 24, 23 * 1024, 8, 9, 128, 1008, false, false, false, 0, true),
            make_device(1, 12, 11 * 1024, 8, 9, 46, 504, false, false, false, 0, true),
            make_device(2, 8, 7 * 1024, 8, 6, 38, 360, false, false, false, 0, false),
        };
        const auto mp_asym3 = mem::plan(asym3, host64, nc.fp, mreq);
        check_conservation(r, mp_asym3, asym3, host64, nc.fp, "mgpu_asym3");
        b_mgpu.record(mp_asym3.is_feasible, "asym 24+12+8G infeasible");

        const std::array<mem::DeviceSnapshot, 2> zero_peer = {
            make_device(0, 24, 23 * 1024, 8, 9, 128, 1008, false, false, false, 0, true),
            make_device(1, 24, 0, 8, 9, 128, 1008, false, false, false, 0, true),
        };
        const auto mp_zp = mem::plan(zero_peer, host64, q4.fp, mreq);
        check_conservation(r, mp_zp, zero_peer, host64, q4.fp, "mgpu_zero_peer");
        b_mgpu.record(mp_zp.is_feasible && mp_zp.cards[1].expert_vram_bytes == 0,
                      "0-free peer must not receive expert VRAM placement");

        const std::array<mem::DeviceSnapshot, 4> mixed4 = {
            make_device(0, 32, 31 * 1024, 12, 0, 170, 1792, false, false, false, 0, true),
            make_device(1, 24, 23 * 1024, 8, 9, 128, 1008, false, false, false, 0, false),
            make_device(2, 24, 23 * 1024, 8, 6, 82, 936, false, false, false, 0, false),
            make_device(3, 16, 15 * 1024, 12, 0, 84, 960, false, false, false, 0, true),
        };
        mem::PlanRequest reclaim_req = mreq;
        reclaim_req.reclaim_bytes = {{0, std::size_t{2} << 30}, {1, std::size_t{1} << 30}};
        const auto mp_m4 = mem::plan(mixed4, host64, nc.fp, reclaim_req);
        check_conservation(r, mp_m4, mixed4, host64, nc.fp, "mgpu_mixed4");
        b_mgpu.record(mp_m4.is_feasible, "mixed-CC 4-GPU plan infeasible");
    }

    for (const ModelFixture* fx : {&q4, &nc}) {
        auto dev4090 = make_gpu_by_vram(24);
        dev4090.vmm_granularity_bytes = 2 * k_mib;
        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 65536};
        req.kv_format = kv::Format::fp8;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.max_batch_slots = 1;
        const mem::MemoryPlan mp = mem::plan(std::span(&dev4090, 1), host64, fx->fp, req);

        testing::PoolCase pin{};
        pin.spec.branch_mode = nn::BranchMode::checkpointed;
        pin.spec.page_tokens = 16;
        pin.spec.max_slots = 64;
        pin.spec.recommended_max_slots = std::max(1, mp.recommended_max_slots);
        pin.spec.kv_page_bytes =
            fx->fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)].bytes_per_page();
        pin.spec.slot_state_bytes = fx->fp.bytes_per_slot_state;
        pin.spec.checkpoint_bytes = fx->fp.bytes_per_checkpoint;
        pin.spec.checkpoint_slots = 2;
        pin.requested_max_batch_slots = 1;
        pin.target_ctx_tokens = 65536;
        pin.free_vram_bytes = std::size_t{4} << 30;
        pin.host_ram_available_bytes = std::size_t{32} << 30;
        pin.kv_grow = true;
        pin.kv_initial_mapped_pages = mp.pool.kv.initial_mapped_pages;
        const auto pres = testing::resolve(pin);
        std::ostringstream os;
        os << fx->name << " max_batch=1 pool.max_slots=" << pres.max_slots
           << " pool.checkpoint_slots=" << pres.checkpoint_slots;
        b_ckpt.record(mp.is_feasible && pres.checkpoint_slots >= 2, os.str());
    }

    {
        auto dev4090 = make_gpu_by_vram(24);
        dev4090.vmm_granularity_bytes = 2 * k_mib;
        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 512000};
        req.kv_format = kv::Format::fp8;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.is_embed_host = true;
        req.max_batch_slots = 64;
        const mem::MemoryPlan mp = mem::plan(std::span(&dev4090, 1), host64, q4.fp, req);

        const mem::KvFormatFootprint& kvf =
            q4.fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)];
        testing::PoolCase pin{};
        pin.spec.branch_mode = nn::BranchMode::checkpointed;
        pin.spec.page_tokens = kvf.page_tokens;
        pin.spec.max_slots = 64;
        pin.spec.recommended_max_slots = std::max(1, mp.recommended_max_slots);
        pin.spec.kv_page_bytes = kvf.bytes_per_page();
        pin.spec.slot_state_bytes = 48 * k_mib;
        pin.spec.checkpoint_slots = 32;
        pin.spec.checkpoint_bytes = 48 * k_mib;
        pin.spec.max_spec_verify_rows = 64;
        pin.spec.spec_verify_row_bytes = 2 * k_mib;
        pin.requested_max_batch_slots = 0;
        pin.target_ctx_tokens = mp.pool.kv.ctx_tokens;
        pin.free_vram_bytes = std::size_t{1850} << 20;
        pin.host_ram_available_bytes = std::size_t{32} << 30;
        pin.kv_grow = true;
        pin.kv_initial_mapped_pages = mp.pool.kv.initial_mapped_pages;
        pin.returned_at_growth = mp.kv_elastic_reclaimable_bytes;
        const auto pres = testing::resolve(pin);
        std::ostringstream os;
        os << "Qwen4 4090 auto elastic pool slots=" << pres.max_slots
           << " ckpt=" << pres.checkpoint_slots;
        b_ckpt.record(mp.is_feasible && pres.max_slots == 2 &&
                          pres.checkpoint_slots == 1,
                      os.str());
    }
}

void audit_conservation_and_monotonicity_sweep(AuditReport& r) {
    auto& b_cons = r.bucket("50k_exact_conservation");
    auto& b_cap_mono = r.bucket("50k_cap_monotonicity");
    auto& b_res_mono = r.bucket("50k_reserve_monotonicity");
    auto& b_os_inv = r.bucket("50k_physical_os_invariants");
    auto& b_plan_live = r.bucket("plan_memory_os_and_cap_sweep");

    struct OsMode {
        const char* name;
        bool is_windows;
        bool is_wddm;
        bool is_uma;
    };
    const std::array<OsMode, 5> os_modes{{
        {"linux_disc", false, false, false},
        {"win_wddm", true, true, false},
        {"win_tcc", true, false, false},
        {"linux_uma", false, false, true},
        {"win_uma", true, false, true},
    }};

    const std::array<std::size_t, 24> vram_tiers_bytes{{
        4 * k_gib,
        6 * k_gib,
        8 * k_gib,
        (std::size_t{17} << 29) - k_mib,
        (std::size_t{17} << 29),
        (std::size_t{17} << 29) + k_mib,
        (std::size_t{19} << 29) - k_mib,
        (std::size_t{19} << 29),
        (std::size_t{19} << 29) + k_mib,
        10 * k_gib,
        12 * k_gib,
        (std::size_t{25} << 29) - k_mib,
        (std::size_t{25} << 29),
        (std::size_t{25} << 29) + k_mib,
        15 * k_gib - k_mib,
        15 * k_gib,
        15 * k_gib + k_mib,
        16 * k_gib,
        20 * k_gib,
        22 * k_gib,
        24 * k_gib,
        32 * k_gib,
        48 * k_gib,
        96 * k_gib,
    }};

    const std::array<std::size_t, 3> mega_tiers_bytes{{80 * k_gib, 141 * k_gib, 192 * k_gib}};
    std::vector<std::size_t> all_tiers(vram_tiers_bytes.begin(), vram_tiers_bytes.end());
    all_tiers.insert(all_tiers.end(), mega_tiers_bytes.begin(), mega_tiers_bytes.end());

    auto expected_os_tier_floor = [](const OsMode& om, std::size_t total, bool spilled,
                                     bool hybrid) noexcept -> std::size_t {
        if (om.is_uma) {
            std::size_t base = 700 * k_mib;
            if (total <= (std::size_t{17} << 29)) base = 480 * k_mib;
            else if (total <= (std::size_t{25} << 29)) base = 550 * k_mib;
            return mem::sat_add(base, spilled ? 256 * k_mib : 0);
        }
        if (om.is_wddm) {
            std::size_t base = 448 * k_mib;
            if (total >= 15 * k_gib) base = 1280 * k_mib;
            else if (total >= (std::size_t{19} << 29)) base = 960 * k_mib;
            else if (total >= (std::size_t{11} << 29)) base = 640 * k_mib;
            const std::size_t late = spilled ? (hybrid ? 256 * k_mib : 192 * k_mib) : 0;
            const std::size_t fb = mem::sat_add(base, late);
            if (spilled && hybrid && total >= 15 * k_gib) {
                return std::max(fb, std::size_t{1536} * k_mib);
            }
            return fb;
        }
        return 0;
    };

    const std::array<std::optional<std::size_t>, 7> reserves{{
        std::nullopt,
        std::size_t{0},
        64 * k_mib,
        256 * k_mib,
        512 * k_mib,
        1024 * k_mib,
        2048 * k_mib,
    }};

    std::size_t points_checked = 0;
    for (const OsMode& om : os_modes) {
        for (const std::size_t total : all_tiers) {
            const std::size_t cuda_free = mem::sat_sub(total, 512 * k_mib);
            const std::array<std::pair<bool, std::size_t>, 6> nvml_modes{{
                {false, 0},
                {true, cuda_free},
                {true, mem::sat_sub(cuda_free, 2 * k_gib)},
                {true, cuda_free / 2u},
                {true, mem::sat_add(total, 2 * k_gib)},
                {true, 0},
            }};
            for (const auto& [has_nvml, nvml_raw] : nvml_modes) {
                const std::size_t clamped_nvml = std::min(nvml_raw, total);
                const std::size_t raw_free =
                    has_nvml ? std::min(cuda_free, clamped_nvml) : cuda_free;
                const std::size_t host_avail = total;
                const std::size_t base_free =
                    om.is_uma ? std::min(raw_free, host_avail) : raw_free;

                for (const std::size_t reclaim : {std::size_t{0}, 2 * k_gib}) {
                    const std::size_t hw = mem::sat_add(base_free, reclaim);
                    for (const std::size_t fixed : {std::size_t{0}, 180 * k_mib}) {
                        for (const bool spilled : {false, true}) {
                            const bool hybrid = spilled;
                            const std::size_t tier_fl =
                                expected_os_tier_floor(om, total, spilled, hybrid);
                            const std::size_t default_os_fl =
                                std::max(mem::safety_bytes(hw), tier_fl);

                            if (om.is_wddm && spilled && hybrid && total >= 15 * k_gib) {
                                b_os_inv.record(default_os_fl >= 1536 * k_mib,
                                                "WDDM >=15G hybrid floor < 1536 MiB");
                            }
                            if (!om.is_wddm && !om.is_uma) {
                                b_os_inv.record(default_os_fl == mem::safety_bytes(hw) &&
                                                    default_os_fl <= 512 * k_mib,
                                                "Linux/TCC floor != safety_bytes(hw)");
                            }
                            if (om.is_uma) {
                                b_os_inv.record(default_os_fl >= tier_fl,
                                                "UMA lost conservative floor");
                            }

                            const std::size_t knee = mem::sat_sub(hw, default_os_fl);
                            const std::array<std::size_t, 28> caps{{
                                0,
                                1,
                                200 * k_mib,
                                400 * k_mib,
                                450 * k_mib - 1,
                                450 * k_mib,
                                450 * k_mib + 1,
                                4 * k_gib,
                                8 * k_gib,
                                (std::size_t{17} << 29) - k_mib,
                                (std::size_t{17} << 29) + k_mib,
                                std::size_t{11} * k_gib + 512 * k_mib,
                                12 * k_gib,
                                (std::size_t{25} << 29) - k_mib,
                                (std::size_t{25} << 29) + k_mib,
                                15 * k_gib - 100 * k_mib,
                                15 * k_gib - k_mib,
                                15 * k_gib,
                                15 * k_gib + k_mib,
                                16 * k_gib,
                                20 * k_gib,
                                std::size_t{23347} * k_mib,
                                std::size_t{24064} * k_mib,
                                24 * k_gib,
                                mem::sat_sub(knee, k_mib),
                                knee,
                                mem::sat_add(knee, k_mib),
                                std::numeric_limits<std::size_t>::max(),
                            }};

                            const std::size_t unset_usable =
                                mem::usable_with_floor(hw, default_os_fl, 0, fixed);
                            std::vector<std::size_t> pos_caps;
                            pos_caps.reserve(caps.size() + 2);
                            for (std::size_t c : caps) {
                                if (c > 0) pos_caps.push_back(c);
                            }
                            pos_caps.push_back(total);
                            pos_caps.push_back(mem::sat_add(total, 2 * k_gib));
                            std::sort(pos_caps.begin(), pos_caps.end());
                            pos_caps.erase(std::unique(pos_caps.begin(), pos_caps.end()),
                                           pos_caps.end());

                            std::size_t prev_u = 0;
                            bool have_prev = false;
                            for (std::size_t cap : pos_caps) {
                                const std::size_t u =
                                    mem::usable_with_floor(hw, default_os_fl, cap, fixed);
                                const auto raw = std::min(mem::sat_sub(hw, default_os_fl), cap);
                                const bool cons_ok = u == (raw > fixed ? raw - fixed : 0);
                                b_cons.record(cons_ok, om.name);
                                if (have_prev) {
                                    b_cap_mono.record(u >= prev_u, om.name);
                                }
                                if (cap >= knee) {
                                    b_cap_mono.record(u == unset_usable, om.name);
                                }
                                prev_u = u;
                                have_prev = true;
                                ++points_checked;
                            }

                            std::size_t prev_res_u = std::numeric_limits<std::size_t>::max();
                            for (const auto& res_opt : reserves) {
                                if (!res_opt.has_value()) continue;
                                const std::size_t res = *res_opt;
                                const std::size_t u =
                                    mem::usable_with_floor(hw, res, 0, fixed);
                                const std::size_t fl = res;
                                const std::size_t raw_u = mem::sat_sub(hw, res);
                                const bool cons_ok =
                                    (raw_u >= fixed && hw >= fl)
                                        ? (mem::sat_add(mem::sat_add(u, fl), fixed) == hw)
                                        : (u == 0);
                                b_cons.record(cons_ok, om.name);
                                b_res_mono.record(u <= prev_res_u, om.name);
                                prev_res_u = u;
                                ++points_checked;
                            }
                            const std::size_t over_u = mem::usable_with_floor(
                                hw, mem::sat_add(hw, k_gib), 0, fixed);
                            b_res_mono.record(over_u == 0, om.name);
                            ++points_checked;
                        }
                    }
                }
            }
        }
    }
    b_cons.record(points_checked >= 50000, "sweep checked fewer than 50,000 points");

    mem::ModelFootprint light_moe{};
    light_moe.static_dense_bytes = 2 * k_gib;
    light_moe.embed_bytes = 256 * k_mib;
    light_moe.lm_head_bytes = 256 * k_mib;
    light_moe.decode_scratch_bytes = 64 * k_mib;
    light_moe.prefill = mem::WorkingSet{128 * k_mib};
    light_moe.has_slot_checkpoints = true;
    light_moe.bytes_per_slot_state = 32 * k_mib;
    light_moe.bytes_per_checkpoint = 32 * k_mib;
    light_moe.supports_cpu_miss_compute = true;
    light_moe.default_kv_format = kv::Format::fp8;
    for (std::size_t i = 0; i < kv::k_format_count; ++i) light_moe.kv_fallback[i] = kv::Format::fp8;
    light_moe.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 160 * k_kib, 0};
    for (int l = 0; l < 8; ++l) {
        light_moe.moe_layers.push_back(mem::LayerExpertFootprint{
            .layer = l,
            .experts = 64,
            .top_k = 4,
            .expert_slab_bytes = 48 * k_mib,
            .size_class_id = 0,
        });
    }

    const std::array<std::size_t, 12> plan_caps{{
        0,
        8 * k_gib,
        (std::size_t{17} << 29) - k_mib,
        (std::size_t{17} << 29) + k_mib,
        12 * k_gib,
        (std::size_t{25} << 29) - k_mib,
        (std::size_t{25} << 29) + k_mib,
        15 * k_gib - 100 * k_mib,
        15 * k_gib,
        16 * k_gib,
        20 * k_gib,
        24 * k_gib,
    }};
    for (const OsMode& om : os_modes) {
        if (om.is_uma) continue;
        for (const bool blas_warm : {false, true}) {
            for (const SpillMode sm : {SpillMode::gpu, SpillMode::hybrid}) {
                mem::DeviceSnapshot dev = make_device(
                    0, 24, 23 * 1024, 8, 9, 128, 1008, om.is_wddm, om.is_uma);
                dev.is_blas_prewarmed = blas_warm;
                mem::HostSnapshot h = make_host(128, 96, om.is_windows);
                h.supports_avx2 = true;
                h.usable_physical_cores = 16;
                int prev_slots = -1;
                bool saw_feasible = false;
                for (std::size_t cap : plan_caps) {
                    if (cap == 0) continue;
                    mem::PlanRequest req{};
                    req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 8192};
                    req.kv_format = kv::Format::fp8;
                    req.is_kv_format_explicit = true;
                    req.kv_grow = true;
                    req.spill_mode = sm;
                    req.vram_budget_bytes = cap;
                    const mem::MemoryPlan mp =
                        mem::plan(std::span(&dev, 1), h, light_moe, req);
                    if (!mp.is_feasible) {
                        b_plan_live.record(!saw_feasible && !mp.reject_reason.empty(),
                                           std::string(om.name) + ": feasibility regression");
                        continue;
                    }
                    saw_feasible = true;
                    const std::size_t alloc =
                        mp.cards[0].static_weights_bytes + mp.cards[0].expert_vram_bytes +
                        mp.cards[0].kv_initial_mapped_bytes + mp.cards[0].scratch_and_graph_bytes;
                    const bool ok =
                        (alloc + mp.cards[0].estimated_free_vram_bytes ==
                         dev.cuda_free_bytes) &&
                        (mp.cards[0].estimated_free_vram_bytes >= mp.cards[0].vram_floor_bytes) &&
                        (prev_slots < 0 || mp.cards[0].expert_slots_total >= prev_slots);
                    b_plan_live.record(ok, om.name);
                    prev_slots = mp.cards[0].expert_slots_total;
                }
                b_plan_live.record(saw_feasible, std::string(om.name) + ": zero feasible caps");
            }
        }
    }
}

void audit_dense_boundaries(AuditReport& r) {
    auto& exact = r.bucket("dense_exact_byte_boundary");
    const auto host = make_host(64, 48, false);
    mem::ModelFootprint fp{};
    fp.static_dense_bytes = k_gib + 3;
    fp.embed_bytes = 8093;
    fp.lm_head_bytes = 5051;
    fp.vision_bytes = 3691;
    fp.vision_dynamic_peak_bytes = 8129;
    fp.drafter.storage = mem::WorkingSet{17389};
    fp.prefill = mem::WorkingSet{15013};
    fp.decode_scratch_bytes = 2431;
    fp.bytes_per_slot_state = 271;
    fp.has_slot_checkpoints = true;
    fp.bytes_per_checkpoint = 758;
    mem::PlanRequest req{};
    req.is_kv_format_explicit = true;
    req.kv_grow = false;
    req.kv_host_mode = tier::HostMode::disabled;
    req.vram_reserve_bytes = 0;
    auto& kv = fp.kv_by_format[static_cast<std::size_t>(req.kv_format)];
    for (int page : {1, 16, 32, 127, 256}) {
        for (std::size_t stride : {1u, 255u, 256u, 257u, 65537u}) {
            kv = {page, stride, 97};
            for (int ctx : {16, 31, 32, 33, 255, 256, 257, 8191, 8192, 8193, 411856, 501056}) {
                req.ctx = {mem::CtxMode::fixed, ctx};
                const int pages = (ctx + page - 1) / page;
                const auto kv_bytes = 97u + static_cast<std::size_t>(pages) * stride;
                for (int path = 0; path < 12; ++path) {
                    req.has_drafter = (path & 1) != 0;
                    req.is_embed_host = (path & 2) != 0;
                    const auto vmode = path < 4 ? gpu::VisionMode::off :
                        path < 8 ? gpu::VisionMode::resident : gpu::VisionMode::dynamic;
                    req.vision_preference = gpu::vision_preference_from_mode(vmode);
                    const auto weights = k_gib + 3 + 5051 + (*req.is_embed_host ? 0u : 8093u) +
                                         (req.has_drafter ? 17389u : 0u) +
                                         (vmode == gpu::VisionMode::resident ? 3691u : 0u);
                    const auto scratch = 15013u + 2431u + 271u + 758u;
                    const auto live = weights + scratch + kv_bytes;
                    const auto peak = live + (vmode == gpu::VisionMode::dynamic ? 8129u : 0u);
                    for (int source = 0; source < 3; ++source) {
                        for (int delta : {-1, 0, 1}) {
                            auto dev = peak > 23 * k_gib ? make_device(0, 96, 95000, 12, 0, 188, 1792)
                                                         : make_device(0, 24, 23 * 1024, 8, 6, 82, 936);
                            const auto budget = peak - 1 + static_cast<std::size_t>(delta + 1);
                            if (source == 0) dev.cuda_free_bytes = budget;
                            dev.has_nvml_free = source == 1;
                            dev.nvml_free_bytes = dev.has_nvml_free ? budget : 0;
                            req.vram_budget_bytes.reset();
                            if (source == 2) req.vram_budget_bytes = budget;
                            const auto mp = mem::plan(std::span(&dev, 1), host, fp, req);
                            const auto free = source == 2 ? dev.cuda_free_bytes : budget;
                            const bool ok = delta < 0
                                ? !mp.is_feasible && !mp.reject_reason.empty()
                                : mp.is_feasible && mp.cards.size() == 1 &&
                                  mp.cards[0].static_weights_bytes == weights &&
                                  mp.cards[0].scratch_and_graph_bytes == scratch &&
                                  mp.cards[0].kv_initial_mapped_bytes == kv_bytes &&
                                  mp.cards[0].estimated_free_vram_bytes == free - live &&
                                  mp.pool.kv.reserved_pages == pages && mp.pool.kv.ctx_tokens == ctx;
                            exact.record(ok, ok ? "" : "ctx=" + std::to_string(ctx) +
                                " path=" + std::to_string(path) + " source=" + std::to_string(source) +
                                " delta=" + std::to_string(delta) + " " + mp.reject_reason);
                        }
                    }
                }
            }
        }
    }
}

void audit_all_families_kv_ctx_feature_matrix(AuditReport& r, bool exhaustive) {
    struct CardEnv {
        const char* name;
        std::size_t total_gib;
        bool is_win;
        bool is_wddm;
        bool is_uma;
    };
    const std::array<CardEnv, 7> envs{{
        {"ampere_24g", 24, false, false, false},
        {"linux_24g", 24, false, false, false},
        {"wddm_24g", 24, true, true, false},
        {"tcc_24g", 24, true, false, false},
        {"uma_24g", 24, false, false, true},
        {"linux_32g", 32, false, false, false},
        {"linux_96g", 96, false, false, false},
    }};

    const std::array<int, 7> ctx_grid{2048, 8192, 32768, 65536, 262144, 524288, 1048576};
    const std::array<std::optional<bool>, 3> embed_grid{std::nullopt, true, false};
    const std::array<gpu::VisionMode, 3> vision_grid{
        gpu::VisionMode::off, gpu::VisionMode::resident, gpu::VisionMode::dynamic};

    test::TempDir tmp("seppia_matrix_probe");
    const std::vector<std::byte> dummy_embed(16 * 16 * 2, std::byte{0});
    const weights::safetensors::WriteTensor wt{"model.embed_tokens.weight", weights::Storage::bf16,
                                      {16, 16}, dummy_embed};
    weights::safetensors::write_file(tmp.child("model.safetensors"), std::span(&wt, 1));
    {
        std::ofstream cfg_out(tmp.child("config.json"));
        cfg_out << "{}";
    }

    const mem::DeviceSnapshot probe_dev =
        make_device(0, 96, 94 * 1024, 8, 9, 128, 1008, false, false);
    struct FamilyPrep {
        const models::Family* fam = nullptr;
        ModelConfig cfg;
        std::string fname;
        models::DetectedModel det;
        mem::ModelFootprint fp;
        std::vector<kv::Format> supported_fmts;
    };
    std::vector<FamilyPrep> preps;
    for (const models::Family& fam : models::families()) {
        if (!fam.caps.has_runtime) continue;
        SEPPIA_TEST_CHECK(fam.default_config && fam.probe_footprint);
        FamilyPrep p{};
        p.fam = &fam;
        p.cfg = fam.default_config();
        p.fname = std::string(fam.name);
        const bool is_moe = p.cfg.experts > 0;
        const int moe_layers = is_moe ? std::min(p.cfg.num_layers, 40) : 0;
        const std::size_t static_mib = is_moe ? 2800u : 4096u;
        const std::size_t slab_kib = is_moe ? 1920u : 0u;
        p.det.family = fam.id;
        p.det.config = p.cfg;
        models::FootprintProbeInput pin{};
        pin.model_path = tmp.path();
        pin.config = p.cfg;
        pin.facts = probe_dev.facts;
        pin.profile = mem::pick(probe_dev.facts, mem::Preset::auto_pick, {}, p.cfg);
        p.fp = models::probe_footprint(p.det, pin);
        p.fp.static_dense_bytes = static_mib * k_mib;
        p.fp.embed_bytes = 512 * k_mib;
        p.fp.embed_host_payload_bytes = 0;
        p.fp.lm_head_bytes = 512 * k_mib;
        p.fp.vision_bytes = 400 * k_mib;
        p.fp.vision_dynamic_peak_bytes = 528 * k_mib;
        p.fp.drafter.storage = mem::WorkingSet{626 * k_mib};
        p.fp.moe_layers.clear();
        for (int l = 0; l < moe_layers; ++l) {
            p.fp.moe_layers.push_back(mem::LayerExpertFootprint{
                .layer = l,
                .experts = p.cfg.experts > 0 ? p.cfg.experts : 256,
                .top_k = p.cfg.top_k > 0 ? p.cfg.top_k : 8,
                .expert_slab_bytes = slab_kib * k_kib,
                .size_class_id = 0,
            });
        }
        for (std::size_t i = 0; i < kv::k_format_count; ++i) {
            if (p.fp.kv_by_format[i].bytes_per_page() > 0 && p.fp.kv_by_format[i].page_tokens > 0) {
                p.supported_fmts.push_back(static_cast<kv::Format>(i));
            }
        }
        r.bucket("all_families_kv_ctx_feature_matrix").record(!p.supported_fmts.empty(), p.fname);
        preps.push_back(std::move(p));
    }

    struct TaskOut {
        AuditReport report;
        std::size_t attempted = 0;
        std::size_t accepted = 0;
        std::size_t rejected = 0;
        std::exception_ptr error;
    };
    const std::size_t num_tasks = preps.size() * envs.size();
    std::vector<TaskOut> outs(num_tasks);
    std::atomic<std::size_t> next_task{0};
    const unsigned hw = std::thread::hardware_concurrency();
    const std::size_t num_workers =
        std::min<std::size_t>(num_tasks, std::clamp<std::size_t>(hw ? hw : 4u, 4u, 16u));
    std::vector<std::thread> workers;
    workers.reserve(num_workers);

    for (std::size_t w = 0; w < num_workers; ++w) {
        workers.emplace_back([&] {
            for (;;) {
                const std::size_t task_idx = next_task.fetch_add(1, std::memory_order_relaxed);
                if (task_idx >= num_tasks) break;
                try {
                    const std::size_t f_idx = task_idx / envs.size();
                    const std::size_t e_idx = task_idx % envs.size();
                    const FamilyPrep& p = preps[f_idx];
                    const CardEnv& env = envs[e_idx];
                    auto& out = outs[task_idx];
                    auto& lr = out.report;
                    auto& l_matrix = lr.bucket("all_families_kv_ctx_feature_matrix");
                    auto& l_probed = lr.bucket("runtime_providers");
                    auto& l_decisions = lr.bucket("forced_feature_decisions");
                    const bool ampere = e_idx == 0;
                    const bool blackwell = env.total_gib >= 32;
                    const auto dev = make_device(0, env.total_gib, env.total_gib * 1024u - 512u,
                                                 blackwell ? 12 : 8,
                                                 blackwell ? 0 : ampere ? 6 : 9,
                                                 blackwell ? 188 : ampere ? 82 : 128,
                                                 blackwell ? 1792 : ampere ? 936 : 1008,
                                                 env.is_wddm, env.is_uma);
                    const auto host = make_host(128, 96, env.is_win);
                    models::FootprintProbeInput pin{};
                    pin.model_path = tmp.path();
                    pin.config = p.cfg;
                    pin.facts = dev.facts;
                    pin.profile = mem::pick(dev.facts, mem::Preset::auto_pick, {}, p.cfg);
                    const auto native = models::probe_footprint(p.det, pin);
                    const std::string tag = p.fname + "/" + env.name;
                    const auto requires_spill = [&](const mem::ModelFootprint& layout,
                                                    std::size_t fmt_idx, int min_ctx_tokens) {
                        std::size_t weights = layout.static_dense_bytes + layout.lm_head_bytes;
                        for (const auto& layer : layout.moe_layers) {
                            weights +=
                                static_cast<std::size_t>(layer.experts) * layer.expert_slab_bytes;
                        }
                        const std::size_t scratch =
                            layout.aliases_prefill_decode_scratch
                                ? std::max(layout.decode_scratch_bytes,
                                           layout.prefill.preferred_bytes)
                                : layout.decode_scratch_bytes + layout.prefill.preferred_bytes;
                        const auto& kv_fmt = layout.kv_by_format[fmt_idx];
                        const int min_pages = std::max(
                            1, (min_ctx_tokens + kv_fmt.page_tokens - 1) / kv_fmt.page_tokens);
                        const std::size_t kv_bytes = kv_fmt.extent(min_pages, 0).value_or(0);
                        const auto minimum = weights + layout.embed_bytes + scratch + kv_bytes +
                                             layout.bytes_per_slot_state +
                                             layout.bytes_per_checkpoint;
                        return env.is_uma && minimum + mem::safety_bytes(dev.cuda_free_bytes) >
                                                 dev.cuda_free_bytes;
                    };
                    for (const auto fmt : p.supported_fmts) {
                        const auto fi = static_cast<std::size_t>(fmt);
                        mem::PlanRequest req{};
                        req.kv_format = fmt;
                        req.is_kv_format_explicit = true;
                        req.max_decode_m = 8;
                        req.ctx = {mem::CtxMode::fixed, 2048};
                        req.kv_grow = native.supports_kv_grow();
                        const auto raw =
                            mem::plan(std::span(&dev, 1), host, native, req);
                        check_conservation(lr, raw, std::span(&dev, 1), host, native,
                                           tag.c_str());
                        const bool impossible = requires_spill(native, fi, 2048);
                        l_probed.record(
                            impossible
                                ? !raw.is_feasible &&
                                      raw.reject_reason.find("unified-memory") != std::string::npos
                                : raw.is_feasible && raw.resolved_kv_format == fmt &&
                                      raw.pool.kv.ctx_tokens == 2048,
                            tag + " " + raw.reject_reason);
                        std::size_t hits = 0;
                        constexpr std::array<std::size_t, 5> caps{0, 1, 12, 16, 20};
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
                        constexpr bool k_is_sanitizer = true;
#elif defined(__has_feature)
                        constexpr bool k_is_sanitizer =
                            __has_feature(address_sanitizer) || __has_feature(thread_sanitizer);
#else
                        constexpr bool k_is_sanitizer = false;
#endif
                        const int variants = exhaustive ? 1080 : 108;
                        const int variant_stride = (exhaustive && k_is_sanitizer) ? 5 : 1;
                        for (int ctx : ctx_grid) {
                            for (int variant = 0; variant < variants; variant += variant_stride) {
                                req.is_embed_host = embed_grid[variant % 3];
                                req.has_drafter = (variant / 3) % 2 != 0;
                                const gpu::VisionMode expected_vision =
                                    vision_grid[(variant / 6) % 3];
                                req.vision_preference =
                                    gpu::vision_preference_from_mode(expected_vision);
                                req.ctx = {(variant / 18) % 2 ? mem::CtxMode::auto_fit
                                                              : mem::CtxMode::fixed,
                                           ctx};
                                req.max_batch_slots = 1 << ((variant / 36) % 3);
                                req.is_max_batch_explicit = true;
                                req.kv_grow = (variant / 108) % 2 == 0;
                                const auto cap = caps[variant / 216];
                                req.vram_budget_bytes.reset();
                                if (cap) req.vram_budget_bytes = cap * k_gib;
                                const auto mp =
                                    mem::plan(std::span(&dev, 1), host, p.fp, req);
                                ++out.attempted;
                                check_conservation(lr, mp, std::span(&dev, 1), host, p.fp,
                                                   tag.c_str());
                                if (!mp.is_feasible) {
                                    ++out.rejected;
                                    continue;
                                }
                                if (cap == 1) {
                                    l_decisions.record(false, tag + " impossible cap accepted");
                                }
                                ++out.accepted;
                                ++hits;
                                const auto& kv = p.fp.kv_by_format[fi];
                                const int tail_pages = kv::checkpoint_tail_pages(
                                    fmt, p.fp.format_has_slot_checkpoints(fmt), kv.page_tokens);
                                const int pages =
                                    (mp.pool.kv.ctx_tokens + kv.page_tokens - 1) / kv.page_tokens +
                                    tail_pages;
                                const bool ok =
                                    mp.cards.size() == 1 && mp.resolved_kv_format == fmt &&
                                    mp.vision_mode == expected_vision &&
                                    (req.ctx.mode == mem::CtxMode::fixed
                                         ? mp.pool.kv.ctx_tokens == ctx
                                         : mp.pool.kv.ctx_tokens <= ctx) &&
                                    mp.pool.kv.reserved_pages == pages &&
                                    mp.cards[0].kv_reserved_bytes ==
                                        kv.fixed_bytes +
                                            static_cast<std::size_t>(pages) *
                                                kv.bytes_per_page() &&
                                    mp.cards[0].estimated_free_vram_bytes >=
                                        mp.cards[0].vram_floor_bytes &&
                                    (env.is_wddm || env.is_uma ||
                                     mp.cards[0].vram_floor_bytes <= 512 * k_mib);
                                l_matrix.record(
                                    ok, ok ? ""
                                           : tag + " fmt=" + std::to_string(fi) +
                                                 " ctx=" + std::to_string(ctx) +
                                                 " variant=" + std::to_string(variant));
                            }
                        }
                        l_decisions.record(requires_spill(p.fp, fi, 16) ? hits == 0 : hits > 0,
                                           tag + " fmt=" + std::to_string(fi));
                    }
                } catch (...) {
                    outs[task_idx].error = std::current_exception();
                }
            }
        });
    }
    for (auto& w : workers) w.join();

    const int tested_families = static_cast<int>(preps.size());
    std::size_t attempted = 0;
    std::size_t accepted = 0;
    std::size_t rejected = 0;
    for (const auto& out : outs) {
        if (out.error) std::rethrow_exception(out.error);
        r.merge(out.report);
        attempted += out.attempted;
        accepted += out.accepted;
        rejected += out.rejected;
    }

    auto& b_mono = r.bucket("all_families_budget_slot_monotonicity");
    auto& b_json = r.bucket("all_families_json_schema_parity");
    for (const FamilyPrep& p : preps) {
        if (p.fp.moe_layers.empty()) continue;
        const mem::DeviceSnapshot dev24 =
            make_device(0, 24, 23 * 1024, 8, 9, 128, 1008, false, false);
        mem::DeviceSnapshot idle_peer =
            make_device(1, 24, 600, 8, 9, 128, 1008, false, false);
        idle_peer.is_blas_prewarmed = false;
        idle_peer.supports_p2p_to_primary = true;
        const mem::HostSnapshot host = make_host(128, 96, false);

        int prev_slots = -1;
        bool saw_feasible = false;
        for (std::size_t cap_gib : {std::size_t{16}, std::size_t{18}, std::size_t{20},
                                    std::size_t{22}, std::size_t{24}}) {
            mem::PlanRequest req{};
            req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 8192};
            req.kv_format = p.supported_fmts[0];
            req.is_kv_format_explicit = true;
            req.kv_grow = p.fp.supports_kv_grow();
            req.is_embed_host = true;
            req.vram_budget_bytes = cap_gib * k_gib;
            req.peer_gpu_ids = {1};
            const std::array<mem::DeviceSnapshot, 2> devs2{dev24, idle_peer};
            const mem::MemoryPlan mp = mem::plan(devs2, host, p.fp, req);
            if (!mp.is_feasible) {
                b_mono.record(!saw_feasible && !mp.reject_reason.empty(),
                              p.fname + ": feasibility regression");
                continue;
            }
            saw_feasible = true;
            const bool peer_ok =
                mp.cards[1].expert_vram_bytes == 0 &&
                mp.cards[1].estimated_free_vram_bytes >= mp.cards[1].vram_floor_bytes;
            const bool mono_ok =
                (prev_slots < 0) || (mp.cards[0].expert_slots_total >= prev_slots);
            b_mono.record(peer_ok && mono_ok, p.fname);
            prev_slots = mp.cards[0].expert_slots_total;

            if (cap_gib == 24) {
                const auto j = nlohmann::json::parse(mem::format_plan(mp, true));
                const bool schema_ok =
                    j.at("is_feasible").get<bool>() && j.at("cards").size() == 2 &&
                    j.at("cards").at(0).at("vram_floor_bytes").get<std::size_t>() ==
                        mp.cards[0].vram_floor_bytes &&
                    j.at("cards").at(0).at("estimated_free_vram_bytes").get<std::size_t>() ==
                        mp.cards[0].estimated_free_vram_bytes;
                b_json.record(schema_ok, p.fname);
            }
        }
        if (std::string_view(p.fname) != "deepseek") {
            b_mono.record(saw_feasible, p.fname + ": zero feasible caps");
        }
    }
    auto& decisions = r.bucket("forced_feature_decisions");
    std::printf("cross-family inputs=%zu feasible=%zu rejected=%zu families=%d\n",
                attempted, accepted, rejected, tested_families);
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    constexpr std::size_t k_exhaustive_min = 1596000u / 5u;
#elif defined(__has_feature)
    constexpr std::size_t k_exhaustive_min =
        (__has_feature(address_sanitizer) || __has_feature(thread_sanitizer)) ? (1596000u / 5u)
                                                                              : 1596000u;
#else
    constexpr std::size_t k_exhaustive_min = 1596000u;
#endif
    decisions.record(tested_families >= 6 &&
                         attempted >= (exhaustive ? k_exhaustive_min : 159600u) &&
                         rejected > 0 && accepted + rejected == attempted,
                     "cross-family coverage");
}

}  // namespace

int main(int argc, char** argv) {
    const bool exhaustive = argc == 2 && std::string_view(argv[1]) == "--exhaustive";
    return seppia::test::run("planner_properties", [exhaustive] {
        AuditReport report;
        if (exhaustive) {
            audit_all_families_kv_ctx_feature_matrix(report, true);
            SEPPIA_TEST_CHECK(report.print_and_count_failures() == 0);
            return;
        }
        audit_vram_monotonicity_and_pareto(report);
        audit_elastic_full_spread_and_post_1m_residency(report);
        audit_auto_spec_budget_and_mle(report);
        audit_wddm_profile_dual_gpu_and_outliers(report);
        audit_arch_wddm_multigpu_and_ckpt_ladder(report);
        audit_conservation_and_monotonicity_sweep(report);
        audit_dense_boundaries(report);
        audit_all_families_kv_ctx_feature_matrix(report, false);
        const std::size_t failures = report.print_and_count_failures();
        SEPPIA_TEST_EQ(failures, std::size_t{0});
    });
}
