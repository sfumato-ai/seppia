#include "cli/args.h"
#include "core/os.h"
#include "weights/io/safetensors.h"
#include "engine/memory_map.h"
#include "engine/options.h"
#include "engine/schedule.h"
#include "pool_case.h"
#include "gguf_writer.h"
#include "spec/dflash2/config.h"
#include "moe/cache_plan.h"
#include "models/common/elastic_plan.h"
#include "models/common/footprint.h"
#include "models/common/model.h"
#include "nn/pruned_head.h"
#include "models/common/registry.h"
#include "models/common/reclaim.h"
#include "models/muse_glimmer/arch.h"
#include "models/nemochonk/arch.h"
#include "models/qwen35/arch.h"
#include "models/qwen4/arch.h"
#include "plan_fixtures.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "mem/plan.h"
#include "seppia/mem.h"
#include "test_support.h"
#include "tier/budget.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace {

using namespace seppia;
using test_fixtures::k_gib;
using test_fixtures::k_kib;
using test_fixtures::k_mib;

mem::DeviceSnapshot make_dev(int id, std::size_t total_gib, std::size_t free_gib,
                             bool wddm = false, bool uma = false, bool blas_warm = true) {
    auto d = test_fixtures::make_dev_gib(id, total_gib, free_gib, wddm, uma, blas_warm);
    if (!uma) d.vmm_granularity_bytes = 2 * k_mib;
    return d;
}

mem::HostSnapshot make_host(std::size_t total_gib, std::size_t avail_gib,
                            bool is_windows = false, std::size_t pinned_bytes = 0) {
    return test_fixtures::make_host(total_gib, avail_gib, is_windows, 0, true, 16, pinned_bytes);
}

mem::ModelFootprint make_moe_footprint(int num_layers, int experts, int top_k,
                                       std::size_t slab_bytes,
                                       std::size_t static_dense = 1800 * k_mib,
                                       std::size_t embed = 500 * k_mib) {
    mem::ModelFootprint fp{};
    fp.static_dense_bytes = static_dense;
    fp.embed_bytes = embed;
    fp.lm_head_bytes = 200 * k_mib;
    fp.vision_bytes = 450 * k_mib;
    fp.vision_dynamic_peak_bytes = 700 * k_mib;
    fp.drafter.storage = mem::WorkingSet{300 * k_mib};
    fp.decode_scratch_bytes = 96 * k_mib;
    fp.prefill = mem::WorkingSet{192 * k_mib};
    fp.bytes_per_slot_state = 16 * k_mib;
    fp.has_slot_checkpoints = true;
    fp.bytes_per_checkpoint = 4 * k_mib;
    fp.default_kv_format = kv::Format::fp8;
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        fp.kv_fallback[i] = kv::Format::fp8;
    }
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::bf16)] = {16, 320 * k_kib, 0};
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 160 * k_kib, 0};
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::seal4)] = {16, 112 * k_kib, 12 * k_mib};
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::seal2)] = {16, 64 * k_kib, 12 * k_mib};
    fp.moe_layers.reserve(static_cast<std::size_t>(num_layers));
    for (int l = 0; l < num_layers; ++l) {
        fp.moe_layers.push_back(mem::LayerExpertFootprint{
            .layer = l,
            .experts = experts,
            .top_k = top_k,
            .expert_slab_bytes = slab_bytes,
            .size_class_id = 0,
        });
    }
    return fp;
}

mem::ModelFootprint make_dense_footprint() {
    mem::ModelFootprint fp{};
    fp.static_dense_bytes = 4 * k_gib;
    fp.embed_bytes = 512 * k_mib;
    fp.lm_head_bytes = 256 * k_mib;
    fp.decode_scratch_bytes = 128 * k_mib;
    fp.prefill = mem::WorkingSet{256 * k_mib};
    fp.default_kv_format = kv::Format::int8;
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        fp.kv_fallback[i] = kv::Format::int8;
    }
    models::fill_gqa_kv_footprints(ModelConfig::inkling2_mini(), fp);
    return fp;
}

void assert_plan_conservation(const mem::MemoryPlan& plan,
                              std::span<const mem::DeviceSnapshot> devs,
                              const mem::ModelFootprint& fp,
                              std::size_t primary_reclaim_bytes = 0) {
    SEPPIA_TEST_CHECK(plan.is_feasible);
    SEPPIA_TEST_EQ(plan.cards.size(), devs.size());
    for (std::size_t i = 0; i < devs.size(); ++i) {
        const auto& c = plan.cards[i];
        SEPPIA_TEST_CHECK(c.estimated_free_vram_bytes >= c.vram_floor_bytes);
        const std::size_t raw_free = std::min(
            mem::physical_free_vram_bytes(devs[i].cuda_free_bytes, devs[i].nvml_free_bytes,
                                          devs[i].has_nvml_free, devs[i].is_wddm,
                                          devs[i].is_unified_memory),
            devs[i].total_vram_bytes);
        const std::size_t avail_free =
            i == 0 ? std::min(devs[i].total_vram_bytes, mem::sat_add(raw_free, primary_reclaim_bytes))
                   : raw_free;
        const std::size_t used = mem::sat_add(
            mem::sat_add(c.static_weights_bytes, c.expert_vram_bytes),
            mem::sat_add(c.kv_initial_mapped_bytes, c.scratch_and_graph_bytes));
        SEPPIA_TEST_CHECK(mem::sat_add(used, c.vram_floor_bytes) <= avail_free);
    }
    SEPPIA_TEST_EQ(plan.expert_layers.size(), fp.moe_layers.size());
    std::size_t ram_sum = 0;
    for (std::size_t l = 0; l < fp.moe_layers.size(); ++l) {
        const auto& lp = plan.expert_layers[l];
        const auto& lf = fp.moe_layers[l];
        if (lp.primary_vram_slots == lf.experts && lp.peer_vram_slots == 0 &&
            lp.ram_slots == 0 && lp.nvme_slots == 0) {
            SEPPIA_TEST_EQ(lp.fetch_scratch_slots, 0);
        } else if (lp.primary_vram_slots == lf.experts && lp.peer_vram_slots == 0 &&
                   lp.ram_slots == lf.experts && lp.nvme_slots == 0) {
            SEPPIA_TEST_EQ(lp.fetch_scratch_slots, 0);
        } else if (lp.peer_vram_slots == lf.experts) {
            SEPPIA_TEST_EQ(lp.primary_vram_slots, 0);
            SEPPIA_TEST_EQ(lp.ram_slots, 0);
            SEPPIA_TEST_EQ(lp.nvme_slots, 0);
        } else {
            SEPPIA_TEST_CHECK(lp.fetch_scratch_slots + lp.primary_vram_slots < lf.experts);
            SEPPIA_TEST_EQ(lp.ram_slots + lp.nvme_slots, lf.experts);
        }
        ram_sum += static_cast<std::size_t>(lp.ram_slots) * lf.expert_slab_bytes;
    }
    if (plan.expert_backing == mem::ExpertBacking::file_mmap) {
        SEPPIA_TEST_EQ(plan.expert_ram_bytes, std::size_t{0});
        SEPPIA_TEST_EQ(plan.expert_mmap_bytes, ram_sum);
    } else {
        SEPPIA_TEST_EQ(plan.expert_ram_bytes, ram_sum);
    }
}

int oracle_recommended_max_slots(const mem::ModelFootprint& fp,
                                 const mem::MemoryPlan& plan,
                                 int max_batch_slots) {
    const int cap = std::max(1, max_batch_slots);
    if (fp.moe_layers.empty()) return cap;
    int best = cap;
    constexpr std::array<int, 7> k_candidates{1, 2, 4, 8, 16, 32, 64};
    for (std::size_t i = 0; i < fp.moe_layers.size(); ++i) {
        const auto& lf = fp.moe_layers[i];
        const auto& lp = plan.expert_layers[i];
        if (lp.primary_vram_slots >= lf.experts || lf.experts <= 0) continue;
        if (lp.primary_vram_slots <= 0) return 1;
        int layer_best = 1;
        for (int b : k_candidates) {
            if (b > cap) break;
            const double p_miss = 1.0 - static_cast<double>(lf.top_k) / static_cast<double>(lf.experts);
            const double expected_unique =
                static_cast<double>(lf.experts) * (1.0 - std::pow(p_miss, static_cast<double>(b)));
            if (expected_unique <= 0.75 * static_cast<double>(lp.primary_vram_slots)) {
                layer_best = b;
            }
        }
        best = std::min(best, layer_best);
    }
    return std::max(1, best);
}

void test_context_limits() {
    constexpr std::array values{std::numeric_limits<int>::min(), -1, 0, 1, 15, 16, 17, 2047, 2048,
                                2049, 4095, 4096, 4097, std::numeric_limits<int>::max()};
    mem::ModelFootprint fp{};
    mem::PlanRequest req{};
    for (const auto mode : {mem::CtxMode::fixed, mem::CtxMode::auto_fit}) {
        for (const int tokens : values) {
            req.ctx = {mode, tokens};
            for (const int cap : values) {
                fp.max_position_embeddings = cap;
                req.kv_pool_tokens.reset();
                const auto effective = req.context_limit(fp);
                SEPPIA_TEST_EQ(effective.mode, mode);
                const int bound = cap > 0 ? cap : std::numeric_limits<int>::max();
                const int expected = mode == mem::CtxMode::fixed ? tokens : std::min(bound, tokens);
                SEPPIA_TEST_EQ(effective.tokens, expected);
                for (const int pool : values) {
                    req.kv_pool_tokens = pool;
                    const auto fixed = req.context_limit(fp);
                    SEPPIA_TEST_EQ(fixed.mode, mem::CtxMode::fixed);
                    SEPPIA_TEST_EQ(fixed.tokens, pool);
                }
            }
        }
    }
}

void test_layer1_vram_and_host_budget() {
    constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
    SEPPIA_TEST_EQ(mem::sat_add(k_max - 5, 10), k_max);
    SEPPIA_TEST_EQ(mem::sat_add(3, 4), std::size_t{7});
    SEPPIA_TEST_EQ(mem::sat_sub(3, 10), std::size_t{0});
    SEPPIA_TEST_EQ(mem::sat_sub(10, 3), std::size_t{7});

    SEPPIA_TEST_EQ(mem::mul_div_floor(100, 3, 0), std::size_t{0});
    SEPPIA_TEST_EQ(mem::mul_div_floor(100, 0, 3), std::size_t{0});
    SEPPIA_TEST_EQ(mem::mul_div_floor(0, 3, 2), std::size_t{0});
    SEPPIA_TEST_EQ(mem::mul_div_floor(100, 5, 2), std::size_t{250});
    SEPPIA_TEST_EQ(mem::mul_div_floor(k_max, 1, 1), k_max);
    SEPPIA_TEST_EQ(mem::mul_div_floor(k_max, 2, 1), k_max);
    SEPPIA_TEST_EQ(mem::mul_div_floor(k_max - 1, 35, 100), (k_max - 1) / 100 * 35 + ((k_max - 1) % 100 * 35) / 100);
    SEPPIA_TEST_EQ(mem::mul_div_floor(k_max, k_max - 1, k_max), k_max - 1);

    SEPPIA_TEST_EQ(mem::safety_bytes(512 * k_mib), 128 * k_mib);
    SEPPIA_TEST_EQ(mem::safety_bytes(4 * k_gib), 256 * k_mib);
    SEPPIA_TEST_EQ(mem::safety_bytes(24 * k_gib), 512 * k_mib);

    SEPPIA_TEST_EQ(mem::usable_with_floor(10 * k_gib, mem::safety_bytes(10 * k_gib), 0, 0, 0),
                   10 * k_gib - mem::safety_bytes(10 * k_gib));
    SEPPIA_TEST_EQ(mem::usable_with_floor(10 * k_gib, mem::safety_bytes(8 * k_gib), 8 * k_gib, 0, 0),
                   8 * k_gib);
    SEPPIA_TEST_EQ(mem::usable_with_floor(10 * k_gib, k_gib, 6 * k_gib, 0, k_gib),
                   5 * k_gib);

    SEPPIA_TEST_EQ(default_host_pin_limit_bytes(64 * k_gib, true), 30 * k_gib);
    SEPPIA_TEST_EQ(default_host_pin_limit_bytes(64 * k_gib, false), 48 * k_gib);
    SEPPIA_TEST_EQ(default_host_pin_limit_bytes(4 * k_gib, true), 2 * k_gib);
    SEPPIA_TEST_EQ(default_host_pin_limit_bytes(4 * k_gib, false), 2 * k_gib);
    SEPPIA_TEST_EQ(default_host_pin_limit_bytes(6 * k_gib, true), 2 * k_gib);
    SEPPIA_TEST_EQ(default_host_pin_limit_bytes(6 * k_gib, false), 2 * k_gib);
    SEPPIA_TEST_EQ(default_host_pin_limit_bytes(16 * k_gib, false), 12 * k_gib);

    const HostMemInfo m64{64 * k_gib, 20 * k_gib, 20 * k_gib, 0};
    SEPPIA_TEST_EQ(mem::probe_host_budget(m64, 0, 28 * k_gib, 1 * k_gib, false, false, true),
                   std::size_t{0});
    SEPPIA_TEST_EQ(mem::probe_host_budget(m64, 10 * k_gib, 28 * k_gib, 1 * k_gib, false, false, false),
                   18 * k_gib);
    SEPPIA_TEST_EQ(mem::probe_host_budget(m64, 10 * k_gib, 28 * k_gib, 6 * k_gib, false, false, false),
                   14 * k_gib);

    for (std::size_t total : {16 * k_gib, 32 * k_gib, 48 * k_gib, 48 * k_gib + 1, 64 * k_gib}) {
        const HostMemInfo wm{total, total - 4 * k_gib, total - 4 * k_gib, 0};
        const std::size_t limit = default_host_pin_limit_bytes(total, true);
        const std::size_t got =
            mem::probe_host_budget(wm, 0, limit, 2 * k_gib, false, true, false);
        SEPPIA_TEST_CHECK(got <= limit);
        if (total >= 48 * k_gib) {
            SEPPIA_TEST_CHECK(got > 16 * k_gib);
        }
    }
    {
        const HostMemInfo wm{32 * k_gib, 28 * k_gib, 28 * k_gib, 0};
        const std::size_t default_cap =
            mem::probe_host_budget(wm, 0, 16 * k_gib, 2 * k_gib, false, true, false);
        const std::size_t with_ov =
            mem::probe_host_budget(wm, 0, 20 * k_gib, 2 * k_gib, true, true, false);
        SEPPIA_TEST_CHECK(with_ov > default_cap);
        SEPPIA_TEST_EQ(with_ov, 20 * k_gib);
    }
}

void test_hardware_and_multi_gpu_matrix() {
    const mem::ModelFootprint q4_fp = make_moe_footprint(40, 256, 8, 1600 * k_kib);

    {
        auto d3080 = make_dev(0, 10, 8, true, false, true);
        d3080.has_nvml_free = true;
        d3080.nvml_free_bytes = 8 * k_gib;
        const auto h31 = make_host(31, 24, true);
        mem::ModelFootprint r3080_fp =
            make_moe_footprint(40, 256, 8, 2 * k_mib, 3500 * k_mib, 500 * k_mib);
        r3080_fp.supports_nvme_experts = true;
        mem::PlanRequest req{};
        req.kv_format = kv::Format::seal2;
        req.ctx = mem::CtxLimit{mem::CtxMode::auto_fit, 65536};
        req.kv_grow = true;
        req.max_decode_m = 4;
        req.max_batch_slots = 4;
        const std::array<mem::DeviceSnapshot, 1> devs{d3080};
        const mem::MemoryPlan plan = mem::plan(devs, h31, r3080_fp, req);
        assert_plan_conservation(plan, devs, r3080_fp);
        SEPPIA_TEST_CHECK(plan.is_embed_host);
        SEPPIA_TEST_EQ(plan.recommended_max_slots,
                       oracle_recommended_max_slots(r3080_fp, plan, req.max_batch_slots));
        SEPPIA_TEST_EQ(plan.expert_layers[0].fetch_scratch_slots, 0);
        SEPPIA_TEST_CHECK(plan.expert_layers[0].primary_vram_slots >= req.max_decode_m * 8);
    }

    for (std::size_t vram_gib : {12u, 24u, 32u, 96u}) {
        const auto dev = make_dev(0, vram_gib, vram_gib - 1, false, false, true);
        const auto host = make_host(64, 48, false);
        mem::PlanRequest req{};
        req.kv_format = kv::Format::fp8;
        req.ctx = mem::CtxLimit{mem::CtxMode::auto_fit, 65536};
        req.kv_grow = true;
        req.max_decode_m = 4;
        req.max_batch_slots = 8;
        const std::array<mem::DeviceSnapshot, 1> devs{dev};
        const mem::MemoryPlan plan = mem::plan(devs, host, q4_fp, req);
        assert_plan_conservation(plan, devs, q4_fp);
        if (vram_gib >= 32) {
            SEPPIA_TEST_EQ(plan.expert_ram_bytes, std::size_t{0});
            SEPPIA_TEST_EQ(plan.recommended_max_slots, 8);
        }
    }

    {
        const auto d0 = make_dev(0, 12, 11, false, false, true);
        const auto d1 = make_dev(1, 12, 11, false, false, true);
        const auto host = make_host(32, 24, false);
        mem::PlanRequest req{};
        req.kv_format = kv::Format::fp8;
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 16384};
        req.kv_grow = true;
        req.peer_gpu_ids = {1};
        const std::array<mem::DeviceSnapshot, 2> devs{d0, d1};
        const mem::MemoryPlan plan = mem::plan(devs, host, q4_fp, req);
        assert_plan_conservation(plan, devs, q4_fp);
        SEPPIA_TEST_CHECK(plan.cards[1].expert_slots_total > 0);
        int peer_layers = 0;
        for (const auto& lp : plan.expert_layers) {
            if (lp.peer_device_id == 1 && lp.peer_vram_slots > 0) ++peer_layers;
        }
        SEPPIA_TEST_CHECK(peer_layers > 0);
    }

    {
        mem::ModelFootprint huge_fp =
            make_moe_footprint(60, 384, 8, 20 * k_mib, 4 * k_gib, 1 * k_gib);
        huge_fp.supports_nvme_experts = true;
        const auto d0 = make_dev(0, 24, 22, false, false, true);
        const auto d1 = make_dev(1, 24, 22, false, false, true);
        const auto host = make_host(128, 96, false);
        mem::PlanRequest req{};
        req.kv_format = kv::Format::fp8;
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 8192};
        req.kv_grow = true;
        req.peer_gpu_ids = {1};
        const std::array<mem::DeviceSnapshot, 2> devs{d0, d1};
        const mem::MemoryPlan plan = mem::plan(devs, host, huge_fp, req);
        assert_plan_conservation(plan, devs, huge_fp);
        int peer_total = 0;
        int ram_total = 0;
        int nvme_total = 0;
        for (const auto& lp : plan.expert_layers) {
            peer_total += lp.peer_vram_slots;
            ram_total += lp.ram_slots;
            nvme_total += lp.nvme_slots;
        }
        SEPPIA_TEST_CHECK(peer_total > 0 && ram_total > 0 && nvme_total > 0);
    }

    {
        mem::ModelFootprint mixed = make_moe_footprint(6, 32, 2, 16 * k_mib, 1 * k_gib, 128 * k_mib);
        mixed.moe_layers[0].size_class_id = 0;
        mixed.moe_layers[0].expert_slab_bytes = 8 * k_mib;
        mixed.moe_layers[1].size_class_id = 0;
        mixed.moe_layers[1].expert_slab_bytes = 8 * k_mib;
        mixed.moe_layers[2].size_class_id = 1;
        mixed.moe_layers[2].expert_slab_bytes = 16 * k_mib;
        mixed.moe_layers[3].size_class_id = 1;
        mixed.moe_layers[3].expert_slab_bytes = 16 * k_mib;
        mixed.moe_layers[4].size_class_id = 2;
        mixed.moe_layers[4].expert_slab_bytes = 32 * k_mib;
        mixed.moe_layers[5].size_class_id = 2;
        mixed.moe_layers[5].expert_slab_bytes = 32 * k_mib;

        const auto dev = make_dev(0, 6, 4, false, false, true);
        const auto host = make_host(32, 24, false);
        mem::PlanRequest req{};
        req.kv_format = kv::Format::fp8;
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 4096};
        req.kv_grow = true;
        const std::array<mem::DeviceSnapshot, 1> devs{dev};
        const mem::MemoryPlan plan = mem::plan(devs, host, mixed, req);
        assert_plan_conservation(plan, devs, mixed);
        for (int l = 0; l < 6; ++l) {
            SEPPIA_TEST_CHECK(plan.expert_layers[static_cast<std::size_t>(l)].primary_vram_slots >= 1);
        }
    }
}

void test_mutation_proof_and_conservation_invariants() {
    const mem::ModelFootprint fp = make_moe_footprint(20, 64, 4, 4 * k_mib);
    const auto host = make_host(64, 48, false);
    mem::PlanRequest req{};
    req.kv_format = kv::Format::fp8;
    req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 16384};
    req.kv_grow = true;

    {
        auto d_cap = make_dev(0, 24, 20, true, false, true);
        d_cap.has_nvml_free = true;
        d_cap.nvml_free_bytes = 12 * k_gib;
        const std::array<mem::DeviceSnapshot, 1> devs_cap{d_cap};
        const auto p_cap = mem::plan(devs_cap, host, fp, req);
        assert_plan_conservation(p_cap, devs_cap, fp);

        auto d_nocap = make_dev(0, 24, 20, true, false, true);
        const std::array<mem::DeviceSnapshot, 1> devs_nocap{d_nocap};
        const auto p_nocap = mem::plan(devs_nocap, host, fp, req);
        SEPPIA_TEST_CHECK(p_cap.cards[0].estimated_free_vram_bytes <
                          p_nocap.cards[0].estimated_free_vram_bytes);

        auto d_ecc = make_dev(0, 24, 23, false, false, true);
        d_ecc.has_nvml_free = true;
        d_ecc.nvml_free_bytes = 25 * k_gib;
        const std::array<mem::DeviceSnapshot, 1> devs_ecc{d_ecc};
        const auto p_ecc = mem::plan(devs_ecc, host, fp, req);
        assert_plan_conservation(p_ecc, devs_ecc, fp);
    }

    {
        const mem::ModelFootprint dense = make_dense_footprint();
        const auto d_warm = make_dev(0, 24, 20, false, false, true);
        const auto d_cold = make_dev(0, 24, 20, false, false, false);
        mem::PlanRequest dreq{};
        dreq.kv_format = kv::Format::int8;
        dreq.ctx = mem::CtxLimit{mem::CtxMode::fixed, 8192};
        dreq.kv_grow = true;
        const std::array<mem::DeviceSnapshot, 1> w{d_warm};
        const std::array<mem::DeviceSnapshot, 1> c{d_cold};
        const auto pw = mem::plan(w, host, dense, dreq);
        const auto pc = mem::plan(c, host, dense, dreq);
        SEPPIA_TEST_CHECK(pw.is_feasible && pc.is_feasible);
        SEPPIA_TEST_EQ(pw.cards[0].estimated_free_vram_bytes, pc.cards[0].estimated_free_vram_bytes);

        for (std::size_t reserve : {std::size_t{0}, 64 * k_mib, 2048 * k_mib}) {
            mem::PlanRequest r = dreq;
            r.vram_reserve_bytes = reserve;
            const auto pr = mem::plan(w, host, dense, r);
            SEPPIA_TEST_CHECK(pr.is_feasible);
            SEPPIA_TEST_EQ(pr.cards[0].vram_floor_bytes, reserve);
        }
    }

    {
        auto d_uma = make_dev(0, 24, 24, false, true, true);
        const auto h_uma = make_host(24, 10, false);
        mem::PlanRequest ureq{};
        ureq.kv_format = kv::Format::fp8;
        ureq.ctx = mem::CtxLimit{mem::CtxMode::fixed, 8192};
        ureq.kv_grow = true;
        ureq.reclaim_bytes = {{0, 2 * k_gib}};
        mem::ModelFootprint ufp = make_moe_footprint(4, 16, 2, 16 * k_mib, 2 * k_gib, 512 * k_mib);
        ufp.aux_pinned_ram_bytes = 256 * k_mib;
        const std::array<mem::DeviceSnapshot, 1> devs{d_uma};
        const auto pu = mem::plan(devs, h_uma, ufp, ureq);
        SEPPIA_TEST_CHECK(pu.is_feasible);
        SEPPIA_TEST_CHECK(!pu.is_embed_host);
        SEPPIA_TEST_EQ(pu.expert_ram_bytes, std::size_t{0});
        const std::size_t used_total = pu.cards[0].static_weights_bytes +
                                       pu.cards[0].expert_vram_bytes +
                                       pu.cards[0].kv_initial_mapped_bytes +
                                       pu.cards[0].scratch_and_graph_bytes +
                                       ufp.aux_pinned_ram_bytes;
        SEPPIA_TEST_CHECK(used_total <= 12 * k_gib - pu.cards[0].vram_floor_bytes);
    }

    {
        const mem::ModelFootprint dense = make_dense_footprint();
        const auto dev = make_dev(0, 24, 20, false, false, true);
        const auto h128 = make_host(128, 110, false);
        mem::PlanRequest r_auto{};
        r_auto.kv_format = kv::Format::int8;
        r_auto.ctx = mem::CtxLimit{mem::CtxMode::fixed, 32768};
        r_auto.kv_host_mode = tier::HostMode::auto_size;
        const std::array<mem::DeviceSnapshot, 1> devs{dev};
        const auto p_auto = mem::plan(devs, h128, dense, r_auto);
        SEPPIA_TEST_CHECK(p_auto.is_feasible);
        SEPPIA_TEST_CHECK(p_auto.host_kv_budget_bytes > 32 * k_gib);
        SEPPIA_TEST_CHECK(p_auto.host_kv_budget_bytes <= 64 * k_gib);

        mem::PlanRequest r_fixed = r_auto;
        r_fixed.kv_host_mode = tier::HostMode::fixed_bytes;
        r_fixed.kv_host_budget_bytes = 100 * k_gib;
        const auto p_bad = mem::plan(devs, h128, dense, r_fixed);
        SEPPIA_TEST_CHECK(!p_bad.is_feasible);

        r_fixed.kv_host_budget_bytes = 4 * k_gib;
        const auto p_ok = mem::plan(devs, h128, dense, r_fixed);
        SEPPIA_TEST_CHECK(p_ok.is_feasible);
        SEPPIA_TEST_EQ(p_ok.host_kv_budget_bytes, 4 * k_gib);
    }

    {
        const auto dev = make_dev(0, 12, 11, false, false, true);
        const std::array<mem::DeviceSnapshot, 1> devs{dev};
        mem::PlanRequest r_nogrow = req;
        r_nogrow.kv_grow = false;
        r_nogrow.ctx = mem::CtxLimit{mem::CtxMode::auto_fit, 65536};
        const auto p_ng = mem::plan(devs, host, fp, r_nogrow);
        assert_plan_conservation(p_ng, devs, fp);
        SEPPIA_TEST_EQ(p_ng.pool.kv.initial_mapped_pages, p_ng.pool.kv.reserved_pages);
        SEPPIA_TEST_CHECK(p_ng.pool.kv.ctx_tokens >= 16 && p_ng.pool.kv.ctx_tokens <= 65536);

        mem::ModelFootprint tied = fp;
        tied.embed_bytes = 0;
        const auto p_tied = mem::plan(devs, host, tied, r_nogrow);
        assert_plan_conservation(p_tied, devs, tied);
    }

    {
        const auto dev = make_dev(0, 24, 20, false, false, true);
        const std::array<mem::DeviceSnapshot, 1> devs{dev};
        mem::PlanRequest r_fb = req;
        r_fb.kv_format = kv::Format::int8;
        r_fb.is_kv_format_explicit = false;
        const auto p_fb = mem::plan(devs, host, fp, r_fb);
        SEPPIA_TEST_CHECK(p_fb.is_feasible);
        SEPPIA_TEST_CHECK(p_fb.resolved_kv_format == kv::Format::fp8);

        r_fb.is_kv_format_explicit = true;
        const auto p_rej = mem::plan(devs, host, fp, r_fb);
        SEPPIA_TEST_CHECK(!p_rej.is_feasible);
        SEPPIA_TEST_CHECK(!p_rej.reject_reason.empty());
    }

    {
        const auto dev = make_dev(0, 12, 11, false, false, true);
        const std::array<mem::DeviceSnapshot, 1> devs{dev};
        mem::ModelFootprint aux_fp = fp;
        aux_fp.aux_mmap_bytes = 100 * k_gib;
        const auto p_mmap = mem::plan(devs, make_host(16, 12, false), aux_fp, req);
        assert_plan_conservation(p_mmap, devs, aux_fp);

        mem::ModelFootprint vis_fp = make_moe_footprint(4, 16, 2, 16 * k_mib, 2 * k_gib, 128 * k_mib);
        vis_fp.vision_dynamic_peak_bytes = 12 * k_gib;
        mem::PlanRequest r_vis = req;
        r_vis.vision_preference = gpu::VisionPreference::dynamic;
        const auto p_vis_bad = mem::plan(devs, host, vis_fp, r_vis);
        SEPPIA_TEST_CHECK(!p_vis_bad.is_feasible);
        vis_fp.vision_dynamic_peak_bytes = 1 * k_gib;
        const auto p_vis_ok = mem::plan(devs, host, vis_fp, r_vis);
        SEPPIA_TEST_CHECK(p_vis_ok.is_feasible);
        SEPPIA_TEST_CHECK(p_vis_ok.vision_mode == gpu::VisionMode::dynamic);
    }

    {
        const mem::KvFormatFootprint seal2{16, 64 * k_kib, 12 * k_mib};
        const mem::KvFormatFootprint mla{1, 920, 0};
        const auto max_ctx = [](std::size_t avail, const mem::KvFormatFootprint& kvf, int cap) {
            const int cap_pages = 1 + (cap - 1) / kvf.page_tokens;
            const int pages = kvf.fitting_pages(avail, cap_pages);
            return pages == cap_pages ? cap : pages * kvf.page_tokens;
        };
        SEPPIA_TEST_EQ(max_ctx(11 * k_mib, seal2, 512000), 0);
        SEPPIA_TEST_CHECK(max_ctx(16 * k_mib, seal2, 512000) > 0);
        SEPPIA_TEST_CHECK(max_ctx(32 * k_mib, seal2, 512000) >= max_ctx(16 * k_mib, seal2, 512000));
        SEPPIA_TEST_EQ(max_ctx(920 * 1000, mla, 512000), 1000);
    }

    {
        const auto host_big = make_host(64, 48, false);
        const mem::ModelFootprint cliff_fp = make_moe_footprint(8, 32, 4, 8 * k_mib, 1 * k_gib, 128 * k_mib);
        mem::PlanRequest r_cliff = req;
        r_cliff.ctx = mem::CtxLimit{mem::CtxMode::fixed, 4096};
        for (std::size_t free_mib = 2048; free_mib <= 5120; free_mib += 16) {
            mem::DeviceSnapshot d = make_dev(0, 8, 8, false, false, true);
            d.cuda_free_bytes = free_mib * k_mib;
            const std::array<mem::DeviceSnapshot, 1> devs{d};
            const auto p = mem::plan(devs, host_big, cliff_fp, r_cliff);
            if (p.is_feasible) assert_plan_conservation(p, devs, cliff_fp);
        }
    }
}

void test_recommended_max_slots_oracle() {
    const mem::ModelFootprint dense = make_dense_footprint();
    const auto d24 = make_dev(0, 24, 20, false, false, true);
    const auto host = make_host(64, 48, false);
    const std::array<mem::DeviceSnapshot, 1> devs{d24};
    mem::PlanRequest req{};
    req.kv_format = kv::Format::int8;
    req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 8192};
    req.max_batch_slots = 32;
    const auto p_dense = mem::plan(devs, host, dense, req);
    SEPPIA_TEST_EQ(p_dense.recommended_max_slots, 32);

    const mem::ModelFootprint moe_fp = make_moe_footprint(4, 256, 8, 16 * k_mib, 1 * k_gib, 128 * k_mib);
    mem::PlanRequest mreq{};
    mreq.kv_format = kv::Format::fp8;
    mreq.ctx = mem::CtxLimit{mem::CtxMode::fixed, 4096};
    mreq.max_batch_slots = 64;
    mreq.max_decode_m = 1;
    std::vector<int> seen_b;
    bool saw_feasible = false;
    for (std::size_t free_mib = 3072; free_mib <= 20480; free_mib += 256) {
        mem::DeviceSnapshot d = make_dev(0, 24, 24, false, false, true);
        d.cuda_free_bytes = free_mib * k_mib;
        const std::array<mem::DeviceSnapshot, 1> ds{d};
        const auto p = mem::plan(ds, host, moe_fp, mreq);
        if (!p.is_feasible) {
            SEPPIA_TEST_CHECK(!saw_feasible);
            SEPPIA_TEST_CHECK(!p.reject_reason.empty());
            continue;
        }
        saw_feasible = true;
        const int want = oracle_recommended_max_slots(moe_fp, p, 64);
        SEPPIA_TEST_EQ(p.recommended_max_slots, want);
        if (std::find(seen_b.begin(), seen_b.end(), want) == seen_b.end()) {
            seen_b.push_back(want);
        }
    }
    SEPPIA_TEST_CHECK(seen_b.size() >= 5);
}

void write_synthetic_qwen4_gguf(const std::filesystem::path& path) {
    test::GgufWriter w;
    w.header(5, 27);
    w.kv_str("general.architecture", "qwen4exp");
    w.kv_u32("qwen4exp.embedding_length", 2048);
    w.kv_u32("qwen4exp.block_count", 40);
    w.kv_u32("qwen4exp.attention.head_count", 16);
    w.kv_u32("qwen4exp.attention.head_count_kv", 2);
    w.kv_u32("qwen4exp.attention.key_length", 256);
    w.kv_u32("qwen4exp.expert_feed_forward_length", 512);
    w.kv_u32("qwen4exp.expert_shared_feed_forward_length", 512);
    w.kv_u32("qwen4exp.expert_count", 256);
    w.kv_u32("qwen4exp.expert_used_count", 8);
    w.kv_u32("qwen4exp.vocab_size", 248320);
    w.kv_u32("qwen4exp.rope.dimension_count", 64);
    w.kv_f32("qwen4exp.rope.freq_base", 10000000.0f);
    w.kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    w.kv_u32("qwen4exp.full_attention_interval", 4);
    w.kv_u32("qwen4exp.hyper_connection.count", 4);
    w.kv_u32("qwen4exp.hyper_connection.low_rank", 256);
    w.kv_u32("qwen4exp.ssm.group_count", 16);
    w.kv_u32("qwen4exp.ssm.time_step_rank", 32);
    w.kv_u32("qwen4exp.ssm.state_size", 128);
    w.kv_u32("qwen4exp.ssm.conv_kernel", 4);
    w.kv_u32("qwen4exp.attention.indexer.head_count", 4);
    w.kv_u32("qwen4exp.attention.indexer.key_length", 128);
    w.kv_u32("qwen4exp.attention.indexer.top_k", 2048);
    const std::array<uint32_t, 4> cr{0, 0, 0, 4};
    w.kv_u32_array("qwen4exp.attention.compress_ratios", cr);
    const std::array<uint32_t, 1> ple_l{1};
    w.kv_u32_array("qwen4exp.ple.layers", ple_l);
    w.kv_u32("qwen4exp.embedding_length_per_layer_input", 128);

    uint64_t off = 0;
    auto add_tensor = [&](const char* name, std::initializer_list<uint64_t> dims,
                          uint64_t byte_len) {
        w.str(name);
        w.pod<uint32_t>(static_cast<uint32_t>(dims.size()));
        for (uint64_t d : dims) w.pod<uint64_t>(d);
        w.pod<uint32_t>(30u);
        w.pod<uint64_t>(off);
        off += ((byte_len + 31u) / 32u) * 32u;
    };
    add_tensor("token_embd.weight", {32, 64}, 32ULL * 64 * 2);
    add_tensor("output.weight", {32, 64}, 32ULL * 64 * 2);
    add_tensor("blk.0.attn_q.weight", {64, 64}, 64ULL * 64 * 2);
    add_tensor("blk.0.ffn_gate_exps.weight", {32, 16, 4}, 32ULL * 16 * 4 * 2);
    add_tensor("blk.2.ffn_gate_exps.weight", {32, 16, 4}, 32ULL * 16 * 4 * 2);

    w.pad_to(32);
    std::vector<std::byte> zeros(static_cast<std::size_t>(off), std::byte{0});
    w.raw(zeros.data(), zeros.size());
    w.write_to(path);
}

void test_probe_footprint_and_cli_plan() {
    test::TempDir tmp("seppia_r4_plan");
    const auto q4_gguf = tmp.child("qwen4_meta.gguf");
    write_synthetic_qwen4_gguf(q4_gguf);

    const models::DetectedModel det_q4 = models::detect_model(q4_gguf);
    models::FootprintProbeInput in_q4{};
    in_q4.model_path = q4_gguf;
    in_q4.profile = mem::pick(make_dev(0, 24, 22).facts, mem::Preset::auto_pick, {}, det_q4.config);
    const mem::ModelFootprint fp_q4 = models::probe_footprint(det_q4, in_q4);
    SEPPIA_TEST_EQ(fp_q4.moe_layers.size(), std::size_t{2});
    SEPPIA_TEST_EQ(fp_q4.moe_layers[0].layer, 0);
    SEPPIA_TEST_EQ(fp_q4.moe_layers[1].layer, 2);
    SEPPIA_TEST_CHECK(fp_q4.embed_bytes > 0 && fp_q4.lm_head_bytes > 0);
    SEPPIA_TEST_CHECK(fp_q4.default_kv_format == kv::Format::fp8);
    SEPPIA_TEST_CHECK(fp_q4.prefer_default_kv_format);
    for (kv::Format fmt : {kv::Format::bf16, kv::Format::fp8, kv::Format::int8, kv::Format::seal4,
                           kv::Format::seal42, kv::Format::seal3, kv::Format::seal2}) {
        const auto& kv_fp = fp_q4.kv_by_format[static_cast<std::size_t>(fmt)];
        SEPPIA_TEST_EQ(kv_fp.page_tokens, 16);
        SEPPIA_TEST_CHECK(kv_fp.bytes_per_page() > 0);
    }
    const std::size_t fp8_b = fp_q4.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)].bytes_per_page();
    const std::size_t i8_b = fp_q4.kv_by_format[static_cast<std::size_t>(kv::Format::int8)].bytes_per_page();
    SEPPIA_TEST_EQ(i8_b - fp8_b, static_cast<std::size_t>(det_q4.config.effective_full_visits()) * 16 *
                                     det_q4.config.kv_heads * (32 - 8));
    SEPPIA_TEST_EQ(fp8_b, static_cast<std::size_t>(det_q4.config.effective_full_visits()) *
                              (16 * det_q4.config.kv_heads * (det_q4.config.head_dim * 2 + 8) + 4 * 128));
    SEPPIA_TEST_CHECK(fp_q4.static_dense_bytes > 0);

    {
        const std::array<mem::DeviceSnapshot, 1> dev3090{make_dev(0, 24, 22, false, false, false)};
        const std::array<mem::DeviceSnapshot, 1> dev4090{make_dev(0, 24, 22, false, false, true)};
        const std::array<mem::DeviceSnapshot, 1> dev5090{make_dev(0, 32, 30, false, false, true)};
        const mem::HostSnapshot host = make_host(64, 48);
        for (const auto& devs : {dev3090, dev4090, dev5090}) {
            for (kv::Format auto_req : {kv::Format::fp8, kv::Format::int8}) {
                mem::PlanRequest r{};
                r.ctx = mem::CtxLimit{mem::CtxMode::fixed, 4096};
                r.kv_format = auto_req;
                r.is_kv_format_explicit = false;
                const auto p = mem::plan(devs, host, fp_q4, r);
                SEPPIA_TEST_CHECK(p.is_feasible);
                SEPPIA_TEST_CHECK(p.resolved_kv_format == kv::Format::fp8);
            }
        }
        for (kv::Format fmt : {kv::Format::bf16, kv::Format::fp8, kv::Format::int8,
                               kv::Format::seal4, kv::Format::seal42, kv::Format::seal3,
                               kv::Format::seal2}) {
            mem::PlanRequest r{};
            r.ctx = mem::CtxLimit{mem::CtxMode::fixed, 4096};
            r.kv_format = fmt;
            r.is_kv_format_explicit = true;
            const auto p = mem::plan(dev4090, host, fp_q4, r);
            SEPPIA_TEST_CHECK(p.is_feasible);
            SEPPIA_TEST_CHECK(p.resolved_kv_format == fmt);
        }
        {
            mem::PlanRequest r{};
            r.ctx = mem::CtxLimit{mem::CtxMode::fixed, 4096};
            r.kv_format = static_cast<kv::Format>(kv::k_format_count);
            r.is_kv_format_explicit = true;
            const auto p = mem::plan(dev4090, host, fp_q4, r);
            SEPPIA_TEST_CHECK(!p.is_feasible);
            SEPPIA_TEST_CHECK(p.reject_reason.find("invalid KV format") != std::string::npos);
        }
    }

    const auto ink_dir = tmp.child("inkling_meta");
    test::write_text_file(
        ink_dir / "config.json",
        R"({"model_type":"inkling2","hidden_size":1536,"num_hidden_layers":12,"num_attention_heads":8,
            "num_key_value_heads":2,"head_dim":256,"intermediate_size":6144,"vocab_size":262144})");
    const std::vector<std::byte> dummy_embed(16 * 16 * 2, std::byte{0});
    const weights::safetensors::WriteTensor wt{"model.embed_tokens.weight", weights::Storage::bf16, {16, 16},
                                      dummy_embed};
    weights::safetensors::write_file(ink_dir / "model.safetensors", std::span(&wt, 1));
    const models::DetectedModel det_ink = models::detect_model(ink_dir);
    models::FootprintProbeInput in_ink{};
    in_ink.model_path = ink_dir;
    in_ink.profile = mem::pick(make_dev(0, 24, 22).facts, mem::Preset::auto_pick, {}, det_ink.config);
    SEPPIA_TEST_CHECK(det_ink.family == models::ArchFamily::inkling2);
    auto unregistered = det_ink;
    unregistered.family = models::ArchFamily::unknown;
    SEPPIA_TEST_THROWS(models::probe_footprint(unregistered, in_ink), std::runtime_error);
    const mem::ModelFootprint fp_ink = models::probe_footprint(det_ink, in_ink);
    SEPPIA_TEST_CHECK(fp_ink.moe_layers.empty());
    SEPPIA_TEST_CHECK(fp_ink.kv_by_format[static_cast<std::size_t>(kv::Format::int8)].bytes_per_page() > 0);
    models::FootprintProbeInput std_in{};
    std_in.model_path = ink_dir;
    std_in.config = det_ink.config;
    std_in.profile = in_ink.profile;
    SEPPIA_TEST_CHECK(models::probe_standard_footprint(std_in)
                          .kv_by_format[static_cast<std::size_t>(kv::Format::fp8)]
                          .bytes_per_page() > 0);

    const std::string q4_str = q4_gguf.string();
    {
        std::ostringstream out;
        std::ostringstream err;
        std::vector<std::string> storage{"seppia", q4_str, "--json"};
        std::vector<char*> argv;
        for (auto& s : storage) argv.push_back(s.data());
        const int rc = cli::run_plan(
            static_cast<int>(argv.size()), argv.data(),
            engine::PlanHardware{{make_dev(0, 24, 22)}, make_host(64, 48)}, out, err);
        SEPPIA_TEST_EQ(rc, 0);
        const auto j = nlohmann::json::parse(out.str());
        SEPPIA_TEST_CHECK(j.at("is_feasible").get<bool>());
        SEPPIA_TEST_CHECK(j.at("cards").size() == 1);
        SEPPIA_TEST_CHECK(j.at("recommended_max_slots").get<int>() >= 1);
    }
    {
        std::ostringstream out;
        std::ostringstream err;
        std::vector<std::string> storage{"seppia", q4_str, "--json"};
        std::vector<char*> argv;
        for (auto& s : storage) argv.push_back(s.data());
        mem::DeviceSnapshot tiny = make_dev(0, 1, 1);
        tiny.cuda_free_bytes = 64 * k_mib;
        tiny.total_vram_bytes = 128 * k_mib;
        const int rc = cli::run_plan(static_cast<int>(argv.size()), argv.data(),
                                     engine::PlanHardware{{tiny}, make_host(4, 2)}, out, err);
        SEPPIA_TEST_EQ(rc, 2);
        const auto j = nlohmann::json::parse(out.str());
        SEPPIA_TEST_CHECK(!j.at("is_feasible").get<bool>());
        SEPPIA_TEST_CHECK(!j.at("reject_reason").get<std::string>().empty());
    }
}

void test_dense_fp8_repack_planning() {
    mem::ModelFootprint fp = make_moe_footprint(40, 256, 8, 1600 * k_kib);
    fp.has_lowbit_gguf_dense = true;
    fp.has_gguf_quant_dense = true;
    fp.dense_fp8_repack_delta_bytes = 400 * k_mib;

    const auto host = make_host(64, 48, false);
    mem::PlanRequest req{};
    req.kv_format = kv::Format::fp8;
    req.ctx = mem::CtxLimit{mem::CtxMode::auto_fit, 65536};
    req.kv_grow = true;
    req.max_decode_m = 4;
    req.max_batch_slots = 8;

    const auto dev5090 = make_dev(0, 32, 31, false, false, true);
    const std::array<mem::DeviceSnapshot, 1> d32{dev5090};

    const auto plan_auto_32 = mem::plan(d32, host, fp, req);
    assert_plan_conservation(plan_auto_32, d32, fp);
    SEPPIA_TEST_CHECK(plan_auto_32.dense_fp8_repack);
    SEPPIA_TEST_EQ(plan_auto_32.dense_fp8_repack_bytes, fp.dense_fp8_repack_delta_bytes);

    mem::PlanRequest req_native = req;
    req_native.dense_repack = mem::DenseRepackMode::native;
    const auto plan_native_32 = mem::plan(d32, host, fp, req_native);
    assert_plan_conservation(plan_native_32, d32, fp);
    SEPPIA_TEST_CHECK(!plan_native_32.dense_fp8_repack);
    SEPPIA_TEST_EQ(plan_native_32.dense_fp8_repack_bytes, std::size_t{0});
    SEPPIA_TEST_EQ(plan_auto_32.cards[0].static_weights_bytes -
                       plan_native_32.cards[0].static_weights_bytes,
                   fp.dense_fp8_repack_delta_bytes);

    const auto dev4090 = make_dev(0, 24, 23, false, false, true);
    const std::array<mem::DeviceSnapshot, 1> d24{dev4090};
    const auto plan_auto_24 = mem::plan(d24, host, fp, req);
    assert_plan_conservation(plan_auto_24, d24, fp);
    SEPPIA_TEST_CHECK(plan_auto_24.dense_fp8_repack);
    SEPPIA_TEST_EQ(plan_auto_24.dense_fp8_repack_bytes, fp.dense_fp8_repack_delta_bytes);

    mem::PlanRequest req_fp8 = req;
    req_fp8.dense_repack = mem::DenseRepackMode::fp8;
    const auto plan_fp8_24 = mem::plan(d24, host, fp, req_fp8);
    assert_plan_conservation(plan_fp8_24, d24, fp);
    SEPPIA_TEST_CHECK(plan_fp8_24.dense_fp8_repack);
    SEPPIA_TEST_EQ(plan_fp8_24.dense_fp8_repack_bytes, fp.dense_fp8_repack_delta_bytes);

    auto dev3090_big = make_dev(0, 32, 31, false, false, true);
    dev3090_big.facts.cc_major = 8;
    dev3090_big.facts.cc_minor = 6;
    dev3090_big.facts.has_fp8 = false;
    const std::array<mem::DeviceSnapshot, 1> d_nofp8{dev3090_big};
    const auto plan_nofp8_auto = mem::plan(d_nofp8, host, fp, req);
    assert_plan_conservation(plan_nofp8_auto, d_nofp8, fp);
    SEPPIA_TEST_CHECK(!plan_nofp8_auto.dense_fp8_repack);
    const auto plan_nofp8_force = mem::plan(d_nofp8, host, fp, req_fp8);
    SEPPIA_TEST_CHECK(!plan_nofp8_force.is_feasible);

    const std::size_t tight_free =
        plan_native_32.cards[0].static_weights_bytes + plan_native_32.cards[0].expert_vram_bytes +
        plan_native_32.cards[0].kv_initial_mapped_bytes +
        plan_native_32.cards[0].scratch_and_graph_bytes + plan_native_32.cards[0].vram_floor_bytes +
        128 * k_mib;
    auto dev_tight = dev5090;
    dev_tight.cuda_free_bytes = tight_free;
    const std::array<mem::DeviceSnapshot, 1> d_tight{dev_tight};
    const auto plan_tight = mem::plan(d_tight, host, fp, req);
    assert_plan_conservation(plan_tight, d_tight, fp);
    SEPPIA_TEST_CHECK(!plan_tight.dense_fp8_repack);
    SEPPIA_TEST_CHECK(!plan_tight.has_spilled_experts);

    const auto j = nlohmann::json::parse(mem::format_plan(plan_auto_32, true));
    SEPPIA_TEST_CHECK(j.at("dense_fp8_repack").get<bool>());
    SEPPIA_TEST_EQ(j.at("dense_fp8_repack_bytes").get<std::size_t>(),
                   fp.dense_fp8_repack_delta_bytes);
}

void test_vram_budget_floor_and_hardware_tier_sweep() {
    for (const auto cap : {12 * k_gib, 20 * k_gib}) {
        for (const auto owned : {std::size_t{0}, cap - 450 * k_mib, cap - 1, cap, cap + 1}) {
            const auto remaining = owned < cap ? cap - owned : 0;
            SEPPIA_TEST_EQ(mem::usable_with_floor(24 * k_gib, 512 * k_mib, cap, 0, owned),
                           remaining);
            SEPPIA_TEST_EQ(mem::usable_with_floor(24 * k_gib, 0, cap, 0, owned), remaining);
            SEPPIA_TEST_EQ(mem::usable_with_floor(512 * k_mib + 1, 512 * k_mib, cap, 0, owned),
                           remaining ? 1u : 0u);
            SEPPIA_TEST_EQ(mem::usable_with_floor(512 * k_mib, 512 * k_mib, cap, 0, owned), 0u);
        }
    }
    SEPPIA_TEST_EQ(mem::usable_with_floor(8 * k_gib, mem::safety_bytes(8 * k_gib), 0, 0, 6 * k_gib),
                   8 * k_gib - mem::safety_bytes(8 * k_gib));
    SEPPIA_TEST_EQ(mem::usable_above_floor(5 * k_gib, 4 * k_gib, true, 3 * k_gib), 1 * k_gib);
    SEPPIA_TEST_EQ(mem::usable_above_floor(5 * k_gib, 5 * k_gib, false, 128 * k_mib),
                   5 * k_gib - 128 * k_mib);
    SEPPIA_TEST_EQ(mem::usable_above_floor(5 * k_gib, 5 * k_gib, false, 0),
                   5 * k_gib);
    SEPPIA_TEST_EQ(mem::usable_above_floor(5 * k_gib, 4 * k_gib, true, 128 * k_mib),
                   4 * k_gib - 128 * k_mib);
    SEPPIA_TEST_EQ(mem::usable_above_floor(5 * k_gib, 4 * k_gib, true, 0),
                   4 * k_gib);
    SEPPIA_TEST_EQ(mem::usable_above_floor(2 * k_gib, 2 * k_gib, false, 3 * k_gib),
                   std::size_t{0});

    const mem::ModelFootprint fp = make_moe_footprint(40, 256, 8, 2 * k_mib, 3 * k_gib, 512 * k_mib);
    const auto host = make_host(64, 48, false);
    struct TierCase {
        std::size_t total_gib;
        std::size_t free_mib;
        std::size_t budget_gib;
    };
    const std::array<TierCase, 10> cases{{
        {16, 15 * 1024, 0},
        {16, 15 * 1024, 11},
        {24, 13824, 11},
        {24, 23 * 1024, 11},
        {24, 23 * 1024, 16},
        {24, 23 * 1024, 0},
        {32, 31 * 1024, 16},
        {32, 31 * 1024, 24},
        {96, 94 * 1024, 32},
        {96, 94 * 1024, 0},
    }};
    for (const TierCase& tc : cases) {
        mem::DeviceSnapshot dev = make_dev(0, tc.total_gib, tc.total_gib, false, false, true);
        dev.cuda_free_bytes = tc.free_mib * k_mib;
        dev.nvml_free_bytes = tc.free_mib * k_mib;
        const std::array<mem::DeviceSnapshot, 1> devs{dev};
        mem::PlanRequest req{};
        req.kv_format = kv::Format::fp8;
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 8192};
        req.max_batch_slots = 4;
        req.max_decode_m = 8;
        req.kv_grow = true;
        if (tc.budget_gib > 0) req.vram_budget_bytes = tc.budget_gib * k_gib;

        const auto plan = mem::plan(devs, host, fp, req);
        assert_plan_conservation(plan, devs, fp);
        if (tc.budget_gib > 0) {
            const std::size_t budget = tc.budget_gib * k_gib;
            SEPPIA_TEST_EQ(plan.cards[0].vram_floor_bytes, mem::safety_bytes(dev.cuda_free_bytes));
            SEPPIA_TEST_CHECK(dev.cuda_free_bytes - plan.cards[0].estimated_free_vram_bytes <=
                              budget);
        }
    }
}

void test_zero_silent_kv_downgrade_contract() {
    test::TempDir tmp("seppia_kv_contract");
    const std::vector<std::byte> dummy_embed(16 * 16 * 2, std::byte{0});
    const weights::safetensors::WriteTensor wt{"model.embed_tokens.weight", weights::Storage::bf16, {16, 16},
                                      dummy_embed};
    weights::safetensors::write_file(tmp.child("model.safetensors"), std::span(&wt, 1));

    const std::array<mem::DeviceSnapshot, 1> devs{make_dev(0, 96, 94)};
    const mem::HostSnapshot host = make_host(128, 96);

    auto make_fp = [&](models::ArchFamily family_id, const ModelConfig& cfg) {
        models::DetectedModel det{};
        det.family = family_id;
        det.config = cfg;
        models::FootprintProbeInput in{};
        in.model_path = tmp.path();
        in.config = cfg;
        in.profile = mem::pick(make_dev(0, 96, 94).facts, mem::Preset::auto_pick, {}, cfg);
        return models::probe_footprint(det, in);
    };

    const auto check_family = [&](models::ArchFamily fam, const ModelConfig& cfg,
                                  const std::vector<kv::Format>& expected_supported,
                                  bool expected_nvme_experts) {
        const mem::ModelFootprint fp = make_fp(fam, cfg);
        SEPPIA_TEST_EQ(fp.supports_nvme_experts, expected_nvme_experts);
        for (std::size_t i = 0; i < kv::k_format_count; ++i) {
            const auto fmt = static_cast<kv::Format>(i);
            const bool want_ok = std::find(expected_supported.begin(), expected_supported.end(),
                                           fmt) != expected_supported.end();
            const bool has_fp = fp.kv_by_format[i].bytes_per_page() > 0;
            SEPPIA_TEST_EQ(has_fp, want_ok);

            mem::PlanRequest req{};
            req.kv_format = fmt;
            req.is_kv_format_explicit = true;
            req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 4096};
            req.max_batch_slots = 4;
            req.max_decode_m = 8;
            const auto plan = mem::plan(devs, host, fp, req);
            if (want_ok) {
                SEPPIA_TEST_CHECK(plan.is_feasible);
                SEPPIA_TEST_CHECK(plan.resolved_kv_format == fmt);
            } else {
                SEPPIA_TEST_CHECK(!plan.is_feasible);
                SEPPIA_TEST_CHECK(plan.reject_reason.find("unsupported") != std::string::npos);
            }
        }
    };

    check_family(models::ArchFamily::qwen4, ModelConfig::qwen4_35b_a3b(),
                 {kv::Format::bf16, kv::Format::fp8, kv::Format::int8, kv::Format::seal4,
                  kv::Format::seal42, kv::Format::seal3, kv::Format::seal2},
                 false);

    ModelConfig ds_cfg{};
    ds_cfg.hidden = 4096;
    ds_cfg.num_layers = 8;
    ds_cfg.q_heads = 32;
    ds_cfg.kv_heads = 32;
    ds_cfg.head_dim = 128;
    ds_cfg.vocab_size = 65536;
    check_family(models::ArchFamily::deepseek, ds_cfg, {kv::Format::bf16, kv::Format::fp8}, true);

    ModelConfig ink_cfg{};
    ink_cfg.hidden = 1536;
    ink_cfg.num_layers = 12;
    ink_cfg.q_heads = 8;
    ink_cfg.kv_heads = 2;
    ink_cfg.head_dim = 256;
    ink_cfg.vocab_size = 65536;
    check_family(models::ArchFamily::inkling2, ink_cfg,
                 {kv::Format::bf16, kv::Format::fp8, kv::Format::int8,
                  kv::Format::seal4, kv::Format::seal42, kv::Format::seal3, kv::Format::seal2},
                 false);

    gpu::Facts sm86{};
    sm86.cc_major = 8;
    sm86.cc_minor = 6;
    sm86.sms = 82;
    sm86.vram_bytes = std::size_t{24} << 30;
    sm86.l2_bytes = std::size_t{6} << 20;
    sm86.has_fp8 = false;
    for (mem::Preset preset : {mem::Preset::auto_pick, mem::Preset::rtx_3090, mem::Preset::none}) {
        const mem::Profile p = mem::pick(sm86, preset, {}, ModelConfig::qwen4_35b_a3b());
        SEPPIA_TEST_CHECK(p.precision.kv != kv::Format::fp8);
        SEPPIA_TEST_CHECK(p.precision.dense != weights::QuantFormat::fp8);
    }
}

void test_moe_host_budget_matrix() {
    const mem::ModelFootprint fp = make_moe_footprint(40, 256, 8, 1600 * k_kib);
    mem::ModelFootprint fp_nvme = fp;
    fp_nvme.supports_nvme_experts = true;

    const std::array<mem::DeviceSnapshot, 1> devs{make_dev(0, 24, 23, false, false, true)};
    const mem::HostSnapshot host = make_host(64, 48, false);
    const std::size_t over_pin_cap = 50 * k_gib;

    mem::PlanRequest base_req{};
    base_req.kv_format = kv::Format::fp8;
    base_req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 8192};
    base_req.kv_grow = true;
    base_req.max_decode_m = 4;
    base_req.max_batch_slots = 4;

    for (std::size_t vram_gib : {std::size_t{10}, std::size_t{12}, std::size_t{16}, std::size_t{24}}) {
        mem::PlanRequest auto_req = base_req;
        auto_req.vram_budget_bytes = vram_gib * k_gib;
        const auto p_auto = mem::plan(devs, host, fp, auto_req);
        assert_plan_conservation(p_auto, devs, fp);

        for (std::size_t moe_budget : {std::size_t{0}, 4 * k_gib, 8 * k_gib, over_pin_cap}) {
            mem::PlanRequest r = auto_req;
            r.moe_host_bytes = moe_budget;
            const auto p = mem::plan(devs, host, fp, r);

            if (moe_budget == over_pin_cap) {
                SEPPIA_TEST_CHECK(!p.is_feasible);
                SEPPIA_TEST_CHECK(p.reject_reason.find("--moe-host-budget") != std::string::npos);
                SEPPIA_TEST_CHECK(p.reject_reason.find("--moe-host-mb") == std::string::npos);
                continue;
            }

            if (vram_gib == 24) {
                assert_plan_conservation(p, devs, fp);
                SEPPIA_TEST_EQ(p.expert_ram_bytes, std::size_t{0});
                SEPPIA_TEST_CHECK(!p.is_embed_host);
                for (const auto& lp : p.expert_layers) {
                    SEPPIA_TEST_EQ(lp.primary_vram_slots, 256);
                    SEPPIA_TEST_EQ(lp.ram_slots, 0);
                    SEPPIA_TEST_EQ(lp.nvme_slots, 0);
                }
            } else if ((vram_gib == 12 && moe_budget == 8 * k_gib) ||
                       (vram_gib == 16 && (moe_budget == 4 * k_gib || moe_budget == 8 * k_gib))) {
                assert_plan_conservation(p, devs, fp);
                SEPPIA_TEST_CHECK(p.expert_ram_bytes > 0 && p.expert_ram_bytes <= moe_budget);
                int packed_res = 0;
                for (const auto& lp : p.expert_layers) {
                    if (lp.primary_vram_slots == 256) ++packed_res;
                }
                SEPPIA_TEST_CHECK(packed_res >= (vram_gib == 16 ? 20 : 18));
            } else {
                SEPPIA_TEST_CHECK(!p.is_feasible);
                SEPPIA_TEST_CHECK(p.reject_reason.find("--moe-host-budget") != std::string::npos);

                const auto p_nvme = mem::plan(devs, host, fp_nvme, r);
                assert_plan_conservation(p_nvme, devs, fp_nvme);
                SEPPIA_TEST_CHECK(p_nvme.expert_ram_bytes <= moe_budget);
                SEPPIA_TEST_EQ(p_nvme.cards[0].expert_slots_total,
                               p_auto.cards[0].expert_slots_total);
                for (std::size_t i = 0; i < fp.moe_layers.size(); ++i) {
                    SEPPIA_TEST_EQ(p_nvme.expert_layers[i].primary_vram_slots,
                                   p_auto.expert_layers[i].primary_vram_slots);
                }
                if (moe_budget == 0) {
                    SEPPIA_TEST_EQ(p_nvme.expert_ram_bytes, std::size_t{0});
                }
            }
        }
    }

    const mem::ModelFootprint small_moe = make_moe_footprint(12, 256, 8, 1600 * k_kib);
    mem::PlanRequest fit_req = base_req;
    fit_req.vram_budget_bytes = 6 * k_gib;
    fit_req.max_decode_m = 1;
    fit_req.moe_host_bytes = 8 * k_gib;
    const auto p_fit = mem::plan(devs, host, small_moe, fit_req);
    assert_plan_conservation(p_fit, devs, small_moe);
    SEPPIA_TEST_CHECK(p_fit.expert_ram_bytes > 0 && p_fit.expert_ram_bytes <= 8 * k_gib);
    for (const auto& lp : p_fit.expert_layers) {
        SEPPIA_TEST_EQ(lp.nvme_slots, 0);
    }
}

void test_low_host_ram_fail_closed() {
    const mem::ModelFootprint fp = make_moe_footprint(40, 256, 8, 1600 * k_kib);
    const std::array<mem::DeviceSnapshot, 1> devs{make_dev(0, 12, 11, false, false, true)};

    mem::PlanRequest req{};
    req.kv_format = kv::Format::fp8;
    req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 8192};
    req.kv_grow = true;
    req.max_decode_m = 4;

    for (std::size_t ram_gib : {std::size_t{8}, std::size_t{12}}) {
        const mem::HostSnapshot host = make_host(ram_gib, ram_gib - 2, false);
        const auto plan = mem::plan(devs, host, fp, req);
        SEPPIA_TEST_CHECK(!plan.is_feasible);
        SEPPIA_TEST_CHECK(plan.reject_reason.find("SEPPIA_HOST_PIN_LIMIT_MB") != std::string::npos);
        SEPPIA_TEST_CHECK(plan.reject_reason.find("deficit") != std::string::npos);
    }
    for (std::size_t ram_gib : {std::size_t{16}, std::size_t{20}}) {
        const mem::HostSnapshot host = make_host(ram_gib, ram_gib - 2, false);
        const auto plan = mem::plan(devs, host, fp, req);
        assert_plan_conservation(plan, devs, fp);
        int res_layers = 0;
        for (const auto& lp : plan.expert_layers) {
            if (lp.primary_vram_slots == 256) ++res_layers;
        }
        SEPPIA_TEST_CHECK(res_layers > 0);
    }

    mem::ModelFootprint fp_nvme = fp;
    fp_nvme.supports_nvme_experts = true;
    const auto ok_nvme = mem::plan(devs, make_host(16, 14, false), fp_nvme, req);
    assert_plan_conservation(ok_nvme, devs, fp_nvme);
    int nvme_total = 0;
    for (const auto& lp : ok_nvme.expert_layers) nvme_total += lp.nvme_slots;
    SEPPIA_TEST_CHECK(nvme_total > 0);
}

void test_extreme_low_vram_decode_m() {
    const mem::ModelFootprint fp =
        make_moe_footprint(40, 256, 8, 1600 * k_kib, 1400 * k_mib, 500 * k_mib);
    mem::DeviceSnapshot dev = make_dev(0, 24, 23, false, false, true);
    dev.vmm_granularity_bytes = 2 * k_mib;
    const std::array<mem::DeviceSnapshot, 1> devs{dev};
    const mem::HostSnapshot host = make_host(64, 48, false);

    auto make_req = [](std::size_t vram_gib, int decode_m) {
        mem::PlanRequest r{};
        r.kv_format = kv::Format::fp8;
        r.ctx = mem::CtxLimit{mem::CtxMode::fixed, 4096};
        r.kv_grow = true;
        r.max_decode_m = decode_m;
        r.vram_budget_bytes = vram_gib * k_gib;
        return r;
    };

    const auto p4_m8 = mem::plan(devs, host, fp, make_req(4, 8));
    SEPPIA_TEST_CHECK(!p4_m8.is_feasible);
    SEPPIA_TEST_CHECK(p4_m8.reject_reason.find("minimum live slots") != std::string::npos);

    const auto p4_m1 = mem::plan(devs, host, fp, make_req(4, 1));
    assert_plan_conservation(p4_m1, devs, fp);
    SEPPIA_TEST_EQ(p4_m1.expert_layers[0].fetch_scratch_slots, 0);

    const auto p5_m8 = mem::plan(devs, host, fp, make_req(5, 8));
    SEPPIA_TEST_CHECK(!p5_m8.is_feasible);
    SEPPIA_TEST_CHECK(p5_m8.reject_reason.find("minimum live slots") != std::string::npos);

    const auto p5_m1 = mem::plan(devs, host, fp, make_req(5, 1));
    assert_plan_conservation(p5_m1, devs, fp);
    SEPPIA_TEST_CHECK(p5_m1.cards[0].expert_slots_total > p4_m1.cards[0].expert_slots_total);

    const auto p8_m8 = mem::plan(devs, host, fp, make_req(8, 8));
    const auto p8_m1 = mem::plan(devs, host, fp, make_req(8, 1));
    assert_plan_conservation(p8_m8, devs, fp);
    assert_plan_conservation(p8_m1, devs, fp);
    SEPPIA_TEST_EQ(p8_m8.expert_layers[0].fetch_scratch_slots, 0);
    SEPPIA_TEST_EQ(p8_m1.expert_layers[0].fetch_scratch_slots, 0);
    SEPPIA_TEST_CHECK(p8_m8.expert_layers[0].primary_vram_slots >= 64);
    SEPPIA_TEST_CHECK(p8_m1.kv_elastic_reclaimable_bytes > p8_m8.kv_elastic_reclaimable_bytes);
}

void test_ple_io_modes_planning() {
    mem::ModelFootprint fp = make_dense_footprint();
    fp.aux_mmap_bytes = 6 * k_gib;
    const std::array<mem::DeviceSnapshot, 1> devs{make_dev(0, 24, 22, false, false, true)};
    const mem::HostSnapshot host_big = make_host(64, 48, false);
    const mem::HostSnapshot host_tight = make_host(8, 6, false);

    mem::PlanRequest req{};
    req.kv_format = kv::Format::int8;
    req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 8192};

    {
        mem::PlanRequest r = req;
        r.ple_io = PleIoPreference::ram;
        const auto p_ok = mem::plan(devs, host_big, fp, r);
        assert_plan_conservation(p_ok, devs, fp);
        SEPPIA_TEST_CHECK(p_ok.resolved_ple_io == PleIoPreference::ram);
        SEPPIA_TEST_EQ(p_ok.ple_host_ram_bytes, 6 * k_gib);
        const auto j = nlohmann::json::parse(mem::format_plan(p_ok, true));
        SEPPIA_TEST_EQ(j.at("resolved_ple_io").get<std::string>(), std::string("ram"));
        SEPPIA_TEST_EQ(j.at("ple_host_ram_bytes").get<std::size_t>(), 6 * k_gib);
        SEPPIA_TEST_CHECK(mem::format_plan(p_ok, false).find("ple=6.00 GiB (ram)") !=
                          std::string::npos);

        const auto p_bad = mem::plan(devs, host_tight, fp, r);
        SEPPIA_TEST_CHECK(!p_bad.is_feasible);
        SEPPIA_TEST_CHECK(p_bad.reject_reason.find("--ple-io ram") != std::string::npos);
    }

    {
        mem::PlanRequest r = req;
        r.ple_io = PleIoPreference::mmap;
        const auto p_mmap = mem::plan(devs, host_tight, fp, r);
        assert_plan_conservation(p_mmap, devs, fp);
        SEPPIA_TEST_CHECK(p_mmap.resolved_ple_io == PleIoPreference::mmap);
        SEPPIA_TEST_EQ(p_mmap.ple_host_ram_bytes, std::size_t{0});
    }

    {
        mem::PlanRequest r = req;
        r.ple_io = PleIoPreference::direct;
        r.ple_cache_bytes = 256 * k_mib;
        const auto p_dir = mem::plan(devs, host_tight, fp, r);
        assert_plan_conservation(p_dir, devs, fp);
        SEPPIA_TEST_CHECK(p_dir.resolved_ple_io == PleIoPreference::direct);
        SEPPIA_TEST_EQ(p_dir.ple_host_ram_bytes, 256 * k_mib);
        const auto j = nlohmann::json::parse(mem::format_plan(p_dir, true));
        SEPPIA_TEST_EQ(j.at("resolved_ple_io").get<std::string>(), std::string("direct"));
        SEPPIA_TEST_EQ(j.at("ple_host_ram_bytes").get<std::size_t>(), 256 * k_mib);

        r.ple_cache_bytes = std::size_t{0};
        const auto p_dir_off = mem::plan(devs, host_tight, fp, r);
        assert_plan_conservation(p_dir_off, devs, fp);
        SEPPIA_TEST_EQ(p_dir_off.ple_host_ram_bytes, std::size_t{0});
    }

    {
        mem::PlanRequest r = req;
        r.ple_io = PleIoPreference::auto_pick;
        const auto p_auto_big = mem::plan(devs, host_big, fp, r);
        assert_plan_conservation(p_auto_big, devs, fp);
        SEPPIA_TEST_CHECK(p_auto_big.resolved_ple_io == PleIoPreference::ram);
        SEPPIA_TEST_EQ(p_auto_big.ple_host_ram_bytes, 6 * k_gib);

        const auto p_auto_tight = mem::plan(devs, host_tight, fp, r);
        assert_plan_conservation(p_auto_tight, devs, fp);
        SEPPIA_TEST_CHECK(p_auto_tight.resolved_ple_io == PleIoPreference::mmap);
        SEPPIA_TEST_EQ(p_auto_tight.ple_host_ram_bytes, std::size_t{0});
    }
}

void test_drafter_layout_admission() {
    const mem::HostSnapshot host = make_host(64, 48);
    auto dev = make_dev(0, 24, 20);
    dev.vmm_granularity_bytes = 0;
    const auto devices = std::span(&dev, 1);
    mem::ModelFootprint fp{};
    mem::PlanRequest req{};
    req.has_drafter = true;
    req.kv_grow = false;
    req.kv_host_mode = tier::HostMode::disabled;
    req.kv_pool_floor_tokens = 16;
    req.vram_reserve_bytes = 0;
    fp.static_dense_bytes = 4 * k_gib;
    fp.prefill = mem::WorkingSet{977};
    fp.decode_scratch_bytes = 151;
    fp.drafter.storage = mem::WorkingSet{32 * k_gib};
    auto& kv = fp.kv_by_format[static_cast<std::size_t>(req.kv_format)];
    auto& options = fp.drafter.choices;
    std::size_t successes = 0;
    std::size_t refusals = 0;
    std::size_t second = 0;
    for (const int tokens : {1, 3, 7, 16, 29}) {
        for (const std::size_t stride : {13u, 256u, 1023u}) {
            kv = {tokens, stride, 137};
            for (const int cap : {16, 17, 31, 32, 63, 117}) {
                for (const auto mode : {mem::CtxMode::fixed, mem::CtxMode::auto_fit}) {
                    req.ctx = {mode, cap};
                    const auto pages = [&](int n) {
                        return static_cast<std::size_t>((n + tokens - 1) / tokens);
                    };
                    const std::size_t run_bytes = 977 + 151 + 137 + pages(cap) * stride;
                    for (const auto conversion : {run_bytes - 1, run_bytes, run_bytes + 1,
                                                   run_bytes * 2}) {
                        options = {
                            spec::Placement{.compact_tier = 1, .device_bytes = 4096,
                                             .load_peak_bytes = 4096 + conversion, .source_id = 1},
                            spec::Placement{.compact_tier = 0, .device_bytes = 3072,
                                             .load_peak_bytes = 5096, .source_id = 2}};
                        for (const auto& boundary : options) {
                            const auto peak = std::max(boundary.load_peak_bytes,
                                                       boundary.device_bytes + run_bytes);
                            for (int delta : {-1, 0, 1}) {
                                const auto free = 4 * k_gib + peak + delta;
                                for (bool nvml : {false, true}) {
                                    dev.has_nvml_free = nvml;
                                    dev.nvml_free_bytes = free;
                                    dev.cuda_free_bytes = free + (nvml ? 3 * k_mib : 0);
                                    int max_tokens = 0;
                                    uint64_t owner = 0;
                                    for (const auto& layout : options) {
                                        if (4 * k_gib + layout.load_peak_bytes > free) continue;
                                        for (int n = mode == mem::CtxMode::fixed ? cap : 16;
                                             n <= cap; ++n) {
                                            const auto live = 4 * k_gib + layout.device_bytes +
                                                              977 + 151 + 137 + pages(n) * stride;
                                            if (live <= free && n > max_tokens) {
                                                max_tokens = n;
                                                owner = layout.source_id;
                                            }
                                        }
                                    }
                                    const auto plan = mem::plan(devices, host, fp, req);
                                    SEPPIA_TEST_EQ(plan.is_feasible, owner != 0);
                                    if (owner == 0) {
                                        SEPPIA_TEST_CHECK(!plan.reject_reason.empty());
                                        SEPPIA_TEST_CHECK(!plan.drafter_placement);
                                        ++refusals;
                                        continue;
                                    }
                                    ++successes;
                                    if (owner == 2) ++second;
                                    SEPPIA_TEST_CHECK(plan.drafter_placement.has_value());
                                    SEPPIA_TEST_EQ(plan.drafter_placement->source_id, owner);
                                    SEPPIA_TEST_EQ(plan.pool.kv.ctx_tokens, max_tokens);
                                    SEPPIA_TEST_EQ(plan.cards[0].static_weights_bytes,
                                                   4 * k_gib + options[owner - 1].device_bytes);
                                    SEPPIA_TEST_EQ(plan.cards[0].kv_reserved_bytes,
                                                   137 + pages(max_tokens) * stride);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    SEPPIA_TEST_CHECK(successes > 0 && refusals > 0 && second > 0 && successes > second);
    SEPPIA_TEST_EQ(successes + refusals, 8640u);
    dev = make_dev(0, 24, 22);
    req.ctx = {mem::CtxMode::fixed, 32};
    options[0].pinned_host_bytes = 100 * k_gib;
    auto plan = mem::plan(devices, host, fp, req);
    SEPPIA_TEST_CHECK(plan.is_feasible && plan.drafter_placement == options[1]);
    options.resize(1);
    SEPPIA_TEST_CHECK(!mem::plan(devices, host, fp, req).is_feasible);
    options[0].pinned_host_bytes = 0;
    options[0].load_peak_bytes = options[0].device_bytes - 1;
    SEPPIA_TEST_CHECK(!mem::plan(devices, host, fp, req).is_feasible);
    req.has_drafter = false;
    plan = mem::plan(devices, host, fp, req);
    SEPPIA_TEST_CHECK(plan.is_feasible && !plan.drafter_placement);
    SEPPIA_TEST_EQ(plan.cards[0].static_weights_bytes, 4 * k_gib);
    req.kv_format = static_cast<kv::Format>(kv::k_format_count);
    SEPPIA_TEST_CHECK(!mem::plan(devices, host, fp, req).is_feasible);
    req.kv_format = kv::Format::fp8;
    fp.prefill = {std::numeric_limits<std::size_t>::max(), 1};
    SEPPIA_TEST_CHECK(!mem::plan(devices, host, fp, req).is_feasible);
}

void test_external_drafter_path_probing() {
    test::TempDir tmp("seppia_ext_drafter_plan");
    const auto q4_gguf = tmp.child("qwen4_meta.gguf");
    write_synthetic_qwen4_gguf(q4_gguf);

    const auto dflash_dir = tmp.child("dflash2");
    test::write_text_file(
        dflash_dir / "config.json",
        R"({"architectures":["DFlash2DraftModel"],"hidden_size":2048,"intermediate_size":512,
            "num_hidden_layers":1,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,
            "vocab_size":248320,"dflash_config":{"block_size":8,"mask_token_id":1,
            "selector_rank":16,"selector_top_k":16,"target_layer_ids":[0]}})");
    const std::vector<std::byte> draft_blob(1024 * 1024 * 2, std::byte{0});
    const weights::safetensors::WriteTensor dt{"layers.0.mlp.weight", weights::Storage::bf16, {1024, 1024},
                                      draft_blob};
    weights::safetensors::write_file(dflash_dir / "model.safetensors", std::span(&dt, 1));

    const models::DetectedModel det = models::detect_model(q4_gguf);
    models::FootprintProbeInput in{};
    in.model_path = q4_gguf;
    in.drafter_path = dflash_dir;
    in.probe_draft_footprint = &spec::dflash2::probe_draft_footprint;
    in.profile = mem::pick(make_dev(0, 24, 22).facts, mem::Preset::auto_pick, {}, det.config);

    in.has_drafter = true;
    const mem::ModelFootprint fp_on = models::probe_footprint(det, in);
    SEPPIA_TEST_CHECK(fp_on.drafter.storage.minimum_bytes > 0);

    in.has_drafter = false;
    const mem::ModelFootprint fp_off = models::probe_footprint(det, in);
    SEPPIA_TEST_EQ(fp_off.drafter.storage.minimum_bytes, std::size_t{0});

    auto run_cli_plan = [&](std::vector<std::string> args) {
        std::ostringstream out;
        std::ostringstream err;
        std::vector<char*> argv;
        for (auto& s : args) argv.push_back(s.data());
        const int rc = cli::run_plan(
            static_cast<int>(argv.size()), argv.data(),
            engine::PlanHardware{{make_dev(0, 24, 22)}, make_host(64, 48)}, out, err);
        SEPPIA_TEST_EQ(rc, 0);
        return nlohmann::json::parse(out.str());
    };

    const auto j_on = run_cli_plan({"seppia", q4_gguf.string(), "--drafter", "dflash2",
                                    "--drafter-path", dflash_dir.string(), "--json"});
    const auto j_auto = run_cli_plan({"seppia", q4_gguf.string(), "--json"});
    const auto j_off = run_cli_plan({"seppia", q4_gguf.string(), "--drafter", "none", "--json"});
    const std::size_t static_on = j_on.at("cards").at(0).at("static_weights_bytes").get<std::size_t>();
    const std::size_t static_auto =
        j_auto.at("cards").at(0).at("static_weights_bytes").get<std::size_t>();
    const std::size_t static_off =
        j_off.at("cards").at(0).at("static_weights_bytes").get<std::size_t>();
    SEPPIA_TEST_EQ(static_on - static_off, fp_on.drafter.storage.minimum_bytes);
    SEPPIA_TEST_EQ(static_auto - static_off, fp_on.drafter.storage.minimum_bytes);
}

void test_vram_budget_below_static() {
    const mem::ModelFootprint fp =
        make_moe_footprint(40, 256, 8, 1600 * k_kib, 3 * k_gib, 512 * k_mib);
    const std::array<mem::DeviceSnapshot, 1> devs{make_dev(0, 24, 23, false, false, true)};
    const mem::HostSnapshot host = make_host(64, 48, false);

    mem::PlanRequest req{};
    req.kv_format = kv::Format::fp8;
    req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 4096};
    req.kv_grow = true;
    req.max_decode_m = 1;

    for (std::size_t budget : {std::size_t{1}, 100 * k_mib, 450 * k_mib - 1,
                               450 * k_mib, 450 * k_mib + 64 * k_mib,
                               2 * k_gib}) {
        mem::PlanRequest r = req;
        r.vram_budget_bytes = budget;
        const auto plan = mem::plan(devs, host, fp, r);
        SEPPIA_TEST_CHECK(!plan.is_feasible);
        SEPPIA_TEST_CHECK(!plan.reject_reason.empty());
        for (int max_ctx : plan.max_startable_ctx_by_fmt) {
            SEPPIA_TEST_EQ(max_ctx, 0);
        }
        SEPPIA_TEST_EQ(mem::usable_with_floor(devs[0].cuda_free_bytes, 0, budget, 0, 0), budget);
    }
}

void test_hybrid_spill_mode_and_weighted_slots() {
    mem::DeviceSnapshot disc = make_dev(0, 24, 22, false, false, true);
    disc.vmm_granularity_bytes = 2 * k_mib;
    const std::array<mem::DeviceSnapshot, 1> disc_dev{disc};
    mem::HostSnapshot host = make_host(128, 96, false);
    host.supports_avx2 = true;
    host.usable_physical_cores = 16;

    {
        const std::array<mem::DeviceSnapshot, 1> uma_dev{make_dev(0, 24, 24, false, true, true)};
        mem::HostSnapshot uma_host = make_host(24, 10, false);
        uma_host.supports_avx2 = true;
        uma_host.usable_physical_cores = 16;

        mem::ModelFootprint res_fp = make_moe_footprint(4, 16, 2, 16 * k_mib, 2 * k_gib, 512 * k_mib);
        res_fp.supports_cpu_miss_compute = true;
        mem::PlanRequest req{};
        req.kv_format = kv::Format::fp8;
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 4096};
        req.kv_grow = true;
        const auto p_res = mem::plan(uma_dev, uma_host, res_fp, req);
        SEPPIA_TEST_CHECK(p_res.is_feasible);
        SEPPIA_TEST_CHECK(!p_res.has_spilled_experts);

        mem::ModelFootprint spill_fp =
            make_moe_footprint(16, 64, 4, 32 * k_mib, 2 * k_gib, 512 * k_mib);
        spill_fp.supports_cpu_miss_compute = true;
        for (SpillMode sm : {SpillMode::auto_pick, SpillMode::hybrid, SpillMode::gpu}) {
            mem::PlanRequest r = req;
            r.spill_mode = sm;
            const auto p_spill = mem::plan(uma_dev, uma_host, spill_fp, r);
            SEPPIA_TEST_CHECK(!p_spill.is_feasible);
            SEPPIA_TEST_CHECK(p_spill.reject_reason.find("unified-memory") != std::string::npos);
        }
    }

    {
        mem::ModelFootprint fp = make_moe_footprint(24, 128, 8, 8 * k_mib, 2 * k_gib, 512 * k_mib);
        fp.supports_cpu_miss_compute = true;
        mem::PlanRequest req{};
        req.kv_format = kv::Format::fp8;
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 4096};
        req.kv_grow = true;
        req.max_decode_m = 8;
        req.spill_mode = SpillMode::auto_pick;

        const auto p_hyb = mem::plan(disc_dev, host, fp, req);
        assert_plan_conservation(p_hyb, disc_dev, fp);
        SEPPIA_TEST_CHECK(p_hyb.has_spilled_experts);
        SEPPIA_TEST_EQ(p_hyb.resolved_spill_mode, SpillMode::hybrid);
        SEPPIA_TEST_CHECK(p_hyb.spill_mode_fallback_reason.empty());
        for (const auto& lp : p_hyb.expert_layers) {
            SEPPIA_TEST_EQ(lp.fetch_scratch_slots, 0);
        }

        std::size_t expected_reclaim = 0;
        for (std::size_t i = 0; i < fp.moe_layers.size(); ++i) {
            const auto& lf = fp.moe_layers[i];
            const auto& lp = p_hyb.expert_layers[i];
            if (lp.primary_vram_slots < lf.experts) {
                const int floor_s = std::min(lp.primary_vram_slots, lf.top_k);
                expected_reclaim +=
                    static_cast<std::size_t>(lp.primary_vram_slots - floor_s) * lf.expert_slab_bytes;
            }
        }
        const std::size_t gran = std::size_t{2} << 20;
        SEPPIA_TEST_EQ(p_hyb.kv_elastic_reclaimable_bytes, (expected_reclaim / gran) * gran);

        const std::array<mem::DeviceSnapshot, 1> tight_dev{make_dev(0, 18, 17, false, false, true)};
        mem::PlanRequest req_nogrow = req;
        req_nogrow.kv_grow = false;
        req_nogrow.is_kv_format_explicit = true;
        req_nogrow.ctx = mem::CtxLimit{mem::CtxMode::auto_fit, 512000};
        const auto p_hyb_ng = mem::plan(tight_dev, host, fp, req_nogrow);
        assert_plan_conservation(p_hyb_ng, tight_dev, fp);
        SEPPIA_TEST_EQ(p_hyb_ng.resolved_spill_mode, SpillMode::hybrid);
        for (const auto& lp : p_hyb_ng.expert_layers) {
            SEPPIA_TEST_EQ(lp.fetch_scratch_slots, 0);
        }

        mem::PlanRequest req_gpu_ng = req_nogrow;
        req_gpu_ng.spill_mode = SpillMode::gpu;
        const auto p_gpu_ng = mem::plan(tight_dev, host, fp, req_gpu_ng);
        SEPPIA_TEST_CHECK(p_gpu_ng.is_feasible);
        SEPPIA_TEST_EQ(p_gpu_ng.resolved_spill_mode, SpillMode::gpu);
        SEPPIA_TEST_CHECK(p_gpu_ng.spill_mode_fallback_reason.empty());
        SEPPIA_TEST_CHECK(p_hyb_ng.pool.kv.ctx_tokens > p_gpu_ng.pool.kv.ctx_tokens);

        mem::PlanRequest req_lora = req;
        req_lora.has_dynamic_moe_lora = true;
        const auto p_lora_auto = mem::plan(disc_dev, host, fp, req_lora);
        SEPPIA_TEST_CHECK(p_lora_auto.is_feasible);
        SEPPIA_TEST_EQ(p_lora_auto.resolved_spill_mode, SpillMode::gpu);
        SEPPIA_TEST_CHECK(!p_lora_auto.spill_mode_fallback_reason.empty());

        req_lora.spill_mode = SpillMode::hybrid;
        const auto p_lora_hyb = mem::plan(disc_dev, host, fp, req_lora);
        SEPPIA_TEST_CHECK(!p_lora_hyb.is_feasible);

        mem::HostSnapshot no_avx2 = host;
        no_avx2.supports_avx2 = false;
        const auto p_noavx = mem::plan(disc_dev, no_avx2, fp, req);
        SEPPIA_TEST_CHECK(p_noavx.is_feasible);
        SEPPIA_TEST_EQ(p_noavx.resolved_spill_mode, SpillMode::gpu);
        SEPPIA_TEST_CHECK(!p_noavx.spill_mode_fallback_reason.empty());

        mem::PlanRequest req_hyb_explicit = req;
        req_hyb_explicit.spill_mode = SpillMode::hybrid;
        SEPPIA_TEST_CHECK(!mem::plan(disc_dev, no_avx2, fp, req_hyb_explicit).is_feasible);

        const auto js = nlohmann::json::parse(mem::format_plan(p_hyb, true));
        SEPPIA_TEST_EQ(js.at("resolved_spill_mode").get<std::string>(), std::string("hybrid"));
        SEPPIA_TEST_CHECK(js.at("has_spilled_experts").get<bool>());
        SEPPIA_TEST_CHECK(mem::format_plan(p_hyb, false).find("spill_mode=hybrid") !=
                          std::string::npos);
    }

    {
        mem::ModelFootprint wfp = make_moe_footprint(5, 64, 4, 32 * k_mib, 2 * k_gib, 512 * k_mib);
        wfp.supports_cpu_miss_compute = true;
        wfp.moe_layers[0].slot_weight = 3.0f;
        wfp.moe_layers[1].slot_weight = 1.0f;
        wfp.moe_layers[2].slot_weight = 3.0f;
        wfp.moe_layers[3].slot_weight = 1.0f;
        wfp.moe_layers[4].resident_only = true;

        const std::array<mem::DeviceSnapshot, 1> d8{make_dev(0, 10, 8, false, false, true)};
        mem::PlanRequest req{};
        req.kv_format = kv::Format::fp8;
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 2048};
        req.kv_grow = true;
        req.spill_mode = SpillMode::hybrid;

        const auto plan = mem::plan(d8, host, wfp, req);
        assert_plan_conservation(plan, d8, wfp);
        SEPPIA_TEST_EQ(plan.expert_layers[4].primary_vram_slots, 64);
        SEPPIA_TEST_CHECK(plan.expert_layers[0].primary_vram_slots >
                          plan.expert_layers[1].primary_vram_slots * 2);
        SEPPIA_TEST_CHECK(plan.expert_layers[0].primary_vram_slots >=
                          plan.expert_layers[2].primary_vram_slots);
        SEPPIA_TEST_CHECK(plan.expert_layers[0].primary_vram_slots -
                              plan.expert_layers[2].primary_vram_slots <=
                          1);

        wfp.moe_layers[0].slot_weight = 0.0f;
        SEPPIA_TEST_CHECK(!mem::plan(d8, host, wfp, req).is_feasible);
        wfp.moe_layers[0].slot_weight = std::numeric_limits<float>::quiet_NaN();
        SEPPIA_TEST_CHECK(!mem::plan(d8, host, wfp, req).is_feasible);
    }

    {
        for (const auto& [total_gib, free_gib, num_layers, experts, slab_kib, static_mib] :
             std::array<std::tuple<std::size_t, std::size_t, int, int, std::size_t, std::size_t>, 2>{
                 {{32, 31, 48, 256, 3840, 4700}, {24, 23, 48, 256, 4608, 4200}}}) {
            mem::ModelFootprint big_fp = make_moe_footprint(
                num_layers, experts, 8, slab_kib * k_kib, static_mib * k_mib, 512 * k_mib);
            big_fp.supports_cpu_miss_compute = true;

            for (bool is_wddm : {false, true}) {
                mem::DeviceSnapshot dev_card =
                    make_dev(0, total_gib, free_gib, is_wddm, false, true);
                dev_card.vmm_granularity_bytes = 2 * k_mib;
                const std::array<mem::DeviceSnapshot, 1> card{dev_card};
                mem::HostSnapshot os_host = make_host(128, 96, is_wddm);
                os_host.supports_avx2 = true;
                os_host.usable_physical_cores = 16;

                for (SpillMode sm : {SpillMode::hybrid, SpillMode::gpu}) {
                    mem::PlanRequest r{};
                    r.kv_format = kv::Format::fp8;
                    r.ctx = mem::CtxLimit{mem::CtxMode::fixed, 8192};
                    r.kv_grow = true;
                    r.spill_mode = sm;
                    const auto p = mem::plan(card, os_host, big_fp, r);
                    assert_plan_conservation(p, card, big_fp);
                    SEPPIA_TEST_CHECK(p.has_spilled_experts);
                    const std::size_t min_floor = mem::startup_floor_bytes(
                        card[0].is_wddm, card[0].cuda_free_bytes, card[0].total_vram_bytes);
                    SEPPIA_TEST_EQ(p.cards[0].vram_floor_bytes, min_floor);
                    SEPPIA_TEST_CHECK(p.cards[0].estimated_free_vram_bytes >= min_floor);

                    std::size_t aligned_vmm_expert_bytes = 0;
                    for (std::size_t i = 0; i < big_fp.moe_layers.size(); ++i) {
                        const auto& lf = big_fp.moe_layers[i];
                        const auto& lp = p.expert_layers[i];
                        const std::size_t raw_slots_bytes =
                            static_cast<std::size_t>(lp.fetch_scratch_slots +
                                                     lp.primary_vram_slots) *
                            lf.expert_slab_bytes;
                        aligned_vmm_expert_bytes +=
                            lp.is_elastic ? checked::round_up(raw_slots_bytes, 2 * k_mib)
                                          : raw_slots_bytes;
                    }
                    SEPPIA_TEST_CHECK(p.cards[0].expert_vram_bytes >= aligned_vmm_expert_bytes);
                    const std::size_t phys_committed = p.cards[0].static_weights_bytes +
                                                       aligned_vmm_expert_bytes +
                                                       p.cards[0].kv_initial_mapped_bytes +
                                                       p.cards[0].scratch_and_graph_bytes;
                    SEPPIA_TEST_CHECK(phys_committed + min_floor <= card[0].cuda_free_bytes);
                }
            }
        }
    }

    {
        mem::ModelFootprint nc_fp = make_moe_footprint(
            28, 512, 10, std::size_t{3342336}, std::size_t{4500} * k_mib, std::size_t{1536} * k_mib);
        nc_fp.lm_head_bytes = std::size_t{1536} * k_mib;
        nc_fp.lm_head_q6_bytes = std::size_t{630} * k_mib;
        nc_fp.supports_cpu_miss_compute = true;
        nc_fp.supports_mmap_experts = true;

        const std::array<mem::DeviceSnapshot, 1> rtx4090{make_dev(0, 24, 23, false, false, true)};
        mem::HostSnapshot host60_cg38 = make_host(38, 34, false);
        host60_cg38.supports_avx2 = true;
        host60_cg38.usable_physical_cores = 16;

        mem::HostSnapshot host32 = make_host(32, 26, false);
        host32.supports_avx2 = true;
        host32.usable_physical_cores = 8;

        mem::HostSnapshot host128 = make_host(128, 100, false);
        host128.supports_avx2 = true;
        host128.usable_physical_cores = 16;

        mem::PlanRequest req{};
        req.kv_format = kv::Format::fp8;
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 8192};
        req.kv_grow = true;
        req.spill_mode = SpillMode::hybrid;

        const auto p38 = mem::plan(rtx4090, host60_cg38, nc_fp, req);
        assert_plan_conservation(p38, rtx4090, nc_fp);
        SEPPIA_TEST_CHECK(p38.has_spilled_experts);
        SEPPIA_TEST_EQ(p38.resolved_spill_mode, SpillMode::hybrid);
        SEPPIA_TEST_EQ(p38.expert_backing, mem::ExpertBacking::file_mmap);
        SEPPIA_TEST_EQ(p38.expert_ram_bytes, std::size_t{0});
        SEPPIA_TEST_EQ(p38.expert_mmap_bytes, std::size_t{28} * 512u * 3342336u);
        SEPPIA_TEST_CHECK(p38.expert_disjoint_host_bytes > 0 &&
                          p38.expert_disjoint_host_bytes < p38.expert_mmap_bytes);
        SEPPIA_TEST_CHECK(!p38.lm_head_q6);
        const auto j38 = nlohmann::json::parse(mem::format_plan(p38, true));
        SEPPIA_TEST_EQ(j38.at("expert_backing").get<std::string>(), std::string("file_mmap"));
        SEPPIA_TEST_EQ(j38.at("expert_mmap_bytes").get<std::size_t>(), p38.expert_mmap_bytes);
        SEPPIA_TEST_CHECK(!j38.at("lm_head_q6").get<bool>());
        SEPPIA_TEST_CHECK(mem::format_plan(p38, false).find("expert_backing=file_mmap") !=
                          std::string::npos);

        const auto p32 = mem::plan(rtx4090, host32, nc_fp, req);
        assert_plan_conservation(p32, rtx4090, nc_fp);
        SEPPIA_TEST_EQ(p32.expert_backing, mem::ExpertBacking::file_mmap);
        SEPPIA_TEST_EQ(p32.expert_ram_bytes, std::size_t{0});

        const auto p128 = mem::plan(rtx4090, host128, nc_fp, req);
        assert_plan_conservation(p128, rtx4090, nc_fp);
        SEPPIA_TEST_EQ(p128.expert_backing, mem::ExpertBacking::pinned_ram);
        SEPPIA_TEST_EQ(p128.expert_ram_bytes, std::size_t{28} * 512u * 3342336u);
        SEPPIA_TEST_EQ(p128.expert_mmap_bytes, std::size_t{0});

        mem::PlanRequest req_q6 = req;
        req_q6.lm_head_q6 = true;
        const auto p38_q6 = mem::plan(rtx4090, host60_cg38, nc_fp, req_q6);
        assert_plan_conservation(p38_q6, rtx4090, nc_fp);
        SEPPIA_TEST_CHECK(p38_q6.lm_head_q6);
        SEPPIA_TEST_EQ(p38.cards[0].static_weights_bytes - p38_q6.cards[0].static_weights_bytes,
                       nc_fp.lm_head_bytes - nc_fp.lm_head_q6_bytes);
        SEPPIA_TEST_CHECK(p38_q6.cards[0].expert_slots_total >=
                          p38.cards[0].expert_slots_total + 250);
        SEPPIA_TEST_CHECK(p38_q6.expert_disjoint_host_bytes < p38.expert_disjoint_host_bytes);
        SEPPIA_TEST_CHECK(mem::format_plan(p38_q6, false).find("lm_head_q6=on") !=
                          std::string::npos);
    }
}

void test_embedded_mtp_vmm_overhead_and_qwen4_probe_taxes() {
    test::TempDir tmp("planner_embedded_mtp_and_taxes");
    const std::filesystem::path gguf_path = tmp.child("qwen4_with_mtp.gguf");
    {
        test::GgufWriter w;
        w.header(5, 13);
        w.kv_str("general.architecture", "qwen4exp");
        w.kv_u32("qwen4exp.block_count", 41);
        w.kv_u32("qwen4exp.nextn_predict_layers", 1);
        w.kv_u32("qwen4exp.embedding_length", 2048);
        w.kv_u32("qwen4exp.attention.head_count", 16);
        w.kv_u32("qwen4exp.attention.head_count_kv", 2);
        w.kv_u32("qwen4exp.attention.key_length", 256);
        w.kv_u32("qwen4exp.full_attention_interval", 4);
        w.kv_u32("qwen4exp.ssm.group_count", 16);
        w.kv_u32("qwen4exp.ssm.time_step_rank", 32);
        w.kv_u32("qwen4exp.ssm.state_size", 128);
        w.kv_u32("qwen4exp.ssm.conv_kernel", 4);
        w.kv_u32("qwen4exp.expert_count", 256);

        uint64_t off = 0;
        auto add_bf16 = [&](const char* name, std::initializer_list<uint64_t> dims,
                            uint64_t byte_len) {
            w.str(name);
            w.pod<uint32_t>(static_cast<uint32_t>(dims.size()));
            for (uint64_t d : dims) w.pod<uint64_t>(d);
            w.pod<uint32_t>(30u);
            w.pod<uint64_t>(off);
            off += ((byte_len + 31u) / 32u) * 32u;
        };
        add_bf16("token_embd.weight", {64, 64}, 64ULL * 64 * 2);
        add_bf16("blk.0.attn_q.weight", {64, 64}, 64ULL * 64 * 2);
        add_bf16("blk.40.attn_q.weight", {1024, 2048}, 1024ULL * 2048 * 2);
        add_bf16("blk.40.ffn_gate_exps.weight", {1024, 2048}, 1024ULL * 2048 * 2);
        add_bf16("blk.40.ffn_down_exps.weight", {1024, 2048}, 1024ULL * 2048 * 2);

        w.pad_to(32);
        std::vector<std::byte> zeros(static_cast<std::size_t>(off), std::byte{0});
        w.raw(zeros.data(), zeros.size());
        w.write_to(gguf_path);
    }

    const models::DetectedModel det = models::detect_model(gguf_path);
    SEPPIA_TEST_EQ(det.config.num_layers, 40);

    models::FootprintProbeInput in{};
    in.model_path = gguf_path;
    in.profile = mem::pick(make_dev(0, 24, 22).facts, mem::Preset::auto_pick, {}, det.config);
    in.profile.precision.dense = weights::QuantFormat::fp8;
    in.profile.drafter = spec::Kind::none;
    in.has_drafter = false;
    const mem::ModelFootprint fp_no_draft = models::probe_footprint(det, in);
    SEPPIA_TEST_EQ(fp_no_draft.drafter.storage.minimum_bytes, std::size_t{0});
    SEPPIA_TEST_CHECK(fp_no_draft.static_dense_bytes < (1u << 20));
    SEPPIA_TEST_CHECK(fp_no_draft.has_slot_checkpoints);
    SEPPIA_TEST_CHECK(fp_no_draft.bytes_per_checkpoint > (std::size_t{64} << 20));

    in.profile.drafter = spec::Kind::suffix;
    in.has_drafter = true;
    const mem::ModelFootprint fp_suffix = models::probe_footprint(det, in);
    SEPPIA_TEST_EQ(fp_suffix.drafter.storage.minimum_bytes, std::size_t{0});

    in.profile.drafter = spec::Kind::mtp;
    in.has_drafter = true;
    const mem::ModelFootprint fp_mtp = models::probe_footprint(det, in);
    SEPPIA_TEST_EQ(fp_mtp.drafter.storage.minimum_bytes, std::size_t{12} << 20);
    SEPPIA_TEST_EQ(fp_mtp.static_dense_bytes, fp_no_draft.static_dense_bytes);

    SEPPIA_TEST_CHECK(models::is_embedded_mtp_layer_tensor("blk.40.attn_q.weight", 40));
    SEPPIA_TEST_CHECK(!models::is_embedded_mtp_layer_tensor("blk.39.attn_q.weight", 40));
    SEPPIA_TEST_CHECK(!models::is_embedded_mtp_layer_tensor("layers.44.attention.wq.weight", 40));
    SEPPIA_TEST_CHECK(!models::is_embedded_mtp_layer_tensor("layers.71.experts.0.w1.weight", 40));
    SEPPIA_TEST_CHECK(
        !models::is_embedded_mtp_layer_tensor("model.layers.44.mlp.experts.0.weight", 40));
    SEPPIA_TEST_CHECK(models::is_drafter_tensor_name("language_model.mtp.norm.weight"));

    const std::filesystem::path st_dir = tmp.child("sparse_st");
    std::filesystem::create_directories(st_dir);
    const std::vector<std::byte> tok_emb(std::size_t{64} * 32u * 2u, std::byte{0});
    const std::vector<std::byte> d0(std::size_t{64} * 64u * 2u, std::byte{0});
    const std::vector<std::byte> d68(std::size_t{128} * 64u * 2u, std::byte{0});
    const std::vector<std::byte> e3(std::size_t{256} * 64u, std::byte{0});
    const std::vector<std::byte> e71(std::size_t{1024} * 64u, std::byte{0});
    const std::vector<std::byte> mtp_w(std::size_t{96} * 64u * 2u, std::byte{0});
    const std::vector<std::byte> mtp_e(std::size_t{512} * 64u, std::byte{0});
    const std::array<weights::safetensors::WriteTensor, 7> st_tensors{{
        {"tok_embeddings.weight", weights::Storage::bf16, {64, 32}, tok_emb},
        {"layers.0.attention.wq.weight", weights::Storage::bf16, {64, 64}, d0},
        {"layers.68.attention.wq.weight", weights::Storage::bf16, {128, 64}, d68},
        {"layers.3.experts.0.w1.weight", weights::Storage::u8, {256, 64}, e3},
        {"layers.71.experts.0.w1.weight", weights::Storage::u8, {1024, 64}, e71},
        {"mtp_layers.0.attention.wq.weight", weights::Storage::bf16, {96, 64}, mtp_w},
        {"mtp_layers.0.experts.0.w1.weight", weights::Storage::u8, {512, 64}, mtp_e},
    }};
    weights::safetensors::write_file(st_dir / "model.safetensors", st_tensors);

    ModelConfig sparse_cfg{};
    sparse_cfg.num_layers = 40;
    sparse_cfg.hidden = 3072;
    sparse_cfg.vocab_size = 262144;
    sparse_cfg.experts = 512;
    sparse_cfg.top_k = 10;

    mem::Profile st_prof{};
    st_prof.precision.dense = weights::QuantFormat::bf16;
    st_prof.drafter = spec::Kind::none;
    models::FootprintProbeInput st_in{};
    st_in.model_path = st_dir;
    st_in.config = sparse_cfg;
    st_in.profile = st_prof;
    st_in.has_drafter = false;
    const mem::ModelFootprint st_none = models::probe_standard_footprint(st_in);
    const std::size_t want_dense =
        math::align_up(d0.size(), std::size_t{256}) + math::align_up(d68.size(), std::size_t{256});
    const std::size_t want_mtp = math::align_up(mtp_w.size(), std::size_t{256}) +
                                 math::align_up(mtp_e.size(), std::size_t{256});
    SEPPIA_TEST_EQ(st_none.static_dense_bytes, want_dense);
    SEPPIA_TEST_EQ(st_none.drafter.storage.minimum_bytes, std::size_t{0});

    st_in.profile.drafter = spec::Kind::mtp;
    st_in.has_drafter = true;
    const mem::ModelFootprint st_mtp = models::probe_standard_footprint(st_in);
    SEPPIA_TEST_EQ(st_mtp.static_dense_bytes, want_dense);
    SEPPIA_TEST_EQ(st_mtp.drafter.storage.minimum_bytes, want_mtp);
}

void test_host_budget_layer_packing_20g_win_32g_ram() {
    mem::ModelFootprint fp =
        make_moe_footprint(40, 256, 8, 1905 * k_kib, 3200 * k_mib, 500 * k_mib);
    fp.supports_nvme_experts = false;

    const std::array<mem::DeviceSnapshot, 1> dev20g{make_dev(0, 20, 19, true, false, true)};
    mem::HostSnapshot win32 = make_host(32, 24, true);
    win32.pin_limit_bytes = 7680 * k_mib;
    win32.has_pin_limit_override = true;

    mem::PlanRequest req{};
    req.kv_format = kv::Format::int8;
    req.ctx = mem::CtxLimit{mem::CtxMode::auto_fit, 65536};
    req.kv_grow = true;
    req.max_decode_m = 8;
    req.spill_mode = SpillMode::gpu;

    const mem::MemoryPlan plan = mem::plan(dev20g, win32, fp, req);
    assert_plan_conservation(plan, dev20g, fp);
    SEPPIA_TEST_CHECK(plan.is_feasible);
    SEPPIA_TEST_CHECK(plan.expert_ram_bytes <= 7680 * k_mib);
    int full_resident_layers = 0;
    for (const auto& lp : plan.expert_layers) {
        SEPPIA_TEST_EQ(lp.fetch_scratch_slots, 0);
        if (lp.primary_vram_slots == 256) {
            ++full_resident_layers;
            SEPPIA_TEST_EQ(lp.ram_slots, 0);
        } else {
            SEPPIA_TEST_CHECK(lp.primary_vram_slots >= 64);
            SEPPIA_TEST_EQ(lp.ram_slots, 256);
        }
    }
    SEPPIA_TEST_CHECK(full_resident_layers >= 20);

    const std::array<mem::DeviceSnapshot, 1> dev8g{make_dev(0, 8, 7, true, false, true)};
    mem::HostSnapshot win16 = make_host(16, 10, true);
    win16.pin_limit_bytes = 4 * k_gib;
    win16.has_pin_limit_override = true;
    const mem::MemoryPlan infeasible = mem::plan(dev8g, win16, fp, req);
    SEPPIA_TEST_CHECK(!infeasible.is_feasible);
}

void test_elastic_full_24g_1m_and_resident_vs_spill_cliff() {
    auto make_q4_kv_fp = [](std::size_t slab_bytes, std::size_t static_bytes) {
        mem::ModelFootprint fp =
            make_moe_footprint(40, 256, 8, slab_bytes, static_bytes, 500 * k_mib);
        fp.supports_nvme_experts = false;
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 164 * k_kib, 0};
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::seal4)] = {16, 94 * k_kib, 0};
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::seal2)] = {16, 56 * k_kib, 0};
        return fp;
    };

    {
        const mem::ModelFootprint fp = make_q4_kv_fp(1760 * k_kib, 2800 * k_mib);
        const std::array<mem::DeviceSnapshot, 1> dev24{make_dev(0, 24, 23, false, false, true)};
        const mem::HostSnapshot host64 = make_host(64, 48, false);

        for (kv::Format fmt : {kv::Format::seal2, kv::Format::fp8}) {
            mem::PlanRequest req{};
            req.kv_format = fmt;
            req.is_kv_format_explicit = true;
            req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 1048576};
            req.kv_grow = true;
            req.max_decode_m = 8;

            const mem::MemoryPlan plan = mem::plan(dev24, host64, fp, req);
            assert_plan_conservation(plan, dev24, fp);
            SEPPIA_TEST_CHECK(plan.is_feasible);
            SEPPIA_TEST_EQ(plan.pool.kv.ctx_tokens, 1048576);
            SEPPIA_TEST_CHECK(plan.kv_elastic_reclaimable_bytes > 0);
            SEPPIA_TEST_CHECK(!plan.has_spilled_experts);
            SEPPIA_TEST_EQ(plan.expert_backing, mem::ExpertBacking::pinned_ram);
            int elastic_layers = 0;
            for (const auto& lp : plan.expert_layers) {
                SEPPIA_TEST_EQ(lp.fetch_scratch_slots, 0);
                SEPPIA_TEST_EQ(lp.primary_vram_slots, 256);
                if (lp.is_elastic && lp.ram_slots == 256) ++elastic_layers;
            }
            SEPPIA_TEST_EQ(elastic_layers, 40);
            SEPPIA_TEST_EQ(plan.expert_layers.front().ram_slots, 256);
            SEPPIA_TEST_EQ(plan.expert_layers.back().ram_slots, 256);
            const auto pj = nlohmann::json::parse(mem::format_plan(plan, true));
            SEPPIA_TEST_EQ(pj.at("elastic_layers").get<int>(), 40);
        }
    }

    {
        const mem::ModelFootprint fp_iq4xs = make_q4_kv_fp(1440 * k_kib, 3100 * k_mib);
        const std::array<mem::DeviceSnapshot, 1> dev20_win{make_dev(0, 20, 19, true, false, true)};
        mem::HostSnapshot win32 = make_host(32, 24, true);
        win32.pin_limit_bytes = 7680 * k_mib;
        win32.has_pin_limit_override = true;

        for (int ctx : {65536, 262144}) {
            mem::PlanRequest req{};
            req.kv_format = kv::Format::fp8;
            req.is_kv_format_explicit = true;
            req.ctx = mem::CtxLimit{mem::CtxMode::fixed, ctx};
            req.kv_grow = true;
            req.has_drafter = true;
            req.max_decode_m = 8;

            const mem::MemoryPlan plan = mem::plan(dev20_win, win32, fp_iq4xs, req);
            assert_plan_conservation(plan, dev20_win, fp_iq4xs);
            SEPPIA_TEST_CHECK(plan.is_feasible);
            SEPPIA_TEST_EQ(plan.pool.kv.ctx_tokens, ctx);
        }

        const std::array<mem::DeviceSnapshot, 1> dev24{make_dev(0, 24, 23, false, false, true)};
        const mem::HostSnapshot host64 = make_host(64, 48, false);
        mem::PlanRequest req_1m_seal4{};
        req_1m_seal4.kv_format = kv::Format::seal4;
        req_1m_seal4.is_kv_format_explicit = true;
        req_1m_seal4.ctx = mem::CtxLimit{mem::CtxMode::fixed, 1048576};
        req_1m_seal4.kv_grow = true;
        req_1m_seal4.has_drafter = true;
        req_1m_seal4.max_decode_m = 8;
        const mem::MemoryPlan p_seal4 = mem::plan(dev24, host64, fp_iq4xs, req_1m_seal4);
        assert_plan_conservation(p_seal4, dev24, fp_iq4xs);
        SEPPIA_TEST_CHECK(p_seal4.is_feasible);
        SEPPIA_TEST_EQ(p_seal4.pool.kv.ctx_tokens, 1048576);
    }

    {
        const mem::ModelFootprint fp_iq4xs = make_q4_kv_fp(1440 * k_kib, 3100 * k_mib);
        const std::array<mem::DeviceSnapshot, 1> dev24{make_dev(0, 24, 23, false, false, true)};
        const mem::HostSnapshot host64 = make_host(64, 48, false);
        mem::PlanRequest req_32k{};
        req_32k.kv_format = kv::Format::fp8;
        req_32k.is_kv_format_explicit = true;
        req_32k.ctx = mem::CtxLimit{mem::CtxMode::fixed, 32768};
        req_32k.kv_grow = true;
        req_32k.max_decode_m = 4;

        const mem::MemoryPlan p32 = mem::plan(dev24, host64, fp_iq4xs, req_32k);
        assert_plan_conservation(p32, dev24, fp_iq4xs);
        SEPPIA_TEST_CHECK(p32.is_feasible);
        SEPPIA_TEST_CHECK(!p32.has_spilled_experts);
        SEPPIA_TEST_CHECK(p32.pool.kv.initial_mapped_pages > p32.pool.kv.floor_pages);
        SEPPIA_TEST_CHECK(p32.pool.kv.initial_mapped_pages <= p32.pool.kv.reserved_pages);
    }
}

void test_linux_24g_qwen4_vram_budget_non_double_sub() {
    const ModelConfig q4_cfg = ModelConfig::qwen4_35b_a3b();
    mem::ModelFootprint fp{};
    fp.static_dense_bytes = 3000 * k_mib;
    fp.embed_bytes = 512 * k_mib;
    fp.lm_head_bytes = 512 * k_mib;
    fp.pruned_unembed_bytes =
        kernels::head::pruned::reserve_bytes(q4_cfg.vocab_size, q4_cfg.hidden);
    fp.drafter.storage = mem::WorkingSet{626 * k_mib};
    fp.decode_scratch_bytes = 64 * k_mib;
    fp.prefill = mem::WorkingSet{128 * k_mib};
    fp.has_slot_checkpoints = true;
    fp.bytes_per_slot_state = 66 * k_mib;
    fp.bytes_per_checkpoint = 66 * k_mib;
    fp.default_kv_format = kv::Format::fp8;
    fp.prefer_default_kv_format = true;
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        const auto fmt = static_cast<kv::Format>(i);
        fp.kv_fallback[i] = kv::Format::fp8;
        if (!kv::is_supported_format(fmt)) continue;
        const auto lb = models::qwen4::single_layer_kv_bytes(fmt, 16, q4_cfg);
        fp.kv_by_format[i] = mem::KvFormatFootprint::layered(
            16, static_cast<std::size_t>(models::qwen4::num_full_layers(q4_cfg)), lb.k, lb.v,
            lb.aux, lb.pool);
    }
    fp.moe_layers.reserve(40);
    for (int l = 0; l < 40; ++l) {
        fp.moe_layers.push_back(mem::LayerExpertFootprint{
            .layer = l,
            .experts = 256,
            .top_k = 8,
            .expert_slab_bytes = 2048 * k_kib,
            .size_class_id = 0,
        });
    }

    const mem::HostSnapshot host = make_host(64, 48, false);
    const std::size_t free_236 = std::size_t{24166} * k_mib;
    const std::size_t cap_228 = std::size_t{23347} * k_mib;

    struct CardSpec {
        int cc_major;
        int cc_minor;
        int sms;
        bool has_fp8;
    };
    const std::array<CardSpec, 2> cards{{{8, 6, 82, false}, {8, 9, 128, true}}};

    for (const CardSpec& cs : cards) {
        for (bool blas_warm : {false, true}) {
            mem::DeviceSnapshot dev = make_dev(0, 24, 23, false, false, blas_warm);
            dev.cuda_free_bytes = free_236;
            dev.nvml_free_bytes = free_236;
            dev.has_nvml_free = true;
            dev.facts.cc_major = cs.cc_major;
            dev.facts.cc_minor = cs.cc_minor;
            dev.facts.sms = cs.sms;
            dev.facts.has_fp8 = cs.has_fp8;
            const std::array<mem::DeviceSnapshot, 1> devs{dev};

            mem::PlanRequest req{};
            req.kv_format = kv::Format::fp8;
            req.is_kv_format_explicit = true;
            req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 262144};
            req.kv_grow = true;
            req.is_embed_host = true;
            req.has_drafter = true;
            req.vision_preference = gpu::VisionPreference::off;
            req.max_decode_m = 8;

            const mem::MemoryPlan plan_unset = mem::plan(devs, host, fp, req);
            assert_plan_conservation(plan_unset, devs, fp);
            SEPPIA_TEST_CHECK(plan_unset.has_spilled_experts);
            SEPPIA_TEST_EQ(plan_unset.cards[0].vram_floor_bytes, 512 * k_mib);
            for (const auto& lp : plan_unset.expert_layers) {
                SEPPIA_TEST_CHECK(lp.primary_vram_slots >= 213);
            }

            mem::PlanRequest req_old_floor = req;
            req_old_floor.vram_reserve_bytes = 956 * k_mib;
            const mem::MemoryPlan plan_old_floor = mem::plan(devs, host, fp, req_old_floor);
            assert_plan_conservation(plan_old_floor, devs, fp);
            SEPPIA_TEST_CHECK(plan_unset.cards[0].expert_slots_total >=
                              plan_old_floor.cards[0].expert_slots_total + 200);

            const std::size_t expected_usable_228 = std::min(free_236 - 512 * k_mib, cap_228);
            SEPPIA_TEST_EQ(mem::usable_with_floor(free_236, 512 * k_mib, cap_228),
                           expected_usable_228);

            mem::PlanRequest req_228 = req;
            req_228.vram_budget_bytes = cap_228;
            const mem::MemoryPlan plan_228 = mem::plan(devs, host, fp, req_228);
            assert_plan_conservation(plan_228, devs, fp);
            SEPPIA_TEST_EQ(plan_228.cards[0].vram_floor_bytes, 512 * k_mib);
            const std::size_t alloc_228 =
                plan_228.cards[0].static_weights_bytes + plan_228.cards[0].expert_vram_bytes +
                plan_228.cards[0].kv_initial_mapped_bytes +
                plan_228.cards[0].scratch_and_graph_bytes;
            SEPPIA_TEST_EQ(alloc_228 + plan_228.cards[0].estimated_free_vram_bytes, free_236);
            SEPPIA_TEST_CHECK(alloc_228 <= expected_usable_228);

            mem::PlanRequest req_236 = req;
            req_236.vram_budget_bytes = free_236;
            const mem::MemoryPlan plan_236 = mem::plan(devs, host, fp, req_236);
            assert_plan_conservation(plan_236, devs, fp);
            SEPPIA_TEST_EQ(plan_236.cards[0].vram_floor_bytes,
                           plan_unset.cards[0].vram_floor_bytes);
            SEPPIA_TEST_EQ(plan_236.cards[0].expert_slots_total,
                           plan_unset.cards[0].expert_slots_total);
        }
    }

    SEPPIA_TEST_EQ(mem::usable_above_floor(24 * k_gib, 24 * k_gib, false, 256 * k_mib),
                   24 * k_gib - 256 * k_mib);
}

void test_kv_pool_tokens_and_floor_override() {
    const std::size_t slab_bytes = 1760 * k_kib;
    const std::size_t static_bytes = 2800 * k_mib;
    mem::ModelFootprint fp =
        make_moe_footprint(40, 256, 8, slab_bytes, static_bytes, 500 * k_mib);
    fp.supports_nvme_experts = false;
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 164 * k_kib, 0};

    const std::array<mem::DeviceSnapshot, 1> dev{make_dev(0, 24, 23, false, false, true)};
    const mem::HostSnapshot host = make_host(64, 48, false);

    {
        mem::PlanRequest req{};
        req.kv_format = kv::Format::fp8;
        req.is_kv_format_explicit = true;
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 262144};
        req.kv_grow = true;
        req.has_drafter = true;
        req.max_decode_m = 8;
        req.kv_pool_tokens = 4096;
        const mem::MemoryPlan p = mem::plan(dev, host, fp, req);
        assert_plan_conservation(p, dev, fp);
        SEPPIA_TEST_CHECK(p.is_feasible);
        SEPPIA_TEST_EQ(p.pool.kv.ctx_tokens, 4096);
        SEPPIA_TEST_EQ(p.pool.kv.reserved_pages, 256);
        SEPPIA_TEST_EQ(p.pool.kv.initial_mapped_pages, 256);
    }

    {
        mem::PlanRequest req{};
        req.kv_format = kv::Format::fp8;
        req.is_kv_format_explicit = true;
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 262144};
        req.kv_grow = true;
        req.has_drafter = true;
        req.max_decode_m = 8;
        req.kv_pool_floor_tokens = 32768;
        const mem::MemoryPlan p = mem::plan(dev, host, fp, req);
        assert_plan_conservation(p, dev, fp);
        SEPPIA_TEST_CHECK(p.is_feasible);
        SEPPIA_TEST_EQ(p.pool.kv.floor_pages, 2048);
        SEPPIA_TEST_CHECK(p.pool.kv.initial_mapped_pages >= 2048);
    }
}

void test_probe_vs_finalize_reserve_vs_pool_ssot() {
    const mem::DeviceSnapshot dev24 = make_dev(0, 24, 23, false, false, true);
    const mem::HostSnapshot host64 = make_host(64, 48, false);

    {
        test::TempDir tmp("seppia_probe_vmm");
        const std::vector<std::byte> dummy_embed(16 * 16 * 2, std::byte{0});
        const weights::safetensors::WriteTensor wt{"model.embed_tokens.weight", weights::Storage::bf16,
                                          {16, 16}, dummy_embed};
        weights::safetensors::write_file(tmp.child("model.safetensors"), std::span(&wt, 1));
        {
            std::ofstream cfg_out(tmp.child("config.json"));
            cfg_out << "{}";
        }

        auto probe_family = [&](models::ArchFamily fam, const ModelConfig& cfg) {
            models::DetectedModel det{};
            det.family = fam;
            det.config = cfg;
            models::FootprintProbeInput in{};
            in.model_path = tmp.path();
            in.config = cfg;
            in.facts = dev24.facts;
            in.profile = mem::pick(dev24.facts, mem::Preset::auto_pick, {}, cfg);
            return models::probe_footprint(det, in);
        };

        const ModelConfig q4_cfg = ModelConfig::qwen4_35b_a3b();
        const mem::ModelFootprint q4_fp = probe_family(models::ArchFamily::qwen4, q4_cfg);
        const int q4_full = models::qwen4::num_full_layers(q4_cfg);
        for (std::size_t i = 0; i < kv::k_format_count; ++i) {
            const auto fmt = static_cast<kv::Format>(i);
            const auto& kvf = q4_fp.kv_by_format[i];
            if (kvf.bytes_per_page() == 0) continue;
            const auto lb = models::qwen4::single_layer_kv_bytes(fmt, 16, q4_cfg);
            SEPPIA_TEST_EQ(kvf.keys.copies, static_cast<std::size_t>(q4_full));
            SEPPIA_TEST_EQ(kvf.keys.stride_bytes, lb.k);
            SEPPIA_TEST_EQ(kvf.values.stride_bytes, lb.v);
            SEPPIA_TEST_EQ(kvf.auxiliary.stride_bytes, lb.aux);
            SEPPIA_TEST_EQ(kvf.index.stride_bytes, lb.pool);
        }

        const ModelConfig q35_cfg = ModelConfig::qwen35_35b_a3b();
        const mem::ModelFootprint q35_fp = probe_family(models::ArchFamily::qwen35, q35_cfg);
        const int q35_full = models::qwen35::full_layer_count(q35_cfg);
        for (std::size_t i = 0; i < kv::k_format_count; ++i) {
            const auto fmt = static_cast<kv::Format>(i);
            const auto& kvf = q35_fp.kv_by_format[i];
            if (kvf.bytes_per_page() == 0) continue;
            const auto pb = models::qwen35::layer_kv_bytes(fmt, 16, q35_cfg);
            SEPPIA_TEST_EQ(kvf.keys.copies, static_cast<std::size_t>(q35_full));
            SEPPIA_TEST_EQ(kvf.keys.stride_bytes, pb.k);
            SEPPIA_TEST_EQ(kvf.values.stride_bytes, pb.v);
            SEPPIA_TEST_EQ(kvf.auxiliary.stride_bytes, pb.aux);
            SEPPIA_TEST_EQ(kvf.index.stride_bytes, 0u);
        }

        const auto* nc_fam = models::find_family(models::ArchFamily::nemochonk);
        SEPPIA_TEST_CHECK(nc_fam != nullptr && nc_fam->default_config != nullptr);
        const ModelConfig nc_cfg = nc_fam->default_config();
        const mem::ModelFootprint nc_fp = probe_family(models::ArchFamily::nemochonk, nc_cfg);
        for (std::size_t i = 0; i < kv::k_format_count; ++i) {
            if (nc_fp.kv_by_format[i].bytes_per_page() == 0) continue;
            SEPPIA_TEST_CHECK(nc_fp.kv_by_format[i].keys.copies > 1);
        }

        const ModelConfig ink_cfg = ModelConfig::inkling2_mini();
        const mem::ModelFootprint ink_fp = probe_family(models::ArchFamily::inkling2, ink_cfg);
        for (std::size_t i = 0; i < kv::k_format_count; ++i) {
            if (ink_fp.kv_by_format[i].bytes_per_page() == 0) continue;
            SEPPIA_TEST_CHECK(ink_fp.kv_by_format[i].keys.copies > 1);
        }

        ModelConfig ds_cfg{};
        ds_cfg.hidden = 4096;
        ds_cfg.num_layers = 8;
        ds_cfg.q_heads = 32;
        ds_cfg.kv_heads = 32;
        ds_cfg.head_dim = 128;
        ds_cfg.vocab_size = 65536;
        const mem::ModelFootprint ds_fp = probe_family(models::ArchFamily::deepseek, ds_cfg);
        SEPPIA_TEST_CHECK(ds_fp.supports_kv_grow());
    }

    {
        const ModelConfig q4_cfg = ModelConfig::qwen4_35b_a3b();
        const ModelConfig q35_cfg = ModelConfig::qwen35_35b_a3b();

        auto check_family_parity = [&](bool is_qwen4, const ModelConfig& base_cfg) {
            for (kv::Format fmt :
                 {kv::Format::fp8, kv::Format::int8, kv::Format::seal4, kv::Format::seal2}) {
                for (bool ple_on : (is_qwen4 ? std::vector<bool>{false, true}
                                             : std::vector<bool>{false})) {
                    for (bool pruned_on : {false, true}) {
                        ModelConfig cfg = base_cfg;
                        if (is_qwen4) cfg.ple_layer_idx = ple_on ? 1 : -1;
                        models::DetectedModel det{};
                        det.family = is_qwen4 ? models::ArchFamily::qwen4
                                              : models::ArchFamily::qwen35;
                        det.config = cfg;
                        models::FootprintProbeInput pin{};
                        pin.config = cfg;
                        pin.facts = dev24.facts;
                        pin.profile = mem::pick(dev24.facts, mem::Preset::auto_pick, {}, cfg);
                        pin.profile.precision.kv = fmt;
                        pin.has_drafter = true;
                        pin.use_pruned_unembed = pruned_on;
                        mem::ModelFootprint fp = models::probe_footprint(det, pin);
                        fp.static_dense_bytes = 2800 * k_mib;
                        fp.embed_bytes = 512 * k_mib;
                        fp.lm_head_bytes = 512 * k_mib;
                        fp.drafter.storage = mem::WorkingSet{626 * k_mib};
                        fp.moe_layers.clear();
                        for (int l = 0; l < 40; ++l) {
                            fp.moe_layers.push_back(mem::LayerExpertFootprint{
                                .layer = l,
                                .experts = 256,
                                .top_k = 8,
                                .expert_slab_bytes = 2048 * k_kib,
                                .size_class_id = 0,
                            });
                        }

                        bool saw_infeasible_ctx = false;
                        for (int ctx : {8192, 65536, 262144, 1048576}) {
                            const std::array<mem::DeviceSnapshot, 1> devs{dev24};
                            mem::PlanRequest req{};
                            req.kv_format = fmt;
                            req.is_kv_format_explicit = true;
                            req.ctx = mem::CtxLimit{mem::CtxMode::fixed, ctx};
                            req.kv_grow = true;
                            req.is_embed_host = true;
                            req.has_drafter = true;
                            req.max_decode_m = 8;

                            const mem::MemoryPlan mp = mem::plan(devs, host64, fp, req);
                            if (!mp.is_feasible) {
                                SEPPIA_TEST_CHECK(!mp.reject_reason.empty());
                                saw_infeasible_ctx = true;
                                continue;
                            }
                            SEPPIA_TEST_CHECK(!saw_infeasible_ctx);
                            assert_plan_conservation(mp, devs, fp);

                            const std::size_t scratch_reserve = mp.cards[0].scratch_and_graph_bytes;
                            const std::size_t free_before_pool =
                                mp.cards[0].estimated_free_vram_bytes +
                                mp.cards[0].scratch_and_graph_bytes + fp.pruned_unembed_bytes +
                                mp.cards[0].kv_initial_mapped_bytes;
                            const std::size_t pool_headroom = mem::sat_sub(
                                free_before_pool,
                                mem::sat_add(mp.cards[0].vram_floor_bytes, scratch_reserve));
                            SEPPIA_TEST_CHECK(pool_headroom > 0);

                            const auto& kvf = fp.kv_by_format[static_cast<std::size_t>(fmt)];
                            testing::PoolCase p_in{};
                            p_in.spec.branch_mode = nn::BranchMode::checkpointed;
                            p_in.spec.page_tokens = kvf.page_tokens;
                            p_in.spec.max_slots = 32;
                            p_in.spec.recommended_max_slots = mp.recommended_max_slots;
                            p_in.spec.max_kv_pages = mp.pool.kv.reserved_pages;
                            p_in.spec.kv_page_bytes = kvf.bytes_per_page();
                            p_in.spec.slot_state_bytes = fp.bytes_per_slot_state;
                            p_in.spec.checkpoint_slots = 8;
                            p_in.spec.checkpoint_bytes = fp.bytes_per_checkpoint;
                            p_in.spec.max_spec_verify_rows = 32;
                            p_in.spec.spec_verify_row_bytes = 3 * k_mib;
                            p_in.target_ctx_tokens = mp.pool.kv.ctx_tokens;
                            p_in.free_vram_bytes = free_before_pool;
                            p_in.vram_reserve_bytes =
                                mem::sat_add(mp.cards[0].vram_floor_bytes, scratch_reserve);
                            p_in.host_ram_available_bytes = host64.mem.available_bytes;
                            p_in.kv_grow = true;
                            p_in.kv_initial_mapped_pages = mp.pool.kv.initial_mapped_pages;
                            p_in.returned_at_growth = mp.kv_elastic_reclaimable_bytes;
                            p_in.kv_layout = mp.kv_layout;
                            const auto pres = testing::resolve(p_in);
                            SEPPIA_TEST_CHECK(pres.max_slots >= 1);
                            SEPPIA_TEST_CHECK(pres.kv.initial_mapped_pages >= 1);
                        }
                    }
                }
            }
        };

        check_family_parity(true, q4_cfg);
        check_family_parity(false, q35_cfg);
    }

    {
        const mem::ModelFootprint fp =
            make_moe_footprint(40, 256, 8, 2 * k_mib, 3 * k_gib, 512 * k_mib);
        mem::DeviceSnapshot p0 = make_dev(0, 24, 23, false, false, true);
        mem::DeviceSnapshot tight_peer = make_dev(1, 24, 1, false, false, false);
        tight_peer.cuda_free_bytes = 512 * k_mib + 64 * k_mib;
        tight_peer.nvml_free_bytes = tight_peer.cuda_free_bytes;

        const std::array<mem::DeviceSnapshot, 2> devs2{p0, tight_peer};
        mem::PlanRequest req{};
        req.kv_format = kv::Format::fp8;
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 8192};
        req.kv_grow = true;
        req.peer_gpu_ids = {1};
        const mem::MemoryPlan mp2 = mem::plan(devs2, host64, fp, req);
        assert_plan_conservation(mp2, devs2, fp);
        SEPPIA_TEST_EQ(mp2.cards[1].expert_vram_bytes, std::size_t{0});
        SEPPIA_TEST_CHECK(mp2.cards[1].estimated_free_vram_bytes >= mp2.cards[1].vram_floor_bytes);

        mem::DeviceSnapshot peer2 = tight_peer;
        peer2.device_id = 2;
        mem::DeviceSnapshot peer3 = tight_peer;
        peer3.device_id = 3;
        const std::array<mem::DeviceSnapshot, 4> devs4{p0, tight_peer, peer2, peer3};
        req.peer_gpu_ids = {1, 2, 3};
        const mem::MemoryPlan mp4 = mem::plan(devs4, host64, fp, req);
        assert_plan_conservation(mp4, devs4, fp);
        for (std::size_t c = 1; c < 4; ++c) {
            SEPPIA_TEST_EQ(mp4.cards[c].expert_vram_bytes, std::size_t{0});
            SEPPIA_TEST_CHECK(mp4.cards[c].estimated_free_vram_bytes >=
                              mp4.cards[c].vram_floor_bytes);
        }
    }

    {
        const mem::ModelFootprint fp =
            make_moe_footprint(40, 256, 8, 1600 * k_kib, 2 * k_gib, 512 * k_mib);
        mem::DeviceSnapshot dev = make_dev(0, 24, 4, false, false, false);
        const std::array<mem::DeviceSnapshot, 1> devs{dev};
        mem::PlanRequest req{};
        req.kv_format = kv::Format::fp8;
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 16384};
        req.kv_grow = true;
        req.reclaim_bytes = {{0, 18 * k_gib}};
        req.vram_budget_bytes = 20 * k_gib;
        const mem::MemoryPlan mp = mem::plan(devs, host64, fp, req);
        assert_plan_conservation(mp, devs, fp, 18 * k_gib);
        const std::size_t hw = 22 * k_gib;
        const std::size_t exp_floor = 512 * k_mib;
        SEPPIA_TEST_EQ(mp.cards[0].vram_floor_bytes, exp_floor);
        const std::size_t alloc = mp.cards[0].static_weights_bytes + mp.cards[0].expert_vram_bytes +
                                  mp.cards[0].kv_initial_mapped_bytes +
                                  mp.cards[0].scratch_and_graph_bytes;
        SEPPIA_TEST_EQ(alloc + mp.cards[0].estimated_free_vram_bytes, hw);
    }

    {
        test::TempDir tmp("seppia_dflash2_parity");
        const std::filesystem::path df_dir = tmp.child("dflash2");
        std::filesystem::create_directories(df_dir);
        {
            std::ofstream cfg_out(df_dir / "config.json");
            cfg_out << R"({
                "model_type": "qwen3",
                "hidden_size": 2048,
                "intermediate_size": 6144,
                "num_hidden_layers": 5,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "vocab_size": 248320,
                "num_target_layers": 40,
                "use_sliding_window": true,
                "sliding_window": 2048,
                "block_size": 8,
                "mask_token_id": 248077,
                "dflash_config": {
                    "target_layer_ids": [19, 23, 27, 31, 35],
                    "block_size": 8,
                    "mask_token_id": 248077,
                    "conv_kernel_size": 2,
                    "conv_group_size": 16,
                    "selector_rank": 256,
                    "selector_top_k": 16
                }
            })";
        }
        const spec::dflash2::Config dcfg = spec::dflash2::load_config(df_dir);
        const std::size_t real_drafter_bytes = spec::dflash2::estimate_dflash2_vram_bytes(
            dcfg, weights::QuantFormat::int8, 0, false, 0);
        const std::size_t real_int8_host_cb_bytes = spec::dflash2::estimate_dflash2_vram_bytes(
            dcfg, weights::QuantFormat::int8, 262144, true, 0);
        SEPPIA_TEST_CHECK(real_drafter_bytes > real_int8_host_cb_bytes);

        struct CardCase {
            std::size_t vram_gib;
            int cc_major;
            int cc_minor;
            int sms;
            std::size_t bw_gbps;
            bool has_fp8;
        };
        const std::array<CardCase, 3> card_cases{{
            {24, 8, 6, 82, 936, false},
            {24, 8, 9, 128, 1008, true},
            {32, 12, 0, 170, 1792, true},
        }};
        for (const CardCase& cc : card_cases) {
            mem::DeviceSnapshot card = make_dev(0, cc.vram_gib, cc.vram_gib - 1, false, false, true);
            card.facts.cc_major = cc.cc_major;
            card.facts.cc_minor = cc.cc_minor;
            card.facts.sms = cc.sms;
            card.facts.mem_bw_gbps = cc.bw_gbps;
            card.facts.has_fp8 = cc.has_fp8;
            const ModelConfig q4_cfg = ModelConfig::qwen4_35b_a3b();
            Options opts{};
            opts.drafter.weights_path = df_dir;
            opts.overrides.ctx = engine::parse_ctx_limit("auto:262144");
            opts.overrides.draft = weights::QuantFormat::int8;
            opts.drafter.host_codebooks = true;
            const models::DetectedModel detected{.family = models::ArchFamily::qwen4,
                                                  .config = q4_cfg};
            engine::PlanHardware hw{{card}, host64};
            hw.measure_drafter = [](const spec::dflash2::PlacementInput& in) {
                const auto cfg = spec::dflash2::load_config(in.drafter_path);
                const auto bytes = spec::dflash2::estimate_dflash2_vram_bytes(
                    cfg, in.format, in.max_ctx_tokens, true, in.full_ring_cap);
                const auto pin = spec::dflash2::plan_codebook_layout(
                    cfg.vocab_size, cfg.selector_rank, in.format);
                return std::vector<spec::Placement>{{.format = in.format,
                                                      .codebook_format = in.format,
                                                      .host_codebooks = true,
                                                      .full_ring_cap = in.full_ring_cap,
                                                      .device_bytes = bytes,
                                                      .load_peak_bytes = bytes,
                                                      .pinned_host_bytes = pin.total_bytes}};
            };
            const auto planned = engine::plan_model_memory(opts, detected, hw);
            SEPPIA_TEST_CHECK(planned.plan.is_feasible);
            const auto& spec = planned.plan.spec_plan.value();
            const auto& placement = planned.plan.drafter_placement.value();
            SEPPIA_TEST_EQ(placement.device_bytes, real_int8_host_cb_bytes);
            SEPPIA_TEST_CHECK(placement.host_codebooks && placement.pinned_host_bytes > 0);
            SEPPIA_TEST_EQ(spec.drafter_format, weights::QuantFormat::int8);
            SEPPIA_TEST_EQ(spec.max_verify_nodes, 16);
            hw.devices.front().cuda_free_bytes = 1;
            const auto runtime = engine::plan_runtime_config(planned, true);
            SEPPIA_TEST_EQ(runtime.memory_plan.drafter_placement.value(), placement);
            SEPPIA_TEST_EQ(runtime.memory_plan.spec_plan->max_verify_nodes, spec.max_verify_nodes);
            SEPPIA_TEST_EQ(runtime.profile.precision.draft.value(), spec.drafter_format);
            SEPPIA_TEST_CHECK(!engine::plan_model_memory(opts, detected, hw).plan.is_feasible);
        }
    }

    {
        const std::size_t free_bytes = 2200 * k_mib;
        const std::size_t vram_floor = 512 * k_mib;
        const std::size_t finalize_reserve = 360 * k_mib;
        const std::size_t draft_reserve = vram_floor + finalize_reserve;
        const std::size_t free_above_floor =
            mem::usable_above_floor(free_bytes, free_bytes, false, draft_reserve);
        SEPPIA_TEST_EQ(free_above_floor, free_bytes - draft_reserve);
        for (const auto bytes : {free_above_floor - 1, free_above_floor, free_above_floor + 1}) {
            const auto codebooks = 300 * k_mib;
            SEPPIA_TEST_EQ(spec::dflash2::should_use_host_codebooks(std::nullopt, free_above_floor, 0,
                                                             bytes - codebooks, codebooks),
                           bytes > free_above_floor);
            SEPPIA_TEST_EQ(spec::dflash2::should_use_host_codebooks(std::nullopt, free_bytes,
                                                             draft_reserve, bytes - codebooks,
                                                             codebooks),
                           bytes > free_above_floor);
            SEPPIA_TEST_EQ(spec::dflash2::should_build_compact_q4(free_bytes, draft_reserve, bytes),
                           bytes <= free_above_floor);
        }
    }

    {
        constexpr std::size_t k_idx = 108 * k_mib;
        constexpr std::size_t k_ws = 17 * k_mib;
        constexpr std::size_t k_floor = 512 * k_mib;
        constexpr std::size_t k_headroom = 256 * k_mib;
        SEPPIA_TEST_CHECK(nn::PrunedHead::fits_vram(
            k_floor + k_idx + k_ws, 0, false, k_floor, k_headroom, k_idx, k_ws));
        SEPPIA_TEST_CHECK(!nn::PrunedHead::fits_vram(
            k_floor + k_idx + k_ws - 1, 0, false, k_floor, k_headroom, k_idx, k_ws));
        SEPPIA_TEST_CHECK(nn::PrunedHead::fits_vram(
            k_headroom + k_idx + k_ws, 0, false, 0, k_headroom, k_idx, k_ws));
        SEPPIA_TEST_CHECK(!nn::PrunedHead::fits_vram(
            k_headroom + k_idx + k_ws - 1, 0, false, 0, k_headroom, k_idx, k_ws));
        SEPPIA_TEST_CHECK(!nn::PrunedHead::fits_vram(
            10 * k_gib, k_floor + k_idx + k_ws - 1, true, k_floor, k_headroom, k_idx, k_ws));
        SEPPIA_TEST_CHECK(!nn::PrunedHead::fits_vram(10 * k_gib, 0, false, k_floor, k_headroom,
                                                        0, k_ws));
        SEPPIA_TEST_CHECK(!nn::PrunedHead::fits_vram(10 * k_gib, 0, false, k_floor, k_headroom,
                                                        k_idx, 0));
        SEPPIA_TEST_CHECK(!nn::PrunedHead::fits_vram(
            10 * k_gib, 0, false, k_floor, k_headroom, std::numeric_limits<std::size_t>::max(),
            k_ws));
    }
}

void test_concurrent_planner_and_probe_tsan() {
    constexpr int k_threads = 12;
    std::barrier sync_point(k_threads);
    std::atomic<int> completed{0};
    std::mutex err_mu;
    std::exception_ptr first_err;

    test::TempDir tmp("seppia_tsan_probe");
    const std::vector<std::byte> dummy_embed(16 * 16 * 2, std::byte{0});
    const weights::safetensors::WriteTensor wt{"model.embed_tokens.weight", weights::Storage::bf16,
                                      {16, 16}, dummy_embed};
    weights::safetensors::write_file(tmp.child("model.safetensors"), std::span(&wt, 1));
    {
        std::ofstream cfg_out(tmp.child("config.json"));
        cfg_out << "{}";
    }

    const mem::ModelFootprint base_fp =
        make_moe_footprint(16, 128, 8, 1600 * k_kib, 2 * k_gib, 512 * k_mib);
    std::vector<models::ArchFamily> families;
    std::vector<ModelConfig> cfgs;
    for (const models::Family& fam : models::families()) {
        if (fam.default_config == nullptr) continue;
        families.push_back(fam.id);
        cfgs.push_back(fam.default_config());
    }
    SEPPIA_TEST_CHECK(families.size() >= std::size_t{5});

    std::vector<std::thread> workers;
    workers.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t]() {
            try {
                sync_point.arrive_and_wait();
                const bool wddm = (t % 4) == 1;
                const bool uma = (t % 4) == 3;
                const std::size_t vram_gib = (t % 3 == 0) ? 24 : ((t % 3 == 1) ? 32 : 16);
                const mem::DeviceSnapshot dev =
                    make_dev(0, vram_gib, vram_gib - 1, wddm, uma, (t % 2) == 0);
                const mem::HostSnapshot host = make_host(64, 48, wddm || (t % 4) == 2);
                const std::array<mem::DeviceSnapshot, 1> devs{dev};

                for (int iter = 0; iter < 16; ++iter) {
                    const std::size_t fi = static_cast<std::size_t>(t + iter) % families.size();
                    models::DetectedModel det{};
                    det.family = families[fi];
                    det.config = cfgs[fi];
                    models::FootprintProbeInput pin{};
                    pin.model_path = tmp.path();
                    pin.config = cfgs[fi];
                    pin.facts = dev.facts;
                    pin.profile = mem::pick(dev.facts, mem::Preset::auto_pick, {}, cfgs[fi]);
                    const mem::ModelFootprint probed = models::probe_footprint(det, pin);
                    SEPPIA_TEST_CHECK(probed.decode_scratch_bytes > 0);

                    mem::PlanRequest req{};
                    req.kv_format = kv::Format::fp8;
                    req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 8192 + (iter % 4) * 8192};
                    req.kv_grow = true;
                    req.max_decode_m = 4;
                    req.preferred_prefill_tokens = 4096;
                    if ((iter % 3) == 1) req.vram_budget_bytes = (vram_gib - 2) * k_gib;
                    const std::array<gpu::VisionPreference, 4> vprefs{
                        gpu::VisionPreference::auto_pick, gpu::VisionPreference::enabled,
                        gpu::VisionPreference::dynamic, gpu::VisionPreference::off};
                    req.vision_preference = vprefs[static_cast<std::size_t>((t + iter) % 4)];
                    req.spill_mode = (iter % 2) == 0 ? SpillMode::auto_pick : SpillMode::hybrid;
                    const mem::MemoryPlan mp = mem::plan(devs, host, base_fp, req);
                    if (mp.is_feasible) {
                        SEPPIA_TEST_CHECK(mp.cards[0].estimated_free_vram_bytes >=
                                          mp.cards[0].vram_floor_bytes);
                        testing::PoolCase p_in{};
                        p_in.spec.page_tokens = 16;
                        p_in.spec.max_slots = 16;
                        p_in.spec.recommended_max_slots = mp.recommended_max_slots;
                        p_in.spec.kv_page_bytes = 160 * k_kib;
                        p_in.spec.slot_state_bytes = base_fp.bytes_per_slot_state;
                        p_in.target_ctx_tokens = mp.pool.kv.ctx_tokens;
                        p_in.free_vram_bytes = mp.cards[0].estimated_free_vram_bytes +
                                               mp.cards[0].kv_initial_mapped_bytes;
                        p_in.vram_reserve_bytes = mp.cards[0].vram_floor_bytes;
                        p_in.host_ram_available_bytes = host.mem.available_bytes;
                        p_in.kv_grow = true;
                        p_in.kv_initial_mapped_pages = mp.pool.kv.initial_mapped_pages;
                        const auto pres = testing::resolve(p_in);
                        SEPPIA_TEST_CHECK(pres.max_slots >= 1);
                    }
                }
                completed.fetch_add(1, std::memory_order_relaxed);
            } catch (...) {
                std::lock_guard<std::mutex> lock(err_mu);
                if (!first_err) first_err = std::current_exception();
            }
        });
    }
    for (auto& w : workers) w.join();
    if (first_err) std::rethrow_exception(first_err);
    SEPPIA_TEST_EQ(completed.load(std::memory_order_relaxed), k_threads);
}

void test_qwen35_finalize_reserve_vmm_graph_and_resident_pool_parity() {
    const ModelConfig cfg = ModelConfig::qwen35_35b_a3b();
    const mem::DeviceSnapshot dev24 = make_dev(0, 24, 23, false, false, true);

    models::DetectedModel det{};
    det.family = models::ArchFamily::qwen35;
    det.config = cfg;
    models::FootprintProbeInput pin{};
    pin.config = cfg;
    pin.facts = dev24.facts;
    pin.profile = mem::pick(dev24.facts, mem::Preset::auto_pick, {}, cfg);
    pin.profile.precision.kv = kv::Format::fp8;
    pin.has_drafter = true;
    pin.use_pruned_unembed = true;
    const mem::ModelFootprint fp = models::probe_footprint(det, pin);

    SEPPIA_TEST_CHECK(fp.prefill.minimum_bytes >= 192 * k_mib);
    SEPPIA_TEST_EQ(
        fp.bytes_per_checkpoint,
        models::qwen35::estimate_slot_state_bytes(cfg, kv::Format::fp8, 1) - sizeof(int32_t));
    SEPPIA_TEST_CHECK(fp.uses_vmm(true));
    SEPPIA_TEST_CHECK(!fp.uses_vmm(false));

    const auto& kvf = fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)];
    testing::PoolCase p_res{};
    p_res.spec.branch_mode = nn::BranchMode::checkpointed;
    p_res.spec.page_tokens = kvf.page_tokens;
    p_res.spec.max_slots = 64;
    p_res.spec.recommended_max_slots = 64;
    p_res.spec.max_kv_pages = 16384;
    p_res.spec.kv_page_bytes = kvf.bytes_per_page();
    p_res.spec.slot_state_bytes = fp.bytes_per_slot_state + 2 * k_mib;
    p_res.spec.checkpoint_slots = 32;
    p_res.spec.checkpoint_bytes = fp.bytes_per_checkpoint;
    p_res.spec.max_spec_verify_rows = 64;
    p_res.spec.spec_verify_row_bytes =
        models::qwen35::estimate_spec_verify_row_bytes(cfg, kv::Format::fp8, 0);
    p_res.spec.has_offloaded_experts = false;
    p_res.draft_caps = spec::SlotCaps{32, 64, 2 * k_mib};
    p_res.requested_max_batch_slots = 0;
    p_res.target_ctx_tokens = 262144;
    const std::size_t scratch_reserve = fp.decode_scratch_bytes + fp.prefill.preferred_bytes;
    p_res.free_vram_bytes = 1730 * k_mib;
    p_res.vram_reserve_bytes = 512 * k_mib + scratch_reserve;
    p_res.host_ram_available_bytes = std::size_t{48} << 30;
    p_res.kv_grow = true;
    p_res.use_multi_slot_spec = true;
    p_res.kv_initial_mapped_pages = mem::k_kv_grow_steady_tokens / kvf.page_tokens;
    p_res.returned_at_growth = std::size_t{12} << 30;
    p_res.kv_layout = kvf;

    const auto res_default = testing::resolve(p_res);
    SEPPIA_TEST_CHECK(res_default.max_slots > 0);
    SEPPIA_TEST_EQ(res_default.kv.initial_mapped_pages, p_res.kv_initial_mapped_pages);
    const std::size_t spent_default =
        kvf.mapped_bytes(res_default.kv.initial_mapped_pages) +
        static_cast<std::size_t>(std::max(0, res_default.neural_slots - 1)) *
            p_res.draft_caps.neural_slot_bytes +
        static_cast<std::size_t>(res_default.max_slots - 1) * p_res.spec.slot_state_bytes +
        static_cast<std::size_t>(res_default.checkpoint_slots) * p_res.spec.checkpoint_bytes +
        static_cast<std::size_t>(res_default.max_spec_verify_rows) *
            p_res.spec.spec_verify_row_bytes;
    const std::size_t avail_default = p_res.free_vram_bytes - p_res.vram_reserve_bytes;
    SEPPIA_TEST_CHECK(avail_default >= spent_default);

    testing::PoolCase p_budget = p_res;
    p_budget.vram_reserve_bytes = 697 * k_mib + scratch_reserve;
    const auto res_budget = testing::resolve(p_budget);
    SEPPIA_TEST_CHECK(res_budget.max_slots > 0);
    SEPPIA_TEST_EQ(res_budget.kv.initial_mapped_pages, p_res.kv_initial_mapped_pages);
    const std::size_t spent_budget =
        kvf.mapped_bytes(res_budget.kv.initial_mapped_pages) +
        static_cast<std::size_t>(std::max(0, res_budget.neural_slots - 1)) *
            p_res.draft_caps.neural_slot_bytes +
        static_cast<std::size_t>(res_budget.max_slots - 1) * p_budget.spec.slot_state_bytes +
        static_cast<std::size_t>(res_budget.checkpoint_slots) *
            p_budget.spec.checkpoint_bytes +
        static_cast<std::size_t>(res_budget.max_spec_verify_rows) *
            p_budget.spec.spec_verify_row_bytes;
    const std::size_t avail_budget = p_budget.free_vram_bytes - p_budget.vram_reserve_bytes;
    SEPPIA_TEST_CHECK(avail_budget >= spent_budget);

    testing::PoolCase p_spilled = p_res;
    p_spilled.spec.has_offloaded_experts = true;
    const auto res_spilled = testing::resolve(p_spilled);
    SEPPIA_TEST_CHECK(res_spilled.max_slots >= res_default.max_slots);
    SEPPIA_TEST_CHECK(res_spilled.max_spec_verify_rows >=
                      res_default.max_spec_verify_rows);

    testing::PoolCase p_explicit = p_res;
    p_explicit.requested_max_batch_slots = 4;
    const auto res_explicit = testing::resolve(p_explicit);
    testing::PoolCase p_explicit_spilled = p_explicit;
    p_explicit_spilled.spec.has_offloaded_experts = true;
    const auto res_explicit_spilled = testing::resolve(p_explicit_spilled);
    SEPPIA_TEST_EQ(res_explicit.max_slots, res_explicit_spilled.max_slots);
    SEPPIA_TEST_EQ(res_explicit.max_spec_verify_rows,
                   res_explicit_spilled.max_spec_verify_rows);
}

void test_combined_host_pin_and_kv_ctx_drafter_matrix() {
    mem::ModelFootprint fp =
        make_moe_footprint(24, 128, 8, 12 * k_mib, 2 * k_gib, 512 * k_mib);
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::int8)] = {16, 176 * k_kib, 0};
    fp.supports_nvme_experts = false;
    fp.supports_mmap_experts = false;
    const mem::DeviceSnapshot dev24 = make_dev(0, 24, 23, false, false, true);
    const std::array<mem::DeviceSnapshot, 1> devs{dev24};

    const std::array<kv::Format, 4> k_kv_fmts = {
        kv::Format::bf16, kv::Format::fp8, kv::Format::int8, kv::Format::seal2};
    const std::array<std::size_t, 3> k_ram_gibs = {32, 64, 128};
    struct KvHostCase {
        tier::HostMode mode;
        std::size_t budget_bytes;
    };
    const std::array<KvHostCase, 3> k_kv_host_cases = {{
        {tier::HostMode::auto_size, 0},
        {tier::HostMode::fixed_bytes, 16 * k_gib},
        {tier::HostMode::disabled, 0},
    }};

    for (kv::Format fmt : k_kv_fmts) {
        for (std::size_t ram_gib : k_ram_gibs) {
            const mem::HostSnapshot host = make_host(ram_gib, ram_gib - 4, false, 0);
            const std::size_t pin_cap = mem::probe_host_budget(
                host.mem, host.pinned_bytes, host.pin_limit_bytes, host.pin_headroom_bytes,
                host.has_pin_limit_override, host.is_windows, false);
            for (const KvHostCase& hc : k_kv_host_cases) {
                mem::PlanRequest req{};
                req.ctx = mem::CtxLimit{mem::CtxMode::auto_fit, 65536};
                req.kv_format = fmt;
                req.is_kv_format_explicit = true;
                req.kv_grow = true;
                req.kv_host_mode = hc.mode;
                req.kv_host_budget_bytes = hc.budget_bytes;
                req.has_drafter = false;
                const mem::MemoryPlan plan = mem::plan(devs, host, fp, req);

                if (plan.is_feasible) {
                    const std::size_t fixed_host = plan.is_embed_host ? fp.embed_bytes : 0;
                    const std::size_t total_pinned =
                        fixed_host + plan.expert_ram_bytes + plan.host_kv_budget_bytes;
                    SEPPIA_TEST_CHECK(total_pinned <= pin_cap);
                    if (hc.mode == tier::HostMode::disabled) {
                        SEPPIA_TEST_EQ(plan.host_kv_budget_bytes, std::size_t{0});
                    } else if (hc.mode == tier::HostMode::fixed_bytes) {
                        SEPPIA_TEST_EQ(plan.host_kv_budget_bytes, hc.budget_bytes);
                    } else {
                        const std::size_t tier_budget = tier::detail::plan_auto_host_budget(
                            tier::detail::AutoHostBudgetInput{
                                .mem = host.mem,
                                .currently_pinned_bytes = fixed_host + plan.expert_ram_bytes,
                                .pin_limit_bytes = host.pin_limit_bytes,
                                .pin_headroom_bytes = host.pin_headroom_bytes,
                                .page_bytes = host.page_bytes,
                                .full_snapshot_bytes = plan.cards[0].kv_reserved_bytes,
                                .planned_budget_bytes = plan.host_kv_budget_bytes,
                                .has_pin_limit_override = host.has_pin_limit_override,
                                .is_windows = host.is_windows,
                            });
                        SEPPIA_TEST_CHECK(tier_budget <= plan.host_kv_budget_bytes);
                        SEPPIA_TEST_CHECK(fixed_host + plan.expert_ram_bytes + tier_budget <=
                                          pin_cap);
                    }
                } else {
                    SEPPIA_TEST_CHECK(!plan.reject_reason.empty());
                    if (ram_gib == 32 && hc.mode == tier::HostMode::fixed_bytes) {
                        SEPPIA_TEST_CHECK(plan.reject_reason.find("pin budget") !=
                                              std::string::npos ||
                                          plan.reject_reason.find("--kv-host-budget") !=
                                              std::string::npos);
                    }
                }
            }
        }
    }

    const mem::DeviceSnapshot dev96 = make_dev(0, 96, 92, false, false, true);
    const std::array<mem::DeviceSnapshot, 1> devs96{dev96};
    const mem::HostSnapshot host128 = make_host(128, 96, false, 0);
    const std::array<int, 4> k_ctxs = {4096, 65536, 262144, 1048576};
    int tested_families = 0;

    for (const models::Family& fam : models::families()) {
        if (fam.default_config == nullptr) continue;
        ++tested_families;
        const models::ArchFamily fam_id = fam.id;
        models::DetectedModel det{};
        det.family = fam_id;
        det.arch_name = std::string(fam.name);
        det.config = fam.default_config();

        for (kv::Format fmt : k_kv_fmts) {
            int prev_fitted = 0;
            for (int ctx_tok : k_ctxs) {
                Options opt{};
                opt.overrides.kv = fmt;
                opt.overrides.ctx = mem::CtxLimit{mem::CtxMode::auto_fit, ctx_tok};
                const engine::ResolvedOptions resolved = engine::resolve_options(opt, dev96.facts, det.config);
                mem::PlanRequest req = engine::make_plan_request(resolved, true);
                req.is_kv_format_explicit = false;
                const mem::MemoryPlan plan = mem::plan(devs96, host128, fp, req);
                SEPPIA_TEST_CHECK(plan.is_feasible);
                SEPPIA_TEST_CHECK(plan.pool.kv.ctx_tokens >= 16);
                SEPPIA_TEST_CHECK(plan.pool.kv.ctx_tokens <= ctx_tok);
                SEPPIA_TEST_CHECK(plan.pool.kv.ctx_tokens >= prev_fitted);
                prev_fitted = plan.pool.kv.ctx_tokens;

                const engine::DrafterResolution dres = engine::resolve_drafter(
                    resolved, det, resolved.options.drafter, false, det.config.has_mtp, true,
                    false);
                const auto spec = engine::plan_auto_spec(resolved, det, dres);
                SEPPIA_TEST_CHECK(spec.is_auto);
                if (dres.kind == spec::Kind::none) {
                    SEPPIA_TEST_EQ(spec.max_verify_nodes, 1);
                    SEPPIA_TEST_CHECK(spec.summary_label.starts_with("off ("));
                } else {
                    SEPPIA_TEST_CHECK(spec.max_verify_nodes >= 2 && spec.max_verify_nodes <= 16);
                    SEPPIA_TEST_CHECK(!spec.summary_label.empty());
                }
            }
        }
    }
    SEPPIA_TEST_CHECK(tested_families >= 5);
}

void test_v083_auto_vision_dynamic_explicit_batch_and_hybrid_floor() {
    const std::array<mem::DeviceSnapshot, 1> dev24{make_dev(0, 24, 23, false, false, true)};
    mem::HostSnapshot host = make_host(64, 48, false);
    host.supports_avx2 = true;
    host.usable_physical_cores = 16;

    {
        mem::ModelFootprint fp{};
        fp.static_dense_bytes = 17 * k_gib;
        fp.drafter.storage = mem::WorkingSet{1920 * k_mib};
        fp.vision_bytes = 3940 * k_mib;
        fp.vision_dynamic_peak_bytes = 294 * k_mib;
        fp.decode_scratch_bytes = 64 * k_mib;
        fp.prefill = mem::WorkingSet{192 * k_mib};
        fp.bytes_per_slot_state = 128 * k_mib;
        fp.has_slot_checkpoints = true;
        fp.bytes_per_checkpoint = 128 * k_mib;
        fp.default_kv_format = kv::Format::fp8;
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = mem::KvFormatFootprint{
            16,
            1 * k_mib,
        };

        mem::PlanRequest req{};
        req.kv_format = kv::Format::fp8;
        req.ctx = mem::CtxLimit{mem::CtxMode::auto_fit, 32768};
        req.kv_grow = true;
        req.has_drafter = true;
        req.vision_preference = gpu::VisionPreference::auto_pick;

        const mem::MemoryPlan plan = mem::plan(dev24, host, fp, req);
        assert_plan_conservation(plan, dev24, fp);
        SEPPIA_TEST_EQ(plan.vision_mode, gpu::VisionMode::dynamic);
        SEPPIA_TEST_CHECK(plan.pool.kv.ctx_tokens >= 16384);

        fp.vision_dynamic_peak_bytes = 6 * k_gib;
        const mem::MemoryPlan plan_off = mem::plan(dev24, host, fp, req);
        assert_plan_conservation(plan_off, dev24, fp);
        SEPPIA_TEST_EQ(plan_off.vision_mode, gpu::VisionMode::off);
    }

    {
        mem::ModelFootprint fp =
            make_moe_footprint(40, 256, 8, 2048 * k_kib, 3500 * k_mib, 512 * k_mib);
        fp.has_slot_checkpoints = true;
        fp.bytes_per_slot_state = 66 * k_mib;
        fp.bytes_per_checkpoint = 66 * k_mib;

        mem::PlanRequest req_b1{};
        req_b1.kv_format = kv::Format::fp8;
        req_b1.ctx = mem::CtxLimit{mem::CtxMode::auto_fit, 32768};
        req_b1.kv_grow = true;
        req_b1.vram_budget_bytes = 20 * k_gib;
        req_b1.max_batch_slots = 1;
        req_b1.is_max_batch_explicit = false;

        mem::PlanRequest req_b3 = req_b1;
        req_b3.max_batch_slots = 3;
        req_b3.is_max_batch_explicit = true;

        const mem::MemoryPlan p1 = mem::plan(dev24, host, fp, req_b1);
        const mem::MemoryPlan p3 = mem::plan(dev24, host, fp, req_b3);
        assert_plan_conservation(p1, dev24, fp);
        assert_plan_conservation(p3, dev24, fp);
        SEPPIA_TEST_EQ(p3.cards[0].scratch_and_graph_bytes,
                       p1.cards[0].scratch_and_graph_bytes + 2u * fp.bytes_per_slot_state);
        SEPPIA_TEST_CHECK(p3.cards[0].expert_vram_bytes <= p1.cards[0].expert_vram_bytes);
    }

    {
        auto make_ti = [](weights::Storage s, int64_t cols, int64_t rows, std::size_t raw_b) {
            weights::checkpoint::TensorInfo ti{};
            ti.storage = s;
            ti.shape = {cols, rows};
            ti.bytes = raw_b;
            return ti;
        };
        const auto q4k = make_ti(weights::Storage::q4_k, 4096, 4096, 4096u * (4096u / 256u) * 144u);
        SEPPIA_TEST_EQ(models::s8tc_repacked_bytes(q4k), (4096u / 16u) * (4096u / 32u) * 320u);
        SEPPIA_TEST_EQ(models::storage_tensor_bytes(q4k, weights::QuantFormat::fp8),
                       models::s8tc_repacked_bytes(q4k));

        const auto iq4xs =
            make_ti(weights::Storage::iq4_xs, 4096, 4096, 4096u * (4096u / 256u) * 136u);
        SEPPIA_TEST_EQ(models::s8tc_repacked_bytes(iq4xs), (4096u / 16u) * (4096u / 32u) * 320u);
        SEPPIA_TEST_CHECK(models::storage_tensor_bytes(iq4xs, weights::QuantFormat::fp8) >
                          iq4xs.bytes);

        const auto q8 = make_ti(weights::Storage::q8_0, 4096, 4096, 4096u * (4096u / 32u) * 34u);
        SEPPIA_TEST_EQ(models::s8tc_repacked_bytes(q8), q8.bytes);
    }
}

void test_v083_1m_reject_hints_and_ckpt2_non_elastic_gate() {
    const std::vector<mem::DeviceSnapshot> dev16{make_dev(0, 16, 15)};
    const mem::HostSnapshot host = make_host(64, 48);

    mem::ModelFootprint fp =
        make_moe_footprint(32, 64, 8, 4 * k_mib, 1800 * k_mib, 400 * k_mib);
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::int8)] = {16, 184 * k_kib, 0};
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::seal4)] = {16, 112 * k_kib, 12 * k_mib};
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::seal2)] = {16, 48 * k_kib, 12 * k_mib};
    fp.kv_fallback[static_cast<std::size_t>(kv::Format::int8)] = kv::Format::int8;
    fp.kv_fallback[static_cast<std::size_t>(kv::Format::seal2)] = kv::Format::seal2;

    for (bool kv_grow : {false, true}) {
        mem::PlanRequest req{};
        req.kv_format = kv::Format::int8;
        req.is_kv_format_explicit = true;
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 1048576};
        req.kv_grow = kv_grow;
        req.vision_preference = gpu::VisionPreference::off;

        const mem::MemoryPlan plan = mem::plan(dev16, host, fp, req);
        SEPPIA_TEST_CHECK(!plan.is_feasible);
        if (kv_grow) {
            SEPPIA_TEST_CHECK(plan.reject_reason.find("VRAM") != std::string::npos);
        }
        const int int8_max = plan.max_startable_ctx_by_fmt[static_cast<std::size_t>(kv::Format::int8)];
        const int seal2_max =
            plan.max_startable_ctx_by_fmt[static_cast<std::size_t>(kv::Format::seal2)];
        SEPPIA_TEST_CHECK(int8_max > 0);
        SEPPIA_TEST_CHECK(int8_max < 1048576);
        SEPPIA_TEST_CHECK(seal2_max > int8_max);
        SEPPIA_TEST_CHECK(plan.reject_reason.find("--quant kv=") != std::string::npos ||
                          plan.reject_reason.find("--ctx ") != std::string::npos);
        SEPPIA_TEST_CHECK(plan.reject_reason.find("--kv ") == std::string::npos);
    }

    {
        nn::BatchSpec spec{};
        spec.branch_mode = nn::BranchMode::checkpointed;
        spec.page_tokens = 16;
        spec.min_prefix_align_tokens = 16;
        spec.max_slots = 4;
        spec.recommended_max_slots = 1;
        spec.max_kv_pages = 4096;
        spec.mapped_kv_pages = 128;
        spec.checkpoint_slots = 4;
        spec.kv_page_bytes = 256 * k_kib;
        spec.checkpoint_bytes = 64 * k_mib;
        spec.slot_state_bytes = 64 * k_mib;

        testing::PoolCase in{};
        in.spec = spec;
        in.requested_max_batch_slots = 1;
        in.target_ctx_tokens = 65536;
        in.vram_reserve_bytes = 900 * k_mib;
        in.kv_grow = true;
        in.kv_initial_mapped_pages = 128;
        const std::size_t floor_kv = 128 * spec.kv_page_bytes;
        const std::size_t target_kv = 4096 * spec.kv_page_bytes;
        in.free_vram_bytes = in.vram_reserve_bytes + floor_kv + 2 * spec.checkpoint_bytes;
        in.returned_at_growth = target_kv - floor_kv;

        const auto elastic_only = testing::resolve(in);
        SEPPIA_TEST_EQ(elastic_only.checkpoint_slots, 1);

        in.free_vram_bytes = in.vram_reserve_bytes + target_kv + 2 * spec.checkpoint_bytes;
        const auto non_elastic_fit = testing::resolve(in);
        SEPPIA_TEST_EQ(non_elastic_fit.checkpoint_slots, 2);
    }
}

void test_v083_b1_tight_20g_elastic_reclaim_sweep() {
    mem::ModelFootprint fp =
        make_moe_footprint(40, 256, 8, 1600 * k_kib, 1650 * k_mib, 480 * k_mib);
    fp.vision_bytes = 0;
    fp.vision_dynamic_peak_bytes = 0;
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::int8)] = {16, 176 * k_kib, 0};
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 160 * k_kib, 0};
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::seal2)] = {16, 64 * k_kib, 12 * k_mib};

    const std::array<mem::DeviceSnapshot, 1> devs{make_dev(0, 24, 23, false, false, true)};
    const mem::HostSnapshot host = make_host(64, 48, false);

    for (std::size_t slab_kib : {std::size_t{1625}, std::size_t{1650}, std::size_t{1675},
                                 std::size_t{1677}, std::size_t{1678}, std::size_t{1700},
                                 std::size_t{1725}}) {
        mem::ModelFootprint tight_fp =
            make_moe_footprint(40, 256, 8, slab_kib * k_kib, 1650 * k_mib, 480 * k_mib);
        tight_fp.vision_bytes = 0;
        tight_fp.vision_dynamic_peak_bytes = 0;
        tight_fp.kv_by_format[static_cast<std::size_t>(kv::Format::int8)] = {16, 176 * k_kib, 0};
        mem::PlanRequest req{};
        req.vram_budget_bytes = 20 * k_gib;
        req.kv_format = kv::Format::int8;
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 65536};
        req.kv_grow = true;
        req.has_drafter = true;
        req.max_decode_m = 8;
        req.is_embed_host = false;
        const auto plan = mem::plan(devs, host, tight_fp, req);
        SEPPIA_TEST_CHECK(plan.is_feasible);
        constexpr auto usable = 20 * k_gib;
        constexpr auto non_moe = (1650 + 480 + 200 + 300 + 96 + 192 + 16 + 4) * k_mib;
        constexpr auto full_kv = 4096 * 176 * k_kib;
        const auto all_experts = 40 * 256 * slab_kib * k_kib;
        const auto full = non_moe + all_experts + full_kv;
        if (full <= usable) {
            SEPPIA_TEST_EQ(plan.kv_elastic_reclaimable_bytes, 0u);
            SEPPIA_TEST_EQ(plan.cards[0].expert_vram_bytes, all_experts);
            SEPPIA_TEST_CHECK(!plan.has_spilled_experts);
        } else {
            SEPPIA_TEST_CHECK(plan.kv_elastic_reclaimable_bytes >= full - usable);
        }
        const auto& card = plan.cards.front();
        SEPPIA_TEST_CHECK(non_moe + card.expert_vram_bytes + full_kv <=
                           usable + plan.kv_elastic_reclaimable_bytes);
        int min_slots = 256;
        for (const auto& lp : plan.expert_layers) {
            min_slots = std::min(min_slots, lp.primary_vram_slots);
        }
        SEPPIA_TEST_CHECK(min_slots >= 200);
    }

    for (const auto cap : {20 * k_gib - 450 * k_mib, 20 * k_gib}) {
        mem::ModelFootprint b1_fp =
            make_moe_footprint(40, 256, 8, 1664 * k_kib, 1686 * k_mib, 500 * k_mib);
        b1_fp.vision_bytes = 0;
        b1_fp.vision_dynamic_peak_bytes = 0;
        b1_fp.decode_scratch_bytes = 235 * k_mib;
        b1_fp.has_slot_checkpoints = true;
        b1_fp.bytes_per_slot_state = 66 * k_mib;
        b1_fp.bytes_per_checkpoint = 66 * k_mib;
        b1_fp.kv_by_format[static_cast<std::size_t>(kv::Format::int8)] = {16, 175 * k_kib, 0};

        mem::PlanRequest b1_req{};
        b1_req.vram_budget_bytes = cap;
        b1_req.kv_format = kv::Format::int8;
        b1_req.is_kv_format_explicit = true;
        b1_req.is_embed_host = true;
        b1_req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 65536};
        b1_req.kv_grow = true;
        b1_req.has_drafter = true;
        b1_req.max_decode_m = 16;

        const auto b1_plan = mem::plan(devs, host, b1_fp, b1_req);
        assert_plan_conservation(b1_plan, devs, b1_fp);
        SEPPIA_TEST_CHECK(b1_plan.is_feasible);
        SEPPIA_TEST_CHECK(b1_plan.pool.checkpoint_slots >= 1);
        const auto& card = b1_plan.cards.front();
        SEPPIA_TEST_CHECK(card.static_weights_bytes + card.expert_vram_bytes +
                          card.scratch_and_graph_bytes + card.kv_reserved_bytes <=
                          cap + b1_plan.kv_elastic_reclaimable_bytes);
        if (cap < 20 * k_gib) {
            SEPPIA_TEST_CHECK(b1_plan.kv_elastic_reclaimable_bytes >= 700 * k_mib);
        }
        int full_resident_layers = 0;
        int min_slots = 256;
        for (const auto& lp : b1_plan.expert_layers) {
            if (lp.primary_vram_slots == 256) ++full_resident_layers;
            min_slots = std::min(min_slots, lp.primary_vram_slots);
        }
        SEPPIA_TEST_CHECK(full_resident_layers >= 32);
        SEPPIA_TEST_CHECK(min_slots >= 250);
    }

    for (std::size_t budget_gib : {12u, 16u, 18u, 19u, 20u, 21u, 22u, 24u}) {
        for (int ctx_tokens : {65536, 131072, 1048576}) {
            for (kv::Format fmt : {kv::Format::int8, kv::Format::fp8, kv::Format::seal2}) {
                mem::PlanRequest req{};
                req.vram_budget_bytes = budget_gib * k_gib;
                req.kv_format = fmt;
                req.ctx = mem::CtxLimit{mem::CtxMode::fixed, ctx_tokens};
                req.kv_grow = true;
                req.max_decode_m = 8;
                const auto plan = mem::plan(devs, host, fp, req);

                const mem::KvFormatFootprint& kvf = fp.kv_by_format[static_cast<std::size_t>(fmt)];
                const std::size_t target_pages =
                    (static_cast<std::size_t>(ctx_tokens) + static_cast<std::size_t>(kvf.page_tokens) - 1u) /
                    static_cast<std::size_t>(kvf.page_tokens);
                const std::size_t need_kv =
                    target_pages * kvf.bytes_per_page() + kvf.fixed_bytes;
                if (budget_gib >= 20u && ctx_tokens == 65536) {
                    SEPPIA_TEST_CHECK(plan.is_feasible);
                }
                if (fmt == kv::Format::seal2 && ctx_tokens <= 131072 && budget_gib >= 16u) {
                    SEPPIA_TEST_CHECK(plan.is_feasible);
                }
                if (plan.is_feasible) {
                    const auto& c0 = plan.cards[0];
                    const std::size_t primary_kv_avail_now =
                        mem::sat_add(c0.kv_initial_mapped_bytes, c0.estimated_free_vram_bytes);
                    SEPPIA_TEST_CHECK(
                        mem::sat_add(primary_kv_avail_now, plan.kv_elastic_reclaimable_bytes) >=
                        need_kv);
                }
            }
        }
    }
}

void test_wave_r2_pin_budget_conservation_uma_and_seal2_probe() {
    for (bool is_win : {false, true}) {
        for (std::size_t ram_gib : {std::size_t{32}, std::size_t{64}}) {
            mem::ModelFootprint fp = make_moe_footprint(40, 256, 8, 1600 * k_kib);
            fp.supports_cpu_miss_compute = true;
            fp.aux_mmap_bytes = 2 * k_gib;
            fp.drafter.storage = mem::WorkingSet{128 * k_mib};
            const std::array<mem::DeviceSnapshot, 1> devs{make_dev(0, 16, 15, false, false, true)};
            const mem::HostSnapshot host = make_host(ram_gib, ram_gib - 4, is_win);
            mem::PlanRequest req{};
            req.kv_format = kv::Format::fp8;
            req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 8192};
            req.kv_grow = true;
            req.max_decode_m = 4;
            const auto plan = mem::plan(devs, host, fp, req);
            assert_plan_conservation(plan, devs, fp);
            const std::size_t pin_cap =
                std::min(host.pin_limit_bytes,
                         mem::sat_sub(host.mem.effective_available_bytes(), host.pin_headroom_bytes));
            const std::size_t embed_pin = plan.is_embed_host ? fp.embed_bytes : std::size_t{0};
            const std::size_t total_pinned =
                embed_pin + plan.expert_ram_bytes + plan.ple_host_ram_bytes +
                plan.host_kv_budget_bytes + plan.runtime_pin_overhead_bytes;
            SEPPIA_TEST_CHECK(total_pinned <= pin_cap);
            const auto j = nlohmann::json::parse(mem::format_plan(plan, true));
            SEPPIA_TEST_EQ(j.at("runtime_pin_overhead_bytes").get<std::size_t>(),
                           plan.runtime_pin_overhead_bytes);
        }
    }

    {
        mem::ModelFootprint fp = make_dense_footprint();
        fp.supports_tier_parking = false;
        const std::array<mem::DeviceSnapshot, 1> devs{make_dev(0, 24, 22, false, false, true)};
        const mem::HostSnapshot host = make_host(64, 48, false);
        mem::PlanRequest req{};
        req.kv_format = kv::Format::fp8;
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 8192};
        const auto plan = mem::plan(devs, host, fp, req);
        SEPPIA_TEST_CHECK(plan.is_feasible);
        SEPPIA_TEST_EQ(plan.host_kv_budget_bytes, std::size_t{0});
    }

    {
        const auto non_uma = mem::plan_headroom(mem::VramProbeInput{
            .cuda_free_bytes = 20 * k_gib,
            .nvml_free_bytes = 18 * k_gib,
            .has_nvml_free = true,
            .host_effective_avail_bytes = 6 * k_gib,
            .is_unified_memory = false,
            .explicit_reserve_bytes = 1 * k_gib,
            .has_explicit_reserve = true,
        });
        SEPPIA_TEST_EQ(non_uma.usable_steady_bytes, 18 * k_gib - 1 * k_gib);
        const auto uma_ok = mem::plan_headroom(mem::VramProbeInput{
            .cuda_free_bytes = 20 * k_gib,
            .nvml_free_bytes = 18 * k_gib,
            .has_nvml_free = true,
            .host_effective_avail_bytes = 6 * k_gib,
            .is_unified_memory = true,
            .explicit_reserve_bytes = 2 * k_gib,
            .has_explicit_reserve = true,
        });
        SEPPIA_TEST_EQ(uma_ok.usable_steady_bytes, 4 * k_gib);
        const auto uma_zero = mem::plan_headroom(mem::VramProbeInput{
            .cuda_free_bytes = 20 * k_gib,
            .nvml_free_bytes = 18 * k_gib,
            .has_nvml_free = true,
            .host_effective_avail_bytes = 1 * k_gib,
            .is_unified_memory = true,
            .explicit_reserve_bytes = 2 * k_gib,
            .has_explicit_reserve = true,
        });
        SEPPIA_TEST_EQ(uma_zero.usable_steady_bytes, std::size_t{0});
    }

    {
        test::TempDir tmp("seppia_r2_seal2_probe");
        const std::vector<std::byte> dummy_embed(16 * 16 * 2, std::byte{0});
        const weights::safetensors::WriteTensor wt{"model.embed_tokens.weight", weights::Storage::bf16,
                                          {16, 16}, dummy_embed};
        weights::safetensors::write_file(tmp.child("model.safetensors"), std::span(&wt, 1));

        ModelConfig ink_cfg{};
        ink_cfg.hidden = 1536;
        ink_cfg.num_layers = 12;
        ink_cfg.q_heads = 8;
        ink_cfg.kv_heads = 2;
        ink_cfg.head_dim = 256;
        ink_cfg.vocab_size = 65536;

        models::DetectedModel det{};
        det.family = models::ArchFamily::inkling2;
        det.config = ink_cfg;
        models::FootprintProbeInput in{};
        in.model_path = tmp.path();
        in.config = ink_cfg;
        in.profile = mem::pick(make_dev(0, 24, 22).facts, mem::Preset::auto_pick, {}, ink_cfg);
        in.profile.precision.kv = kv::Format::fp8;
        const mem::ModelFootprint fp_fp8 = models::probe_footprint(det, in);
        in.profile.precision.kv = kv::Format::seal2;
        const mem::ModelFootprint fp_s2 = models::probe_footprint(det, in);
        SEPPIA_TEST_CHECK(fp_s2.kv_by_format[static_cast<std::size_t>(kv::Format::seal2)].bytes_per_page() >
                          0);
        SEPPIA_TEST_CHECK(fp_s2.bytes_per_slot_state > fp_fp8.bytes_per_slot_state);
        SEPPIA_TEST_CHECK(fp_s2.bytes_per_checkpoint > fp_fp8.bytes_per_checkpoint);
    }

    {
        bool saw_deepseek = false;
        for (const models::Family& fam : models::families()) {
            if (fam.id == models::ArchFamily::deepseek) saw_deepseek = true;
            SEPPIA_TEST_CHECK(fam.caps.supports_tier_parking);
        }
        SEPPIA_TEST_CHECK(saw_deepseek);
    }

    {
        const auto noop = models::next_reclaim_step(models::ReclaimState{
            .free_vram_bytes = 600 * k_mib,
            .need_bytes = 500 * k_mib,
            .reservoir_bytes = 64 * k_mib,
            .can_release_scratch = true,
            .can_clear_caches = false,
            .can_lend_moe = true,
            .prev_lent_bytes = 128 * k_mib,
        });
        SEPPIA_TEST_CHECK(noop.action == models::ReclaimAction::none);
        SEPPIA_TEST_EQ(noop.deficit_bytes, std::size_t{0});

        const auto tier1 = models::next_reclaim_step(models::ReclaimState{
            .free_vram_bytes = 400 * k_mib,
            .need_bytes = 500 * k_mib,
            .reservoir_bytes = 128 * k_mib,
            .can_release_scratch = true,
            .can_clear_caches = false,
            .can_lend_moe = true,
            .prev_lent_bytes = 128 * k_mib,
        });
        SEPPIA_TEST_CHECK(tier1.action == models::ReclaimAction::clear_reservoir);
        SEPPIA_TEST_EQ(tier1.deficit_bytes, 100 * k_mib);

        const auto tier2 = models::next_reclaim_step(models::ReclaimState{
            .free_vram_bytes = 164 * k_mib,
            .need_bytes = 500 * k_mib,
            .reservoir_bytes = 0,
            .can_release_scratch = true,
            .can_clear_caches = false,
            .can_lend_moe = true,
            .prev_lent_bytes = 128 * k_mib,
        });
        SEPPIA_TEST_CHECK(tier2.action == models::ReclaimAction::release_scratch);
        SEPPIA_TEST_EQ(tier2.deficit_bytes, 336 * k_mib);

        const auto tier3 = models::next_reclaim_step(models::ReclaimState{
            .free_vram_bytes = 200 * k_mib,
            .need_bytes = 500 * k_mib,
            .reservoir_bytes = 0,
            .can_release_scratch = false,
            .can_clear_caches = false,
            .can_lend_moe = true,
            .prev_lent_bytes = 128 * k_mib,
        });
        SEPPIA_TEST_CHECK(tier3.action == models::ReclaimAction::lend_moe);
        SEPPIA_TEST_EQ(tier3.deficit_bytes, 300 * k_mib);
        SEPPIA_TEST_EQ(tier3.target_lent_bytes, 128 * k_mib + 300 * k_mib);

        const auto exhausted = models::next_reclaim_step(models::ReclaimState{
            .free_vram_bytes = 200 * k_mib,
            .need_bytes = 500 * k_mib,
        });
        SEPPIA_TEST_CHECK(exhausted.action == models::ReclaimAction::none);
        SEPPIA_TEST_EQ(exhausted.deficit_bytes, 300 * k_mib);

        const auto rgb = std::make_shared<std::vector<uint8_t>>(64u * 64u * 3u, 0u);
        const std::array<PromptImage, 2> imgs{
            PromptImage{0, 64, 64, rgb},
            PromptImage{16, 128, 128, rgb},
        };
        const auto active =
            vision::filter_active_prompt_images(imgs, vision::GridSpec{.tile_px = 32}, 10, 40);
        SEPPIA_TEST_EQ(active.size(), std::size_t{1});
        SEPPIA_TEST_EQ(active[0].token_pos, 16);

        struct Encoder {
            vision::ImageMemory measure_image(int h, int w) const {
                return {4096, static_cast<std::size_t>(h) * w * 16u};
            }
        } encoder;
        SEPPIA_TEST_EQ(vision::measure_vision_request(imgs, &encoder), 8192u + 128u * 128u * 16u);
    }

    {
        mem::ModelFootprint fp = make_moe_footprint(40, 256, 8, 2 * k_mib, 3 * k_gib, 500 * k_mib);
        fp.aux_mmap_bytes = 10 * k_gib;
        fp.supports_nvme_experts = true;
        fp.supports_tier_parking = true;
        const std::array<mem::DeviceSnapshot, 1> dev{make_dev(0, 24, 23)};
        const mem::HostSnapshot host = make_host(64, 34);
        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::auto_fit, 131072};
        req.kv_grow = true;
        req.ple_io = PleIoPreference::auto_pick;
        const mem::MemoryPlan plan = mem::plan(dev, host, fp, req);
        SEPPIA_TEST_CHECK(plan.is_feasible);
        SEPPIA_TEST_EQ(plan.resolved_ple_io, PleIoPreference::ram);
        SEPPIA_TEST_EQ(plan.ple_host_ram_bytes, fp.aux_mmap_bytes);
    }

    {
        mem::ModelFootprint fp = make_moe_footprint(28, 512, 8, 3 * k_mib, 4 * k_gib, 500 * k_mib);
        fp.drafter.storage = mem::WorkingSet{250 * k_mib};
        fp.supports_nvme_experts = true;
        const std::array<mem::DeviceSnapshot, 1> dev{make_dev(0, 24, 23)};
        const mem::HostSnapshot host = make_host(64, 56);
        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::auto_fit, 32768};
        req.kv_grow = true;
        req.has_drafter = true;
        const mem::MemoryPlan with_measured = mem::plan(dev, host, fp, req);
        fp.drafter.storage = mem::WorkingSet{0};
        const mem::MemoryPlan with_empty = mem::plan(dev, host, fp, req);
        SEPPIA_TEST_CHECK(with_measured.is_feasible && with_empty.is_feasible);
        SEPPIA_TEST_CHECK(with_measured.cards[0].expert_vram_bytes <
                          with_empty.cards[0].expert_vram_bytes);
    }

    {
        mem::ModelFootprint fp =
            make_moe_footprint(40, 256, 8, 1704 * k_kib, 3600 * k_mib, 500 * k_mib);
        fp.vision_bytes = 7 * k_gib;
        fp.vision_dynamic_peak_bytes = 0;
        fp.aux_mmap_bytes = 11 * k_gib;
        fp.supports_nvme_experts = false;
        fp.supports_tier_parking = true;
        const std::array<mem::DeviceSnapshot, 1> dev12{make_dev(0, 12, 12)};
        const mem::HostSnapshot host = make_host(64, 24);
        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 65536};
        req.kv_grow = true;
        req.vision_preference = gpu::VisionPreference::auto_pick;
        const mem::MemoryPlan plan12 = mem::plan(dev12, host, fp, req);
        SEPPIA_TEST_CHECK(plan12.is_feasible);
        SEPPIA_TEST_EQ(plan12.vision_mode, gpu::VisionMode::off);
        SEPPIA_TEST_EQ(plan12.expert_backing, mem::ExpertBacking::pinned_ram);
        SEPPIA_TEST_EQ(plan12.resolved_ple_io, PleIoPreference::mmap);

        const mem::HostSnapshot ample_host = make_host(64, 36);
        const mem::MemoryPlan plan12_ample = mem::plan(dev12, ample_host, fp, req);
        SEPPIA_TEST_CHECK(plan12_ample.is_feasible);
        SEPPIA_TEST_EQ(plan12_ample.expert_backing, mem::ExpertBacking::pinned_ram);
        SEPPIA_TEST_EQ(plan12_ample.resolved_ple_io, PleIoPreference::ram);

        const mem::HostSnapshot tight_host = make_host(64, 14);
        const mem::MemoryPlan plan12_tight = mem::plan(dev12, tight_host, fp, req);
        SEPPIA_TEST_CHECK(plan12_tight.is_feasible);
        SEPPIA_TEST_EQ(plan12_tight.expert_backing, mem::ExpertBacking::pinned_ram);
        SEPPIA_TEST_EQ(plan12_tight.resolved_ple_io, PleIoPreference::mmap);

        fp.vision_bytes = 900 * k_mib;
        fp.supports_nvme_experts = false;
        const std::array<mem::DeviceSnapshot, 1> dev24{make_dev(0, 24, 24)};
        mem::PlanRequest req_long{};
        req_long.ctx = mem::CtxLimit{mem::CtxMode::fixed, 700000};
        req_long.kv_grow = true;
        req_long.kv_format = kv::Format::fp8;
        req_long.ple_io = PleIoPreference::auto_pick;
        const mem::MemoryPlan plan_long = mem::plan(dev24, host, fp, req_long);
        SEPPIA_TEST_CHECK(plan_long.is_feasible);
        int elastic_count = 0;
        for (const auto& lp : plan_long.expert_layers) {
            if (lp.is_elastic) ++elastic_count;
        }
        SEPPIA_TEST_CHECK(elastic_count > 0 && elastic_count < 40);
        SEPPIA_TEST_EQ(plan_long.resolved_ple_io, PleIoPreference::ram);
    }

    {
        mem::ModelFootprint fp =
            make_moe_footprint(40, 256, 8, 1704 * k_kib, 2700 * k_mib, 500 * k_mib);
        fp.drafter.storage = {475 * k_mib, 880 * k_mib};
        fp.prefill = {224 * k_mib, 448 * k_mib};
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::int8)] = {16, 180 * k_kib, 0};
        fp.supports_tier_parking = true;
        const std::array<mem::DeviceSnapshot, 1> dev24{make_dev(0, 24, 24)};
        const mem::HostSnapshot host = make_host(64, 56);
        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 65536};
        req.kv_format = kv::Format::int8;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.has_drafter = true;
        req.vram_budget_bytes = 12 * k_gib;
        const mem::MemoryPlan plan12 = mem::plan(dev24, host, fp, req);
        SEPPIA_TEST_CHECK(plan12.is_feasible);
        SEPPIA_TEST_CHECK(plan12.has_spilled_experts);
        SEPPIA_TEST_EQ(plan12.pool.kv.initial_mapped_pages, 512);
        const auto& card = plan12.cards.front();
        const auto used = card.static_weights_bytes + card.expert_vram_bytes +
                          card.scratch_and_graph_bytes + card.kv_initial_mapped_bytes;
        SEPPIA_TEST_CHECK(card.estimated_free_vram_bytes >= card.vram_floor_bytes);
        SEPPIA_TEST_CHECK(used <= *req.vram_budget_bytes);

        mem::ModelFootprint fp_no_extra = fp;
        fp_no_extra.drafter.storage = mem::WorkingSet{fp.drafter.storage.minimum_bytes};
        fp_no_extra.prefill = mem::WorkingSet{fp.prefill.minimum_bytes};
        const mem::MemoryPlan plan12_compact = mem::plan(dev24, host, fp_no_extra, req);
        SEPPIA_TEST_CHECK(plan12_compact.is_feasible);
        SEPPIA_TEST_EQ(card.scratch_and_graph_bytes,
                       plan12_compact.cards[0].scratch_and_graph_bytes +
                           (fp.prefill.preferred_bytes - fp.prefill.minimum_bytes));
        SEPPIA_TEST_CHECK(plan12_compact.cards[0].expert_vram_bytes >
                          plan12.cards[0].expert_vram_bytes);
    }
}

void test_qwen4_40x256_ple_10_7g_pin_cap_22g() {
    mem::ModelFootprint fp = make_moe_footprint(40, 256, 8, 1600 * k_kib, 2 * k_gib, 512 * k_mib);
    fp.aux_mmap_bytes = static_cast<std::size_t>(10.7 * static_cast<double>(k_gib));
    fp.supports_ple_ram = true;
    fp.lm_head_bytes = 512 * k_mib;

    const std::array<mem::DeviceSnapshot, 1> dev24{make_dev(0, 24, 23, false, false, true)};
    mem::HostSnapshot host = make_host(64, 48, false);
    host.pin_limit_bytes = 22 * k_gib;
    host.pin_headroom_bytes = 22 * k_gib;
    host.has_pin_limit_override = true;

    mem::PlanRequest req{};
    req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 65536};
    req.kv_format = kv::Format::fp8;
    req.is_kv_format_explicit = true;
    req.kv_grow = true;
    req.is_embed_host = true;
    req.max_decode_m = 4;

    const mem::MemoryPlan mp = mem::plan(dev24, host, fp, req);
    assert_plan_conservation(mp, dev24, fp);
    SEPPIA_TEST_CHECK(mp.cards[0].expert_slots_total > 0);
    SEPPIA_TEST_CHECK(mp.cards[0].expert_vram_bytes > 0);
    SEPPIA_TEST_CHECK(mp.pool.kv.ctx_tokens >= 65536);
    SEPPIA_TEST_CHECK(mp.pool.kv.initial_mapped_pages > 0);
    SEPPIA_TEST_CHECK(mp.cards[0].estimated_free_vram_bytes >= mp.cards[0].vram_floor_bytes);
    const std::size_t embed_pin_1 = mp.is_embed_host ? fp.embed_host_bytes(host.page_bytes) : 0;
    const std::size_t total_pinned_1 = mp.ple_host_ram_bytes + mp.expert_ram_bytes + embed_pin_1 +
                                       mp.host_kv_budget_bytes + mp.runtime_pin_overhead_bytes;
    SEPPIA_TEST_CHECK(total_pinned_1 <= host.pin_limit_bytes);

    mem::ModelFootprint fp_nvme =
        make_moe_footprint(40, 256, 8, 2600 * k_kib, 2 * k_gib, 512 * k_mib);
    fp_nvme.aux_mmap_bytes = static_cast<std::size_t>(10.7 * static_cast<double>(k_gib));
    fp_nvme.supports_ple_ram = true;
    fp_nvme.lm_head_bytes = 512 * k_mib;
    fp_nvme.supports_nvme_experts = true;
    for (auto& layer : fp_nvme.moe_layers) {
        layer.fetch_slots = 4;
        layer.measure_tier = [](const mem::LayerExpertFootprint& l, int vram_slots, int ram_slots,
                                std::size_t gran, std::size_t page_bytes) -> mem::TierBytes {
            const std::size_t dev_b =
                math::align_up(static_cast<std::size_t>(std::max(0, vram_slots)) * l.expert_slab_bytes,
                               std::max<std::size_t>(1, gran));
            const std::size_t ram_b =
                mem::pin_charge(static_cast<std::size_t>(std::max(0, ram_slots)) * l.expert_slab_bytes,
                                 std::max<std::size_t>(4096, page_bytes));
            const std::size_t stage = mem::pin_charge(std::size_t{4} << 20,
                                                       std::max<std::size_t>(4096, page_bytes));
            return mem::TierBytes{dev_b, ram_b, std::size_t{4} << 20, stage};
        };
    }
    const std::array<mem::DeviceSnapshot, 1> dev16{make_dev(0, 16, 15, false, false, true)};
    mem::PlanRequest req_ple_ram = req;
    req_ple_ram.ple_io = PleIoPreference::ram;
    const mem::MemoryPlan mp2 = mem::plan(dev16, host, fp_nvme, req_ple_ram);
    assert_plan_conservation(mp2, dev16, fp_nvme);
    SEPPIA_TEST_EQ(mp2.resolved_ple_io, PleIoPreference::ram);
    SEPPIA_TEST_CHECK(mp2.ple_host_ram_bytes >= fp_nvme.aux_mmap_bytes);
    SEPPIA_TEST_CHECK(!mp2.expert_layers.empty());
    bool saw_fetch_scratch = false;
    for (const auto& el : mp2.expert_layers) {
        if (el.fetch_scratch_slots > 0) saw_fetch_scratch = true;
    }
    SEPPIA_TEST_CHECK(saw_fetch_scratch);
    const std::size_t embed_pin_2 = mp2.is_embed_host ? fp_nvme.embed_host_bytes(host.page_bytes) : 0;
    const std::size_t total_pinned_2 = mp2.ple_host_ram_bytes + mp2.expert_ram_bytes + embed_pin_2 +
                                       mp2.host_kv_budget_bytes + mp2.runtime_pin_overhead_bytes;
    SEPPIA_TEST_CHECK(total_pinned_2 <= host.pin_limit_bytes);
}

void test_prepare_graph_per_slot_bucket_scaling() {
    SEPPIA_TEST_EQ(mem::warm_slot_bucket_count(0), 1);
    SEPPIA_TEST_EQ(mem::warm_slot_bucket_count(1), 1);
    SEPPIA_TEST_EQ(mem::warm_slot_bucket_count(2), 2);
    SEPPIA_TEST_EQ(mem::warm_slot_bucket_count(3), 3);
    SEPPIA_TEST_EQ(mem::warm_slot_bucket_count(4), 3);
    SEPPIA_TEST_EQ(mem::warm_slot_bucket_count(5), 4);
    SEPPIA_TEST_EQ(mem::warm_slot_bucket_count(8), 4);
    SEPPIA_TEST_EQ(mem::warm_slot_bucket_count(9), 5);
    SEPPIA_TEST_EQ(mem::warm_slot_bucket_count(12), 5);
    SEPPIA_TEST_EQ(mem::warm_slot_bucket_count(16), 5);
    SEPPIA_TEST_EQ(mem::warm_slot_bucket_count(17), 6);
    SEPPIA_TEST_EQ(mem::warm_slot_bucket_count(32), 6);
    SEPPIA_TEST_EQ(mem::warm_slot_bucket_count(33), 7);
    SEPPIA_TEST_EQ(mem::warm_slot_bucket_count(64), 7);

    mem::ModelFootprint fp = make_dense_footprint();
    fp.static_dense_bytes = 18 * k_gib;
    fp.num_layers = 40;
    fp.bytes_per_slot_state = 16 * k_mib;
    fp.bytes_per_verify_row = 0;
    fp.has_slot_checkpoints = false;
    fp.drafter.storage = mem::WorkingSet{256 * k_mib};
    fp.drafter.max_neural_slots = 12;
    fp.drafter.neural_slot_bytes = 4 * k_mib;

    const std::array<mem::DeviceSnapshot, 1> dev24{make_dev(0, 24, 23)};
    const mem::HostSnapshot host = make_host(64, 48);

    auto plan_for = [&](int slots, bool use_graphs, bool has_drafter) {
        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 8192};
        req.kv_format = kv::Format::int8;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.use_cuda_graphs = use_graphs;
        req.has_drafter = has_drafter;
        req.max_batch_slots = slots;
        req.is_max_batch_explicit = true;
        const mem::MemoryPlan plan = mem::plan(dev24, host, fp, req);
        assert_plan_conservation(plan, dev24, fp);
        return plan;
    };

    constexpr std::size_t k_per_graph_bytes =
        std::size_t{40} * mem::k_prepare_graph_per_layer_per_graph_bytes;
    const mem::PoolConfig solo_pool{.max_slots = 1};
    const std::size_t k_base_graph_bytes =
        mem::k_prepare_graph_context_baseline_bytes +
        mem::count_warm_graphs({}, solo_pool, false) * k_per_graph_bytes;

    const mem::MemoryPlan no_graph_1 = plan_for(1, false, false);
    const mem::MemoryPlan graph_1 = plan_for(1, true, false);
    SEPPIA_TEST_EQ(graph_1.cards[0].scratch_and_graph_bytes,
                   no_graph_1.cards[0].scratch_and_graph_bytes + k_base_graph_bytes);

    const mem::MemoryPlan graph_1_draft = plan_for(1, true, true);
    const std::size_t k_base_draft_bytes =
        mem::k_prepare_graph_context_baseline_bytes + mem::k_prepare_drafter_graph_bytes +
        mem::count_warm_graphs({}, solo_pool, true) * k_per_graph_bytes;
    SEPPIA_TEST_EQ(graph_1_draft.cards[0].scratch_and_graph_bytes,
                   no_graph_1.cards[0].scratch_and_graph_bytes + k_base_draft_bytes);

    std::size_t prev_graph_delta = 0;
    for (const auto& [slots, extra_buckets] :
         std::array<std::pair<int, std::size_t>, 5>{{{1, 0}, {2, 1}, {4, 2}, {8, 3}, {12, 4}}}) {
        const mem::MemoryPlan with_g = plan_for(slots, true, false);
        const mem::MemoryPlan without_g = plan_for(slots, false, false);
        const std::size_t graph_delta =
            with_g.cards[0].scratch_and_graph_bytes - without_g.cards[0].scratch_and_graph_bytes;
        const std::size_t extra_graphs =
            extra_buckets > 0 ? (std::size_t{3} + extra_buckets * std::size_t{3}) : std::size_t{0};
        const std::size_t expected_graph_bytes =
            k_base_graph_bytes + extra_graphs * k_per_graph_bytes;
        SEPPIA_TEST_EQ(graph_delta, expected_graph_bytes);
        SEPPIA_TEST_CHECK(graph_delta >= prev_graph_delta);
        prev_graph_delta = graph_delta;
    }

    auto plan_pool = [&](int max_slots, int neural_cap, bool use_graphs,
                         std::optional<std::size_t> budget = std::nullopt) {
        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 8192};
        req.kv_format = kv::Format::int8;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.use_cuda_graphs = use_graphs;
        req.has_drafter = true;
        req.is_embed_host = false;
        req.is_max_batch_explicit = true;
        req.max_batch_slots = max_slots;
        req.vram_budget_bytes = budget;
        req.pool_limits = mem::PoolLimits{
            .max_slots = max_slots,
            .recommended_max_slots = max_slots,
            .target_active_slots = max_slots,
            .max_spec_verify_rows = 32,
            .max_neural_slots = neural_cap,
            .auto_expand_slots = false,
            .use_multi_slot_spec = true,
        };
        const mem::MemoryPlan plan = mem::plan(dev24, host, fp, req);
        assert_plan_conservation(plan, dev24, fp);
        return plan;
    };

    const mem::MemoryPlan pool_n7_g = plan_pool(12, 7, true);
    const mem::MemoryPlan pool_n7_ng = plan_pool(12, 7, false);
    SEPPIA_TEST_EQ(pool_n7_g.pool.neural_slots, 7);
    SEPPIA_TEST_EQ(pool_n7_g.cards[0].scratch_and_graph_bytes -
                       pool_n7_ng.cards[0].scratch_and_graph_bytes,
                   mem::prepare_graph_bytes(40, true, true, pool_n7_g.pool));

    const mem::MemoryPlan pool_n12_g = plan_pool(12, 12, true);
    const mem::MemoryPlan pool_n12_ng = plan_pool(12, 12, false);
    SEPPIA_TEST_EQ(pool_n12_g.pool.max_slots, 12);
    SEPPIA_TEST_EQ(pool_n12_g.pool.neural_slots, 12);
    SEPPIA_TEST_EQ(pool_n12_g.cards[0].scratch_and_graph_bytes -
                       pool_n12_ng.cards[0].scratch_and_graph_bytes,
                   mem::prepare_graph_bytes(40, true, true, pool_n12_g.pool));
    SEPPIA_TEST_EQ(mem::prepare_graph_bytes(40, true, true, pool_n12_g.pool) -
                       mem::prepare_graph_bytes(40, true, true, pool_n7_g.pool),
                   12 * k_mib);

    const auto& card12 = pool_n12_g.cards[0];
    const std::size_t graph_12 = mem::prepare_graph_bytes(40, true, true, pool_n12_g.pool);
    const std::size_t graph_8_n1_v0 =
        mem::prepare_graph_bytes(40, true, true, mem::PoolConfig{.max_slots = 8, .neural_slots = 1});
    const std::size_t base_used_12 = card12.static_weights_bytes + card12.kv_reserved_bytes +
                                     (card12.scratch_and_graph_bytes - graph_12 - 11 * 4 * k_mib);
    const std::size_t tight_budget = base_used_12 + graph_8_n1_v0 + 2 * k_mib;
    const mem::MemoryPlan untrimmed_no_graph = plan_pool(12, 12, false, tight_budget);
    SEPPIA_TEST_EQ(untrimmed_no_graph.pool.max_slots, 12);
    SEPPIA_TEST_EQ(untrimmed_no_graph.pool.neural_slots, 12);
    const mem::MemoryPlan trimmed = plan_pool(12, 12, true, tight_budget);
    SEPPIA_TEST_CHECK(trimmed.pool.max_slots < 12);
    SEPPIA_TEST_CHECK(trimmed.pool.max_slots >= 8);

    {
        mem::PlanRequest expand_req{};
        expand_req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 32768};
        expand_req.kv_format = kv::Format::int8;
        expand_req.is_kv_format_explicit = true;
        expand_req.kv_grow = true;
        expand_req.use_cuda_graphs = true;
        expand_req.has_drafter = true;
        expand_req.is_embed_host = false;
        expand_req.max_batch_slots = 8;
        expand_req.pool_limits = mem::PoolLimits{
            .max_slots = 8,
            .recommended_max_slots = 8,
            .target_active_slots = 2,
            .checkpoint_slots = 4,
            .target_checkpoint_slots = 1,
            .max_spec_verify_rows = 128,
            .max_neural_slots = 8,
            .auto_expand_slots = true,
            .use_multi_slot_spec = true,
        };
        const mem::MemoryPlan full_plan = mem::plan(dev24, host, fp, expand_req);
        SEPPIA_TEST_EQ(full_plan.pool.max_slots, 8);
        SEPPIA_TEST_EQ(full_plan.pool.max_spec_verify_rows, mem::cap_verify_rows(8, 1, 128));
        const auto& c_full = full_plan.cards[0];
        const std::size_t full_used =
            c_full.static_weights_bytes + c_full.kv_reserved_bytes + c_full.scratch_and_graph_bytes;
        expand_req.vram_budget_bytes = full_used - 64 * k_mib;
        const mem::MemoryPlan tight_expand = mem::plan(dev24, host, fp, expand_req);
        assert_plan_conservation(tight_expand, dev24, fp);
        SEPPIA_TEST_EQ(tight_expand.pool.max_slots, 8);
        SEPPIA_TEST_EQ(tight_expand.pool.neural_slots, 8);
        SEPPIA_TEST_CHECK(tight_expand.pool.max_spec_verify_rows >= mem::cap_verify_rows(2, 1, 48));
    }
}

mem::ModelFootprint make_sparse_moe_footprint(int num_layers, int full_layers, int experts,
                                              int top_k, std::size_t slab_bytes,
                                              int sparse_block_tokens,
                                              int max_selected_blocks_per_row,
                                              std::size_t k_page_bytes,
                                              std::size_t v_page_bytes,
                                              std::size_t aux_page_bytes,
                                              std::size_t idx_page_bytes,
                                              std::size_t static_dense = 2 * k_gib,
                                              bool supports_nvme = false) {
    mem::ModelFootprint fp{};
    fp.num_layers = num_layers;
    fp.static_dense_bytes = static_dense;
    fp.embed_bytes = 256 * k_mib;
    fp.lm_head_bytes = 256 * k_mib;
    fp.decode_scratch_bytes = 96 * k_mib;
    fp.prefill = mem::WorkingSet{192 * k_mib};
    fp.bytes_per_slot_state = 16 * k_mib;
    fp.has_slot_checkpoints = true;
    fp.bytes_per_checkpoint = 4 * k_mib;
    fp.default_kv_format = kv::Format::int8;
    fp.supports_nvme_experts = supports_nvme;
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        fp.kv_fallback[i] = kv::Format::int8;
    }
    const auto fl = static_cast<std::size_t>(full_layers);
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::int8)] =
        mem::KvFormatFootprint::layered(16, fl, k_page_bytes, v_page_bytes, aux_page_bytes,
                                        idx_page_bytes);
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] =
        mem::KvFormatFootprint::layered(16, fl, k_page_bytes, v_page_bytes, aux_page_bytes,
                                        idx_page_bytes);
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::bf16)] =
        mem::KvFormatFootprint::layered(16, fl, k_page_bytes * 2, v_page_bytes * 2, 0,
                                        idx_page_bytes);
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::seal4)] =
        mem::KvFormatFootprint::layered(16, fl, k_page_bytes / 2, v_page_bytes / 2, aux_page_bytes,
                                        idx_page_bytes);
    fp.kv_resident = mem::KvResidentCapability{
        .supported = true,
        .sparse_block_tokens = sparse_block_tokens,
        .max_selected_blocks_per_row = max_selected_blocks_per_row,
        .min_resident_pages = 1024,
    };
    fp.moe_layers.reserve(static_cast<std::size_t>(num_layers));
    for (int l = 0; l < num_layers; ++l) {
        mem::LayerExpertFootprint layer{
            .layer = l,
            .experts = experts,
            .top_k = top_k,
            .expert_slab_bytes = slab_bytes,
            .size_class_id = 0,
        };
        if (supports_nvme) {
            layer.measure_tier = [](const mem::LayerExpertFootprint& lf, int vram_slots,
                                    int ram_slots, std::size_t gran,
                                    std::size_t page_bytes) -> mem::TierBytes {
                const std::size_t dev_raw =
                    static_cast<std::size_t>(vram_slots + lf.fetch_slots) * lf.expert_slab_bytes;
                const std::size_t dev =
                    gran > 1 ? ((dev_raw + gran - 1) / gran) * gran : dev_raw;
                const std::size_t pin_raw =
                    static_cast<std::size_t>(ram_slots) * lf.expert_slab_bytes;
                const std::size_t pin =
                    page_bytes > 1 ? ((pin_raw + page_bytes - 1) / page_bytes) * page_bytes
                                   : pin_raw;
                return mem::TierBytes{
                    .device_bytes = dev,
                    .pinned_bytes = pin,
                    .shared_stage_bytes = 8 * k_mib,
                    .shared_pinned_stage_bytes = 8 * k_mib,
                };
            };
        }
        fp.moe_layers.push_back(layer);
    }
    return fp;
}

void test_kv_resident_planner_matrix() {
    auto make_mapped_dev = [](std::size_t total_gib, std::size_t free_gib, bool uma = false) {
        mem::DeviceSnapshot d = make_dev(0, total_gib, free_gib, false, uma, true);
        d.facts.can_map_host_memory = !uma;
        return d;
    };

    const mem::ModelFootprint qwen4_fp = make_sparse_moe_footprint(
        40, 10, 256, 8, 1200 * k_kib, 4, 512, 8 * k_kib, 8 * k_kib, 1 * k_kib, 512);
    const mem::ModelFootprint nemo_fp = make_sparse_moe_footprint(
        32, 8, 128, 6, 1500 * k_kib, 1, 2048, 4 * k_kib, 4 * k_kib, 512, 2 * k_kib);

    const mem::DeviceSnapshot dev16 = make_mapped_dev(16, 16);
    const mem::HostSnapshot host64 = make_host(64, 56);
    const std::pair<const mem::ModelFootprint*, int> fp_cases[] = {
        {&qwen4_fp, 16384},
        {&nemo_fp, 32800},
    };
    for (const auto& [fp, min_res_tokens] : fp_cases) {
        mem::PlanRequest req16k{};
        req16k.ctx = {mem::CtxMode::fixed, min_res_tokens};
        req16k.kv_format = kv::Format::int8;
        req16k.is_kv_format_explicit = true;
        req16k.kv_resident_mode = gpu::KvResidentMode::fixed;
        req16k.kv_resident_tokens = min_res_tokens;
        const mem::MemoryPlan plan16k =
            mem::plan(std::span(&dev16, 1), host64, *fp, req16k);
        SEPPIA_TEST_CHECK(plan16k.is_feasible);
        SEPPIA_TEST_CHECK(plan16k.uses_kv_resident());
        SEPPIA_TEST_EQ(plan16k.kv_elastic_reclaimable_bytes, std::size_t{0});
        SEPPIA_TEST_EQ(plan16k.host_kv_budget_bytes, std::size_t{0});
        SEPPIA_TEST_EQ(plan16k.host_kv_disable_reason, mem::KvDisableReason::kv_resident_active);

        mem::PlanRequest req1m = req16k;
        req1m.ctx = {mem::CtxMode::fixed, 1048576};
        const mem::MemoryPlan plan1m =
            mem::plan(std::span(&dev16, 1), host64, *fp, req1m);
        SEPPIA_TEST_CHECK(plan1m.is_feasible);
        SEPPIA_TEST_CHECK(plan1m.uses_kv_resident());
        SEPPIA_TEST_EQ(plan1m.pool.kv.ctx_tokens, 1048576);
        SEPPIA_TEST_EQ(plan1m.kv_elastic_reclaimable_bytes, std::size_t{0});
        SEPPIA_TEST_EQ(plan1m.host_kv_budget_bytes, std::size_t{0});
        SEPPIA_TEST_EQ(plan1m.host_kv_disable_reason, mem::KvDisableReason::kv_resident_active);
        SEPPIA_TEST_EQ(plan1m.cards[0].expert_slots_total, plan16k.cards[0].expert_slots_total);

        bool has_prepare_pin = false;
        bool has_grow_pin = false;
        bool has_shrink_pin = false;
        bool has_grow_dev = false;
        bool has_shrink_dev = false;
        std::size_t grow_pin_bytes = 0;
        std::size_t shrink_pin_bytes = 0;
        std::size_t grow_dev_bytes = 0;
        std::size_t shrink_dev_bytes = 0;
        for (const auto& c : plan1m.selected.prepare) {
            if (c.phase == mem::Phase::prepare && c.resource.kind == mem::ResourceKind::pin &&
                c.acquire_bytes > 0) {
                has_prepare_pin = true;
            }
        }
        for (const auto& c : plan1m.selected.protected_path) {
            if (c.phase == mem::Phase::grow && c.resource.kind == mem::ResourceKind::pin) {
                has_grow_pin = true;
                grow_pin_bytes += c.acquire_bytes;
            }
            if (c.phase == mem::Phase::shrink && c.resource.kind == mem::ResourceKind::pin) {
                has_shrink_pin = true;
                shrink_pin_bytes += c.return_bytes;
            }
            if (c.phase == mem::Phase::grow && c.resource.kind == mem::ResourceKind::device) {
                has_grow_dev = true;
                grow_dev_bytes += c.acquire_bytes;
            }
            if (c.phase == mem::Phase::shrink && c.resource.kind == mem::ResourceKind::device) {
                has_shrink_dev = true;
                shrink_dev_bytes += c.return_bytes;
            }
        }
        SEPPIA_TEST_CHECK(has_prepare_pin);
        SEPPIA_TEST_CHECK(has_grow_pin && has_shrink_pin);
        SEPPIA_TEST_EQ(grow_pin_bytes, shrink_pin_bytes);
        SEPPIA_TEST_CHECK(has_grow_dev && has_shrink_dev);
        SEPPIA_TEST_EQ(grow_dev_bytes, shrink_dev_bytes);
        SEPPIA_TEST_CHECK(plan1m.selected.fill.empty());
        SEPPIA_TEST_CHECK(plan1m.selected.filled_path.empty());
    }

    const mem::ModelFootprint dense_fit_fp = make_sparse_moe_footprint(
        8, 8, 16, 4, 32 * k_mib, 4, 512, 64 * k_kib, 64 * k_kib, 4 * k_kib, 2 * k_kib,
        2 * k_gib);
    const mem::DeviceSnapshot dev24 = make_mapped_dev(24, 24);
    {
        mem::PlanRequest req_auto{};
        req_auto.ctx = {mem::CtxMode::fixed, 131072};
        req_auto.kv_format = kv::Format::int8;
        req_auto.is_kv_format_explicit = true;
        req_auto.kv_resident_mode = gpu::KvResidentMode::auto_pick;
        const mem::MemoryPlan plan_roomy =
            mem::plan(std::span(&dev24, 1), host64, dense_fit_fp, req_auto);
        SEPPIA_TEST_CHECK(plan_roomy.is_feasible);
        SEPPIA_TEST_CHECK(!plan_roomy.has_spilled_experts);
        SEPPIA_TEST_CHECK(!plan_roomy.uses_kv_resident());
    }
    const mem::DeviceSnapshot dev12 = make_mapped_dev(12, 12);
    {
        mem::PlanRequest req_auto{};
        req_auto.ctx = {mem::CtxMode::fixed, 131072};
        req_auto.kv_format = kv::Format::int8;
        req_auto.is_kv_format_explicit = true;
        req_auto.kv_resident_mode = gpu::KvResidentMode::auto_pick;
        const mem::MemoryPlan plan_tight =
            mem::plan(std::span(&dev12, 1), host64, dense_fit_fp, req_auto);
        SEPPIA_TEST_CHECK(plan_tight.is_feasible);
        SEPPIA_TEST_CHECK(!plan_tight.has_spilled_experts);
        SEPPIA_TEST_CHECK(plan_tight.uses_kv_resident());
        SEPPIA_TEST_CHECK(plan_tight.resident_pages >= 1024);
        SEPPIA_TEST_CHECK(plan_tight.resident_pages < plan_tight.pool.kv.reserved_pages);
    }

    const mem::ModelFootprint nvme_fp = make_sparse_moe_footprint(
        8, 8, 64, 4, 32 * k_mib, 4, 512, 32 * k_kib, 32 * k_kib, 2 * k_kib, 1 * k_kib,
        2 * k_gib, /*supports_nvme=*/true);
    const mem::HostSnapshot host24 = make_host(24, 20);
    {
        mem::PlanRequest req_pin{};
        req_pin.ctx = {mem::CtxMode::fixed, 262144};
        req_pin.kv_format = kv::Format::int8;
        req_pin.is_kv_format_explicit = true;
        req_pin.kv_resident_mode = gpu::KvResidentMode::auto_pick;
        const mem::MemoryPlan plan_pin =
            mem::plan(std::span(&dev12, 1), host24, nvme_fp, req_pin);
        SEPPIA_TEST_CHECK(plan_pin.is_feasible);
        SEPPIA_TEST_CHECK(plan_pin.uses_kv_resident());
        const auto pin_fit = mem::simulate(plan_pin.observed, plan_pin.selected.prepare);
        SEPPIA_TEST_CHECK(static_cast<bool>(pin_fit));
        const auto grow_fit =
            mem::simulate(pin_fit.projection, plan_pin.selected.protected_path);
        SEPPIA_TEST_CHECK(static_cast<bool>(grow_fit));
    }

    const mem::DeviceSnapshot dev_uma = make_mapped_dev(32, 32, /*uma=*/true);
    {
        mem::PlanRequest req_uma{};
        req_uma.ctx = {mem::CtxMode::fixed, 65536};
        req_uma.kv_format = kv::Format::int8;
        req_uma.is_kv_format_explicit = true;
        req_uma.kv_resident_mode = gpu::KvResidentMode::auto_pick;
        const mem::MemoryPlan plan_uma =
            mem::plan(std::span(&dev_uma, 1), host64, dense_fit_fp, req_uma);
        SEPPIA_TEST_CHECK(plan_uma.is_feasible);
        SEPPIA_TEST_CHECK(!plan_uma.uses_kv_resident());
        SEPPIA_TEST_EQ(plan_uma.kv_resident_disable_reason, mem::KvDisableReason::unified_memory);

        req_uma.kv_resident_mode = gpu::KvResidentMode::fixed;
        req_uma.kv_resident_tokens = 32768;
        const mem::MemoryPlan plan_uma_fixed =
            mem::plan(std::span(&dev_uma, 1), host64, dense_fit_fp, req_uma);
        SEPPIA_TEST_CHECK(!plan_uma_fixed.is_feasible);
        SEPPIA_TEST_CHECK(plan_uma_fixed.reject_reason.find("unified-memory") != std::string::npos);
    }

    mem::DeviceSnapshot dev_nomap = make_mapped_dev(24, 24);
    dev_nomap.facts.can_map_host_memory = false;
    {
        mem::PlanRequest req_nomap{};
        req_nomap.ctx = {mem::CtxMode::fixed, 65536};
        req_nomap.kv_format = kv::Format::int8;
        req_nomap.is_kv_format_explicit = true;
        req_nomap.kv_resident_mode = gpu::KvResidentMode::auto_pick;
        const mem::MemoryPlan plan_auto =
            mem::plan(std::span(&dev_nomap, 1), host64, dense_fit_fp, req_nomap);
        SEPPIA_TEST_CHECK(plan_auto.is_feasible);
        SEPPIA_TEST_CHECK(!plan_auto.uses_kv_resident());
        SEPPIA_TEST_EQ(plan_auto.kv_resident_disable_reason,
                       mem::KvDisableReason::no_mapped_host_memory);

        req_nomap.kv_resident_mode = gpu::KvResidentMode::fixed;
        req_nomap.kv_resident_tokens = 32768;
        const mem::MemoryPlan plan_fixed =
            mem::plan(std::span(&dev_nomap, 1), host64, dense_fit_fp, req_nomap);
        SEPPIA_TEST_CHECK(!plan_fixed.is_feasible);
        SEPPIA_TEST_CHECK(plan_fixed.reject_reason.find("can_map_host_memory") !=
                          std::string::npos);
    }

    {
        mem::PlanRequest req_seal{};
        req_seal.ctx = {mem::CtxMode::fixed, 65536};
        req_seal.kv_format = kv::Format::seal4;
        req_seal.is_kv_format_explicit = true;
        req_seal.kv_resident_mode = gpu::KvResidentMode::auto_pick;
        const mem::MemoryPlan plan_seal_auto =
            mem::plan(std::span(&dev24, 1), host64, dense_fit_fp, req_seal);
        SEPPIA_TEST_CHECK(plan_seal_auto.is_feasible);
        SEPPIA_TEST_CHECK(!plan_seal_auto.uses_kv_resident());
        SEPPIA_TEST_EQ(plan_seal_auto.kv_resident_disable_reason,
                       mem::KvDisableReason::sealed_unsupported);

        req_seal.kv_resident_mode = gpu::KvResidentMode::fixed;
        req_seal.kv_resident_tokens = 32768;
        const mem::MemoryPlan plan_seal_fixed =
            mem::plan(std::span(&dev24, 1), host64, dense_fit_fp, req_seal);
        SEPPIA_TEST_CHECK(!plan_seal_fixed.is_feasible);
        SEPPIA_TEST_CHECK(plan_seal_fixed.reject_reason.find("sealed") != std::string::npos);
    }

    {
        mem::PlanRequest req_small{};
        req_small.ctx = {mem::CtxMode::fixed, 65536};
        req_small.kv_format = kv::Format::int8;
        req_small.is_kv_format_explicit = true;
        req_small.kv_resident_mode = gpu::KvResidentMode::fixed;
        req_small.kv_resident_tokens = 4096;
        const mem::MemoryPlan plan_small =
            mem::plan(std::span(&dev24, 1), host64, dense_fit_fp, req_small);
        SEPPIA_TEST_CHECK(!plan_small.is_feasible);
        SEPPIA_TEST_CHECK(plan_small.reject_reason.find("below minimum") != std::string::npos);
    }

    {
        mem::PlanRequest req_nemo{};
        req_nemo.ctx = {mem::CtxMode::fixed, 131072};
        req_nemo.kv_format = kv::Format::int8;
        req_nemo.is_kv_format_explicit = true;
        req_nemo.kv_resident_mode = gpu::KvResidentMode::fixed;
        req_nemo.kv_resident_tokens = 16384;
        const mem::MemoryPlan rej_16k =
            mem::plan(std::span(&dev24, 1), host64, nemo_fp, req_nemo);
        SEPPIA_TEST_CHECK(!rej_16k.is_feasible);
        SEPPIA_TEST_CHECK(rej_16k.reject_reason.find("below minimum") != std::string::npos);

        req_nemo.kv_resident_tokens = 32784;
        const mem::MemoryPlan rej_2049 =
            mem::plan(std::span(&dev24, 1), host64, nemo_fp, req_nemo);
        SEPPIA_TEST_CHECK(!rej_2049.is_feasible);
        SEPPIA_TEST_CHECK(rej_2049.reject_reason.find("below minimum") != std::string::npos);

        req_nemo.kv_resident_tokens = 32800;
        const mem::MemoryPlan ok_2050 =
            mem::plan(std::span(&dev24, 1), host64, nemo_fp, req_nemo);
        SEPPIA_TEST_CHECK(ok_2050.is_feasible);
        SEPPIA_TEST_CHECK(ok_2050.uses_kv_resident());
        SEPPIA_TEST_EQ(ok_2050.resident_pages, 2050);
    }

    {
        mem::PlanRequest req_multi{};
        req_multi.ctx = {mem::CtxMode::fixed, 131072};
        req_multi.kv_format = kv::Format::int8;
        req_multi.is_kv_format_explicit = true;
        req_multi.kv_resident_mode = gpu::KvResidentMode::fixed;
        req_multi.max_batch_slots = 4;
        req_multi.is_max_batch_explicit = true;

        req_multi.kv_resident_tokens = 16384;
        const mem::MemoryPlan rej_16k =
            mem::plan(std::span(&dev24, 1), host64, qwen4_fp, req_multi);
        SEPPIA_TEST_CHECK(!rej_16k.is_feasible);
        SEPPIA_TEST_CHECK(rej_16k.reject_reason.find("below minimum") != std::string::npos);

        req_multi.kv_resident_tokens = 32880;
        const mem::MemoryPlan rej_2055 =
            mem::plan(std::span(&dev24, 1), host64, qwen4_fp, req_multi);
        SEPPIA_TEST_CHECK(!rej_2055.is_feasible);
        SEPPIA_TEST_CHECK(rej_2055.reject_reason.find("below minimum") != std::string::npos);

        req_multi.kv_resident_tokens = 32896;
        const mem::MemoryPlan ok_2056 =
            mem::plan(std::span(&dev24, 1), host64, qwen4_fp, req_multi);
        SEPPIA_TEST_CHECK(ok_2056.is_feasible);
        SEPPIA_TEST_CHECK(ok_2056.uses_kv_resident());
        SEPPIA_TEST_EQ(ok_2056.resident_pages, 2056);
    }

    {
        mem::DeviceSnapshot dev_vmm = make_mapped_dev(24, 24);
        dev_vmm.vmm_granularity_bytes = 2 * k_mib;
        mem::DeviceSnapshot dev_novmm = dev_vmm;
        dev_novmm.vmm_granularity_bytes = 0;

        mem::PlanRequest req_cons{};
        req_cons.ctx = {mem::CtxMode::fixed, 1048576};
        req_cons.kv_format = kv::Format::int8;
        req_cons.is_kv_format_explicit = true;
        req_cons.kv_resident_mode = gpu::KvResidentMode::fixed;
        req_cons.kv_resident_tokens = 16384;
        req_cons.preferred_prefill_tokens = 512;
        req_cons.kv_grow = false;

        const mem::MemoryPlan plan_vmm =
            mem::plan(std::span(&dev_vmm, 1), host64, qwen4_fp, req_cons);
        const mem::MemoryPlan plan_novmm =
            mem::plan(std::span(&dev_novmm, 1), host64, qwen4_fp, req_cons);
        SEPPIA_TEST_CHECK(plan_vmm.is_feasible && plan_novmm.is_feasible);
        SEPPIA_TEST_CHECK(plan_vmm.uses_kv_resident() && plan_novmm.uses_kv_resident());

        const auto& lay = plan_vmm.kv_layout;
        const std::size_t vmm_kv = lay.kv_planes_extent(1024, 2 * k_mib).value();
        const std::size_t raw_kv = lay.kv_planes_extent(1024, 0).value();
        const std::size_t vmm_idx =
            lay.index_plane_extent(plan_vmm.pool.kv.initial_mapped_pages, 2 * k_mib).value();
        const std::size_t raw_idx =
            lay.index_plane_extent(plan_novmm.pool.kv.initial_mapped_pages, 0).value();
        SEPPIA_TEST_CHECK(vmm_kv > raw_kv);
        SEPPIA_TEST_EQ(plan_vmm.cards[0].kv_initial_mapped_bytes -
                           plan_novmm.cards[0].kv_initial_mapped_bytes,
                       (vmm_kv - raw_kv) + (vmm_idx - raw_idx));

        const std::size_t page_bytes =
            lay.keys.stride_bytes + lay.values.stride_bytes + lay.auxiliary.stride_bytes;
        const std::size_t stage_pages = 130;
        const std::size_t double_stage = 2u * stage_pages * page_bytes;
        const std::size_t transient_cap =
            ((std::size_t{64} << 20) - 3u * 256u) / page_bytes;
        const std::size_t transient_bytes = transient_cap * page_bytes;
        SEPPIA_TEST_CHECK(plan_vmm.cards[0].kv_initial_mapped_bytes >=
                          vmm_kv + vmm_idx + double_stage + transient_bytes);

        mem::PlanRequest req_small_ctx = req_cons;
        req_small_ctx.ctx = {mem::CtxMode::fixed, 16384};
        const mem::MemoryPlan plan_small_ctx =
            mem::plan(std::span(&dev_vmm, 1), host64, qwen4_fp, req_small_ctx);
        SEPPIA_TEST_CHECK(plan_small_ctx.is_feasible);
        const std::size_t small_transient = std::size_t{1024} * page_bytes;
        SEPPIA_TEST_CHECK(plan_vmm.cards[0].kv_initial_mapped_bytes >
                          plan_small_ctx.cards[0].kv_initial_mapped_bytes +
                              (transient_bytes - small_transient));
    }
}

void test_auto_fit_uncapped_1m_and_vram_bound() {
    SEPPIA_TEST_CHECK(ModelConfig::qwen35_35b_a3b().max_position_embeddings > 0);
    SEPPIA_TEST_CHECK(ModelConfig::qwen4_35b_a3b().max_position_embeddings > 0);
    SEPPIA_TEST_CHECK(ModelConfig::inkling2_mini().max_position_embeddings > 0);

    mem::ModelFootprint fp = make_dense_footprint();
    fp.max_position_embeddings = 1048576;
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        fp.kv_by_format[i] = {16, 128 * k_kib, 4 * k_mib};
    }

    const mem::HostSnapshot host = make_host(128, 110, false);
    const std::array<mem::DeviceSnapshot, 1> dev96{make_dev(0, 96, 92, false, false, true)};
    mem::PlanRequest req{};
    req.ctx = mem::CtxLimit::auto_uncapped();
    req.kv_format = kv::Format::fp8;
    req.kv_grow = true;
    const mem::MemoryPlan plan_1m = mem::plan(dev96, host, fp, req);
    SEPPIA_TEST_CHECK(plan_1m.is_feasible);
    SEPPIA_TEST_EQ(plan_1m.pool.kv.ctx_tokens, 1048576);

    const std::array<mem::DeviceSnapshot, 1> dev_tight{make_dev(0, 12, 9, false, false, true)};
    const mem::MemoryPlan plan_tight = mem::plan(dev_tight, host, fp, req);
    SEPPIA_TEST_CHECK(plan_tight.is_feasible);
    SEPPIA_TEST_CHECK(plan_tight.pool.kv.ctx_tokens >= 16);
    SEPPIA_TEST_CHECK(plan_tight.pool.kv.ctx_tokens < 1048576);

    mem::ModelFootprint fp_no_max = fp;
    fp_no_max.max_position_embeddings = 0;
    const mem::MemoryPlan plan_no_max = mem::plan(dev_tight, host, fp_no_max, req);
    SEPPIA_TEST_CHECK(plan_no_max.is_feasible);
    SEPPIA_TEST_CHECK(plan_no_max.pool.kv.ctx_tokens >= 16);

    mem::PlanRequest req_cap = req;
    req_cap.ctx = mem::CtxLimit{mem::CtxMode::auto_fit, 131072};
    const mem::MemoryPlan plan_cap = mem::plan(dev96, host, fp, req_cap);
    SEPPIA_TEST_CHECK(plan_cap.is_feasible);
    SEPPIA_TEST_EQ(plan_cap.pool.kv.ctx_tokens, 131072);

    mem::ModelFootprint fp_small_max = fp;
    fp_small_max.max_position_embeddings = 32768;
    const mem::MemoryPlan plan_small_max = mem::plan(dev96, host, fp_small_max, req_cap);
    SEPPIA_TEST_CHECK(plan_small_max.is_feasible);
    SEPPIA_TEST_EQ(plan_small_max.pool.kv.ctx_tokens, 32768);

    mem::PlanRequest req_bad_fixed = req;
    req_bad_fixed.ctx = mem::CtxLimit{mem::CtxMode::fixed, 0};
    SEPPIA_TEST_CHECK(!mem::plan(dev96, host, fp, req_bad_fixed).is_feasible);
    req_bad_fixed.ctx = mem::CtxLimit{mem::CtxMode::fixed, 15};
    SEPPIA_TEST_CHECK(!mem::plan(dev96, host, fp, req_bad_fixed).is_feasible);
    req_bad_fixed.ctx = mem::CtxLimit{mem::CtxMode::auto_fit, 0};
    SEPPIA_TEST_CHECK(!mem::plan(dev96, host, fp, req_bad_fixed).is_feasible);
}

void test_prepare_only_auto_expand_caps_verify_rows_for_moe_residency() {
    mem::MemoryPlan dummy_plan{};
    dummy_plan.pool.kv.ctx_tokens = 65536;
    dummy_plan.pool.kv.reserved_pages = 4096;
    dummy_plan.pool.kv.initial_mapped_pages = 1024;
    const auto accept_all = [](const mem::PoolConfig&) { return true; };

    mem::PoolLimits auto_lim{};
    auto_lim.max_slots = 32;
    auto_lim.recommended_max_slots = 32;
    auto_lim.target_active_slots = 2;
    auto_lim.checkpoint_slots = 4;
    auto_lim.target_checkpoint_slots = 1;
    auto_lim.max_spec_verify_rows = 128;
    auto_lim.max_neural_slots = 32;
    auto_lim.auto_expand_slots = true;
    auto_lim.use_multi_slot_spec = true;
    auto_lim.max_decode_m = 64;

    const mem::PoolConfig prep_auto =
        mem::pick_pool(auto_lim, dummy_plan, 1024, accept_all, true);
    SEPPIA_TEST_EQ(prep_auto.max_slots, 2);
    SEPPIA_TEST_EQ(prep_auto.max_spec_verify_rows, 48);

    const mem::PoolConfig full_auto =
        mem::pick_pool(auto_lim, dummy_plan, 1024, accept_all, false);
    SEPPIA_TEST_EQ(full_auto.max_slots, 32);
    SEPPIA_TEST_EQ(full_auto.max_spec_verify_rows, 128);

    mem::PoolLimits fixed_lim = auto_lim;
    fixed_lim.auto_expand_slots = false;
    const mem::PoolConfig prep_fixed =
        mem::pick_pool(fixed_lim, dummy_plan, 1024, accept_all, true);
    SEPPIA_TEST_EQ(prep_fixed.max_slots, 2);
    SEPPIA_TEST_EQ(prep_fixed.max_spec_verify_rows, 128);

    mem::ModelFootprint fp =
        make_moe_footprint(40, 256, 8, 2 * k_mib, 2 * k_gib, 512 * k_mib);
    fp.bytes_per_verify_row = 2 * k_mib;
    fp.bytes_per_slot_state = 24 * k_mib;
    fp.bytes_per_checkpoint = 16 * k_mib;
    fp.has_slot_checkpoints = true;
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::int8)] = {16, 128 * k_kib, 0};
    fp.default_kv_format = kv::Format::int8;

    const std::array<mem::DeviceSnapshot, 1> dev24{make_dev(0, 24, 23, false, false, true)};
    const mem::HostSnapshot host = make_host(64, 48, false);

    mem::PlanRequest req{};
    req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 65536};
    req.kv_format = kv::Format::int8;
    req.is_kv_format_explicit = true;
    req.kv_grow = true;
    req.use_cuda_graphs = true;
    req.has_drafter = true;
    req.is_embed_host = false;
    req.vram_budget_bytes = 12 * k_gib;
    req.pool_limits = auto_lim;

    const mem::MemoryPlan auto_plan = mem::plan(dev24, host, fp, req);
    SEPPIA_TEST_CHECK(auto_plan.is_feasible);
    assert_plan_conservation(auto_plan, dev24, fp);
    SEPPIA_TEST_EQ(auto_plan.pool.max_spec_verify_rows, 48);

    mem::PlanRequest fixed_req = req;
    fixed_req.pool_limits = fixed_lim;
    const mem::MemoryPlan fixed_plan = mem::plan(dev24, host, fp, fixed_req);
    SEPPIA_TEST_CHECK(fixed_plan.is_feasible);
    assert_plan_conservation(fixed_plan, dev24, fp);
    SEPPIA_TEST_EQ(fixed_plan.pool.max_spec_verify_rows, 128);
    SEPPIA_TEST_CHECK(auto_plan.selected.capacity.resident_experts >
                      fixed_plan.selected.capacity.resident_experts);
}

void test_issue589_vision_dynamic_preserves_checkpoint_slot() {
    const mem::HostSnapshot host = make_host(64, 48, true);
    auto make_wddm_4090 = [](std::size_t free_bytes) {
        mem::DeviceSnapshot dev = make_dev(0, 24, 23, true, false, true);
        dev.total_vram_bytes = 24564 * k_mib;
        dev.facts.vram_bytes = dev.total_vram_bytes;
        dev.cuda_free_bytes = free_bytes;
        dev.nvml_free_bytes = free_bytes;
        dev.has_nvml_free = true;
        return dev;
    };

    auto make_muse_glimmer_fp = []() {
        mem::ModelFootprint fp{};
        fp.num_layers = 52;
        fp.static_dense_bytes = 15004 * k_mib;
        fp.embed_bytes = 721 * k_mib;
        fp.lm_head_bytes = 801 * k_mib;
        fp.pruned_unembed_bytes = 661 * k_mib;
        fp.vision_bytes = 1577 * k_mib;
        fp.vision_dynamic_peak_bytes = 132 * k_mib;
        fp.prefill = mem::WorkingSet{416 * k_mib, 416 * k_mib};
        fp.decode_scratch_bytes = 104 * k_mib;
        fp.aliases_prefill_decode_scratch = true;
        fp.has_slot_checkpoints = true;
        fp.bytes_per_slot_state = 82 * k_mib;
        fp.bytes_per_checkpoint = 82 * k_mib;
        fp.bytes_per_verify_row = 0;
        fp.supports_embed_host = true;
        fp.supports_tier_parking = true;
        fp.kv_backing = mem::KvBacking::vmm;
        fp.default_kv_format = kv::Format::fp8;
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::seal4)] =
            mem::KvFormatFootprint::layered(16, 13, 2304, 2304, 0);
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::seal2)] =
            mem::KvFormatFootprint::layered(16, 13, 1280, 1280, 0);
        spec::Placement dflash{};
        dflash.format = weights::QuantFormat::q4_k;
        dflash.device_bytes = 1800 * k_mib;
        dflash.load_peak_bytes = 1864 * k_mib;
        dflash.neural_slot_bytes = 10 * k_mib;
        dflash.max_neural_slots = 8;
        fp.drafter.storage = mem::WorkingSet{dflash.device_bytes, dflash.device_bytes};
        fp.drafter.neural_slot_bytes = dflash.neural_slot_bytes;
        fp.drafter.max_neural_slots = dflash.max_neural_slots;
        fp.drafter.choices = {dflash};
        return fp;
    };

    const mem::ModelFootprint mg_fp = make_muse_glimmer_fp();
    const mem::PoolLimits mg_limits{
        .max_slots = 32,
        .recommended_max_slots = 32,
        .target_active_slots = 2,
        .checkpoint_slots = 16,
        .target_checkpoint_slots = 1,
        .max_spec_verify_rows = 128,
        .max_neural_slots = 8,
        .max_suffix_slots = 0,
        .hybrid_max_decode_rows = 0,
        .auto_expand_slots = true,
        .use_multi_slot_spec = true,
        .use_drafter_placement_neural_cap = true,
    };

    for (const auto& [kv_fmt, ctx_tokens] : std::array<std::pair<kv::Format, int>, 2>{
             {{kv::Format::seal4, 524288}, {kv::Format::seal2, 1048576}}}) {
        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, ctx_tokens};
        req.kv_format = kv_fmt;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.is_embed_host = true;
        req.vision_preference = gpu::VisionPreference::dynamic;
        req.has_drafter = true;
        req.max_decode_m = 8;
        req.use_cuda_graphs = true;
        req.charge_park_bounce = true;
        req.charge_blas_workspace = true;
        req.kv_host_mode = tier::HostMode::auto_size;
        req.pool_limits = mg_limits;

        std::size_t min_feasible_free = 0;
        for (std::size_t probe_mib = 21500; probe_mib <= 23200; probe_mib += 16) {
            const std::array devs{make_wddm_4090(probe_mib * k_mib)};
            const mem::MemoryPlan probe = mem::plan(devs, host, mg_fp, req);
            if (probe.is_feasible) {
                min_feasible_free = probe_mib * k_mib;
                break;
            }
        }
        SEPPIA_TEST_CHECK(min_feasible_free > 0);

        {
            const std::array tight_devs{make_wddm_4090(min_feasible_free + 16 * k_mib)};
            const mem::MemoryPlan tight = mem::plan(tight_devs, host, mg_fp, req);
            SEPPIA_TEST_CHECK(tight.is_feasible);
            assert_plan_conservation(tight, tight_devs, mg_fp);
            SEPPIA_TEST_EQ(tight.pool.max_slots, 1);
            SEPPIA_TEST_EQ(tight.pool.checkpoint_slots, 0);
        }

        bool saw_ckpt = false;
        for (std::size_t extra_mib = 144; extra_mib <= 416; extra_mib += 16) {
            const std::array devs{make_wddm_4090(min_feasible_free + extra_mib * k_mib)};
            const mem::MemoryPlan plan = mem::plan(devs, host, mg_fp, req);
            SEPPIA_TEST_CHECK(plan.is_feasible);
            assert_plan_conservation(plan, devs, mg_fp);
            SEPPIA_TEST_EQ(plan.vision_mode, gpu::VisionMode::dynamic);
            SEPPIA_TEST_CHECK(plan.pool.max_spec_verify_rows >= 2);
            if (saw_ckpt) SEPPIA_TEST_CHECK(plan.pool.checkpoint_slots >= 1);
            if (plan.pool.checkpoint_slots >= 1) saw_ckpt = true;
            if (plan.pool.max_slots >= 2) SEPPIA_TEST_CHECK(plan.pool.checkpoint_slots >= 1);
        }
        SEPPIA_TEST_CHECK(saw_ckpt);

        {
            mem::PlanRequest explicit_ckpt_req = req;
            explicit_ckpt_req.pool_limits->checkpoint_slots_explicit = true;
            const std::array devs{make_wddm_4090(min_feasible_free + 144 * k_mib)};
            const mem::MemoryPlan plan = mem::plan(devs, host, mg_fp, explicit_ckpt_req);
            SEPPIA_TEST_CHECK(plan.is_feasible);
            assert_plan_conservation(plan, devs, mg_fp);
            SEPPIA_TEST_CHECK(plan.pool.checkpoint_slots >= 1);
        }

        const std::size_t slot2_graph_delta =
            mem::prepare_graph_bytes(mg_fp.num_layers, true, true, mem::PoolConfig{.max_slots = 2},
                                     mg_fp.warm_graphs) -
            mem::prepare_graph_bytes(mg_fp.num_layers, true, true, mem::PoolConfig{.max_slots = 1},
                                     mg_fp.warm_graphs);
        const std::size_t trap_free =
            min_feasible_free +
            std::max<std::size_t>(180 * k_mib, mg_fp.bytes_per_slot_state + slot2_graph_delta +
                                                   32 * k_mib);
        const std::array trap_devs{make_wddm_4090(trap_free)};
        mem::PlanRequest explicit_batch_req = req;
        explicit_batch_req.is_max_batch_explicit = true;
        explicit_batch_req.max_batch_slots = 2;
        explicit_batch_req.pool_limits->auto_expand_slots = false;
        explicit_batch_req.pool_limits->target_active_slots = 2;
        const mem::MemoryPlan explicit_plan =
            mem::plan(trap_devs, host, mg_fp, explicit_batch_req);
        SEPPIA_TEST_CHECK(explicit_plan.is_feasible);
        assert_plan_conservation(explicit_plan, trap_devs, mg_fp);
        SEPPIA_TEST_EQ(explicit_plan.pool.max_slots, 2);

        mem::PlanRequest no_ckpt_req = req;
        no_ckpt_req.pool_limits->target_checkpoint_slots = 0;
        const mem::MemoryPlan no_ckpt_plan = mem::plan(trap_devs, host, mg_fp, no_ckpt_req);
        SEPPIA_TEST_CHECK(no_ckpt_plan.is_feasible);
        assert_plan_conservation(no_ckpt_plan, trap_devs, mg_fp);
        SEPPIA_TEST_EQ(no_ckpt_plan.pool.checkpoint_slots, 0);
        SEPPIA_TEST_CHECK(no_ckpt_plan.pool.max_spec_verify_rows >= 2);

        mem::PlanRequest no_ckpt_no_spec_req = no_ckpt_req;
        no_ckpt_no_spec_req.pool_limits->max_spec_verify_rows = 0;
        const mem::MemoryPlan no_ckpt_no_spec_plan =
            mem::plan(trap_devs, host, mg_fp, no_ckpt_no_spec_req);
        SEPPIA_TEST_CHECK(no_ckpt_no_spec_plan.is_feasible);
        assert_plan_conservation(no_ckpt_no_spec_plan, trap_devs, mg_fp);
        SEPPIA_TEST_EQ(no_ckpt_no_spec_plan.pool.checkpoint_slots, 0);
        SEPPIA_TEST_EQ(no_ckpt_no_spec_plan.pool.max_slots, 2);
    }

    struct VisionFamilyProfile {
        int num_layers;
        std::size_t slot_state_mib;
        std::size_t checkpoint_mib;
        std::size_t vision_dynamic_mib;
    };
    const std::array<VisionFamilyProfile, 5> other_vision_families{{
        {40, 114, 66, 294},
        {48, 114, 66, 294},
        {44, 64, 64, 160},
        {48, 48, 40, 128},
        {61, 36, 36, 128},
    }};
    for (const VisionFamilyProfile& prof : other_vision_families) {
        mem::ModelFootprint fp{};
        fp.num_layers = prof.num_layers;
        fp.static_dense_bytes = 14 * k_gib;
        fp.lm_head_bytes = 512 * k_mib;
        fp.vision_bytes = 1024 * k_mib;
        fp.vision_dynamic_peak_bytes = prof.vision_dynamic_mib * k_mib;
        fp.prefill = mem::WorkingSet{256 * k_mib, 256 * k_mib};
        fp.decode_scratch_bytes = 128 * k_mib;
        fp.has_slot_checkpoints = true;
        fp.bytes_per_slot_state = prof.slot_state_mib * k_mib;
        fp.bytes_per_checkpoint = prof.checkpoint_mib * k_mib;
        fp.default_kv_format = kv::Format::fp8;
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 128 * k_kib, 0};

        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 131072};
        req.kv_format = kv::Format::fp8;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.vision_preference = gpu::VisionPreference::dynamic;
        req.use_cuda_graphs = true;
        req.kv_host_mode = tier::HostMode::disabled;
        req.vram_reserve_bytes = 0;
        req.pool_limits = mem::PoolLimits{
            .max_slots = 16,
            .recommended_max_slots = 16,
            .target_active_slots = 2,
            .checkpoint_slots = 16,
            .target_checkpoint_slots = 1,
            .auto_expand_slots = true,
        };

        const std::array full_devs{make_dev(0, 24, 23, false, false, true)};
        const mem::MemoryPlan base_plan = mem::plan(full_devs, host, fp, req);
        SEPPIA_TEST_CHECK(base_plan.is_feasible);
        const std::size_t slot2_graph_bytes =
            static_cast<std::size_t>(prof.num_layers) * (std::size_t{1280} << 10);
        const std::size_t min_base =
            fp.static_dense_bytes + fp.lm_head_bytes +
            base_plan.cards[0].kv_reserved_bytes +
            fp.prefill.preferred_bytes + fp.decode_scratch_bytes +
            static_cast<std::size_t>(prof.num_layers) * (std::size_t{3} << 20) +
            fp.bytes_per_slot_state + fp.vision_dynamic_peak_bytes;
        const std::size_t trap_budget =
            min_base + fp.bytes_per_slot_state + slot2_graph_bytes + fp.bytes_per_checkpoint / 2;
        req.vram_budget_bytes = trap_budget;
        const mem::MemoryPlan trap_plan = mem::plan(full_devs, host, fp, req);
        SEPPIA_TEST_CHECK(trap_plan.is_feasible);
        assert_plan_conservation(trap_plan, full_devs, fp);
        SEPPIA_TEST_EQ(trap_plan.vision_mode, gpu::VisionMode::dynamic);
        SEPPIA_TEST_CHECK(trap_plan.pool.checkpoint_slots >= 1);
    }
}

void test_m2_per_format_kv_footprint_and_pruned_graphs() {
    const std::array<mem::DeviceSnapshot, 1> dev24{make_dev(0, 24, 22, false, false, true)};
    const mem::HostSnapshot host = make_host(64, 48, false);
    mem::ModelFootprint fp{};
    fp.static_dense_bytes = 6 * k_gib;
    fp.prefill = {256 * k_mib, 512 * k_mib};
    fp.decode_scratch_bytes = 128 * k_mib;
    fp.default_kv_format = kv::Format::fp8;
    fp.max_position_embeddings = 65536;
    fp.num_layers = 32;
    fp.max_prefill_chunk_tokens = 2048;

    auto& fp8_kv = fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)];
    fp8_kv = mem::KvFormatFootprint::layered(16, 32, 65536, 65536);
    fp8_kv.has_slot_checkpoints = false;
    fp8_kv.bytes_per_slot_state = 2 * k_mib;
    fp8_kv.bytes_per_checkpoint = 0;
    fp8_kv.bytes_per_verify_row = 1 * k_mib;
    fp8_kv.vmm_grow_chunk_bytes = 2 * k_mib;

    auto& seal4_kv = fp.kv_by_format[static_cast<std::size_t>(kv::Format::seal4)];
    seal4_kv = mem::KvFormatFootprint::layered(16, 32, 32768, 32768);
    seal4_kv.has_slot_checkpoints = true;
    seal4_kv.bytes_per_slot_state = 16 * k_mib;
    seal4_kv.bytes_per_checkpoint = 12 * k_mib;
    seal4_kv.bytes_per_verify_row = 2 * k_mib;
    seal4_kv.vmm_grow_chunk_bytes = 2 * k_mib;

    SEPPIA_TEST_CHECK(!fp.format_has_slot_checkpoints(kv::Format::fp8));
    SEPPIA_TEST_CHECK(fp.format_has_slot_checkpoints(kv::Format::seal4));
    SEPPIA_TEST_EQ(fp.format_bytes_per_checkpoint(kv::Format::fp8), std::size_t{0});
    SEPPIA_TEST_EQ(fp.format_bytes_per_checkpoint(kv::Format::seal4), 12 * k_mib);

    mem::PlanRequest req{};
    req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 8192};
    req.kv_format = kv::Format::seal4;
    req.is_kv_format_explicit = true;
    req.use_cuda_graphs = true;
    req.pool_limits = mem::make_pool_limits(mem::PoolLimitsInput{
        .max_slots = 8,
        .recommended_max_slots = 4,
        .checkpoint_slots = 4,
        .requested_max_batch_slots = 2,
    });
    const mem::MemoryPlan seal_plan = mem::plan(dev24, host, fp, req);
    SEPPIA_TEST_CHECK(seal_plan.is_feasible);
    SEPPIA_TEST_CHECK(seal_plan.pool.checkpoint_slots >= 1);

    req.kv_format = kv::Format::fp8;
    const mem::MemoryPlan fp8_plan = mem::plan(dev24, host, fp, req);
    SEPPIA_TEST_CHECK(fp8_plan.is_feasible);
    SEPPIA_TEST_EQ(fp8_plan.pool.checkpoint_slots, 0);
}

void test_issue557_24g_qwen4_minimal_elastic_and_ple_ram() {
    mem::ModelFootprint fp =
        make_moe_footprint(40, 256, 8, 1760 * k_kib, 2600 * k_mib, 500 * k_mib);
    fp.aux_mmap_bytes = static_cast<std::size_t>(10.73 * static_cast<double>(k_gib));
    fp.supports_ple_ram = true;
    fp.supports_nvme_experts = false;
    fp.supports_tier_parking = true;
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 164 * k_kib, 0};

    const std::array<mem::DeviceSnapshot, 1> dev24{make_dev(0, 24, 23, false, false, true)};
    mem::HostSnapshot host_tight_pin = make_host(64, 48, false);
    host_tight_pin.pin_limit_bytes = 22 * k_gib;
    host_tight_pin.pin_headroom_bytes = 22 * k_gib;
    host_tight_pin.has_pin_limit_override = true;
    mem::PlanRequest req{};
    req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 262144};
    req.kv_format = kv::Format::fp8;
    req.is_kv_format_explicit = true;
    req.kv_grow = true;
    req.is_embed_host = true;
    req.ple_io = PleIoPreference::auto_pick;
    req.max_decode_m = 8;

    const mem::MemoryPlan plan = mem::plan(dev24, host_tight_pin, fp, req);
    assert_plan_conservation(plan, dev24, fp);
    SEPPIA_TEST_CHECK(plan.is_feasible);
    SEPPIA_TEST_EQ(plan.resolved_ple_io, PleIoPreference::ram);
    int elastic_layers = 0;
    int direct_resident_layers = 0;
    for (const auto& lp : plan.expert_layers) {
        if (lp.is_elastic) ++elastic_layers;
        else if (lp.primary_vram_slots == 256) ++direct_resident_layers;
        SEPPIA_TEST_EQ(lp.primary_vram_slots, 256);
    }
    SEPPIA_TEST_CHECK(elastic_layers > 0 && elastic_layers < 40);
    SEPPIA_TEST_CHECK(direct_resident_layers > 0);
    SEPPIA_TEST_CHECK(plan.ple_host_ram_bytes + plan.expert_ram_bytes <=
                      host_tight_pin.pin_limit_bytes);

    const mem::HostSnapshot host64 = make_host(64, 48, false);
    const std::array<mem::DeviceSnapshot, 1> dev20{make_dev(0, 20, 19, false, false, true)};
    mem::PlanRequest req20 = req;
    req20.kv_format = kv::Format::int8;
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::int8)] = {16, 164 * k_kib, 0};
    req20.vram_reserve_bytes = 600 * k_mib;
    const mem::MemoryPlan plan20 = mem::plan(dev20, host64, fp, req20);
    assert_plan_conservation(plan20, dev20, fp);
    SEPPIA_TEST_CHECK(plan20.is_feasible);
    SEPPIA_TEST_CHECK(plan20.selected.capacity.min_cached_slots >= 180);
}

void test_auto_expand_pairs_neural_slots_with_max_slots() {
    mem::MemoryPlan dummy_plan{};
    dummy_plan.pool.kv.ctx_tokens = 32768;
    dummy_plan.pool.kv.reserved_pages = 2048;
    dummy_plan.pool.kv.initial_mapped_pages = 64;

    const auto make_limits = [](int max_neural) {
        return mem::PoolLimits{
            .max_slots = 32,
            .recommended_max_slots = 32,
            .target_active_slots = 2,
            .checkpoint_slots = 4,
            .target_checkpoint_slots = 1,
            .max_spec_verify_rows = 128,
            .max_neural_slots = max_neural,
            .max_suffix_slots = 32,
            .auto_expand_slots = true,
            .use_multi_slot_spec = true,
        };
    };

    const auto budget_accepts = [](std::size_t budget_mib) {
        return [budget_mib](const mem::PoolConfig& pool) {
            const std::size_t slot_mib = static_cast<std::size_t>(pool.max_slots) * 50;
            const std::size_t neural_mib =
                static_cast<std::size_t>(std::max(0, pool.neural_slots - 1)) * 50;
            const std::size_t ckpt_mib = static_cast<std::size_t>(pool.checkpoint_slots) * 50;
            return slot_mib + neural_mib + ckpt_mib <= budget_mib;
        };
    };

    const auto acc_1050 = budget_accepts(1050);
    const mem::PoolConfig paired =
        mem::pick_pool(make_limits(64), dummy_plan, 2048, acc_1050, false);
    SEPPIA_TEST_EQ(paired.neural_slots, 10);
    SEPPIA_TEST_EQ(paired.max_slots, 11);
    SEPPIA_TEST_EQ(paired.suffix_slots, 11);
    SEPPIA_TEST_EQ(paired.checkpoint_slots, 1);

    const auto acc_4096 = budget_accepts(4096);
    const mem::PoolConfig capped_neural =
        mem::pick_pool(make_limits(6), dummy_plan, 2048, acc_4096, false);
    SEPPIA_TEST_EQ(capped_neural.neural_slots, 6);
    SEPPIA_TEST_EQ(capped_neural.max_slots, 32);
    SEPPIA_TEST_EQ(capped_neural.suffix_slots, 32);

    const auto acc_250 = budget_accepts(250);
    const mem::PoolConfig tight_unpaired =
        mem::pick_pool(make_limits(64), dummy_plan, 2048, acc_250, false);
    SEPPIA_TEST_EQ(tight_unpaired.neural_slots, 2);
    SEPPIA_TEST_EQ(tight_unpaired.max_slots, 3);
}

void test_vram_budget_ladder_monotonic_moe_and_batch_slots() {
    mem::ModelFootprint fp =
        make_moe_footprint(40, 256, 8, 1664 * k_kib, 2800 * k_mib, 500 * k_mib);
    fp.supports_nvme_experts = false;
    fp.decode_scratch_bytes = 235 * k_mib;
    fp.has_slot_checkpoints = true;
    fp.bytes_per_slot_state = 24 * k_mib;
    fp.bytes_per_checkpoint = 24 * k_mib;
    fp.bytes_per_verify_row = 2 * k_mib;
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 164 * k_kib, 0};
    fp.default_kv_format = kv::Format::fp8;

    const std::array<mem::DeviceSnapshot, 1> dev24{make_dev(0, 24, 23, false, false, true)};
    const mem::HostSnapshot host = make_host(64, 48, false);

    mem::PoolLimits lim{};
    lim.max_slots = 32;
    lim.recommended_max_slots = 32;
    lim.target_active_slots = 2;
    lim.checkpoint_slots = 4;
    lim.target_checkpoint_slots = 1;
    lim.max_spec_verify_rows = 128;
    lim.max_neural_slots = 32;
    lim.max_suffix_slots = 32;
    lim.auto_expand_slots = true;
    lim.use_multi_slot_spec = true;

    int prev_min_slots = 0;
    std::size_t prev_resident_experts = 0;
    int prev_batch_slots = 0;
    bool saw_spilled = false;
    bool saw_full_resident_expanded = false;

    for (const std::size_t budget_mib :
         {16u * 1024u, 18u * 1024u, 20u * 1024u, 21u * 1024u,
          21u * 1024u + 512u, 22u * 1024u, 22u * 1024u + 512u, 23u * 1024u}) {
        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 65536};
        req.kv_format = kv::Format::fp8;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.use_cuda_graphs = true;
        req.has_drafter = true;
        req.is_embed_host = true;
        req.vram_budget_bytes = budget_mib * k_mib;
        req.pool_limits = lim;

        const mem::MemoryPlan plan = mem::plan(dev24, host, fp, req);
        SEPPIA_TEST_CHECK(plan.is_feasible);
        assert_plan_conservation(plan, dev24, fp);
        int min_slots = 256;
        for (const auto& lp : plan.expert_layers) {
            min_slots = std::min(min_slots, lp.primary_vram_slots);
        }
        SEPPIA_TEST_CHECK(min_slots >= prev_min_slots);
        SEPPIA_TEST_CHECK(plan.selected.capacity.resident_experts >= prev_resident_experts);
        SEPPIA_TEST_CHECK(plan.pool.max_slots >= prev_batch_slots);
        if (!plan.selected.capacity.is_fully_resident) {
            saw_spilled = true;
            SEPPIA_TEST_CHECK(plan.pool.max_slots <= lim.target_active_slots);
        } else if (plan.pool.max_slots > lim.target_active_slots) {
            saw_full_resident_expanded = true;
        }
        prev_min_slots = min_slots;
        prev_resident_experts = plan.selected.capacity.resident_experts;
        prev_batch_slots = plan.pool.max_slots;
    }
    SEPPIA_TEST_CHECK(saw_spilled);
    SEPPIA_TEST_CHECK(saw_full_resident_expanded);
}

void test_warm_graph_measure_equals_execute_ssot() {
    auto manual_execute_count = [](const mem::WarmGraphProfile& raw_profile,
                                   const mem::PoolConfig& pool, bool has_drafter) -> std::size_t {
        const mem::WarmGraphProfile prof =
            raw_profile.empty() ? mem::default_warm_graph_profile(has_drafter) : raw_profile;
        const int max_slots = std::max(1, pool.max_slots);
        std::vector<int> slot_buckets;
        for (int b : mem::k_slot_buckets) {
            const int s = std::min(b, max_slots);
            if (slot_buckets.empty() || slot_buckets.back() != s) slot_buckets.push_back(s);
            if (s == max_slots) break;
        }
        const int raw_vcap = mem::floor_verify_bucket_rows(pool.max_spec_verify_rows);
        const int vcap =
            prof.max_verify_rows_cap >= 0 ? std::min(raw_vcap, prof.max_verify_rows_cap) : raw_vcap;
        std::vector<int> verify_buckets;
        if (vcap > 1) {
            for (int r : mem::k_verify_bucket_rows) {
                if (r > 1 && r <= vcap) verify_buckets.push_back(r);
            }
        }
        const mem::WarmGraphPlan plan{
            .flags = prof.flags | mem::k_warm_graphs_enabled | mem::k_warm_pool_ready,
            .max_slots = max_slots,
            .max_verify_rows = vcap,
            .max_decode_m = prof.max_decode_m,
        };
        std::vector<std::uint64_t> keys;
        const auto record = [&](const mem::WarmBatch& b) {
            keys.push_back(mem::warm_batch_graph_key(b, prof));
        };
        mem::for_each_warm_graph(plan, slot_buckets, verify_buckets, record);
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        std::size_t n = keys.size();
        if (prof.doubles_sparse_batches) n *= 2u;
        n += static_cast<std::size_t>(std::max(0, prof.extra_solo_graphs));
        if (vcap > 1) n += static_cast<std::size_t>(std::max(0, prof.extra_verify_solo_graphs));
        return n;
    };

    const std::array<mem::WarmGraphProfile, 5> profiles{{
        mem::WarmGraphProfile{},
        models::qwen4::warm_graph_profile({.has_drafter = true,
                                           .record_taps = true,
                                           .use_trees = true,
                                           .has_sparse_attn = true}),
        mem::WarmGraphProfile{
            .flags = mem::k_warm_fast_head | mem::k_warm_second_slot | mem::k_warm_topk_verify |
                     mem::k_warm_seal_after,
            .max_decode_m = 8,
            .graph_layers = 48,
            .extra_solo_graphs = 2,
        },
        mem::WarmGraphProfile{
            .flags = mem::k_warm_fast_head | mem::k_warm_topk_verify | mem::k_warm_seal_after,
            .max_decode_m = 8,
            .extra_solo_graphs = 16,
            .doubles_sparse_batches = true,
        },
        mem::WarmGraphProfile{
            .flags = mem::k_warm_second_slot | mem::k_warm_seal_after,
            .max_decode_m = 0,
            .max_verify_rows_cap = 0,
            .extra_solo_graphs = 19,
        },
    }};

    for (const mem::WarmGraphProfile& prof : profiles) {
        for (const bool has_drafter : {false, true}) {
            for (const int slots : {1, 2, 4, 8, 14}) {
                for (const int vrows : {0, 32, 48, 128}) {
                    mem::PoolConfig pool{};
                    pool.max_slots = slots;
                    pool.max_spec_verify_rows = vrows;
                    const std::size_t measured = mem::count_warm_graphs(prof, pool, has_drafter);
                    const std::size_t executed = manual_execute_count(prof, pool, has_drafter);
                    SEPPIA_TEST_EQ(measured, executed);
                    SEPPIA_TEST_CHECK(measured > 0);
                }
            }
        }
    }

    mem::PoolConfig p1{.max_slots = 1, .max_spec_verify_rows = 48};
    mem::PoolConfig p2{.max_slots = 2, .max_spec_verify_rows = 48};
    mem::PoolConfig p14{.max_slots = 14, .max_spec_verify_rows = 48};
    const mem::WarmGraphProfile q4_prof = models::qwen4::warm_graph_profile({
        .has_drafter = true,
        .record_taps = true,
        .use_trees = true,
        .has_sparse_attn = true,
    });
    const std::size_t b1 = mem::prepare_graph_bytes(40, true, true, p1, q4_prof);
    const std::size_t b2 = mem::prepare_graph_bytes(40, true, true, p2, q4_prof);
    const std::size_t b14 = mem::prepare_graph_bytes(40, true, true, p14, q4_prof);
    SEPPIA_TEST_CHECK(b1 < b2);
    SEPPIA_TEST_CHECK(b2 < b14);

    const mem::WarmGraphProfile looped_24{.flags = mem::default_warm_graph_profile(false).flags,
                                          .max_decode_m = 8,
                                          .graph_layers = 24};
    const mem::WarmGraphProfile looped_48{.flags = mem::default_warm_graph_profile(false).flags,
                                          .max_decode_m = 8,
                                          .graph_layers = 48};
    mem::PoolConfig p14_v0{.max_slots = 14, .max_spec_verify_rows = 0};
    const std::size_t g24 = mem::prepare_graph_bytes(24, true, false, p14_v0, looped_24);
    const std::size_t g48 = mem::prepare_graph_bytes(24, true, false, p14_v0, looped_48);
    SEPPIA_TEST_EQ(g48 - mem::k_prepare_graph_context_baseline_bytes,
                   2u * (g24 - mem::k_prepare_graph_context_baseline_bytes));

    const auto count_verify = [](int slots, int rows, mem::WarmFlags flags) {
        std::vector<mem::WarmBatch> out;
        const auto emit = [&](const mem::WarmBatch& b) { out.push_back(b); };
        mem::for_each_verify_graph({.slots = slots, .rows = rows, .flags = flags}, emit);
        return out;
    };
    const mem::WarmFlags full_verify = mem::k_warm_fast_head | mem::k_warm_record_taps;
    const auto v1_taps = count_verify(1, 8, full_verify);
    const auto v2_taps = count_verify(2, 8, full_verify);
    SEPPIA_TEST_EQ(v1_taps.size(), std::size_t{6});
    SEPPIA_TEST_EQ(v2_taps.size(), std::size_t{6});
    bool saw_v1_dense_taps = false;
    bool saw_v1_dense_notaps = false;
    bool saw_v1_notaps_greedy = false;
    bool saw_v1_notaps_topk = false;
    for (const mem::WarmBatch& b : v1_taps) {
        if (b.record_taps && b.head == mem::WarmHead::dense) saw_v1_dense_taps = true;
        if (!b.record_taps && b.head == mem::WarmHead::dense) saw_v1_dense_notaps = true;
        if (!b.record_taps && b.head == mem::WarmHead::greedy) saw_v1_notaps_greedy = true;
        if (!b.record_taps && b.head == mem::WarmHead::topk) saw_v1_notaps_topk = true;
    }
    SEPPIA_TEST_CHECK(saw_v1_dense_taps);
    SEPPIA_TEST_CHECK(saw_v1_dense_notaps);
    SEPPIA_TEST_CHECK(saw_v1_notaps_greedy);
    SEPPIA_TEST_CHECK(saw_v1_notaps_topk);

    const mem::WarmFlags fast_only = mem::k_warm_fast_head;
    SEPPIA_TEST_EQ(count_verify(1, 8, fast_only).size(), std::size_t{3});
    SEPPIA_TEST_EQ(count_verify(2, 8, fast_only).size(), std::size_t{3});
    SEPPIA_TEST_EQ(count_verify(1, 8, mem::k_warm_record_taps).size(), std::size_t{2});
    SEPPIA_TEST_EQ(count_verify(2, 8, mem::k_warm_record_taps).size(), std::size_t{2});

    const auto count_suffix_burst = [](bool with_taps, bool with_suffix_burst) {
        std::vector<mem::WarmBatch> out;
        const std::array<int, 1> sb{1};
        const std::array<int, 1> vb{16};
        const mem::WarmGraphPlan plan{
            .flags = mem::k_warm_graphs_enabled | mem::k_warm_pool_ready |
                     mem::k_warm_topk_verify | mem::k_warm_fast_head |
                     (with_taps ? mem::k_warm_record_taps : mem::k_warm_none) |
                     (with_suffix_burst ? mem::k_warm_suffix_burst : mem::k_warm_none),
            .max_slots = 1,
            .max_verify_rows = 16,
            .max_decode_m = 8,
        };
        const auto emit = [&](const mem::WarmBatch& b) {
            if (b.rows > b.slots || b.force_verify) out.push_back(b);
        };
        mem::for_each_warm_graph(plan, sb, vb, emit);
        return out;
    };
    const auto burst_taps = count_suffix_burst(true, true);
    const auto burst_notaps = count_suffix_burst(false, true);
    SEPPIA_TEST_EQ(burst_taps.size(), std::size_t{2});
    SEPPIA_TEST_EQ(burst_notaps.size(), std::size_t{1});
    SEPPIA_TEST_EQ(count_suffix_burst(true, false).size(), std::size_t{0});
    SEPPIA_TEST_EQ(count_suffix_burst(false, false).size(), std::size_t{0});
    for (const mem::WarmBatch& b : burst_taps) SEPPIA_TEST_EQ(b.head, mem::WarmHead::greedy);
    for (const mem::WarmBatch& b : burst_notaps) SEPPIA_TEST_EQ(b.head, mem::WarmHead::greedy);

    const auto count_plain_verify_notaps = [](int max_slots) {
        std::size_t verify_notaps = 0;
        std::size_t verify_taps = 0;
        const std::array<int, 2> sb{1, 2};
        const std::array<int, 1> vb{8};
        const mem::WarmGraphPlan plan{
            .flags = mem::k_warm_graphs_enabled | mem::k_warm_pool_ready | mem::k_warm_record_taps,
            .max_slots = max_slots,
            .max_verify_rows = 8,
            .max_decode_m = 8,
        };
        const auto emit = [&](const mem::WarmBatch& b) {
            if (b.rows <= b.slots && !b.force_verify) return;
            if (b.record_taps) ++verify_taps;
            else ++verify_notaps;
        };
        mem::for_each_warm_graph(plan, sb, vb, emit);
        return std::pair{verify_taps, verify_notaps};
    };
    const auto [plain1_taps, plain1_notaps] = count_plain_verify_notaps(1);
    const auto [plain2_taps, plain2_notaps] = count_plain_verify_notaps(2);
    SEPPIA_TEST_EQ(plain1_taps, std::size_t{1});
    SEPPIA_TEST_EQ(plain1_notaps, std::size_t{1});
    SEPPIA_TEST_EQ(plain2_taps, std::size_t{2});
    SEPPIA_TEST_EQ(plain2_notaps, std::size_t{2});

    const mem::WarmGraphProfile nemo_taps{
        .flags = mem::k_warm_fast_head | mem::k_warm_topk_verify | mem::k_warm_record_taps |
                 mem::k_warm_seal_after,
        .max_decode_m = 8,
        .doubles_sparse_batches = true,
    };
    const mem::PoolConfig p1_v16{.max_slots = 1, .max_spec_verify_rows = 16};
    const mem::PoolConfig p1_v16_suffix{
        .max_slots = 1, .max_spec_verify_rows = 16, .suffix_slots = 1};
    const std::size_t nemo_s1_graphs = mem::count_warm_graphs(nemo_taps, p1_v16, true);
    const std::size_t nemo_s1_suffix_graphs =
        mem::count_warm_graphs(nemo_taps, p1_v16_suffix, true);
    const mem::PoolConfig p1_v0{.max_slots = 1, .max_spec_verify_rows = 0};
    const std::size_t nemo_s1_decode_only = mem::count_warm_graphs(nemo_taps, p1_v0, true);
    SEPPIA_TEST_EQ(nemo_s1_graphs - nemo_s1_decode_only, std::size_t{48});
    SEPPIA_TEST_EQ(nemo_s1_suffix_graphs - nemo_s1_decode_only, std::size_t{56});
}

void test_format_plan_json_emits_wddm_parking_and_pin_limit() {
    auto dev_linux = make_dev(0, 24, 22);
    dev_linux.is_wddm = false;
    auto host_linux = make_host(64, 48, false);
    host_linux.is_windows = false;
    host_linux.is_wddm_host = false;
    host_linux.pin_limit_bytes = std::size_t{40} << 30;
    mem::ModelFootprint fp =
        make_moe_footprint(4, 16, 2, 1024 * k_kib, 512 * k_mib, 64 * k_mib);
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 64 * k_kib, 0};
    fp.default_kv_format = kv::Format::fp8;
    mem::PlanRequest req{};
    req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 8192};

    const auto p_linux = mem::plan(std::span{&dev_linux, 1}, host_linux, fp, req);
    SEPPIA_TEST_CHECK(p_linux.is_feasible);
    SEPPIA_TEST_CHECK(!p_linux.is_wddm);
    SEPPIA_TEST_CHECK(p_linux.vmm_ram_parking);
    SEPPIA_TEST_EQ(p_linux.host_pin_limit_bytes, host_linux.pin_limit_bytes);
    const auto j_linux = nlohmann::json::parse(mem::format_plan(p_linux, true));
    const bool linux_wddm = j_linux.at("is_wddm").get<bool>();
    const bool linux_park = j_linux.at("vmm_ram_parking").get<bool>();
    const std::size_t linux_pin = j_linux.at("host_pin_limit_bytes").get<std::size_t>();
    SEPPIA_TEST_EQ(linux_wddm, false);
    SEPPIA_TEST_EQ(linux_park, true);
    SEPPIA_TEST_EQ(linux_pin, host_linux.pin_limit_bytes);

    auto dev_wddm = dev_linux;
    dev_wddm.is_wddm = true;
    auto host_wddm = host_linux;
    host_wddm.is_wddm_host = true;
    host_wddm.pin_limit_bytes = std::size_t{28} << 30;
    const auto p_wddm = mem::plan(std::span{&dev_wddm, 1}, host_wddm, fp, req);
    SEPPIA_TEST_CHECK(p_wddm.is_feasible);
    SEPPIA_TEST_CHECK(p_wddm.is_wddm);
    SEPPIA_TEST_CHECK(!p_wddm.vmm_ram_parking);
    SEPPIA_TEST_EQ(p_wddm.host_pin_limit_bytes, host_wddm.pin_limit_bytes);
    const auto j_wddm = nlohmann::json::parse(mem::format_plan(p_wddm, true));
    const bool wddm_wddm = j_wddm.at("is_wddm").get<bool>();
    const bool wddm_park = j_wddm.at("vmm_ram_parking").get<bool>();
    const std::size_t wddm_pin = j_wddm.at("host_pin_limit_bytes").get<std::size_t>();
    SEPPIA_TEST_EQ(wddm_wddm, true);
    SEPPIA_TEST_EQ(wddm_park, false);
    SEPPIA_TEST_EQ(wddm_pin, host_wddm.pin_limit_bytes);
}

void test_issue638_direct_elastic_gpu_and_zero_park_bounce_when_host_off() {
    mem::ModelFootprint fp =
        make_moe_footprint(40, 256, 8, 1760 * k_kib, 2600 * k_mib, 480 * k_mib);
    fp.embed_bytes = 512 * k_mib;
    fp.supports_embed_host = true;
    fp.vision_bytes = 900 * k_mib;
    fp.vision_dynamic_peak_bytes = 900 * k_mib;
    fp.supports_cpu_miss_compute = true;
    fp.supports_nvme_experts = false;
    fp.supports_tier_parking = true;
    fp.num_layers = 40;
    fp.decode_scratch_bytes = 256 * k_mib;
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 164 * k_kib, 0};
    fp.default_kv_format = kv::Format::fp8;

    mem::DeviceSnapshot dev24 = make_dev(0, 24, 23, false, false, true);
    dev24.vmm_granularity_bytes = 2 * k_mib;
    const std::array<mem::DeviceSnapshot, 1> devs24{dev24};
    mem::HostSnapshot host = make_host(64, 48, false);
    host.supports_avx2 = true;
    host.usable_physical_cores = 16;

    mem::PlanRequest req{};
    req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 262144};
    req.kv_format = kv::Format::fp8;
    req.is_kv_format_explicit = true;
    req.kv_grow = true;
    req.is_embed_host = true;
    req.vision_preference = gpu::VisionPreference::resident;
    req.kv_host_mode = tier::HostMode::disabled;
    req.spill_mode = SpillMode::auto_pick;
    req.charge_park_bounce = true;
    req.charge_blas_workspace = true;
    req.use_cuda_graphs = true;
    req.max_decode_m = 8;

    const mem::MemoryPlan plan = mem::plan(devs24, host, fp, req);
    SEPPIA_TEST_CHECK(plan.is_feasible);
    assert_plan_conservation(plan, devs24, fp);
    SEPPIA_TEST_EQ(plan.resolved_spill_mode, SpillMode::gpu);
    SEPPIA_TEST_CHECK(plan.resident_ratio >= 0.85);
    int elastic_count = 0;
    for (const auto& lp : plan.expert_layers) {
        if (lp.is_elastic) ++elastic_count;
    }
    SEPPIA_TEST_EQ(elastic_count, 40);

    mem::PlanRequest req_no_bounce = req;
    req_no_bounce.charge_park_bounce = false;
    const mem::MemoryPlan plan_no_bounce = mem::plan(devs24, host, fp, req_no_bounce);
    SEPPIA_TEST_CHECK(plan_no_bounce.is_feasible);
    SEPPIA_TEST_EQ(plan.cards.front().scratch_and_graph_bytes,
                   plan_no_bounce.cards.front().scratch_and_graph_bytes);

    mem::PlanRequest req_auto_host = req;
    req_auto_host.kv_host_mode = tier::HostMode::auto_size;
    const mem::MemoryPlan plan_auto_host = mem::plan(devs24, host, fp, req_auto_host);
    SEPPIA_TEST_CHECK(plan_auto_host.is_feasible);
    SEPPIA_TEST_CHECK(plan_auto_host.cards.front().scratch_and_graph_bytes >
                      plan.cards.front().scratch_and_graph_bytes);

    mem::DeviceSnapshot dev16 = make_dev(0, 16, 15, false, false, true);
    dev16.vmm_granularity_bytes = 2 * k_mib;
    const std::array<mem::DeviceSnapshot, 1> devs16{dev16};
    const mem::MemoryPlan plan_low_res = mem::plan(devs16, host, fp, req);
    SEPPIA_TEST_CHECK(plan_low_res.is_feasible);
    SEPPIA_TEST_CHECK(plan_low_res.resident_ratio < 0.85);
    SEPPIA_TEST_EQ(plan_low_res.resolved_spill_mode, SpillMode::hybrid);
}

void test_m3_deepseek_nvme_tier_static_prefix_retry_and_fit() {
    mem::ModelFootprint fp{};
    fp.static_dense_bytes = 2400 * k_mib;
    fp.embed_bytes = 1260 * k_mib;
    fp.lm_head_bytes = 1260 * k_mib;
    fp.num_layers = 40;
    fp.max_position_embeddings = 1048576;
    fp.supports_nvme_experts = true;
    fp.supports_cpu_miss_compute = false;
    fp.supports_embed_host = false;
    fp.supports_tier_parking = true;
    fp.kv_backing = mem::KvBacking::vmm;
    fp.prefill = mem::WorkingSet{1200 * k_mib};
    fp.aliases_prefill_decode_scratch = true;
    fp.has_slot_checkpoints = true;
    fp.bytes_per_checkpoint = 4 * k_mib;
    fp.bytes_per_slot_state = 6 * k_mib;
    fp.bytes_per_verify_row = 2 * k_mib;
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 16 * k_kib, 0};
    fp.default_kv_format = kv::Format::fp8;
    for (int l = 0; l < 40; ++l) {
        mem::LayerExpertFootprint layer{};
        layer.layer = l;
        layer.experts = 384;
        layer.top_k = 6;
        layer.plane_strides = {4 * k_mib, 0, 0, 2 * k_mib, 0, 0};
        layer.expert_slab_bytes = 6 * k_mib;
        layer.fetch_slots = 48;
        layer.supports_peer_vram = false;
        layer.measure_tier = moe::measure_expert_tier;
        fp.moe_layers.push_back(layer);
    }

    mem::DeviceSnapshot dev24 = make_dev(0, 24, 23, false, false, true);
    dev24.vmm_granularity_bytes = 2 * k_mib;
    const std::array<mem::DeviceSnapshot, 1> devs{dev24};
    const mem::HostSnapshot host = make_host(128, 96, false);

    mem::PlanRequest req{};
    req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 32768};
    req.max_batch_slots = 4;
    req.is_max_batch_explicit = true;
    req.kv_format = kv::Format::fp8;
    req.kv_grow = true;
    req.use_cuda_graphs = true;
    req.charge_blas_workspace = true;
    req.pool_limits = mem::make_pool_limits(mem::PoolLimitsInput{
        .max_slots = 8,
        .recommended_max_slots = 8,
        .checkpoint_slots = 4,
        .requested_max_batch_slots = 4,
    });

    const mem::MemoryPlan initial = mem::plan(devs, host, fp, req);
    SEPPIA_TEST_CHECK(initial.is_feasible);
    assert_plan_conservation(initial, devs, fp);
    SEPPIA_TEST_EQ(initial.resolved_spill_mode, SpillMode::gpu);
    SEPPIA_TEST_EQ(initial.pool.max_slots, 4);
    for (const auto& lp : initial.expert_layers) {
        SEPPIA_TEST_CHECK(!lp.is_elastic);
        SEPPIA_TEST_EQ(lp.fetch_scratch_slots, 48);
    }
    SEPPIA_TEST_CHECK(initial.selected.id.path.static_prefix_slots > 0);

    const std::size_t shortfall = 1280 * k_mib;
    const auto pressure = mem::record_pressure(
        initial.observed, initial.selected, mem::Phase::prepare, 0,
        mem::Resource{mem::ResourceKind::device, 0}, shortfall, false);
    SEPPIA_TEST_CHECK(pressure.has_value());

    const std::array<mem::Pressure, 1> history{*pressure};
    mem::PlanRequest retry_req = req;
    retry_req.pressures = history;
    const mem::MemoryPlan retried = mem::plan(devs, host, fp, retry_req);
    SEPPIA_TEST_CHECK(retried.is_feasible);
    assert_plan_conservation(retried, devs, fp);
    SEPPIA_TEST_EQ(retried.pool.max_slots, 4);
    SEPPIA_TEST_CHECK(retried.selected.id.path.static_prefix_slots <
                      initial.selected.id.path.static_prefix_slots);
    const auto retried_pressure = mem::record_pressure(
        retried.observed, retried.selected, mem::Phase::prepare, 0,
        mem::Resource{mem::ResourceKind::device, 0}, shortfall, false);
    SEPPIA_TEST_CHECK(retried_pressure.has_value());
    SEPPIA_TEST_CHECK(retried_pressure->demand_bytes + shortfall <= pressure->demand_bytes);
}

void test_issue640_infeasible_plan_diagnostic_format_and_cards() {
    mem::ModelFootprint fp{};
    fp.num_layers = 32;
    fp.static_dense_bytes = 20 * k_gib;
    fp.embed_bytes = 1 * k_gib;
    fp.lm_head_bytes = 1 * k_gib;
    fp.prefill = mem::WorkingSet{512 * k_mib};
    fp.decode_scratch_bytes = 256 * k_mib;
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 64 * k_kib, 0};
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::seal3)] = {16, 32 * k_kib, 0};
    fp.default_kv_format = kv::Format::fp8;

    mem::DeviceSnapshot dev8 = make_dev(0, 8, 7, false, false, true);
    dev8.facts.mem_bw_gbps = 448;
    const std::array<mem::DeviceSnapshot, 1> devs{dev8};
    const mem::HostSnapshot host = make_host(32, 24, false);

    mem::PlanRequest req{};
    req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 8192};
    req.kv_format = kv::Format::seal3;
    req.is_kv_format_explicit = true;
    req.is_embed_host = false;

    const mem::MemoryPlan plan = mem::plan(devs, host, fp, req);
    SEPPIA_TEST_CHECK(!plan.is_feasible);
    SEPPIA_TEST_EQ(plan.resolved_kv_format, kv::Format::seal3);
    SEPPIA_TEST_EQ(plan.resident_layers, 0);
    SEPPIA_TEST_EQ(plan.total_layers, 0);
    SEPPIA_TEST_EQ(plan.resident_ratio, 0.0);
    SEPPIA_TEST_CHECK(!plan.spec_plan.has_value());
    SEPPIA_TEST_EQ(plan.cards.size(), std::size_t{1});
    SEPPIA_TEST_EQ(plan.cards[0].device_id, 0);
    SEPPIA_TEST_EQ(plan.cards[0].static_weights_bytes, 22 * k_gib);
    SEPPIA_TEST_CHECK(plan.cards[0].vram_floor_bytes > 0);
    SEPPIA_TEST_EQ(plan.cards[0].estimated_free_vram_bytes, 7 * k_gib);

    const std::string text = mem::format_plan(plan, false);
    SEPPIA_TEST_CHECK(text.find("GPU Memory Plan: INFEASIBLE") != std::string::npos);
    SEPPIA_TEST_CHECK(text.find("requested_kv_format=seal3") != std::string::npos);
    SEPPIA_TEST_CHECK(text.find("  kv_format=") == std::string::npos);
    SEPPIA_TEST_CHECK(text.find("shortfall=") != std::string::npos);
    SEPPIA_TEST_CHECK(text.find("gpu[0]: static=22.00 GiB") != std::string::npos);
    SEPPIA_TEST_CHECK(text.find("est_free=7.00 GiB") != std::string::npos);
    SEPPIA_TEST_CHECK(text.find("bw=448 GB/s") != std::string::npos);
    SEPPIA_TEST_CHECK(text.find("residency:") == std::string::npos);
    SEPPIA_TEST_CHECK(text.find("spec:") == std::string::npos);

    const auto j = nlohmann::json::parse(mem::format_plan(plan, true));
    SEPPIA_TEST_CHECK(!j.at("is_feasible").get<bool>());
    SEPPIA_TEST_EQ(j.at("resolved_kv_format").get<std::string>(), std::string("seal3"));
    SEPPIA_TEST_EQ(j.at("resident_layers").get<int>(), 0);
    SEPPIA_TEST_EQ(j.at("total_layers").get<int>(), 0);
    SEPPIA_TEST_EQ(j.at("resident_ratio").get<double>(), 0.0);
    SEPPIA_TEST_CHECK(!j.contains("spec"));
    SEPPIA_TEST_EQ(j.at("cards").size(), std::size_t{1});
    SEPPIA_TEST_EQ(j.at("cards")[0].at("device_id").get<int>(), 0);
    SEPPIA_TEST_EQ(j.at("cards")[0].at("static_weights_bytes").get<std::size_t>(), 22 * k_gib);
    SEPPIA_TEST_EQ(j.at("cards")[0].at("estimated_free_vram_bytes").get<std::size_t>(), 7 * k_gib);
}

void test_dual_dispatch_graph_bytes_for_full_resident_elastic_only() {
    const mem::WarmGraphProfile q4_prof = models::qwen4::warm_graph_profile({
        .has_drafter = true,
        .record_taps = true,
        .use_trees = true,
        .has_sparse_attn = true,
    });
    const mem::WarmGraphProfile nodraft_prof =
        models::qwen4::warm_graph_profile({.has_sparse_attn = true});
    mem::PoolConfig pool{};
    pool.max_slots = 8;
    pool.max_spec_verify_rows = 32;
    pool.neural_slots = 4;
    const std::size_t single_b =
        mem::prepare_graph_bytes(40, true, true, pool, q4_prof, {.dual_dispatch = false});
    const std::size_t dual_b =
        mem::prepare_graph_bytes(40, true, true, pool, q4_prof, {.dual_dispatch = true});
    SEPPIA_TEST_CHECK(dual_b > single_b);

    auto make_elastic_fp = [&](int experts_per_layer) {
        mem::ModelFootprint fp =
            make_moe_footprint(40, experts_per_layer, 8, 1760 * k_kib, 2600 * k_mib, 480 * k_mib);
        fp.embed_bytes = 512 * k_mib;
        fp.supports_embed_host = true;
        fp.supports_cpu_miss_compute = true;
        fp.supports_nvme_experts = false;
        fp.supports_tier_parking = true;
        fp.num_layers = 40;
        fp.decode_scratch_bytes = 256 * k_mib;
        fp.warm_graphs = nodraft_prof;
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 164 * k_kib, 0};
        fp.default_kv_format = kv::Format::fp8;
        return fp;
    };

    mem::DeviceSnapshot dev24 = make_dev(0, 24, 23, false, false, true);
    dev24.vmm_granularity_bytes = 2 * k_mib;
    const std::array<mem::DeviceSnapshot, 1> devs{dev24};
    mem::HostSnapshot host = make_host(128, 96, false);
    host.supports_avx2 = true;
    host.usable_physical_cores = 16;

    mem::PlanRequest req{};
    req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 524288};
    req.max_batch_slots = 4;
    req.is_max_batch_explicit = true;
    req.kv_format = kv::Format::fp8;
    req.is_kv_format_explicit = true;
    req.kv_grow = true;
    req.use_cuda_graphs = true;
    req.has_drafter = false;
    req.is_embed_host = true;
    req.kv_host_mode = tier::HostMode::disabled;
    req.spill_mode = SpillMode::gpu;
    req.pool_limits = mem::make_pool_limits(mem::PoolLimitsInput{
        .max_slots = 4,
        .recommended_max_slots = 4,
        .checkpoint_slots = 1,
        .requested_max_batch_slots = 4,
    });

    const mem::ModelFootprint fp_full = make_elastic_fp(220);
    const mem::MemoryPlan plan_full = mem::plan(devs, host, fp_full, req);
    SEPPIA_TEST_CHECK(plan_full.is_feasible);
    SEPPIA_TEST_CHECK(plan_full.expert_layers[0].is_elastic);
    SEPPIA_TEST_EQ(plan_full.cards[0].expert_slots_total, 40 * 220);

    const mem::ModelFootprint fp_spilled = make_elastic_fp(300);
    const mem::MemoryPlan plan_spilled = mem::plan(devs, host, fp_spilled, req);
    SEPPIA_TEST_CHECK(plan_spilled.is_feasible);
    SEPPIA_TEST_CHECK(plan_spilled.expert_layers[0].is_elastic);
    SEPPIA_TEST_CHECK(plan_spilled.cards[0].expert_slots_total < 40 * 300);

    const std::size_t expected_single = mem::prepare_graph_bytes(
        40, true, false, plan_spilled.pool, nodraft_prof, {.dual_dispatch = false});
    const std::size_t expected_dual = mem::prepare_graph_bytes(
        40, true, false, plan_full.pool, nodraft_prof, {.dual_dispatch = true});
    SEPPIA_TEST_EQ(plan_full.pool.max_slots, plan_spilled.pool.max_slots);
    SEPPIA_TEST_EQ(plan_full.cards[0].scratch_and_graph_bytes -
                       plan_spilled.cards[0].scratch_and_graph_bytes,
                   expected_dual - expected_single);

    {
        mem::PlanRequest capped = req;
        capped.vram_budget_bytes = 22 * k_gib + 512 * k_mib;
        const mem::MemoryPlan plan_full_capped = mem::plan(devs, host, fp_full, capped);
        const mem::MemoryPlan plan_spilled_capped = mem::plan(devs, host, fp_spilled, capped);
        SEPPIA_TEST_CHECK(plan_full_capped.is_feasible && plan_spilled_capped.is_feasible);
        SEPPIA_TEST_EQ(plan_full_capped.cards[0].expert_slots_total, 40 * 220);
        SEPPIA_TEST_CHECK(plan_spilled_capped.cards[0].expert_slots_total < 40 * 300);
        SEPPIA_TEST_EQ(plan_full_capped.cards[0].scratch_and_graph_bytes,
                       plan_full.cards[0].scratch_and_graph_bytes + mem::k_dual_cap_safety_bytes);
        SEPPIA_TEST_EQ(plan_spilled_capped.cards[0].scratch_and_graph_bytes,
                       plan_spilled.cards[0].scratch_and_graph_bytes);
    }

    const std::size_t measured_first_set = 900 * k_mib;
    const mem::ElasticFillHeadroom dual_headroom = mem::plan_elastic_fill_headroom({
        .planned_graph_bytes = dual_b,
        .graph_pool_reserved_bytes = measured_first_set,
        .use_cuda_graphs = true,
        .graphs_captured = false,
        .pending_second_graph_set_bytes = measured_first_set,
    });
    SEPPIA_TEST_CHECK(dual_headroom.floor_bytes >= measured_first_set);
    const mem::ElasticFillHeadroom captured_single = mem::plan_elastic_fill_headroom({
        .planned_graph_bytes = single_b,
        .graph_pool_reserved_bytes = measured_first_set,
        .use_cuda_graphs = true,
        .graphs_captured = true,
        .pending_second_graph_set_bytes = 0,
    });
    SEPPIA_TEST_EQ(captured_single.floor_bytes, std::size_t{0});
    SEPPIA_TEST_EQ(captured_single.cap_bytes, mem::k_min_safety_bytes);

    mem::PoolConfig s2_v48{};
    s2_v48.max_slots = 2;
    s2_v48.max_spec_verify_rows = 48;
    mem::PoolConfig s2_v128 = s2_v48;
    s2_v128.max_spec_verify_rows = 128;
    SEPPIA_TEST_EQ(
        mem::prepare_graph_bytes(40, true, true, s2_v128, q4_prof, {.dual_dispatch = true}),
        mem::prepare_graph_bytes(40, true, true, s2_v48, q4_prof, {.dual_dispatch = true}));

    mem::PoolConfig s4_v48{};
    s4_v48.max_slots = 4;
    s4_v48.max_spec_verify_rows = 48;
    mem::PoolConfig s4_v64 = s4_v48;
    s4_v64.max_spec_verify_rows = 64;
    mem::PoolConfig s4_v128 = s4_v48;
    s4_v128.max_spec_verify_rows = 128;
    SEPPIA_TEST_EQ(
        mem::prepare_graph_bytes(40, true, true, s4_v64, q4_prof, {.dual_dispatch = true}),
        mem::prepare_graph_bytes(40, true, true, s4_v48, q4_prof, {.dual_dispatch = true}));
    SEPPIA_TEST_EQ(
        mem::prepare_graph_bytes(40, true, true, s4_v128, q4_prof, {.dual_dispatch = true}),
        mem::prepare_graph_bytes(40, true, true, s4_v48, q4_prof, {.dual_dispatch = true}));
    s4_v48.suffix_slots = 1;
    s4_v64.suffix_slots = 1;
    s4_v128.suffix_slots = 1;
    const std::size_t b4_48 =
        mem::prepare_graph_bytes(40, true, true, s4_v48, q4_prof, {.dual_dispatch = true});
    const std::size_t b4_64 =
        mem::prepare_graph_bytes(40, true, true, s4_v64, q4_prof, {.dual_dispatch = true});
    const std::size_t b4_128 =
        mem::prepare_graph_bytes(40, true, true, s4_v128, q4_prof, {.dual_dispatch = true});
    SEPPIA_TEST_CHECK(b4_64 > b4_48);
    SEPPIA_TEST_EQ(b4_128, b4_64);

    mem::PoolConfig s8_v64{};
    s8_v64.max_slots = 8;
    s8_v64.max_spec_verify_rows = 64;
    mem::PoolConfig s8_v128 = s8_v64;
    s8_v128.max_spec_verify_rows = 128;
    SEPPIA_TEST_EQ(
        mem::prepare_graph_bytes(40, true, true, s8_v128, q4_prof, {.dual_dispatch = true}),
        mem::prepare_graph_bytes(40, true, true, s8_v64, q4_prof, {.dual_dispatch = true}));
    s8_v64.suffix_slots = 1;
    s8_v128.suffix_slots = 1;
    SEPPIA_TEST_CHECK(
        mem::prepare_graph_bytes(40, true, true, s8_v128, q4_prof, {.dual_dispatch = true}) >
        mem::prepare_graph_bytes(40, true, true, s8_v64, q4_prof, {.dual_dispatch = true}));

    const std::array<mem::DeviceSnapshot, 1> dev96{make_dev(0, 96, 94, false, false, true)};
    mem::ModelFootprint capped_fp{};
    capped_fp.static_dense_bytes = 6 * k_gib;
    capped_fp.prefill = {256 * k_mib, 512 * k_mib};
    capped_fp.decode_scratch_bytes = 128 * k_mib;
    capped_fp.default_kv_format = kv::Format::int8;
    capped_fp.max_position_embeddings = 65536;
    capped_fp.num_layers = 24;
    capped_fp.max_prefill_chunk_tokens = 3072;
    capped_fp.kv_by_format[static_cast<std::size_t>(kv::Format::int8)] = {16, 64 * k_kib, 0};

    mem::PlanRequest cap_req{};
    cap_req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 16384};
    cap_req.kv_format = kv::Format::int8;
    cap_req.is_kv_format_explicit = true;
    const mem::MemoryPlan cap_plan = mem::plan(dev96, host, capped_fp, cap_req);
    SEPPIA_TEST_CHECK(cap_plan.is_feasible);
    SEPPIA_TEST_CHECK(cap_plan.pool.prefill_chunk_tokens > 0);
    SEPPIA_TEST_CHECK(cap_plan.pool.prefill_chunk_tokens <= 3072);

    const std::size_t est_no_extra =
        mem::estimate_second_graph_set_bytes(40, true, true, s2_v48, q4_prof, 456 * k_mib, 0);
    const std::size_t est_with_extra =
        mem::estimate_second_graph_set_bytes(40, true, true, s2_v48, q4_prof, 456 * k_mib, 3);
    SEPPIA_TEST_CHECK(est_no_extra >= 456 * k_mib);
    SEPPIA_TEST_CHECK(est_with_extra > est_no_extra);
    SEPPIA_TEST_EQ(
        mem::estimate_second_graph_set_bytes(40, false, true, s2_v48, q4_prof, 456 * k_mib, 3),
        std::size_t{0});
}

void test_issue663a_static_resident_moe_no_dual_dispatch_graphs() {
    const mem::HostSnapshot host = make_host(64, 48, false);
    const mem::WarmGraphProfile q4_prof = models::qwen4::warm_graph_profile({
        .has_drafter = true,
        .record_taps = true,
        .use_trees = true,
        .has_sparse_attn = true,
    });
    mem::ModelFootprint fp =
        make_moe_footprint(40, 256, 8, 1300 * k_kib, 1400 * k_mib, 256 * k_mib);
    fp.num_layers = 40;
    fp.warm_graphs = q4_prof;
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 160 * k_kib, 0};
    fp.default_kv_format = kv::Format::fp8;
    fp.prefill = {256 * k_mib, 256 * k_mib};
    fp.decode_scratch_bytes = 128 * k_mib;
    fp.bytes_per_slot_state = 16 * k_mib;
    fp.bytes_per_checkpoint = 4 * k_mib;
    fp.bytes_per_verify_row = 1 * k_mib;

    for (const std::size_t vram_gib : {std::size_t{24}, std::size_t{96}}) {
        const std::array devs{make_dev(0, vram_gib, vram_gib - 1, false, false, true)};
        mem::PlanRequest req{};
        req.ctx = {mem::CtxMode::fixed, 32768};
        req.kv_format = kv::Format::fp8;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.has_drafter = true;
        req.use_cuda_graphs = true;
        req.kv_host_mode = tier::HostMode::disabled;
        req.pool_limits = mem::PoolLimits{
            .max_slots = 4,
            .recommended_max_slots = 4,
            .target_active_slots = 4,
            .checkpoint_slots = 1,
            .target_checkpoint_slots = 1,
            .max_spec_verify_rows = 64,
            .max_neural_slots = 4,
            .auto_expand_slots = false,
        };
        const mem::MemoryPlan plan = mem::plan(devs, host, fp, req);
        SEPPIA_TEST_CHECK(plan.is_feasible);
        assert_plan_conservation(plan, devs, fp);
        SEPPIA_TEST_EQ(plan.expert_backing, mem::ExpertBacking::none);
        for (const auto& lp : plan.expert_layers) {
            SEPPIA_TEST_CHECK(!lp.is_elastic);
        }
        const std::size_t single_graph =
            mem::prepare_graph_bytes(40, true, true, plan.pool, q4_prof, {.dual_dispatch = false});
        const std::size_t dual_graph =
            mem::prepare_graph_bytes(40, true, true, plan.pool, q4_prof, {.dual_dispatch = true});
        SEPPIA_TEST_CHECK(dual_graph > single_graph);
        const int verify_rows =
            std::max({plan.pool.max_spec_verify_rows, plan.pool.max_slots, req.max_decode_m});
        const std::size_t expected_working =
            fp.prefill.preferred_bytes + fp.decode_scratch_bytes + single_graph +
            static_cast<std::size_t>(plan.pool.max_slots) * fp.bytes_per_slot_state +
            static_cast<std::size_t>(plan.pool.checkpoint_slots) * fp.bytes_per_checkpoint +
            static_cast<std::size_t>(verify_rows) * fp.bytes_per_verify_row;
        SEPPIA_TEST_EQ(plan.cards[0].scratch_and_graph_bytes, expected_working);
    }

    const std::array devs24{make_dev(0, 24, 23, false, false, true)};
    mem::ModelFootprint elastic_fp = fp;
    elastic_fp.static_dense_bytes = 7 * k_gib;
    mem::PlanRequest elastic_req{};
    elastic_req.ctx = {mem::CtxMode::fixed, 262144};
    elastic_req.kv_format = kv::Format::fp8;
    elastic_req.is_kv_format_explicit = true;
    elastic_req.kv_grow = true;
    elastic_req.has_drafter = false;
    elastic_req.use_cuda_graphs = true;
    elastic_req.kv_host_mode = tier::HostMode::disabled;
    elastic_req.max_batch_slots = 4;
    elastic_req.is_max_batch_explicit = true;
    const mem::MemoryPlan elastic_plan = mem::plan(devs24, host, elastic_fp, elastic_req);
    SEPPIA_TEST_CHECK(elastic_plan.is_feasible);
    SEPPIA_TEST_EQ(elastic_plan.expert_backing, mem::ExpertBacking::pinned_ram);
    SEPPIA_TEST_CHECK(elastic_plan.expert_layers[0].is_elastic);
    if (!elastic_plan.has_spilled_experts) {
        const std::size_t dual_g = mem::prepare_graph_bytes(
            40, true, false, elastic_plan.pool, q4_prof, {.dual_dispatch = true});
        SEPPIA_TEST_CHECK(elastic_plan.cards[0].scratch_and_graph_bytes >= dual_g);
    }
}

void test_issue663b_prepare_graph_bytes_no_verify_double_count() {
    SEPPIA_TEST_CHECK(mem::k_prepare_graph_per_layer_per_graph_bytes >= (std::size_t{128} << 10));
    SEPPIA_TEST_CHECK(mem::k_prepare_graph_per_layer_per_graph_bytes <= (std::size_t{256} << 10));
    const mem::WarmGraphProfile q4_prof = models::qwen4::warm_graph_profile({
        .has_drafter = true,
        .record_taps = true,
        .use_trees = true,
        .has_sparse_attn = true,
    });

    for (const int slots : {1, 2, 4, 8, 32}) {
        mem::PoolConfig p32{};
        p32.max_slots = slots;
        p32.max_spec_verify_rows = 32;
        p32.suffix_slots = 1;
        mem::PoolConfig p48 = p32;
        p48.max_spec_verify_rows = 48;
        mem::PoolConfig p64 = p32;
        p64.max_spec_verify_rows = 64;
        mem::PoolConfig p128 = p32;
        p128.max_spec_verify_rows = 128;

        mem::PoolConfig p32_no_suf = p32;
        p32_no_suf.suffix_slots = 0;
        mem::PoolConfig p128_no_suf = p128;
        p128_no_suf.suffix_slots = 0;
        if (slots <= 4) {
            SEPPIA_TEST_EQ(
                mem::prepare_graph_bytes(40, true, true, p128_no_suf, {}, {.dual_dispatch = false}),
                mem::prepare_graph_bytes(40, true, true, p32_no_suf, {}, {.dual_dispatch = false}));
        }

        const std::size_t e0_32 =
            mem::prepare_graph_bytes(40, true, true, p32, {}, {.dual_dispatch = false});
        const std::size_t e0_48 =
            mem::prepare_graph_bytes(40, true, true, p48, {}, {.dual_dispatch = false});
        const std::size_t e0_64 =
            mem::prepare_graph_bytes(40, true, true, p64, {}, {.dual_dispatch = false});
        const std::size_t e0_128 =
            mem::prepare_graph_bytes(40, true, true, p128, {}, {.dual_dispatch = false});
        SEPPIA_TEST_CHECK(e0_48 >= e0_32);
        SEPPIA_TEST_CHECK(e0_64 >= e0_48);
        SEPPIA_TEST_CHECK(e0_128 >= e0_64);
        if (slots <= 2) {
            SEPPIA_TEST_EQ(e0_48, e0_32);
            SEPPIA_TEST_EQ(e0_128, e0_32);
        } else if (slots == 4) {
            SEPPIA_TEST_CHECK(e0_64 > e0_48);
            SEPPIA_TEST_EQ(e0_128, e0_64);
        } else {
            SEPPIA_TEST_CHECK(e0_128 > e0_64);
        }

        const std::size_t q_32 =
            mem::prepare_graph_bytes(40, true, true, p32, q4_prof, {.dual_dispatch = false});
        const std::size_t q_48 =
            mem::prepare_graph_bytes(40, true, true, p48, q4_prof, {.dual_dispatch = false});
        const std::size_t q_64 =
            mem::prepare_graph_bytes(40, true, true, p64, q4_prof, {.dual_dispatch = false});
        const std::size_t q_128 =
            mem::prepare_graph_bytes(40, true, true, p128, q4_prof, {.dual_dispatch = false});
        SEPPIA_TEST_CHECK(q_48 >= q_32 && q_64 >= q_48 && q_128 >= q_64);
        if (slots <= 2) {
            SEPPIA_TEST_EQ(q_128, q_32);
        }
    }
}

void test_issue663d_vision_preference_and_moe_residency_ranking() {
    const gpu::Facts f4090 = make_dev(0, 24, 23).facts;
    const auto parse_req = [&](std::initializer_list<const char*> args,
                               bool has_vision_checkpoint = true) {
        cli::ArgParser ap("seppia", "test");
        cli::EngineFlags flags{};
        cli::add_engine_flags(ap, flags);
        std::vector<std::string> storage(args.begin(), args.end());
        std::vector<char*> argv;
        argv.reserve(storage.size());
        for (std::string& s : storage) argv.push_back(s.data());
        ap.parse(static_cast<int>(argv.size()), argv.data());
        const Options opt = cli::build_engine_options(ap, flags);
        engine::ResolvedOptions res = engine::resolve_options(opt, f4090);
        if (!has_vision_checkpoint) res.profile.vision_mode = gpu::VisionMode::off;
        return engine::make_plan_request(res, false);
    };

    SEPPIA_TEST_EQ(parse_req({"seppia", "model"}).vision_preference,
                   gpu::VisionPreference::auto_pick);
    SEPPIA_TEST_EQ(parse_req({"seppia", "model", "--vision", "on"}).vision_preference,
                   gpu::VisionPreference::enabled);
    SEPPIA_TEST_EQ(parse_req({"seppia", "model", "--vision", "resident"}).vision_preference,
                   gpu::VisionPreference::resident);
    SEPPIA_TEST_EQ(parse_req({"seppia", "model", "--vision", "dynamic"}).vision_preference,
                   gpu::VisionPreference::dynamic);
    SEPPIA_TEST_EQ(parse_req({"seppia", "model", "--vision", "off"}).vision_preference,
                   gpu::VisionPreference::off);
    SEPPIA_TEST_EQ(parse_req({"seppia", "model", "--vision-path", "/m/mmproj.gguf"})
                       .vision_preference,
                   gpu::VisionPreference::enabled);
    SEPPIA_TEST_EQ(parse_req({"seppia", "model", "--vision=/m/mmproj.gguf"}).vision_preference,
                   gpu::VisionPreference::enabled);
    {
        test::ScopedEnv env_vis("SEPPIA_VISION", "on");
        const Options env_opt = engine::options_from_env();
        const engine::ResolvedOptions res = engine::resolve_options(env_opt, f4090);
        SEPPIA_TEST_EQ(engine::make_plan_request(res, false).vision_preference,
                       gpu::VisionPreference::enabled);
    }

    const mem::HostSnapshot host = make_host(64, 48, false);
    mem::ModelFootprint fp =
        make_moe_footprint(40, 256, 8, 1800 * k_kib, 1400 * k_mib, 256 * k_mib);
    fp.num_layers = 40;
    fp.vision_bytes = 1800 * k_mib;
    fp.vision_dynamic_peak_bytes = 256 * k_mib;
    fp.prefill = {256 * k_mib, 256 * k_mib};
    fp.decode_scratch_bytes = 128 * k_mib;
    fp.bytes_per_slot_state = 16 * k_mib;
    fp.bytes_per_checkpoint = 4 * k_mib;
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 160 * k_kib, 0};
    fp.default_kv_format = kv::Format::fp8;

    mem::PlanRequest req{};
    req.ctx = {mem::CtxMode::fixed, 32768};
    req.kv_format = kv::Format::fp8;
    req.is_kv_format_explicit = true;
    req.kv_grow = true;
    req.kv_host_mode = tier::HostMode::disabled;
    req.vision_preference = gpu::VisionPreference::enabled;

    const std::array dev24{make_dev(0, 24, 22, false, false, true)};
    const mem::MemoryPlan plan24 = mem::plan(dev24, host, fp, req);
    SEPPIA_TEST_CHECK(plan24.is_feasible);
    assert_plan_conservation(plan24, dev24, fp);
    SEPPIA_TEST_EQ(plan24.vision_mode, gpu::VisionMode::dynamic);
    SEPPIA_TEST_CHECK(!plan24.has_spilled_experts);
    SEPPIA_TEST_EQ(plan24.resident_layers, 40);

    const std::array dev96{make_dev(0, 96, 94, false, false, true)};
    const mem::MemoryPlan plan96 = mem::plan(dev96, host, fp, req);
    SEPPIA_TEST_CHECK(plan96.is_feasible);
    assert_plan_conservation(plan96, dev96, fp);
    SEPPIA_TEST_EQ(plan96.vision_mode, gpu::VisionMode::resident);
    SEPPIA_TEST_CHECK(!plan96.has_spilled_experts);

    mem::ModelFootprint dense_tight{};
    dense_tight.num_layers = 24;
    dense_tight.static_dense_bytes = 10 * k_gib;
    dense_tight.lm_head_bytes = 512 * k_mib;
    dense_tight.vision_bytes = 3 * k_gib;
    dense_tight.vision_dynamic_peak_bytes = 2 * k_gib;
    dense_tight.prefill = {256 * k_mib, 256 * k_mib};
    dense_tight.decode_scratch_bytes = 128 * k_mib;
    dense_tight.default_kv_format = kv::Format::fp8;
    dense_tight.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 160 * k_kib, 0};
    const std::array dev12{make_dev(0, 12, 12, false, false, true)};
    mem::PlanRequest tight_req{};
    tight_req.ctx = {mem::CtxMode::fixed, 4096};
    tight_req.kv_format = kv::Format::fp8;
    tight_req.is_kv_format_explicit = true;
    tight_req.kv_grow = false;
    tight_req.kv_host_mode = tier::HostMode::disabled;
    tight_req.vram_reserve_bytes = 0;

    tight_req.vision_preference = gpu::VisionPreference::enabled;
    SEPPIA_TEST_CHECK(!mem::plan(dev12, host, dense_tight, tight_req).is_feasible);
    tight_req.vision_preference = gpu::VisionPreference::resident;
    SEPPIA_TEST_CHECK(!mem::plan(dev12, host, dense_tight, tight_req).is_feasible);
    tight_req.vision_preference = gpu::VisionPreference::auto_pick;
    const mem::MemoryPlan plan12_auto = mem::plan(dev12, host, dense_tight, tight_req);
    SEPPIA_TEST_CHECK(plan12_auto.is_feasible);
    SEPPIA_TEST_EQ(plan12_auto.vision_mode, gpu::VisionMode::off);
}

void test_issue661b_hybrid_spill_clamps_prefill_chunk_ssot() {
    const mem::HostSnapshot host = make_host(64, 48, false);
    mem::ModelFootprint fp =
        make_moe_footprint(40, 256, 8, 1600 * k_kib, 1600 * k_mib, 256 * k_mib);
    fp.num_layers = 40;
    fp.max_prefill_chunk_tokens = 4096;
    fp.min_prefill_chunk_tokens = 2048;
    fp.prefill = {256 * k_mib, 900 * k_mib};
    fp.decode_scratch_bytes = 128 * k_mib;
    fp.supports_cpu_miss_compute = true;
    fp.measure_hybrid_stage_bytes = [](std::span<const mem::LayerExpertFootprint>,
                                       std::span<const int> offloaded) -> std::size_t {
        bool any = false;
        for (int o : offloaded) any |= (o > 0);
        return any ? (std::size_t{64} << 20) : std::size_t{0};
    };

    {
        mem::ModelFootprint bad_fp = fp;
        bad_fp.min_prefill_chunk_tokens = 8192;
        const std::array dev16{make_dev(0, 16, 15, false, false, true)};
        mem::PlanRequest req{};
        req.ctx = {mem::CtxMode::fixed, 8192};
        const mem::MemoryPlan bad_plan = mem::plan(dev16, host, bad_fp, req);
        SEPPIA_TEST_CHECK(!bad_plan.is_feasible);
        SEPPIA_TEST_CHECK(bad_plan.reject_reason.find("min_prefill_chunk_tokens") !=
                          std::string::npos);
    }

    const std::array dev16{make_dev(0, 16, 15, false, false, true)};
    const std::array dev96{make_dev(0, 96, 94, false, false, true)};
    for (const bool with_pool_limits : {false, true}) {
        mem::PlanRequest req{};
        req.ctx = {mem::CtxMode::fixed, 16384};
        req.kv_format = kv::Format::fp8;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.preferred_prefill_tokens = 4096;
        req.spill_mode = SpillMode::hybrid;
        req.kv_host_mode = tier::HostMode::disabled;
        if (with_pool_limits) {
            req.pool_limits = mem::PoolLimits{
                .max_slots = 4,
                .recommended_max_slots = 4,
                .target_active_slots = 2,
                .checkpoint_slots = 1,
                .target_checkpoint_slots = 1,
                .auto_expand_slots = false,
            };
        }

        const mem::MemoryPlan p16 = mem::plan(dev16, host, fp, req);
        SEPPIA_TEST_CHECK(p16.is_feasible);
        assert_plan_conservation(p16, dev16, fp);
        SEPPIA_TEST_EQ(p16.resolved_spill_mode, SpillMode::hybrid);
        SEPPIA_TEST_CHECK(p16.has_spilled_experts);
        SEPPIA_TEST_EQ(p16.pool.prefill_chunk_tokens, 2048);

        mem::ModelFootprint fp_no_min = fp;
        fp_no_min.min_prefill_chunk_tokens = 0;
        const mem::MemoryPlan p16_no_min = mem::plan(dev16, host, fp_no_min, req);
        SEPPIA_TEST_CHECK(p16_no_min.is_feasible);
        SEPPIA_TEST_EQ(p16_no_min.pool.prefill_chunk_tokens, 4096);
        SEPPIA_TEST_CHECK(p16_no_min.cards[0].scratch_and_graph_bytes >
                          p16.cards[0].scratch_and_graph_bytes);

        const mem::MemoryPlan p96 = mem::plan(dev96, host, fp, req);
        SEPPIA_TEST_CHECK(p96.is_feasible);
        assert_plan_conservation(p96, dev96, fp);
        SEPPIA_TEST_CHECK(!p96.has_spilled_experts);
        SEPPIA_TEST_EQ(p96.pool.prefill_chunk_tokens, 4096);
    }
}

void test_issue648a_dflash2_compact_tier_after_protected_work_and_residency() {
    const mem::HostSnapshot host = make_host(64, 48, false);
    const auto make_dense_dflash_fp = [&]() {
        mem::ModelFootprint fp{};
        fp.num_layers = 52;
        fp.static_dense_bytes = 11800 * k_mib;
        fp.lm_head_bytes = 512 * k_mib;
        fp.prefill = {256 * k_mib, 256 * k_mib};
        fp.decode_scratch_bytes = 256 * k_mib;
        fp.has_slot_checkpoints = true;
        fp.bytes_per_slot_state = 128 * k_mib;
        fp.bytes_per_checkpoint = 128 * k_mib;
        fp.bytes_per_verify_row = 1 * k_mib;
        fp.default_kv_format = kv::Format::fp8;
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 64 * k_kib, 0};
        fp.drafter.max_neural_slots = 4;
        fp.drafter.choices = {
            spec::Placement{
                .format = weights::QuantFormat::int8,
                .compact_tier = 1,
                .device_bytes = 1200 * k_mib,
                .load_peak_bytes = 1200 * k_mib,
                .neural_slot_bytes = 64 * k_mib,
                .max_neural_slots = 4,
            },
            spec::Placement{
                .format = weights::QuantFormat::int8,
                .compact_tier = 0,
                .device_bytes = 400 * k_mib,
                .load_peak_bytes = 400 * k_mib,
                .neural_slot_bytes = 64 * k_mib,
                .max_neural_slots = 4,
            },
        };
        return fp;
    };

    {
        const mem::ModelFootprint fp = make_dense_dflash_fp();
        const std::array dev16{make_dev(0, 16, 15, false, false, true)};
        mem::PlanRequest req{};
        req.ctx = {mem::CtxMode::fixed, 8192};
        req.kv_format = kv::Format::fp8;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.has_drafter = true;
        req.is_max_batch_explicit = true;
        req.max_batch_slots = 4;
        req.kv_host_mode = tier::HostMode::disabled;
        req.vram_reserve_bytes = 0;
        req.vram_budget_bytes = 14800 * k_mib;
        req.pool_limits = mem::PoolLimits{
            .max_slots = 4,
            .recommended_max_slots = 4,
            .target_active_slots = 4,
            .checkpoint_slots = 1,
            .target_checkpoint_slots = 1,
            .max_spec_verify_rows = 32,
            .max_neural_slots = 4,
            .auto_expand_slots = false,
            .use_multi_slot_spec = true,
            .use_drafter_placement_neural_cap = true,
        };
        const mem::MemoryPlan plan = mem::plan(dev16, host, fp, req);
        SEPPIA_TEST_CHECK(plan.is_feasible);
        SEPPIA_TEST_CHECK(plan.drafter_placement.has_value());
        SEPPIA_TEST_EQ(plan.pool.max_slots, 4);
        SEPPIA_TEST_EQ(plan.pool.neural_slots, 4);
        SEPPIA_TEST_EQ(plan.drafter_placement->compact_tier, 0);
    }

    {
        const mem::ModelFootprint fp = make_dense_dflash_fp();
        const std::array dev16{make_dev(0, 16, 16, false, false, true)};
        mem::PlanRequest req{};
        req.ctx = {mem::CtxMode::fixed, 8192};
        req.kv_format = kv::Format::fp8;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.has_drafter = true;
        req.is_max_batch_explicit = false;
        req.max_batch_slots = 16;
        req.kv_host_mode = tier::HostMode::disabled;
        req.vram_reserve_bytes = 0;
        req.vram_budget_bytes = 15400 * k_mib;
        req.pool_limits = mem::PoolLimits{
            .max_slots = 16,
            .recommended_max_slots = 16,
            .target_active_slots = 2,
            .checkpoint_slots = 1,
            .target_checkpoint_slots = 1,
            .max_spec_verify_rows = 32,
            .max_neural_slots = 4,
            .auto_expand_slots = true,
            .use_multi_slot_spec = true,
            .use_drafter_placement_neural_cap = true,
        };
        const mem::MemoryPlan plan = mem::plan(dev16, host, fp, req);
        SEPPIA_TEST_CHECK(plan.is_feasible);
        SEPPIA_TEST_CHECK(plan.drafter_placement.has_value());
        SEPPIA_TEST_CHECK(plan.pool.max_slots >= 2);
        SEPPIA_TEST_EQ(plan.drafter_placement->compact_tier, 1);
    }

    {
        mem::ModelFootprint fp =
            make_moe_footprint(40, 256, 8, 1750 * k_kib, 1400 * k_mib, 256 * k_mib);
        fp.num_layers = 40;
        fp.vision_bytes = 2400 * k_mib;
        fp.vision_dynamic_peak_bytes = 256 * k_mib;
        fp.prefill = {256 * k_mib, 256 * k_mib};
        fp.decode_scratch_bytes = 128 * k_mib;
        fp.bytes_per_slot_state = 64 * k_mib;
        fp.bytes_per_checkpoint = 64 * k_mib;
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 160 * k_kib, 0};
        fp.default_kv_format = kv::Format::fp8;
        fp.drafter.max_neural_slots = 4;
        fp.drafter.choices = {
            spec::Placement{
                .format = weights::QuantFormat::int8,
                .compact_tier = 1,
                .device_bytes = 2400 * k_mib,
                .load_peak_bytes = 2400 * k_mib,
                .neural_slot_bytes = 32 * k_mib,
                .max_neural_slots = 4,
            },
            spec::Placement{
                .format = weights::QuantFormat::int8,
                .compact_tier = 0,
                .device_bytes = 400 * k_mib,
                .load_peak_bytes = 400 * k_mib,
                .neural_slot_bytes = 32 * k_mib,
                .max_neural_slots = 4,
            },
        };

        mem::PlanRequest req{};
        req.ctx = {mem::CtxMode::fixed, 16384};
        req.kv_format = kv::Format::fp8;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.has_drafter = true;
        req.vision_preference = gpu::VisionPreference::enabled;
        req.kv_host_mode = tier::HostMode::disabled;
        req.pool_limits = mem::PoolLimits{
            .max_slots = 16,
            .recommended_max_slots = 16,
            .target_active_slots = 2,
            .checkpoint_slots = 1,
            .target_checkpoint_slots = 1,
            .max_spec_verify_rows = 32,
            .max_neural_slots = 4,
            .auto_expand_slots = true,
            .use_multi_slot_spec = true,
            .use_drafter_placement_neural_cap = true,
        };

        const std::array dev24{make_dev(0, 24, 22, false, false, true)};
        const mem::MemoryPlan p24 = mem::plan(dev24, host, fp, req);
        SEPPIA_TEST_CHECK(p24.is_feasible);
        SEPPIA_TEST_CHECK(!p24.has_spilled_experts);
        SEPPIA_TEST_EQ(p24.vision_mode, gpu::VisionMode::dynamic);
        SEPPIA_TEST_CHECK(p24.drafter_placement.has_value());
        SEPPIA_TEST_EQ(p24.drafter_placement->compact_tier, 0);

        const std::array dev32{make_dev(0, 32, 30, false, false, true)};
        const mem::MemoryPlan p32 = mem::plan(dev32, host, fp, req);
        SEPPIA_TEST_CHECK(p32.is_feasible);
        SEPPIA_TEST_CHECK(!p32.has_spilled_experts);
        SEPPIA_TEST_EQ(p32.vision_mode, gpu::VisionMode::resident);
        SEPPIA_TEST_CHECK(p32.drafter_placement.has_value());
        SEPPIA_TEST_EQ(p32.drafter_placement->compact_tier, 1);

        const std::array dev96{make_dev(0, 96, 94, false, false, true)};
        const mem::MemoryPlan p96 = mem::plan(dev96, host, fp, req);
        SEPPIA_TEST_CHECK(p96.is_feasible);
        SEPPIA_TEST_CHECK(!p96.has_spilled_experts);
        SEPPIA_TEST_EQ(p96.vision_mode, gpu::VisionMode::resident);
        SEPPIA_TEST_CHECK(p96.drafter_placement.has_value());
        SEPPIA_TEST_EQ(p96.drafter_placement->compact_tier, 1);
    }

    {
        mem::ModelFootprint fp =
            make_moe_footprint(8, 64, 4, 2 * k_mib, 1200 * k_mib, 128 * k_mib);
        fp.num_layers = 8;
        fp.vision_bytes = 600 * k_mib;
        fp.vision_dynamic_peak_bytes = 200 * k_mib;
        fp.aux_mmap_bytes = 512 * k_mib;
        fp.supports_ple_ram = true;
        fp.drafter.max_neural_slots = 4;
        fp.drafter.choices = {
            spec::Placement{.format = weights::QuantFormat::int8,
                             .compact_tier = 1,
                             .device_bytes = 500 * k_mib,
                             .load_peak_bytes = 500 * k_mib,
                             .max_neural_slots = 4},
            spec::Placement{.format = weights::QuantFormat::int8,
                             .compact_tier = 0,
                             .device_bytes = 200 * k_mib,
                             .load_peak_bytes = 200 * k_mib,
                             .max_neural_slots = 4},
        };
        const std::array dev_tight{make_dev(0, 12, 3, false, false, true)};
        mem::PlanRequest req{};
        req.ctx = {mem::CtxMode::auto_fit, 16384};
        req.kv_format = kv::Format::fp8;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.has_drafter = true;
        req.vision_preference = gpu::VisionPreference::auto_pick;
        req.kv_host_mode = tier::HostMode::disabled;
        const mem::MemoryPlan full_plan = mem::plan(dev_tight, host, fp, req);
        SEPPIA_TEST_CHECK(full_plan.is_feasible);

        std::optional<mem::MemoryPlan> brute_best;
        for (const auto vp : {gpu::VisionPreference::resident, gpu::VisionPreference::dynamic,
                              gpu::VisionPreference::off}) {
            for (const std::size_t di : {std::size_t{0}, std::size_t{1}}) {
                mem::ModelFootprint single_fp = fp;
                single_fp.drafter.choices = {fp.drafter.choices[di]};
                mem::PlanRequest single_req = req;
                single_req.vision_preference = vp;
                mem::MemoryPlan cand = mem::plan(dev_tight, host, single_fp, single_req);
                if (!cand.is_feasible) continue;
                cand.selected.preference.profile_order = (vp == gpu::VisionPreference::off) ? 1u : 0u;
                cand.selected.preference.working_set_order = di;
                cand.selected.preference.vision_order =
                    (vp == gpu::VisionPreference::dynamic ? 1u : 0u);
                if (!brute_best || mem::outranks(cand.selected, brute_best->selected)) {
                    brute_best = std::move(cand);
                }
            }
        }
        SEPPIA_TEST_CHECK(brute_best.has_value());
        SEPPIA_TEST_EQ(full_plan.pool.kv.ctx_tokens, brute_best->pool.kv.ctx_tokens);
        SEPPIA_TEST_EQ(full_plan.vision_mode, brute_best->vision_mode);
        SEPPIA_TEST_EQ(full_plan.has_spilled_experts, brute_best->has_spilled_experts);
        SEPPIA_TEST_EQ(full_plan.drafter_placement->compact_tier,
                       brute_best->drafter_placement->compact_tier);
        if (full_plan.has_spilled_experts) {
            SEPPIA_TEST_EQ(full_plan.vision_mode, gpu::VisionMode::dynamic);
        }
    }

    {
        mem::ModelFootprint fp =
            make_moe_footprint(8, 64, 4, 2 * k_mib, 1200 * k_mib, 128 * k_mib);
        fp.num_layers = 8;
        fp.drafter.max_neural_slots = 4;
        fp.drafter.choices = {
            spec::Placement{.format = weights::QuantFormat::q4_0,
                            .host_codebooks = false,
                            .compact_tier = 1,
                            .device_bytes = 340 * k_mib,
                            .load_peak_bytes = 340 * k_mib,
                            .max_neural_slots = 4},
            spec::Placement{.format = weights::QuantFormat::q4_0,
                            .host_codebooks = true,
                            .compact_tier = 1,
                            .device_bytes = 212 * k_mib,
                            .load_peak_bytes = 212 * k_mib,
                            .max_neural_slots = 4},
        };
        const std::array dev_tight{make_dev(0, 12, 3, false, false, true)};
        mem::PlanRequest req{};
        req.ctx = {mem::CtxMode::auto_fit, 16384};
        req.kv_format = kv::Format::fp8;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.has_drafter = true;
        req.kv_host_mode = tier::HostMode::disabled;
        const mem::MemoryPlan p = mem::plan(dev_tight, host, fp, req);
        SEPPIA_TEST_CHECK(p.is_feasible);
        SEPPIA_TEST_CHECK(p.drafter_placement.has_value());
        SEPPIA_TEST_CHECK(!p.drafter_placement->host_codebooks);

        mem::PlanRequest tight_req = req;
        tight_req.ctx = {mem::CtxMode::fixed, 16384};
        fp.drafter.choices[0].device_bytes = 1500 * k_mib;
        fp.drafter.choices[0].load_peak_bytes = 1500 * k_mib;
        mem::ModelFootprint resident_only = fp;
        resident_only.drafter.choices = {fp.drafter.choices[0]};
        const mem::MemoryPlan p_res = mem::plan(dev_tight, host, resident_only, tight_req);
        const mem::MemoryPlan p_host = mem::plan(dev_tight, host, fp, tight_req);
        SEPPIA_TEST_CHECK(!p_res.is_feasible);
        SEPPIA_TEST_CHECK(p_host.is_feasible);
        SEPPIA_TEST_CHECK(p_host.drafter_placement.has_value());
        SEPPIA_TEST_CHECK(p_host.drafter_placement->host_codebooks);
    }

    {
        mem::ModelFootprint fp =
            make_moe_footprint(8, 64, 4, 2 * k_mib, 1200 * k_mib, 128 * k_mib);
        fp.num_layers = 8;
        fp.drafter.max_neural_slots = 4;
        fp.drafter.choices = {
            spec::Placement{.format = weights::QuantFormat::q4_0,
                            .host_codebooks = false,
                            .compact_tier = 1,
                            .device_bytes = 566 * k_mib,
                            .load_peak_bytes = 566 * k_mib,
                            .max_neural_slots = 4},
            spec::Placement{.format = weights::QuantFormat::q4_0,
                            .host_codebooks = false,
                            .compact_tier = -1,
                            .device_bytes = 339 * k_mib,
                            .load_peak_bytes = 339 * k_mib,
                            .max_neural_slots = 4},
        };
        const std::array dev_spilled{make_dev(0, 12, 3, false, false, true)};
        mem::PlanRequest req{};
        req.ctx = {mem::CtxMode::auto_fit, 16384};
        req.kv_format = kv::Format::fp8;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.has_drafter = true;
        req.kv_host_mode = tier::HostMode::disabled;
        const mem::MemoryPlan p = mem::plan(dev_spilled, host, fp, req);
        SEPPIA_TEST_CHECK(p.is_feasible);
        SEPPIA_TEST_CHECK(p.has_spilled_experts);
        SEPPIA_TEST_CHECK(p.drafter_placement.has_value());
        SEPPIA_TEST_EQ(p.drafter_placement->compact_tier, 1);
    }
}

void test_issue_690_sealkv_checkpoint_tail_pages() {
    mem::DeviceSnapshot dev = make_dev(0, 24, 23, false, false, true);
    dev.vmm_granularity_bytes = 2 * k_mib;
    const std::array<mem::DeviceSnapshot, 1> devs{dev};
    const mem::HostSnapshot host = make_host(64, 48, false);

    mem::ModelFootprint fp{};
    fp.num_layers = 40;
    fp.static_dense_bytes = 4 * k_gib;
    fp.prefill = {256 * k_mib, 256 * k_mib};
    fp.decode_scratch_bytes = 64 * k_mib;
    fp.bytes_per_slot_state = 16 * k_mib;
    fp.bytes_per_checkpoint = 4 * k_mib;
    fp.has_slot_checkpoints = true;
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::seal2)] = {16, 40 * k_kib, 2 * k_mib};
    fp.default_kv_format = kv::Format::seal2;

    const int tail_pages = kv::checkpoint_tail_pages(kv::Format::seal2, true, 16);
    SEPPIA_TEST_EQ(tail_pages, 15);

    for (int requested_ctx : {1048576, 1048336}) {
        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, requested_ctx};
        req.kv_format = kv::Format::seal2;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.pool_limits = mem::make_pool_limits(mem::PoolLimitsInput{
            .max_slots = 4,
            .recommended_max_slots = 4,
            .checkpoint_slots = 2,
            .requested_checkpoint_slots = 1,
            .cache_isolation_enabled = true,
        });
        const mem::MemoryPlan plan = mem::plan(devs, host, fp, req);
        SEPPIA_TEST_CHECK(plan.is_feasible);
        SEPPIA_TEST_EQ(plan.pool.kv.ctx_tokens, requested_ctx);
        const int expected_pages = (requested_ctx + 15) / 16 + tail_pages;
        SEPPIA_TEST_EQ(plan.pool.kv.reserved_pages, expected_pages);
        SEPPIA_TEST_EQ(plan.pool.kv.reserved_pages, expected_pages);
        SEPPIA_TEST_EQ(
            engine::max_prompt_tokens(plan.pool.kv.ctx_tokens, plan.pool.kv.reserved_pages, 16,
                                      kv::Format::seal2, plan.pool.checkpoint_slots > 0),
            requested_ctx - 1);
    }

    mem::DeviceSnapshot tight_dev = make_dev(0, 8, 6, false, false, true);
    tight_dev.vmm_granularity_bytes = 2 * k_mib;
    const std::array<mem::DeviceSnapshot, 1> tight_devs{tight_dev};
    mem::PlanRequest tight_req{};
    tight_req.ctx = mem::CtxLimit{mem::CtxMode::auto_fit, 1048576};
    tight_req.kv_format = kv::Format::seal2;
    tight_req.is_kv_format_explicit = true;
    tight_req.kv_grow = true;
    tight_req.pool_limits = mem::make_pool_limits(mem::PoolLimitsInput{
        .max_slots = 4,
        .recommended_max_slots = 4,
        .checkpoint_slots = 2,
        .requested_checkpoint_slots = 1,
        .cache_isolation_enabled = true,
    });
    const mem::MemoryPlan tight_plan = mem::plan(tight_devs, host, fp, tight_req);
    SEPPIA_TEST_CHECK(tight_plan.is_feasible);
    SEPPIA_TEST_CHECK(tight_plan.pool.kv.ctx_tokens < 1048576);
    const int expected_tight_tail = tight_plan.pool.checkpoint_slots > 0 ? tail_pages : 0;
    SEPPIA_TEST_EQ(tight_plan.pool.kv.tail_pages, expected_tight_tail);
    SEPPIA_TEST_EQ(tight_plan.pool.kv.reserved_pages,
                   (tight_plan.pool.kv.ctx_tokens + 15) / 16 + expected_tight_tail);
}

void test_issue_695_wddm_1m_int8_qwen4_dflash2_and_solo_spec() {
    mem::DeviceSnapshot dev = make_dev(0, 24, 23, true, false, true);
    dev.vmm_granularity_bytes = 2 * k_mib;
    const std::array<mem::DeviceSnapshot, 1> devs{dev};
    const mem::HostSnapshot host = make_host(128, 96, true);

    mem::ModelFootprint fp =
        make_moe_footprint(40, 256, 8, 1600 * k_kib, 2200 * k_mib, 256 * k_mib);
    fp.num_layers = 40;
    fp.embed_bytes = 800 * k_mib;
    fp.prefill = {384 * k_mib, 384 * k_mib};
    fp.decode_scratch_bytes = 96 * k_mib;
    fp.bytes_per_slot_state = 24 * k_mib;
    fp.bytes_per_checkpoint = 8 * k_mib;
    fp.bytes_per_verify_row = 2 * k_mib;
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::int8)] = {16, 160 * k_kib, 2 * k_mib};
    fp.default_kv_format = kv::Format::int8;
    fp.kv_resident = mem::KvResidentCapability{.supported = true, .min_resident_pages = 64};
    fp.drafter.max_neural_slots = 8;
    fp.drafter.neural_slot_bytes = 32 * k_mib;
    spec::Placement dpl{};
    dpl.format = weights::QuantFormat::int8;
    dpl.codebook_format = weights::QuantFormat::int8;
    dpl.max_neural_slots = 8;
    dpl.device_bytes = 640 * k_mib;
    dpl.load_peak_bytes = 640 * k_mib;
    dpl.neural_slot_bytes = 32 * k_mib;
    fp.drafter.choices = {dpl};

    mem::PlanRequest req{};
    req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 1048576};
    req.kv_format = kv::Format::int8;
    req.is_kv_format_explicit = true;
    req.kv_grow = true;
    req.is_embed_host = true;
    req.has_drafter = true;
    req.max_decode_m = 8;
    req.preferred_prefill_tokens = 12288;
    req.max_batch_slots = 1;
    req.is_max_batch_explicit = true;
    req.pool_limits = mem::make_pool_limits(mem::PoolLimitsInput{
        .max_slots = 64,
        .recommended_max_slots = 8,
        .checkpoint_slots = 4,
        .max_spec_verify_rows = 128,
        .requested_max_batch_slots = 1,
        .cache_isolation_enabled = true,
        .use_multi_slot_spec = true,
        .max_neural_slots = 8,
        .max_suffix_slots = 64,
        .auto_expand_slots = false,
        .use_drafter_placement_neural_cap = true,
    });

    const mem::MemoryPlan plan = mem::plan(devs, host, fp, req);
    SEPPIA_TEST_CHECK(plan.is_feasible);
    SEPPIA_TEST_EQ(plan.pool.max_slots, 1);
    SEPPIA_TEST_CHECK(plan.pool.max_spec_verify_rows >= 2);
    SEPPIA_TEST_CHECK(plan.pool.neural_slots >= 1);
    SEPPIA_TEST_CHECK(plan.cards[0].expert_slots_total > 0);

    LiveStats st{};
    st.vram_total_bytes = 24 * k_gib;
    st.vram_used_bytes = 14 * k_gib;
    st.moe_cache_live_slots = 112;
    st.moe_cache_max_slots = 256;
    st.moe_vram_used_bytes = 7 * k_gib;
    const MemoryMap map_live = engine::make_memory_map(engine::MemoryMapInput{
        .stats = &st,
        .plan = &plan,
        .device_index = 0,
    });
    const auto it_live = std::ranges::find(map_live.segments, "moe_cache", &MemorySegment::kind);
    SEPPIA_TEST_CHECK(it_live != map_live.segments.end());
    SEPPIA_TEST_EQ(it_live->used_bytes, uint64_t{7 * k_gib});
    SEPPIA_TEST_CHECK(it_live->reserved_bytes >= plan.cards[0].expert_vram_bytes);

    st.moe_vram_used_bytes = 0;
    const MemoryMap map_prop = engine::make_memory_map(engine::MemoryMapInput{
        .stats = &st,
        .plan = &plan,
        .device_index = 0,
    });
    const auto it_prop = std::ranges::find(map_prop.segments, "moe_cache", &MemorySegment::kind);
    SEPPIA_TEST_CHECK(it_prop != map_prop.segments.end());
    SEPPIA_TEST_EQ(it_prop->used_bytes,
                   mem::mul_div_floor(plan.cards[0].expert_vram_bytes, 112u, 256u));
}

void test_butcher_sealkv_ckpt0_post_capture_clamp_and_bounds() {
    struct SealKvStub final : models::Model {
        ModelConfig cfg = ModelConfig::qwen4_35b_a3b();
        gpu::Facts dev_facts{};
        gpu::Paths dev_paths{};
        weights::edit::Plan edit{};
        weights::Policy policy{};
        std::array<int, 1> widths{1};
        nn::BatchSpec spec{};
        int max_ctx = 65536;

        explicit SealKvStub(int max_slots, int ckpts, int page_tokens) {
            spec.max_slots = max_slots;
            spec.recommended_max_slots = max_slots;
            spec.page_tokens = page_tokens;
            spec.kv_page_bytes = 64 * k_kib;
            spec.checkpoint_slots = ckpts;
            info_.config = &cfg;
            info_.facts = dev_facts;
            info_.paths = dev_paths;
            info_.edit_plan = &edit;
            info_.resolved_policy = &policy;
            info_.model_hash = 0x690B07C4ULL;
            info_.family_name = "sealkv_stub";
            info_.default_model_id = "sealkv-stub";
            info_.vocab_size = cfg.vocab_size;
            info_.logits_row_stride = cfg.vocab_size;
            info_.max_ctx_tokens = max_ctx;
            info_.kv_format = kv::Format::seal4;
            info_.verify_widths = widths;
            info_.batch_spec = spec;
        }

        int resize_kv(const models::KvResizeRequest& req) override {
            if (req.mode == models::KvResizeMode::clamp_ctx && req.max_ctx_tokens > 0) {
                const int pt = std::max(1, spec.page_tokens);
                const int new_max_pages =
                    (req.max_ctx_tokens + pt - 1) / pt + std::max(0, req.tail_pages);
                max_ctx = std::min(max_ctx, req.max_ctx_tokens);
                spec.max_kv_pages = std::min(spec.max_kv_pages, new_max_pages);
                spec.mapped_kv_pages = std::min(spec.mapped_kv_pages, spec.max_kv_pages);
                info_.max_ctx_tokens = max_ctx;
                info_.batch_spec = spec;
            }
            return spec.mapped_kv_pages;
        }
        void init_batch_pool(const mem::PoolConfig& pool) override {
            const auto b = nn::resolve_elastic_ctx_bounds(pool, spec.page_tokens);
            max_ctx = b.reserved_ctx_tokens;
            spec.max_slots = pool.max_slots;
            spec.max_kv_pages = b.reserved_kv_pages;
            spec.mapped_kv_pages = b.initial_kv_pages;
            spec.checkpoint_slots = pool.checkpoint_slots;
            info_.max_ctx_tokens = max_ctx;
            info_.batch_spec = spec;
        }
        void warm_graphs(std::span<const int>, std::span<const int>, std::size_t = 0) override {}
        void reset_slot(int32_t) override {}
        void copy_slot(nn::SlotRef, nn::SlotRef) override {}
        nn::SlotSample sample_logits(const models::SampleRequest&) override { return {}; }
        nn::BatchOut step_batch(const nn::BatchRequest&) override { return {}; }
        const float* step_logits(std::span<const int32_t>, int) override { return nullptr; }
        void prefill(std::span<const models::PrefillRequest>, std::span<models::PrefillOut>,
                     spec::Drafter*) override {}
        spec::Stats run_spec_decode(const models::SpecRequest&,
                                    FunctionRef<bool(std::span<const int32_t>)>) override {
            return {};
        }
        void clear_caches(bool = false) override {}
    };

    // Finding 1: Tight-VRAM SealKV model where fit_pool_config drops checkpoint_slots to 0 must
    // drop checkpoint_tail_pages to 0 and bind cleanly into engine::bind_pool without throwing.
    {
        mem::ModelFootprint fp =
            make_moe_footprint(4, 32, 4, 2 * k_mib, 1200 * k_mib, 256 * k_mib);
        fp.has_slot_checkpoints = true;
        fp.bytes_per_slot_state = 16 * k_mib;
        fp.bytes_per_checkpoint = 600 * k_mib;
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::seal4)] = {16, 128 * k_kib, 0};
        fp.default_kv_format = kv::Format::seal4;

        const std::array<mem::DeviceSnapshot, 1> devs{make_dev(0, 24, 23, false, false, true)};
        const mem::HostSnapshot host = make_host(64, 48, false);

        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 4096};
        req.kv_format = kv::Format::seal4;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.is_embed_host = true;
        req.kv_host_mode = tier::HostMode::disabled;
        req.vram_budget_bytes = 2300 * k_mib;
        req.pool_limits = mem::PoolLimits{
            .max_slots = 4,
            .recommended_max_slots = 4,
            .target_active_slots = 1,
            .checkpoint_slots = 1,
            .target_checkpoint_slots = 1,
            .auto_expand_slots = true,
        };

        const mem::MemoryPlan plan = mem::plan(devs, host, fp, req);
        SEPPIA_TEST_CHECK(plan.is_feasible);
        SEPPIA_TEST_EQ(plan.pool.checkpoint_slots, 0);
        SEPPIA_TEST_EQ(plan.pool.kv.tail_pages, 0);
        const int base_pages = (plan.pool.kv.ctx_tokens + 15) / 16;
        SEPPIA_TEST_EQ(plan.pool.kv.reserved_pages, base_pages);
        SEPPIA_TEST_EQ(plan.pool.kv.reserved_pages, base_pages);

        SealKvStub stub(4, 1, 16);
        engine::bind_pool(stub, nullptr, plan.pool);
        engine::validate_bound_pool(stub, nullptr, plan.pool);
    }

    // Finding 2: Post-capture clamp on SealKV with active checkpoint preserves tail pages and
    // satisfies validate_bound_pool.
    {
        SealKvStub stub(4, 1, 16);
        mem::PoolConfig pool{};
        pool.max_slots = 1;
        pool.checkpoint_slots = 1;
        pool.kv.ctx_tokens = 16384;
        pool.prefill_chunk_tokens = 2048;
        pool.kv.tail_pages = 15;
        pool.kv.reserved_pages = (16384 / 16) + 15;
        pool.kv.initial_mapped_pages = 256;
        engine::bind_pool(stub, nullptr, pool);

        const bool clamped = engine::clamp_pool_to_pages(pool, kv::Format::seal4, 16, 515);
        SEPPIA_TEST_CHECK(clamped);
        SEPPIA_TEST_EQ(pool.kv.reserved_pages, 515);
        SEPPIA_TEST_EQ(pool.kv.tail_pages, 15);
        SEPPIA_TEST_EQ(pool.kv.ctx_tokens, 500 * 16);
        stub.clamp_max_ctx_tokens(pool.kv.ctx_tokens, pool.kv.tail_pages);
        SEPPIA_TEST_EQ(stub.batch_spec().max_kv_pages, 515);
        engine::validate_bound_pool(stub, nullptr, pool);
    }

    {
        mem::PoolConfig cfg{};
        cfg.kv.ctx_tokens = 0;
        cfg.kv.reserved_pages = 100;
        cfg.kv.initial_mapped_pages = 32;
        cfg.kv.tail_pages = 15;
        const auto b = nn::resolve_elastic_ctx_bounds(cfg, 16);
        SEPPIA_TEST_EQ(b.reserved_kv_pages, 100);
        SEPPIA_TEST_EQ(b.reserved_ctx_tokens, 85 * 16);
        SEPPIA_TEST_EQ(b.initial_kv_pages, 32);

        cfg.kv.reserved_pages = 15;
        cfg.kv.initial_mapped_pages = 15;
        SEPPIA_TEST_THROWS((void)nn::resolve_elastic_ctx_bounds(cfg, 16), std::invalid_argument);
    }

    {
        mem::PoolConfig pool{};
        pool.max_slots = 1;
        pool.checkpoint_slots = 1;
        pool.kv.ctx_tokens = 2048;
        pool.prefill_chunk_tokens = 128;
        pool.kv.tail_pages = 15;
        pool.kv.reserved_pages = 128 + 15;
        pool.kv.initial_mapped_pages = 8;

        const bool clamped = engine::clamp_pool_to_pages(pool, kv::Format::seal4, 16, 10);
        SEPPIA_TEST_CHECK(clamped);
        SEPPIA_TEST_EQ(pool.kv.reserved_pages, 16);
        SEPPIA_TEST_EQ(pool.kv.tail_pages, 15);
        SEPPIA_TEST_EQ(pool.kv.ctx_tokens, 16);
        const int max_prompt =
            engine::max_prompt_tokens(pool.kv.ctx_tokens, pool.kv.reserved_pages, 16,
                                      kv::Format::seal4, true);
        SEPPIA_TEST_EQ(max_prompt, 15);
        SEPPIA_TEST_EQ(max_prompt + 1, pool.kv.ctx_tokens);
    }

    {
        const mem::PoolGeometry tiny = mem::make_pool_geometry(mem::PoolGeometryInput{
            .ctx_tokens = 1,
            .page_tokens = 64,
            .floor_tokens = 1,
            .steady_tokens = 8192,
            .tail_pages = 15,
            .is_growing = true,
        });
        SEPPIA_TEST_CHECK(tiny.is_valid());
        SEPPIA_TEST_EQ(tiny.reserved_pages, 16);
        SEPPIA_TEST_EQ(tiny.usable_pages(), 1);
        SEPPIA_TEST_EQ(tiny.initial_mapped_pages, 1);
        SEPPIA_TEST_EQ(tiny.initial_mapped_tokens(), 1);

        mem::ChoiceRank hybrid_winner{};
        hybrid_winner.ctx_tokens = 65536;
        hybrid_winner.profile_order = 0;
        hybrid_winner.is_fully_resident = false;
        hybrid_winner.tier_order = 2;
        mem::ChoiceUpperBound elastic_gpu_ub{};
        elastic_gpu_ub.max_ctx_tokens = 65536;
        elastic_gpu_ub.min_profile_order = 0;
        elastic_gpu_ub.can_beat_protected_work = false;
        elastic_gpu_ub.can_be_fully_resident = false;
        elastic_gpu_ub.min_tier_order = 3;
        elastic_gpu_ub.can_promote_direct_elastic_gpu = true;
        SEPPIA_TEST_CHECK(mem::can_outrank(elastic_gpu_ub, hybrid_winner));
        elastic_gpu_ub.can_promote_direct_elastic_gpu = false;
        SEPPIA_TEST_CHECK(!mem::can_outrank(elastic_gpu_ub, hybrid_winner));
    }
}

void test_systemic_class_law3_four_tier_utilization_floors() {
    auto make_qwen4_fp = [](std::size_t expert_slab_bytes, std::size_t static_dense_bytes) {
        mem::ModelFootprint fp =
            make_moe_footprint(40, 256, 8, expert_slab_bytes, static_dense_bytes, 512 * k_mib);
        fp.num_layers = 40;
        fp.embed_bytes = 960 * k_mib;
        fp.supports_embed_host = true;
        fp.aux_mmap_bytes = 10988 * k_mib;
        fp.supports_ple_ram = true;
        fp.warm_graphs = models::qwen4::warm_graph_profile({.has_drafter = true});
        fp.prefill = {256 * k_mib, 450 * k_mib};
        fp.decode_scratch_bytes = 420 * k_mib;
        fp.has_slot_checkpoints = true;
        fp.bytes_per_slot_state = 63 * k_mib;
        fp.bytes_per_checkpoint = 63 * k_mib;
        fp.bytes_per_verify_row = 4 * k_mib;
        fp.default_kv_format = kv::Format::int8;
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::int8)] = {16, 128 * k_kib, 2 * k_mib};
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 160 * k_kib, 2 * k_mib};
        fp.drafter.max_neural_slots = 8;
        fp.drafter.neural_slot_bytes = 16 * k_mib;
        fp.drafter.choices = {
            spec::Placement{
                .format = weights::QuantFormat::int4,
                .compact_tier = 1,
                .device_bytes = 635 * k_mib,
                .load_peak_bytes = 635 * k_mib,
                .neural_slot_bytes = 16 * k_mib,
                .max_neural_slots = 8,
            },
            spec::Placement{
                .format = weights::QuantFormat::int4,
                .compact_tier = 0,
                .device_bytes = 527 * k_mib,
                .load_peak_bytes = 527 * k_mib,
                .neural_slot_bytes = 16 * k_mib,
                .max_neural_slots = 8,
            },
            spec::Placement{
                .format = weights::QuantFormat::int4,
                .compact_tier = -1,
                .device_bytes = 420 * k_mib,
                .load_peak_bytes = 420 * k_mib,
                .neural_slot_bytes = 16 * k_mib,
                .max_neural_slots = 8,
            },
        };
        return fp;
    };

    const mem::ModelFootprint fp_iq4 = make_qwen4_fp(1664 * k_kib, 1850 * k_mib);
    const mem::ModelFootprint fp_q4xl = make_qwen4_fp(2098 * k_kib, 2100 * k_mib);

    auto make_req = [](int ctx_tokens, int requested_batch,
                       std::optional<int> requested_ckpt, int pref_chunk,
                       std::optional<std::size_t> reserve = std::nullopt,
                       std::optional<std::size_t> budget = std::nullopt) {
        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, ctx_tokens};
        req.kv_format = kv::Format::int8;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.has_drafter = true;
        req.use_cuda_graphs = true;
        req.max_decode_m = 16;
        req.preferred_prefill_tokens = pref_chunk;
        req.kv_host_mode = tier::HostMode::disabled;
        req.vram_reserve_bytes = reserve;
        req.vram_budget_bytes = budget;
        if (requested_batch > 0) {
            req.max_batch_slots = requested_batch;
            req.is_max_batch_explicit = true;
        }
        req.pool_limits = mem::make_pool_limits(mem::PoolLimitsInput{
            .max_slots = 64,
            .recommended_max_slots = 32,
            .checkpoint_slots = 4,
            .max_spec_verify_rows = 128,
            .requested_max_batch_slots = requested_batch,
            .requested_checkpoint_slots = requested_ckpt,
            .cache_isolation_enabled = true,
            .use_multi_slot_spec = true,
            .max_neural_slots = 8,
            .max_suffix_slots = 64,
            .auto_expand_slots = requested_batch == 0,
            .use_drafter_placement_neural_cap = true,
        });
        return req;
    };

    auto min_planned_slots = [](const mem::MemoryPlan& plan) {
        int min_slots = 256;
        for (const auto& lp : plan.expert_layers) {
            min_slots = std::min(min_slots, lp.primary_vram_slots);
        }
        return min_slots;
    };

    auto total_planned_vram = [](const mem::CardAllocation& c) {
        return c.static_weights_bytes + c.expert_vram_bytes + c.kv_initial_mapped_bytes +
               c.scratch_and_graph_bytes;
    };

    {
        const mem::HostSnapshot host64 = make_host(64, 52, false);
        mem::DeviceSnapshot dev24 = make_dev(0, 24, 23, false, false, true);
        dev24.vmm_granularity_bytes = 2 * k_mib;
        const std::array<mem::DeviceSnapshot, 1> devs{dev24};

        const mem::MemoryPlan p681 =
            mem::plan(devs, host64, fp_iq4, make_req(131072, 0, std::nullopt, 4096));
        assert_plan_conservation(p681, devs, fp_iq4);
        SEPPIA_TEST_CHECK(p681.pool.max_slots >= 8);
        SEPPIA_TEST_CHECK(min_planned_slots(p681) >= 252);
        SEPPIA_TEST_CHECK(p681.drafter_placement.has_value());
        SEPPIA_TEST_EQ(p681.drafter_placement->compact_tier, 1);

        const std::size_t used_before_fill =
            p681.cards[0].static_weights_bytes + p681.cards[0].kv_initial_mapped_bytes +
            p681.cards[0].scratch_and_graph_bytes +
            static_cast<std::size_t>(40) * static_cast<std::size_t>(8) * (1664 * k_kib);
        const std::size_t to_full_direct =
            static_cast<std::size_t>(40) * static_cast<std::size_t>(248) * (1664 * k_kib);
        models::StartupElasticFillInput fill_in{};
        fill_in.use_cuda_graphs = true;
        fill_in.can_become_direct = true;
        fill_in.num_layers = 40;
        fill_in.has_drafter = true;
        fill_in.pool = p681.pool;
        fill_in.warm_graphs = fp_iq4.warm_graphs;
        fill_in.graph_pool_bytes = 640 * k_mib;
        fill_in.spent_graph_bytes = 640 * k_mib;
        fill_in.extra_resident_verify_pairs = 2;
        fill_in.bytes_to_full_direct = to_full_direct;
        fill_in.steady_primary_floor_bytes = mem::steady_floor_bytes(false, 24 * k_gib);
        fill_in.cur_free_bytes = mem::sat_sub(23 * k_gib, used_before_fill);
        fill_in.cur_owned_bytes = used_before_fill;
        const models::StartupElasticFillPlan fill_plan =
            models::plan_startup_elastic_fill(fill_in);
        SEPPIA_TEST_CHECK(fill_plan.allow_direct);

        const mem::MemoryPlan base_solo =
            mem::plan(devs, host64, fp_iq4, make_req(131072, 1, 0, 4096));
        assert_plan_conservation(base_solo, devs, fp_iq4);
        SEPPIA_TEST_EQ(base_solo.drafter_placement->compact_tier, 1);
        const std::size_t tight_cap = total_planned_vram(base_solo.cards[0]) + 32 * k_mib;

        const mem::MemoryPlan p703_implicit =
            mem::plan(devs, host64, fp_iq4,
                      make_req(131072, 1, std::nullopt, 4096, std::size_t{0}, tight_cap));
        assert_plan_conservation(p703_implicit, devs, fp_iq4);
        SEPPIA_TEST_CHECK(p703_implicit.drafter_placement.has_value());
        SEPPIA_TEST_EQ(p703_implicit.drafter_placement->compact_tier, 1);
        SEPPIA_TEST_EQ(p703_implicit.pool.max_slots, 1);

        const mem::MemoryPlan p703_explicit =
            mem::plan(devs, host64, fp_iq4,
                      make_req(131072, 1, 1, 4096, std::size_t{0}, tight_cap));
        assert_plan_conservation(p703_explicit, devs, fp_iq4);
        SEPPIA_TEST_EQ(p703_explicit.pool.checkpoint_slots, 1);
    }

    {
        const mem::HostSnapshot host64_win = make_host(64, 52, true);
        mem::DeviceSnapshot dev24_wddm = make_dev(0, 24, 23, true, false, true);
        dev24_wddm.nvml_free_bytes = 23 * k_gib;
        dev24_wddm.cuda_free_bytes = 16 * k_gib;
        dev24_wddm.has_nvml_free = true;
        dev24_wddm.vmm_granularity_bytes = 2 * k_mib;
        const std::array<mem::DeviceSnapshot, 1> devs{dev24_wddm};

        struct WddmFlagCase {
            std::optional<std::size_t> reserve;
            std::optional<std::size_t> budget;
        };
        const std::array<WddmFlagCase, 3> cases{{
            {std::nullopt, std::nullopt},
            {1280 * k_mib, std::nullopt},
            {768 * k_mib, 23 * k_gib},
        }};
        for (const WddmFlagCase& c : cases) {
            const mem::MemoryPlan p704 = mem::plan(
                devs, host64_win, fp_iq4, make_req(131072, 0, std::nullopt, 4096, c.reserve, c.budget));
            assert_plan_conservation(p704, devs, fp_iq4);
            SEPPIA_TEST_CHECK(min_planned_slots(p704) >= 230);
            const std::size_t used = total_planned_vram(p704.cards[0]);
            SEPPIA_TEST_CHECK(used * 100u >= (24 * k_gib) * 85u);
        }

        const mem::MemoryPlan p717 =
            mem::plan(devs, host64_win, fp_q4xl, make_req(131072, 1, std::nullopt, 4096));
        assert_plan_conservation(p717, devs, fp_q4xl);
        SEPPIA_TEST_CHECK(min_planned_slots(p717) >= 200);
    }

    for (const bool is_wddm : {false, true}) {
        const mem::HostSnapshot host64 = make_host(64, 52, is_wddm);
        mem::DeviceSnapshot dev32 = make_dev(0, 32, 31, is_wddm, false, true);
        dev32.facts.cc_major = 12;
        dev32.facts.cc_minor = 0;
        dev32.nvml_free_bytes = 31 * k_gib;
        dev32.cuda_free_bytes = is_wddm ? 24 * k_gib : 31 * k_gib;
        dev32.has_nvml_free = true;
        dev32.vmm_granularity_bytes = 2 * k_mib;
        const std::array<mem::DeviceSnapshot, 1> devs{dev32};

        const mem::MemoryPlan p5090 =
            mem::plan(devs, host64, fp_iq4, make_req(131072, 0, std::nullopt, 8192));
        assert_plan_conservation(p5090, devs, fp_iq4);
        SEPPIA_TEST_EQ(min_planned_slots(p5090), 256);
        SEPPIA_TEST_CHECK(p5090.drafter_placement.has_value());
        SEPPIA_TEST_EQ(p5090.drafter_placement->compact_tier, 1);
        SEPPIA_TEST_CHECK(p5090.pool.checkpoint_slots >= 1);
        SEPPIA_TEST_CHECK(p5090.pool.max_slots >= 16);
    }

    {
        const mem::HostSnapshot host128 = make_host(128, 108, false);
        mem::DeviceSnapshot dev96 = make_dev(0, 96, 94, false, false, true);
        dev96.facts.cc_major = 12;
        dev96.facts.cc_minor = 0;
        dev96.vmm_granularity_bytes = 2 * k_mib;
        const std::array<mem::DeviceSnapshot, 1> devs{dev96};

        const mem::MemoryPlan p6000 =
            mem::plan(devs, host128, fp_q4xl, make_req(131072, 0, std::nullopt, 16384));
        assert_plan_conservation(p6000, devs, fp_q4xl);
        SEPPIA_TEST_CHECK(!p6000.has_spilled_experts);
        SEPPIA_TEST_EQ(p6000.expert_backing, mem::ExpertBacking::none);
        SEPPIA_TEST_CHECK(!p6000.expert_layers.empty() && !p6000.expert_layers[0].is_elastic);
        SEPPIA_TEST_CHECK(p6000.drafter_placement.has_value());
        SEPPIA_TEST_EQ(p6000.drafter_placement->compact_tier, 1);
        SEPPIA_TEST_CHECK(p6000.pool.checkpoint_slots >= 1);
        SEPPIA_TEST_EQ(p6000.pool.prefill_chunk_tokens, 16384);
        SEPPIA_TEST_EQ(p6000.pool.max_slots, 32);
    }
}

void test_dflash2_compact_and_vram_codebooks_rank_above_partial_moe_slots() {
    const mem::HostSnapshot host = make_host(64, 48, false);
    mem::ModelFootprint fp =
        make_moe_footprint(40, 256, 8, 1750 * k_kib, 1400 * k_mib, 256 * k_mib);
    fp.num_layers = 40;
    fp.prefill = {256 * k_mib, 256 * k_mib};
    fp.decode_scratch_bytes = 128 * k_mib;
    fp.bytes_per_slot_state = 64 * k_mib;
    fp.bytes_per_checkpoint = 64 * k_mib;
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 160 * k_kib, 0};
    fp.default_kv_format = kv::Format::fp8;
    fp.drafter.max_neural_slots = 4;
    fp.drafter.choices = {
        spec::Placement{
            .format = weights::QuantFormat::int8,
            .host_codebooks = false,
            .compact_tier = 0,
            .device_bytes = 560 * k_mib,
            .load_peak_bytes = 560 * k_mib,
            .neural_slot_bytes = 32 * k_mib,
            .max_neural_slots = 4,
        },
        spec::Placement{
            .format = weights::QuantFormat::int8,
            .host_codebooks = true,
            .compact_tier = -1,
            .device_bytes = 260 * k_mib,
            .load_peak_bytes = 260 * k_mib,
            .neural_slot_bytes = 32 * k_mib,
            .max_neural_slots = 4,
        },
    };

    mem::PlanRequest req{};
    req.ctx = {mem::CtxMode::fixed, 131072};
    req.kv_format = kv::Format::fp8;
    req.is_kv_format_explicit = true;
    req.kv_grow = true;
    req.has_drafter = true;
    req.vision_preference = gpu::VisionPreference::off;
    req.kv_host_mode = tier::HostMode::disabled;
    req.pool_limits = mem::PoolLimits{
        .max_slots = 2,
        .recommended_max_slots = 2,
        .target_active_slots = 2,
        .checkpoint_slots = 1,
        .target_checkpoint_slots = 1,
        .max_spec_verify_rows = 32,
        .max_neural_slots = 2,
        .auto_expand_slots = false,
        .use_multi_slot_spec = true,
        .use_drafter_placement_neural_cap = true,
    };

    const std::array dev_partial{make_dev(0, 24, 15, false, false, true)};
    const mem::MemoryPlan p_partial = mem::plan(dev_partial, host, fp, req);
    SEPPIA_TEST_CHECK(p_partial.is_feasible);
    SEPPIA_TEST_CHECK(p_partial.has_spilled_experts);
    SEPPIA_TEST_CHECK(p_partial.drafter_placement.has_value());
    SEPPIA_TEST_EQ(p_partial.drafter_placement->compact_tier, 0);
    SEPPIA_TEST_CHECK(!p_partial.drafter_placement->host_codebooks);
}

}  // namespace

void test_m5_dual_dispatch_graphs_monotonic_and_high_vram_parity() {
    mem::ModelFootprint fp =
        make_moe_footprint(40, 256, 8, 1760 * k_kib, 2400 * k_mib, 480 * k_mib);
    fp.embed_bytes = 512 * k_mib;
    fp.supports_embed_host = true;
    fp.supports_cpu_miss_compute = true;
    fp.supports_nvme_experts = false;
    fp.supports_tier_parking = true;
    fp.num_layers = 40;
    fp.decode_scratch_bytes = 256 * k_mib;
    fp.warm_graphs = models::qwen4::warm_graph_profile({
        .has_drafter = true,
        .record_taps = true,
        .use_trees = true,
        .has_sparse_attn = true,
    });
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 164 * k_kib, 0};
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::seal2)] = {16, 48 * k_kib, 16 * k_mib};
    fp.default_kv_format = kv::Format::fp8;

    mem::DeviceSnapshot dev24 = make_dev(0, 24, 23, false, false, true);
    dev24.cuda_free_bytes = 22 * k_gib + 512 * k_mib;
    dev24.vmm_granularity_bytes = 2 * k_mib;
    const std::array<mem::DeviceSnapshot, 1> devs24{dev24};

    mem::HostSnapshot host = make_host(128, 96, false);
    host.supports_avx2 = true;
    host.usable_physical_cores = 16;

    mem::PlanRequest req{};
    req.ctx = mem::CtxLimit{mem::CtxMode::auto_fit, 1048576};
    req.kv_format = kv::Format::seal2;
    req.is_kv_format_explicit = true;
    req.kv_grow = true;
    req.use_cuda_graphs = true;
    req.has_drafter = true;
    req.is_embed_host = true;
    req.kv_host_mode = tier::HostMode::disabled;
    req.spill_mode = SpillMode::gpu;
    req.pool_limits = mem::make_pool_limits(mem::PoolLimitsInput{
        .max_slots = 8,
        .recommended_max_slots = 4,
        .checkpoint_slots = 1,
        .max_spec_verify_rows = 128,
        .max_neural_slots = 4,
        .auto_expand_slots = true,
    });

    int prev_slots = 0;
    for (const double gb : {18.0, 19.0, 20.0, 21.0, 21.5, 22.0, 22.5, 23.0, 23.5, 24.0}) {
        mem::PlanRequest r = req;
        r.vram_budget_bytes = static_cast<std::size_t>(gb * static_cast<double>(k_gib));
        const mem::MemoryPlan p = mem::plan(devs24, host, fp, r);
        SEPPIA_TEST_CHECK(p.is_feasible);
        SEPPIA_TEST_CHECK(p.cards[0].expert_slots_total >= prev_slots);
        prev_slots = p.cards[0].expert_slots_total;
        if (gb >= 23.5) {
            SEPPIA_TEST_EQ(p.cards[0].expert_slots_total, 40 * 256);
            SEPPIA_TEST_CHECK(!p.has_spilled_experts);
        }
    }

    for (const std::size_t vram_gib : {std::size_t{80}, std::size_t{96}}) {
        mem::DeviceSnapshot dev_hi = make_dev(0, vram_gib, vram_gib - 2, false, false, true);
        dev_hi.vmm_granularity_bytes = 2 * k_mib;
        const std::array<mem::DeviceSnapshot, 1> devs_hi{dev_hi};
        const mem::MemoryPlan p_hi = mem::plan(devs_hi, host, fp, req);
        SEPPIA_TEST_CHECK(p_hi.is_feasible);
        SEPPIA_TEST_EQ(p_hi.cards[0].expert_slots_total, 40 * 256);
        SEPPIA_TEST_CHECK(!p_hi.has_spilled_experts);
        SEPPIA_TEST_EQ(p_hi.pool.max_slots, 4);
        SEPPIA_TEST_CHECK(!p_hi.expert_layers[0].is_elastic);
        const std::size_t single_g = mem::prepare_graph_bytes(
            40, true, true, p_hi.pool, fp.warm_graphs, {.dual_dispatch = false});
        SEPPIA_TEST_CHECK(p_hi.cards[0].scratch_and_graph_bytes >= single_g);
    }

    mem::PoolConfig q4_pool{};
    q4_pool.max_slots = 2;
    q4_pool.max_spec_verify_rows = 48;
    q4_pool.neural_slots = 2;
    const std::size_t q4_single_graph_bytes = mem::prepare_graph_bytes(
        40, true, true, q4_pool, fp.warm_graphs, {.dual_dispatch = false});
    const std::size_t q4_dual_graph_bytes = mem::prepare_graph_bytes(
        40, true, true, q4_pool, fp.warm_graphs, {.dual_dispatch = true});
    SEPPIA_TEST_CHECK(q4_single_graph_bytes >= 512 * k_mib);
    SEPPIA_TEST_CHECK(q4_dual_graph_bytes > q4_single_graph_bytes);

    const models::Family* ink_fam = models::find_family(models::ArchFamily::inkling2);
    SEPPIA_TEST_CHECK(ink_fam != nullptr);
    models::FootprintProbeInput ink_in{};
    ink_in.config = ink_fam->default_config();
    ink_in.profile.prefill_chunk_tokens = 2048;
    const mem::ModelFootprint ink_fp_base = ink_fam->probe_footprint(ink_in);
    ink_in.has_drafter = true;
    const mem::ModelFootprint ink_fp_draft = ink_fam->probe_footprint(ink_in);
    SEPPIA_TEST_EQ(ink_fp_base.warm_graphs.graph_layers, 48);
    SEPPIA_TEST_EQ(ink_fp_draft.warm_graphs.graph_layers, 48);
    mem::PoolConfig a5_pool{};
    a5_pool.max_slots = 14;
    a5_pool.max_spec_verify_rows = 0;
    const std::size_t a5_base_graph_bytes = mem::prepare_graph_bytes(
        24, true, false, a5_pool, ink_fp_base.warm_graphs, {.dual_dispatch = false});
    mem::PoolConfig a5_draft_pool = a5_pool;
    a5_draft_pool.max_spec_verify_rows = 48;
    a5_draft_pool.neural_slots = 8;
    const std::size_t a5_draft_graph_bytes = mem::prepare_graph_bytes(
        24, true, true, a5_draft_pool, ink_fp_draft.warm_graphs, {.dual_dispatch = false});
    SEPPIA_TEST_CHECK(a5_base_graph_bytes >= 110 * k_mib);
    SEPPIA_TEST_EQ(a5_base_graph_bytes,
                   mem::k_prepare_graph_context_baseline_bytes +
                       std::size_t{48} * mem::count_warm_graphs(ink_fp_base.warm_graphs, a5_pool, false) *
                           mem::k_prepare_graph_per_layer_per_graph_bytes);
    SEPPIA_TEST_CHECK(a5_draft_graph_bytes > a5_base_graph_bytes);
}

void test_dynamic_vision_pin_dual_dispatch_and_tight_12g_ple_regimes() {
    {
        mem::ModelFootprint fp{};
        fp.num_layers = 4;
        fp.static_dense_bytes = 2 * k_gib;
        fp.embed_bytes = 256 * k_mib;
        fp.lm_head_bytes = 256 * k_mib;
        fp.decode_scratch_bytes = 128 * k_mib;
        fp.prefill = mem::WorkingSet{256 * k_mib};
        fp.vision_bytes = 512 * k_mib;
        fp.vision_dynamic_peak_bytes = 512 * k_mib;
        fp.supports_tier_parking = true;
        fp.default_kv_format = kv::Format::fp8;
        for (std::size_t i = 0; i < kv::k_format_count; ++i) fp.kv_fallback[i] = kv::Format::fp8;
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 256 * k_kib, 0};
        for (int l = 0; l < 4; ++l) {
            fp.moe_layers.push_back(mem::LayerExpertFootprint{
                .layer = l, .experts = 16, .top_k = 2, .expert_slab_bytes = 64 * k_mib});
        }

        mem::DeviceSnapshot dev = make_dev(0, 16, 15, false, false, true);
        dev.vmm_granularity_bytes = 2 * k_mib;
        const std::array<mem::DeviceSnapshot, 1> devs{dev};
        const mem::HostSnapshot host = make_host(16, 6);

        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 32768};
        req.kv_format = kv::Format::fp8;
        req.kv_grow = true;
        req.vision_preference = gpu::VisionPreference::dynamic;
        req.kv_host_mode = tier::HostMode::auto_size;

        const mem::MemoryPlan p_dyn = mem::plan(devs, host, fp, req);
        SEPPIA_TEST_CHECK(p_dyn.is_feasible);
        SEPPIA_TEST_EQ(p_dyn.vision_mode, gpu::VisionMode::dynamic);

        mem::ModelFootprint fp_no_vis = fp;
        fp_no_vis.vision_bytes = 0;
        fp_no_vis.vision_dynamic_peak_bytes = 0;
        req.vision_preference = gpu::VisionPreference::off;
        const mem::MemoryPlan p_off = mem::plan(devs, host, fp_no_vis, req);
        SEPPIA_TEST_CHECK(p_off.is_feasible);
        SEPPIA_TEST_CHECK(p_dyn.host_kv_budget_bytes < p_off.host_kv_budget_bytes);
    }

    {
        mem::ModelFootprint fp{};
        fp.num_layers = 40;
        fp.static_dense_bytes = 2600 * k_mib;
        fp.embed_bytes = 900 * k_mib;
        fp.lm_head_bytes = 400 * k_mib;
        fp.decode_scratch_bytes = 320 * k_mib;
        fp.prefill = mem::WorkingSet{320 * k_mib, 640 * k_mib};
        fp.aliases_prefill_decode_scratch = true;
        fp.supports_embed_host = true;
        fp.supports_tier_parking = true;
        fp.has_slot_checkpoints = true;
        fp.bytes_per_slot_state = 24 * k_mib;
        fp.bytes_per_checkpoint = 24 * k_mib;
        fp.bytes_per_verify_row = 4 * k_mib;
        fp.default_kv_format = kv::Format::fp8;
        for (std::size_t i = 0; i < kv::k_format_count; ++i) fp.kv_fallback[i] = kv::Format::fp8;
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 160 * k_kib, 0};
        fp.warm_graphs = models::qwen4::warm_graph_profile(
            {.has_drafter = true, .record_taps = true, .use_trees = true, .has_sparse_attn = true});
        fp.drafter.storage = mem::WorkingSet{500 * k_mib, 900 * k_mib};
        fp.drafter.choices = {
            spec::Placement{.format = weights::QuantFormat::bf16,
                            .compact_tier = 1,
                            .device_bytes = 900 * k_mib,
                            .load_peak_bytes = 900 * k_mib},
            spec::Placement{.format = weights::QuantFormat::bf16,
                            .compact_tier = 0,
                            .device_bytes = 500 * k_mib,
                            .load_peak_bytes = 500 * k_mib},
        };
        fp.moe_layers.reserve(40);
        for (int l = 0; l < 40; ++l) {
            fp.moe_layers.push_back(mem::LayerExpertFootprint{
                .layer = l, .experts = 256, .top_k = 8, .expert_slab_bytes = 1400 * k_kib});
        }

        mem::DeviceSnapshot dev = make_dev(0, 24, 24, false, false, true);
        dev.vmm_granularity_bytes = 2 * k_mib;
        const std::array<mem::DeviceSnapshot, 1> devs{dev};
        const mem::HostSnapshot host = make_host(64, 48);

        mem::PoolLimits pl{};
        pl.max_slots = 4;
        pl.recommended_max_slots = 4;
        pl.checkpoint_slots = 2;
        pl.target_active_slots = 1;
        pl.target_checkpoint_slots = 1;
        pl.max_spec_verify_rows = 48;
        pl.max_neural_slots = 4;
        pl.max_suffix_slots = 4;
        pl.auto_expand_slots = true;

        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 65536};
        req.kv_format = kv::Format::fp8;
        req.kv_grow = true;
        req.has_drafter = true;
        req.use_cuda_graphs = true;
        req.pool_limits = pl;

        bool prev_embed_host = true;
        int prev_compact_tier = 0;
        for (const double gb : {21.5, 22.0, 22.5, 23.0, 23.5, 24.0}) {
            mem::PlanRequest r = req;
            r.vram_budget_bytes = static_cast<std::size_t>(gb * static_cast<double>(k_gib));
            const mem::MemoryPlan p = mem::plan(devs, host, fp, r);
            SEPPIA_TEST_CHECK(p.is_feasible);
            SEPPIA_TEST_CHECK(p.drafter_placement.has_value());
            if (!prev_embed_host) {
                SEPPIA_TEST_CHECK(!p.is_embed_host);
            }
            if (prev_compact_tier > 0) {
                SEPPIA_TEST_CHECK(p.drafter_placement->compact_tier >= prev_compact_tier);
            }
            prev_embed_host = p.is_embed_host;
            prev_compact_tier = p.drafter_placement->compact_tier;
        }
    }

    {
        mem::ModelFootprint fp{};
        fp.num_layers = 40;
        fp.static_dense_bytes = 2200 * k_mib;
        fp.embed_bytes = 700 * k_mib;
        fp.lm_head_bytes = 400 * k_mib;
        fp.vision_bytes = 440 * k_mib;
        fp.vision_dynamic_peak_bytes = 440 * k_mib;
        fp.decode_scratch_bytes = 256 * k_mib;
        fp.prefill = mem::WorkingSet{256 * k_mib, 512 * k_mib};
        fp.aliases_prefill_decode_scratch = true;
        fp.aux_mmap_bytes = 11000 * k_mib;
        fp.supports_ple_ram = true;
        fp.supports_embed_host = true;
        fp.supports_tier_parking = true;
        fp.has_slot_checkpoints = true;
        fp.bytes_per_slot_state = 16 * k_mib;
        fp.bytes_per_checkpoint = 16 * k_mib;
        fp.bytes_per_verify_row = 4 * k_mib;
        fp.default_kv_format = kv::Format::fp8;
        for (std::size_t i = 0; i < kv::k_format_count; ++i) fp.kv_fallback[i] = kv::Format::fp8;
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 160 * k_kib, 0};
        fp.warm_graphs = models::qwen4::warm_graph_profile(
            {.has_drafter = true, .record_taps = true, .use_trees = true, .has_sparse_attn = true});
        fp.drafter.storage = mem::WorkingSet{500 * k_mib, 500 * k_mib};
        fp.moe_layers.reserve(40);
        for (int l = 0; l < 40; ++l) {
            fp.moe_layers.push_back(mem::LayerExpertFootprint{
                .layer = l, .experts = 256, .top_k = 8, .expert_slab_bytes = 1704 * k_kib});
        }

        mem::DeviceSnapshot dev12 = make_dev(0, 12, 12, false, false, true);
        dev12.vmm_granularity_bytes = 2 * k_mib;
        const std::array<mem::DeviceSnapshot, 1> devs12{dev12};

        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 32768};
        req.kv_format = kv::Format::fp8;
        req.kv_grow = true;
        req.has_drafter = true;
        req.use_cuda_graphs = true;
        req.vision_preference = gpu::VisionPreference::dynamic;
        req.ple_io = PleIoPreference::auto_pick;
        req.vram_budget_bytes = 12 * k_gib;

        const auto layer_stats = [](const mem::MemoryPlan& p) {
            int min_slots = 256;
            int static_256 = 0;
            for (const auto& lp : p.expert_layers) {
                min_slots = std::min(min_slots, lp.primary_vram_slots);
                if (!lp.is_elastic && lp.primary_vram_slots == 256) ++static_256;
            }
            return std::pair{min_slots, static_256};
        };

        const mem::HostSnapshot host38 = make_host(38, 34);
        const mem::MemoryPlan p38 = mem::plan(devs12, host38, fp, req);
        SEPPIA_TEST_CHECK(p38.is_feasible);
        SEPPIA_TEST_EQ(p38.resolved_ple_io, PleIoPreference::ram);
        const auto [min38, static38] = layer_stats(p38);
        SEPPIA_TEST_EQ(static38, 0);
        SEPPIA_TEST_CHECK(min38 >= 100);

        const mem::HostSnapshot host36 = make_host(36, 30);
        const mem::MemoryPlan p36 = mem::plan(devs12, host36, fp, req);
        SEPPIA_TEST_CHECK(p36.is_feasible);
        SEPPIA_TEST_EQ(p36.resolved_ple_io, PleIoPreference::ram);
        const auto [min36, static36] = layer_stats(p36);
        SEPPIA_TEST_CHECK(static36 > 0);
        SEPPIA_TEST_CHECK(min36 * 4 >= min38 * 3);

        const mem::HostSnapshot host24 = make_host(64, 24);
        const mem::MemoryPlan p24 = mem::plan(devs12, host24, fp, req);
        SEPPIA_TEST_CHECK(p24.is_feasible);
        SEPPIA_TEST_EQ(p24.resolved_ple_io, PleIoPreference::mmap);
        const auto [min24, static24] = layer_stats(p24);
        SEPPIA_TEST_EQ(static24, 0);
        SEPPIA_TEST_CHECK(min24 >= 100);
    }
}

void test_candidate_warm_graph_pricing_dual_dispatch_and_qwen35_mtp() {
    const mem::PoolConfig verify_pool{
        .max_slots = 4,
        .kv = {.ctx_tokens = 8192, .reserved_pages = 512, .initial_mapped_pages = 512},
        .max_spec_verify_rows = 48,
        .neural_slots = 4,
    };

    const mem::WarmGraphProfile q35_prof = models::qwen35::warm_graph_profile({
        .has_drafter = true,
        .record_taps = false,
        .use_trees = false,
    });
    SEPPIA_TEST_CHECK(q35_prof.extra_verify_solo_gpu_embed_graphs > 0);
    SEPPIA_TEST_CHECK(q35_prof.solo_requires_unsealed_kv);

    const std::size_t q35_gpu_unsealed = mem::count_warm_graphs(
        q35_prof, verify_pool, true, {.embed_on_host = false, .kv_is_sealed = false});
    const std::size_t q35_host_unsealed = mem::count_warm_graphs(
        q35_prof, verify_pool, true, {.embed_on_host = true, .kv_is_sealed = false});
    const std::size_t q35_gpu_sealed = mem::count_warm_graphs(
        q35_prof, verify_pool, true, {.embed_on_host = false, .kv_is_sealed = true});
    SEPPIA_TEST_EQ(q35_gpu_unsealed,
                   q35_host_unsealed +
                       static_cast<std::size_t>(q35_prof.extra_verify_solo_gpu_embed_graphs));
    SEPPIA_TEST_EQ(q35_gpu_sealed, q35_host_unsealed);

    const std::size_t q35_gpu_bytes = mem::prepare_graph_bytes(
        40, true, true, verify_pool, q35_prof,
        {.dual_dispatch = false, .embed_on_host = false, .kv_is_sealed = false});
    const std::size_t q35_host_bytes = mem::prepare_graph_bytes(
        40, true, true, verify_pool, q35_prof,
        {.dual_dispatch = false, .embed_on_host = true, .kv_is_sealed = false});
    SEPPIA_TEST_CHECK(q35_gpu_bytes > q35_host_bytes);

    const mem::WarmGraphProfile mg_prof = models::muse_glimmer::warm_graph_profile({
        .has_drafter = true,
        .record_taps = true,
        .use_trees = true,
    });
    SEPPIA_TEST_CHECK(mg_prof.extra_verify_solo_gpu_embed_graphs > 0);
    SEPPIA_TEST_CHECK(!mg_prof.solo_requires_unsealed_kv);
    SEPPIA_TEST_CHECK(
        mem::count_warm_graphs(mg_prof, verify_pool, true,
                               {.embed_on_host = false, .kv_is_sealed = true}) >
        mem::count_warm_graphs(mg_prof, verify_pool, true,
                               {.embed_on_host = true, .kv_is_sealed = true}));

    const mem::WarmGraphProfile nc_prof = models::nemochonk::warm_graph_profile({
        .has_drafter = true,
        .record_taps = true,
        .has_sparse_attn = true,
    });
    SEPPIA_TEST_CHECK(nc_prof.extra_verify_solo_gpu_embed_graphs > 0);
    SEPPIA_TEST_CHECK(
        mem::count_warm_graphs(nc_prof, verify_pool, true,
                               {.embed_on_host = false, .kv_is_sealed = false}) >
        mem::count_warm_graphs(nc_prof, verify_pool, true,
                               {.embed_on_host = true, .kv_is_sealed = false}));

    const models::Family* q35_fam = models::find_family(models::ArchFamily::qwen35);
    SEPPIA_TEST_CHECK(q35_fam != nullptr);
    models::FootprintProbeInput q35_in{};
    q35_in.config = q35_fam->default_config();
    q35_in.config.has_mtp = true;
    q35_in.facts.vram_bytes = 24 * k_gib;
    q35_in.facts.has_fp8 = true;
    q35_in.profile.ctx = mem::CtxLimit{mem::CtxMode::fixed, 8192};
    q35_in.has_drafter = false;
    const mem::ModelFootprint q35_no_draft = q35_fam->probe_footprint(q35_in);
    q35_in.has_drafter = true;
    const mem::ModelFootprint q35_with_draft = q35_fam->probe_footprint(q35_in);
    const mem::WarmGraphProfile q35_tree_prof = models::qwen35::warm_graph_profile({
        .has_drafter = true,
        .record_taps = true,
        .use_trees = true,
    });
    SEPPIA_TEST_EQ(q35_with_draft.warm_graphs.extra_verify_solo_gpu_embed_graphs,
                   q35_tree_prof.extra_verify_solo_gpu_embed_graphs);
    SEPPIA_TEST_CHECK(q35_with_draft.warm_graphs.solo_requires_unsealed_kv);
    SEPPIA_TEST_EQ(q35_no_draft.warm_graphs.extra_verify_solo_gpu_embed_graphs, 0);

    mem::ModelFootprint fp =
        make_moe_footprint(40, 256, 8, 1760 * k_kib, 2400 * k_mib, 480 * k_mib);
    fp.embed_bytes = 512 * k_mib;
    fp.supports_embed_host = true;
    fp.supports_cpu_miss_compute = true;
    fp.supports_tier_parking = true;
    fp.num_layers = 40;
    fp.decode_scratch_bytes = 256 * k_mib;
    fp.warm_graphs = models::qwen4::warm_graph_profile({
        .has_drafter = true,
        .record_taps = true,
        .use_trees = true,
        .has_sparse_attn = true,
    });
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 164 * k_kib, 0};
    fp.default_kv_format = kv::Format::fp8;

    mem::DeviceSnapshot dev24 = make_dev(0, 24, 23, false, false, true);
    dev24.vmm_granularity_bytes = 2 * k_mib;
    const std::array<mem::DeviceSnapshot, 1> devs24{dev24};
    mem::HostSnapshot host = make_host(128, 96, false);
    host.supports_avx2 = true;
    host.usable_physical_cores = 16;

    mem::PlanRequest req{};
    req.ctx = mem::CtxLimit{mem::CtxMode::auto_fit, 1048576};
    req.kv_format = kv::Format::fp8;
    req.is_kv_format_explicit = true;
    req.kv_grow = true;
    req.use_cuda_graphs = true;
    req.has_drafter = true;
    req.is_embed_host = true;
    req.kv_host_mode = tier::HostMode::disabled;
    req.spill_mode = SpillMode::gpu;
    req.pool_limits = mem::make_pool_limits(mem::PoolLimitsInput{
        .max_slots = 4,
        .recommended_max_slots = 4,
        .checkpoint_slots = 1,
        .max_spec_verify_rows = 48,
        .max_neural_slots = 4,
        .auto_expand_slots = true,
    });
    const mem::MemoryPlan elastic_plan = mem::plan(devs24, host, fp, req);
    SEPPIA_TEST_CHECK(elastic_plan.is_feasible);
    if (!elastic_plan.has_spilled_experts &&
        elastic_plan.pool.kv.reserved_pages > elastic_plan.pool.kv.initial_mapped_pages) {
        SEPPIA_TEST_CHECK(elastic_plan.allow_dual_dispatch);
    }
}

void test_m7_kv_resident_ranking_dual_dispatch_squeeze_and_fill_headroom() {
    {
        mem::ChoiceRank kv_res{};
        kv_res.ctx_tokens = 1048576;
        kv_res.profile_order = 0;
        kv_res.protected_work[0] = 4096;
        kv_res.protected_work[1] = 4;
        kv_res.protected_work[2] = 1;
        kv_res.protected_work[3] = 128;
        kv_res.protected_work[4] = 4;
        kv_res.protected_work[5] = 4;
        kv_res.protected_work[6] = 512;
        kv_res.uses_kv_resident = true;
        kv_res.is_fully_resident = true;
        kv_res.tier_order = 0;

        mem::ChoiceRank vmm = kv_res;
        vmm.uses_kv_resident = false;
        vmm.protected_work[3] = 64;
        vmm.protected_work[4] = 2;
        vmm.protected_work[5] = 2;
        vmm.protected_work[6] = 256;
        vmm.is_fully_resident = false;
        vmm.tier_order = 3;
        SEPPIA_TEST_EQ(mem::compare_choice_rank(vmm, kv_res), 1);
        SEPPIA_TEST_EQ(mem::compare_choice_rank(kv_res, vmm), -1);

        mem::ChoiceRank vmm_fewer_slots = vmm;
        vmm_fewer_slots.protected_work[1] = 3;
        SEPPIA_TEST_EQ(mem::compare_choice_rank(vmm_fewer_slots, kv_res), 1);

        mem::ChoiceRank vmm_smaller_chunk = vmm;
        vmm_smaller_chunk.protected_work[0] = 2048;
        SEPPIA_TEST_EQ(mem::compare_choice_rank(vmm_smaller_chunk, kv_res), 1);

        for (const int w_ctx : {65536, 1048576}) {
            for (const std::size_t w_prof : {std::size_t{0}, std::size_t{1}}) {
                for (const bool w_kv_res : {false, true}) {
                    for (const bool w_full : {false, true}) {
                        for (const std::size_t w_tier : {std::size_t{1}, std::size_t{2}}) {
                            mem::ChoiceRank winner{};
                            winner.ctx_tokens = w_ctx;
                            winner.profile_order = w_prof;
                            winner.protected_work[0] = 4096;
                            winner.protected_work[1] = 4;
                            winner.protected_work[2] = 1;
                            winner.protected_work[3] = 128;
                            winner.uses_kv_resident = w_kv_res;
                            winner.is_fully_resident = w_full;
                            winner.tier_order = w_tier;
                            winner.has_pinned_host_table = true;

                            for (const int ub_ctx : {65536, 1048576}) {
                                for (const std::size_t ub_prof : {std::size_t{0}, std::size_t{1}}) {
                                    for (const bool can_beat_pw : {false, true}) {
                                        for (const bool must_kv_res : {false, true}) {
                                            for (const bool can_full : {false, true}) {
                                                for (const bool can_promote : {false, true}) {
                                                    mem::ChoiceUpperBound ub{};
                                                    ub.max_ctx_tokens = ub_ctx;
                                                    ub.min_profile_order = ub_prof;
                                                    ub.can_beat_protected_work = can_beat_pw;
                                                    ub.must_use_kv_resident = must_kv_res;
                                                    ub.can_be_fully_resident = can_full;
                                                    ub.min_tier_order = 3;
                                                    ub.can_promote_direct_elastic_gpu = can_promote;
                                                    ub.can_have_pinned_host_table = true;

                                                    for (const bool c_kv_res : {false, true}) {
                                                        if (must_kv_res && !c_kv_res) continue;
                                                        for (const int c_vrows : {64, 128, 256}) {
                                                            if (!can_beat_pw && c_vrows > 128) continue;
                                                            mem::ChoiceRank cand = winner;
                                                            cand.ctx_tokens = ub_ctx;
                                                            cand.profile_order = ub_prof;
                                                            if (can_beat_pw) cand.protected_work[1] = 5;
                                                            cand.protected_work[3] = c_vrows;
                                                            cand.uses_kv_resident = c_kv_res;
                                                            cand.is_fully_resident = can_full;
                                                            cand.tier_order =
                                                                can_promote ? std::size_t{1}
                                                                            : std::size_t{3};
                                                            if (mem::compare_choice_rank(cand, winner) >=
                                                                0) {
                                                                SEPPIA_TEST_CHECK(
                                                                    mem::can_outrank(ub, winner));
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    auto make_m7_fp = []() {
        mem::ModelFootprint fp = make_sparse_moe_footprint(
            40, 10, 256, 8, 1664 * k_kib, 4, 512, 8 * k_kib, 8 * k_kib, 1 * k_kib, 512,
            1850 * k_mib);
        fp.embed_bytes = 960 * k_mib;
        fp.lm_head_bytes = 512 * k_mib;
        fp.vision_bytes = 440 * k_mib;
        fp.vision_dynamic_peak_bytes = 440 * k_mib;
        fp.aux_mmap_bytes = 10988 * k_mib;
        fp.supports_embed_host = true;
        fp.supports_ple_ram = true;
        fp.supports_tier_parking = true;
        fp.supports_cpu_miss_compute = true;
        fp.decode_scratch_bytes = 320 * k_mib;
        fp.prefill = mem::WorkingSet{256 * k_mib, 450 * k_mib};
        fp.aliases_prefill_decode_scratch = true;
        fp.bytes_per_slot_state = 24 * k_mib;
        fp.bytes_per_checkpoint = 24 * k_mib;
        fp.bytes_per_verify_row = 4 * k_mib;
        fp.default_kv_format = kv::Format::int8;
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::int8)] =
            mem::KvFormatFootprint::layered(16, 10, 8 * k_kib, 4 * k_kib, 1 * k_kib, 512);
        fp.warm_graphs = models::qwen4::warm_graph_profile({
            .has_drafter = true,
            .record_taps = true,
            .use_trees = true,
            .has_sparse_attn = true,
        });
        fp.drafter.max_neural_slots = 4;
        fp.drafter.neural_slot_bytes = 16 * k_mib;
        fp.drafter.storage = mem::WorkingSet{420 * k_mib, 635 * k_mib};
        fp.drafter.choices = {
            spec::Placement{
                .format = weights::QuantFormat::int4,
                .compact_tier = 1,
                .device_bytes = 635 * k_mib,
                .load_peak_bytes = 635 * k_mib,
                .neural_slot_bytes = 16 * k_mib,
                .max_neural_slots = 4,
            },
            spec::Placement{
                .format = weights::QuantFormat::int4,
                .compact_tier = 0,
                .device_bytes = 527 * k_mib,
                .load_peak_bytes = 527 * k_mib,
                .neural_slot_bytes = 16 * k_mib,
                .max_neural_slots = 4,
            },
        };
        return fp;
    };

    const mem::ModelFootprint m7_fp = make_m7_fp();
    mem::HostSnapshot host = make_host(128, 96, false);
    host.supports_avx2 = true;
    host.usable_physical_cores = 16;

    mem::PlanRequest m7_req{};
    m7_req.ctx = mem::CtxLimit{mem::CtxMode::auto_fit, 1048576};
    m7_req.kv_format = kv::Format::int8;
    m7_req.is_kv_format_explicit = true;
    m7_req.kv_grow = true;
    m7_req.has_drafter = true;
    m7_req.use_cuda_graphs = true;
    m7_req.max_decode_m = 16;
    m7_req.preferred_prefill_tokens = 4096;
    m7_req.is_max_batch_explicit = true;
    m7_req.max_batch_slots = 4;
    m7_req.vision_preference = gpu::VisionPreference::auto_pick;
    m7_req.kv_host_mode = tier::HostMode::auto_size;
    m7_req.kv_resident_mode = gpu::KvResidentMode::auto_pick;
    m7_req.pool_limits = mem::make_pool_limits(mem::PoolLimitsInput{
        .max_slots = 4,
        .recommended_max_slots = 4,
        .checkpoint_slots = 4,
        .max_spec_verify_rows = 128,
        .requested_max_batch_slots = 4,
        .requested_checkpoint_slots = 1,
        .cache_isolation_enabled = true,
        .use_multi_slot_spec = true,
        .max_neural_slots = 4,
        .max_suffix_slots = 4,
        .auto_expand_slots = false,
        .use_drafter_placement_neural_cap = true,
    });

    for (const std::size_t budget_gib : {std::size_t{23}, std::size_t{24}}) {
        for (const std::size_t proc_mib :
             {std::size_t{200}, std::size_t{300}, std::size_t{400}, std::size_t{500},
              std::size_t{600}}) {
            mem::DeviceSnapshot dev = make_dev(0, 24, 24, false, false, true);
            dev.cuda_free_bytes = (24 * k_gib) - (proc_mib * k_mib);
            dev.vmm_granularity_bytes = 2 * k_mib;
            dev.facts.can_map_host_memory = true;
            const std::array<mem::DeviceSnapshot, 1> devs{dev};

            mem::PlanRequest r = m7_req;
            r.vram_budget_bytes = (budget_gib * k_gib) - (proc_mib * k_mib);
            const mem::MemoryPlan p = mem::plan(devs, host, m7_fp, r);
            SEPPIA_TEST_CHECK(p.is_feasible);
            SEPPIA_TEST_CHECK(!p.uses_kv_resident());
            SEPPIA_TEST_EQ(p.resident_pages, 0);
            SEPPIA_TEST_CHECK(p.host_kv_budget_bytes > 0);
            SEPPIA_TEST_EQ(p.pool.kv.ctx_tokens, 1048576);
            SEPPIA_TEST_EQ(p.pool.max_slots, 4);
        }
    }

    {
        mem::ModelFootprint sq_fp = m7_fp;
        sq_fp.kv_resident.supported = false;
        sq_fp.vision_bytes = 0;
        sq_fp.vision_dynamic_peak_bytes = 0;
        sq_fp.aux_mmap_bytes = 0;
        sq_fp.supports_ple_ram = false;
        sq_fp.drafter.choices = {m7_fp.drafter.choices.front()};

        mem::DeviceSnapshot dev24 = make_dev(0, 24, 24, false, false, true);
        dev24.vmm_granularity_bytes = 2 * k_mib;
        const std::array<mem::DeviceSnapshot, 1> devs24{dev24};

        mem::PlanRequest sq_req = m7_req;
        sq_req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 524288};
        sq_req.is_embed_host = true;
        sq_req.kv_host_mode = tier::HostMode::disabled;
        sq_req.vision_preference = gpu::VisionPreference::off;
        sq_req.spill_mode = SpillMode::gpu;
        sq_req.vram_reserve_bytes = 0;

        const mem::MemoryPlan roomy = mem::plan(devs24, host, sq_fp, sq_req);
        SEPPIA_TEST_CHECK(roomy.is_feasible);
        SEPPIA_TEST_CHECK(!roomy.has_spilled_experts);
        SEPPIA_TEST_CHECK(!roomy.expert_layers.empty() && roomy.expert_layers[0].is_elastic);
        SEPPIA_TEST_CHECK(roomy.allow_dual_dispatch);
        SEPPIA_TEST_EQ(roomy.pool.max_spec_verify_rows, mem::cap_verify_rows(4, 8, 128));

        const std::size_t dual_g = mem::prepare_graph_bytes(
            sq_fp.num_layers, true, true, roomy.pool, sq_fp.warm_graphs,
            {.dual_dispatch = true, .embed_on_host = true, .kv_is_sealed = false});
        const std::size_t single_g = mem::prepare_graph_bytes(
            sq_fp.num_layers, true, true, roomy.pool, sq_fp.warm_graphs,
            {.dual_dispatch = false, .embed_on_host = true, .kv_is_sealed = false});
        SEPPIA_TEST_CHECK(dual_g > single_g);

        const std::size_t roomy_total = roomy.cards[0].static_weights_bytes +
                                        roomy.cards[0].expert_vram_bytes +
                                        roomy.cards[0].kv_initial_mapped_bytes +
                                        roomy.cards[0].scratch_and_graph_bytes;
        const std::size_t single_total = roomy_total - (dual_g - single_g);
        mem::PlanRequest tight_req = sq_req;
        tight_req.vram_budget_bytes = single_total + 128 * k_mib;
        const mem::MemoryPlan tight = mem::plan(devs24, host, sq_fp, tight_req);
        SEPPIA_TEST_CHECK(tight.is_feasible);
        SEPPIA_TEST_CHECK(!tight.has_spilled_experts);
        SEPPIA_TEST_CHECK(!tight.allow_dual_dispatch);
        SEPPIA_TEST_EQ(tight.pool.max_slots, 4);
        SEPPIA_TEST_EQ(tight.pool.max_spec_verify_rows, mem::cap_verify_rows(4, 8, 128));
        SEPPIA_TEST_EQ(tight.pool.neural_slots, 4);
    }

    {
        mem::DeviceSnapshot dev18 = make_dev(0, 24, 24, false, false, true);
        dev18.vmm_granularity_bytes = 2 * k_mib;
        dev18.facts.can_map_host_memory = true;
        const std::array<mem::DeviceSnapshot, 1> devs18{dev18};

        mem::PlanRequest kr_req = m7_req;
        kr_req.kv_format = kv::Format::int8;
        kr_req.is_max_batch_explicit = true;
        kr_req.max_batch_slots = 1;
        kr_req.kv_resident_mode = gpu::KvResidentMode::fixed;
        kr_req.kv_resident_tokens = 16384;
        kr_req.vram_budget_bytes = 18 * k_gib;
        kr_req.pool_limits = mem::make_pool_limits(mem::PoolLimitsInput{
            .max_slots = 1,
            .recommended_max_slots = 1,
            .checkpoint_slots = 1,
            .max_spec_verify_rows = 16,
            .requested_max_batch_slots = 1,
            .requested_checkpoint_slots = 1,
            .cache_isolation_enabled = true,
            .use_multi_slot_spec = false,
            .max_neural_slots = 1,
            .max_suffix_slots = 1,
            .auto_expand_slots = false,
            .use_drafter_placement_neural_cap = true,
        });

        const mem::MemoryPlan kr_plan = mem::plan(devs18, host, m7_fp, kr_req);
        SEPPIA_TEST_CHECK(kr_plan.is_feasible);
        SEPPIA_TEST_CHECK(kr_plan.uses_kv_resident());
        SEPPIA_TEST_EQ(kr_plan.pool.kv.ctx_tokens, 1048576);
        SEPPIA_TEST_CHECK(kr_plan.pool.kv.reserved_pages > kr_plan.pool.kv.initial_mapped_pages);

        const std::size_t grow_reserve = mem::kv_resident_grow_vram_bytes(
            kr_plan, 2 * k_mib, m7_fp.kv_resident, 16, 4096);
        SEPPIA_TEST_CHECK(grow_reserve > 0);

        const std::size_t steady_floor = mem::steady_floor_bytes(false, 24 * k_gib);
        const std::size_t cap_bytes = 18 * k_gib;
        const std::size_t owned_before_fill = cap_bytes - grow_reserve - 512 * k_mib;
        const std::size_t free_before_fill = steady_floor + grow_reserve + 512 * k_mib;

        models::StartupElasticFillInput fill_in{};
        fill_in.use_cuda_graphs = true;
        fill_in.can_become_direct = false;
        fill_in.num_layers = m7_fp.num_layers;
        fill_in.has_drafter = true;
        fill_in.pool = kr_plan.pool;
        fill_in.warm_graphs = m7_fp.warm_graphs;
        fill_in.graph_pool_bytes = 512 * k_mib;
        fill_in.spent_graph_bytes = 512 * k_mib;
        fill_in.steady_primary_floor_bytes = steady_floor;
        fill_in.cur_free_bytes = free_before_fill;
        fill_in.cur_owned_bytes = owned_before_fill;
        fill_in.budget_cap_bytes = cap_bytes;
        fill_in.reserved_vram_grow_bytes = grow_reserve;

        const models::StartupElasticFillPlan with_reserve =
            models::plan_startup_elastic_fill(fill_in);
        SEPPIA_TEST_CHECK(with_reserve.fill_headroom_bytes >= grow_reserve);

        const std::size_t fill_avail =
            std::min(mem::sat_sub(free_before_fill, with_reserve.fill_ceilings.floor_bytes),
                     mem::sat_sub(*with_reserve.fill_ceilings.cap_bytes, owned_before_fill));
        const std::size_t free_after_fill = free_before_fill - fill_avail;
        const std::size_t owned_after_fill = owned_before_fill + fill_avail;

        const int step_rows = mem::kv_resident_max_step_rows(
            kr_plan.pool.max_spec_verify_rows, 16, kr_plan.pool.max_slots);
        const int reconciled_with = mem::reconcile_pages(mem::ReconcileInput{
            .planned_reserved_pages = kr_plan.pool.kv.reserved_pages,
            .initial_mapped_pages = kr_plan.pool.kv.initial_mapped_pages,
            .free_vram_bytes = free_after_fill,
            .steady_floor_bytes = steady_floor,
            .cap_bytes = cap_bytes,
            .observed_used_bytes = owned_after_fill,
            .vmm_granularity_bytes = 2 * k_mib,
            .elastic_reclaimable_bytes = 0,
            .kv_layout = kr_plan.kv_layout,
            .uses_kv_resident = true,
            .resident_pages = kr_plan.resident_pages,
            .kv_resident = m7_fp.kv_resident,
            .max_step_rows = step_rows,
            .prefill_chunk_tokens = std::max(1, kr_plan.pool.prefill_chunk_tokens),
            .host_pin_headroom_bytes = 64 * k_gib,
            .host_ram_headroom_bytes = 64 * k_gib,
            .host_page_bytes = 4096,
            .is_auto_ctx = true,
        });
        SEPPIA_TEST_EQ(reconciled_with, kr_plan.pool.kv.reserved_pages);

        models::StartupElasticFillInput fill_no_reserve = fill_in;
        fill_no_reserve.reserved_vram_grow_bytes = 0;
        const models::StartupElasticFillPlan without_reserve =
            models::plan_startup_elastic_fill(fill_no_reserve);
        const std::size_t greedy_avail =
            std::min(mem::sat_sub(free_before_fill, without_reserve.fill_ceilings.floor_bytes),
                     mem::sat_sub(*without_reserve.fill_ceilings.cap_bytes, owned_before_fill));
        const int reconciled_without = mem::reconcile_pages(mem::ReconcileInput{
            .planned_reserved_pages = kr_plan.pool.kv.reserved_pages,
            .initial_mapped_pages = kr_plan.pool.kv.initial_mapped_pages,
            .free_vram_bytes = free_before_fill - greedy_avail,
            .steady_floor_bytes = steady_floor,
            .cap_bytes = cap_bytes,
            .observed_used_bytes = owned_before_fill + greedy_avail,
            .vmm_granularity_bytes = 2 * k_mib,
            .elastic_reclaimable_bytes = 0,
            .kv_layout = kr_plan.kv_layout,
            .uses_kv_resident = true,
            .resident_pages = kr_plan.resident_pages,
            .kv_resident = m7_fp.kv_resident,
            .max_step_rows = step_rows,
            .prefill_chunk_tokens = std::max(1, kr_plan.pool.prefill_chunk_tokens),
            .host_pin_headroom_bytes = 64 * k_gib,
            .host_ram_headroom_bytes = 64 * k_gib,
            .host_page_bytes = 4096,
            .is_auto_ctx = true,
        });
        SEPPIA_TEST_CHECK(reconciled_without < kr_plan.pool.kv.reserved_pages);
    }
}

void test_m5_verify_rows_never_one_and_auto_expand_order() {
    {
        mem::MemoryPlan dummy_plan{};
        dummy_plan.pool.kv.ctx_tokens = 32768;
        dummy_plan.pool.kv.reserved_pages = 2048;
        dummy_plan.pool.kv.initial_mapped_pages = 64;
        const mem::WarmGraphProfile prof = models::qwen4::warm_graph_profile({
            .has_drafter = true,
            .record_taps = true,
            .use_trees = true,
            .has_sparse_attn = true,
        });
        const mem::PoolLimits lim{
            .max_slots = 8,
            .recommended_max_slots = 8,
            .target_active_slots = 2,
            .checkpoint_slots = 2,
            .target_checkpoint_slots = 1,
            .max_spec_verify_rows = 128,
            .max_neural_slots = 4,
            .max_suffix_slots = 8,
            .auto_expand_slots = true,
            .use_multi_slot_spec = true,
        };
        const std::size_t base_graphs =
            mem::count_warm_graphs(prof, mem::PoolConfig{.max_slots = 1}, true);
        const std::size_t verify2_graphs = mem::count_warm_graphs(
            prof, mem::PoolConfig{.max_slots = 1, .max_spec_verify_rows = 2}, true);
        SEPPIA_TEST_CHECK(verify2_graphs > base_graphs);

        const auto only_base_graphs_fit = [&](const mem::PoolConfig& cand) {
            return mem::count_warm_graphs(prof, cand, true) <= base_graphs;
        };
        const mem::PoolConfig no_verify =
            mem::pick_pool(lim, dummy_plan, 2048, only_base_graphs_fit, false);
        SEPPIA_TEST_EQ(no_verify.max_spec_verify_rows, 0);
    }

    {
        mem::MemoryPlan dummy_plan{};
        dummy_plan.pool.kv.ctx_tokens = 65536;
        dummy_plan.pool.kv.reserved_pages = 4096;
        dummy_plan.pool.kv.initial_mapped_pages = 128;
        const mem::WarmGraphProfile prof = models::qwen4::warm_graph_profile({
            .has_drafter = true,
            .record_taps = true,
            .use_trees = true,
            .has_sparse_attn = true,
        });
        const auto graph_cost = [&](const mem::PoolConfig& cand) {
            return mem::prepare_graph_bytes(40, true, true, cand, prof) +
                   static_cast<std::size_t>(cand.max_slots) * (24 * k_mib) +
                   static_cast<std::size_t>(cand.checkpoint_slots) * (24 * k_mib) +
                   static_cast<std::size_t>(cand.max_spec_verify_rows) * (4 * k_mib);
        };
        const mem::PoolConfig solo_v48{
            .max_slots = 1,
            .checkpoint_slots = 1,
            .max_spec_verify_rows = 48,
            .neural_slots = 1,
            .suffix_slots = 1,
        };
        const mem::PoolConfig two_slot_v48{
            .max_slots = 2,
            .checkpoint_slots = 1,
            .max_spec_verify_rows = 48,
            .neural_slots = 1,
            .suffix_slots = 1,
        };
        const mem::PoolConfig two_slot_v4{
            .max_slots = 2,
            .checkpoint_slots = 1,
            .max_spec_verify_rows = 4,
            .neural_slots = 1,
            .suffix_slots = 1,
        };
        const std::size_t c_solo_v48 = graph_cost(solo_v48);
        const std::size_t c_two_v4 = graph_cost(two_slot_v4);
        const std::size_t c_two_v48 = graph_cost(two_slot_v48);
        SEPPIA_TEST_CHECK(c_solo_v48 < c_two_v48);
        const std::size_t tight_budget = std::max(c_solo_v48, c_two_v4);
        SEPPIA_TEST_CHECK(tight_budget < c_two_v48);

        const auto tight_accepts = [&](const mem::PoolConfig& cand) {
            return graph_cost(cand) <= tight_budget;
        };
        const mem::PoolLimits auto_lim{
            .max_slots = 8,
            .recommended_max_slots = 8,
            .target_active_slots = 2,
            .checkpoint_slots = 2,
            .target_checkpoint_slots = 1,
            .max_spec_verify_rows = 128,
            .max_neural_slots = 4,
            .max_suffix_slots = 8,
            .auto_expand_slots = true,
            .use_multi_slot_spec = true,
        };
        const mem::PoolConfig auto_pool =
            mem::pick_pool(auto_lim, dummy_plan, 2048, tight_accepts, false);
        SEPPIA_TEST_EQ(auto_pool.max_slots, 2);
        SEPPIA_TEST_EQ(auto_pool.checkpoint_slots, 1);
        SEPPIA_TEST_CHECK(auto_pool.max_spec_verify_rows >= 2);
        SEPPIA_TEST_CHECK(auto_pool.max_spec_verify_rows < 48);

        mem::PoolLimits explicit_lim = auto_lim;
        explicit_lim.auto_expand_slots = false;
        const mem::PoolConfig explicit_pool =
            mem::pick_pool(explicit_lim, dummy_plan, 2048, tight_accepts, false);
        SEPPIA_TEST_EQ(explicit_pool.max_slots, 2);
        SEPPIA_TEST_CHECK(explicit_pool.max_spec_verify_rows != 1);
        SEPPIA_TEST_CHECK(explicit_pool.max_spec_verify_rows < 48);

        const auto roomy_accepts = [](const mem::PoolConfig&) { return true; };
        const mem::PoolConfig roomy_pool =
            mem::pick_pool(auto_lim, dummy_plan, 2048, roomy_accepts, false);
        SEPPIA_TEST_EQ(roomy_pool.max_slots, 8);
        SEPPIA_TEST_EQ(roomy_pool.max_spec_verify_rows, 128);
    }

    {
        mem::ModelFootprint fp =
            make_moe_footprint(40, 256, 8, 1664 * k_kib, 2200 * k_mib, 512 * k_mib);
        fp.num_layers = 40;
        fp.embed_bytes = 960 * k_mib;
        fp.supports_embed_host = true;
        fp.supports_tier_parking = true;
        fp.supports_cpu_miss_compute = true;
        fp.decode_scratch_bytes = 320 * k_mib;
        fp.prefill = mem::WorkingSet{256 * k_mib, 450 * k_mib};
        fp.aliases_prefill_decode_scratch = true;
        fp.has_slot_checkpoints = true;
        fp.bytes_per_slot_state = 24 * k_mib;
        fp.bytes_per_checkpoint = 24 * k_mib;
        fp.bytes_per_verify_row = 4 * k_mib;
        fp.default_kv_format = kv::Format::int8;
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::int8)] = {16, 160 * k_kib, 0};
        fp.warm_graphs = models::qwen4::warm_graph_profile({
            .has_drafter = true,
            .record_taps = true,
            .use_trees = true,
            .has_sparse_attn = true,
        });
        fp.drafter.max_neural_slots = 4;
        fp.drafter.neural_slot_bytes = 16 * k_mib;
        fp.drafter.storage = mem::WorkingSet{500 * k_mib, 500 * k_mib};

        mem::HostSnapshot host = make_host(128, 96, false);
        host.supports_avx2 = true;
        host.usable_physical_cores = 16;

        const mem::PoolLimits auto_lim = mem::make_pool_limits(mem::PoolLimitsInput{
            .max_slots = 8,
            .recommended_max_slots = 8,
            .checkpoint_slots = 2,
            .max_spec_verify_rows = 128,
            .requested_max_batch_slots = 0,
            .cache_isolation_enabled = true,
            .use_multi_slot_spec = true,
            .max_neural_slots = 4,
            .max_suffix_slots = 8,
            .auto_expand_slots = true,
        });

        for (const std::size_t gpu_gib : {std::size_t{24}, std::size_t{32}, std::size_t{96}}) {
            mem::DeviceSnapshot dev = make_dev(0, gpu_gib, gpu_gib, false, false, true);
            dev.vmm_granularity_bytes = 2 * k_mib;
            const std::array<mem::DeviceSnapshot, 1> devs{dev};

            for (std::size_t budget_mib = 16 * 1024; budget_mib <= 24 * 1024; budget_mib += 256) {
                mem::PlanRequest req{};
                req.ctx = mem::CtxLimit{mem::CtxMode::auto_fit, 1048576};
                req.kv_format = kv::Format::int8;
                req.is_kv_format_explicit = true;
                req.kv_grow = true;
                req.has_drafter = true;
                req.use_cuda_graphs = true;
                req.max_decode_m = 16;
                req.preferred_prefill_tokens = 2048;
                req.kv_host_mode = tier::HostMode::disabled;
                req.spill_mode = SpillMode::gpu;
                req.vram_budget_bytes = budget_mib * k_mib;
                req.pool_limits = auto_lim;

                const mem::MemoryPlan p = mem::plan(devs, host, fp, req);
                if (!p.is_feasible) continue;
                SEPPIA_TEST_CHECK(p.pool.max_spec_verify_rows != 1);
                if (p.pool.max_spec_verify_rows > 0) {
                    SEPPIA_TEST_CHECK(p.pool.max_spec_verify_rows >= 2);
                    mem::PoolConfig zero_verify = p.pool;
                    zero_verify.max_spec_verify_rows = 0;
                    const mem::GraphCostFlags gflags{
                        .embed_on_host = p.is_embed_host,
                        .kv_is_sealed = kv::is_sealed(p.resolved_kv_format),
                    };
                    SEPPIA_TEST_CHECK(
                        mem::count_warm_graphs(fp.warm_graphs, p.pool, true, gflags) >
                        mem::count_warm_graphs(fp.warm_graphs, zero_verify, true, gflags));
                }
                if (p.pool.max_slots >= 2 && p.pool.max_spec_verify_rows > 0) {
                    SEPPIA_TEST_CHECK(p.pool.checkpoint_slots >= 1);
                    SEPPIA_TEST_CHECK(p.pool.max_spec_verify_rows >= 2);
                    SEPPIA_TEST_CHECK(p.pool.max_spec_verify_rows <=
                                      mem::cap_verify_rows(p.pool.max_slots, 8, 128));
                }
            }
        }
    }
}

void test_direct_dispatch_ranking_and_no_squeeze_auto_expand() {
    {
        mem::ChoiceRank dual_off{};
        dual_off.ctx_tokens = 1048576;
        dual_off.profile_order = 0;
        dual_off.protected_work[0] = 4096;
        dual_off.protected_work[1] = 1;
        dual_off.protected_work[2] = 2;
        dual_off.protected_work[3] = 48;
        dual_off.uses_kv_resident = false;
        dual_off.is_fully_resident = true;
        dual_off.tier_order = 1;
        dual_off.has_pinned_host_table = true;
        dual_off.allows_direct_dispatch = false;
        dual_off.working_set_order = 0;
        dual_off.resident_experts = 10240;
        dual_off.active_slots = 4;
        dual_off.upgrade_order = 0;
        dual_off.checkpoint_slots = 2;

        mem::ChoiceRank dual_on = dual_off;
        dual_on.allows_direct_dispatch = true;
        dual_on.working_set_order = 1;
        dual_on.active_slots = 2;
        dual_on.upgrade_order = 2;
        dual_on.checkpoint_slots = 1;
        SEPPIA_TEST_EQ(mem::compare_choice_rank(dual_on, dual_off), 1);
        SEPPIA_TEST_EQ(mem::compare_choice_rank(dual_off, dual_on), -1);

        mem::ChoiceRank spilled_direct = dual_on;
        spilled_direct.is_fully_resident = false;
        SEPPIA_TEST_EQ(mem::compare_choice_rank(dual_off, spilled_direct), 1);

        mem::ChoiceRank unpinned_direct = dual_on;
        unpinned_direct.has_pinned_host_table = false;
        SEPPIA_TEST_EQ(mem::compare_choice_rank(dual_off, unpinned_direct), 1);

        mem::ChoiceUpperBound ub_direct{};
        ub_direct.max_ctx_tokens = 1048576;
        ub_direct.min_profile_order = 0;
        ub_direct.can_beat_protected_work = false;
        ub_direct.must_use_kv_resident = false;
        ub_direct.can_be_fully_resident = true;
        ub_direct.min_tier_order = 1;
        ub_direct.can_have_pinned_host_table = true;
        ub_direct.can_allow_direct_dispatch = true;
        ub_direct.min_working_set_order = 2;
        ub_direct.max_active_slots = 2;
        ub_direct.min_upgrade_order = 2;
        ub_direct.max_checkpoint_slots = 1;
        SEPPIA_TEST_CHECK(mem::can_outrank(ub_direct, dual_off));

        mem::ChoiceUpperBound ub_no_direct = ub_direct;
        ub_no_direct.can_allow_direct_dispatch = false;
        ub_no_direct.min_working_set_order = 0;
        ub_no_direct.max_active_slots = 8;
        ub_no_direct.min_upgrade_order = 0;
        ub_no_direct.max_checkpoint_slots = 4;
        SEPPIA_TEST_CHECK(!mem::can_outrank(ub_no_direct, dual_on));
    }

    auto make_qwen4_24g_fp = []() {
        mem::ModelFootprint fp = make_sparse_moe_footprint(
            40, 10, 256, 8, 1664 * k_kib, 4, 512, 8 * k_kib, 8 * k_kib, 1 * k_kib, 512,
            1500 * k_mib);
        fp.embed_bytes = 960 * k_mib;
        fp.lm_head_bytes = 512 * k_mib;
        fp.vision_bytes = 440 * k_mib;
        fp.vision_dynamic_peak_bytes = 440 * k_mib;
        fp.aux_mmap_bytes = 10988 * k_mib;
        fp.supports_embed_host = true;
        fp.supports_ple_ram = true;
        fp.supports_tier_parking = true;
        fp.supports_cpu_miss_compute = true;
        fp.has_slot_checkpoints = true;
        fp.decode_scratch_bytes = 320 * k_mib;
        fp.prefill = mem::WorkingSet{256 * k_mib, 450 * k_mib};
        fp.aliases_prefill_decode_scratch = true;
        fp.bytes_per_slot_state = 8 * k_mib;
        fp.bytes_per_checkpoint = 8 * k_mib;
        fp.bytes_per_verify_row = 1 * k_mib;
        fp.default_kv_format = kv::Format::fp8;
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] =
            mem::KvFormatFootprint::layered(16, 10, 8 * k_kib, 8 * k_kib, 1 * k_kib, 512);
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::seal2)] =
            mem::KvFormatFootprint::layered(16, 10, 4 * k_kib, 2 * k_kib, 1 * k_kib, 512);
        fp.warm_graphs = models::qwen4::warm_graph_profile({
            .has_drafter = true,
            .record_taps = true,
            .use_trees = true,
            .has_sparse_attn = true,
        });
        fp.drafter.max_neural_slots = 4;
        fp.drafter.neural_slot_bytes = 16 * k_mib;
        fp.drafter.storage = mem::WorkingSet{420 * k_mib, 540 * k_mib};
        fp.drafter.choices = {
            spec::Placement{
                .format = weights::QuantFormat::int8,
                .compact_tier = 1,
                .device_bytes = 540 * k_mib,
                .load_peak_bytes = 540 * k_mib,
                .pinned_host_bytes = 128 * k_mib,
                .neural_slot_bytes = 16 * k_mib,
                .max_neural_slots = 4,
            },
        };
        return fp;
    };

    const mem::ModelFootprint fp = make_qwen4_24g_fp();
    mem::HostSnapshot host = make_host(128, 96, false);
    host.supports_avx2 = true;
    host.usable_physical_cores = 16;

    mem::DeviceSnapshot dev24 = make_dev(0, 24, 24, false, false, true);
    dev24.cuda_free_bytes = 24 * k_gib - 200 * k_mib;
    dev24.vmm_granularity_bytes = 2 * k_mib;
    dev24.facts.can_map_host_memory = true;
    const std::array<mem::DeviceSnapshot, 1> devs24{dev24};

    const mem::PoolLimits auto_lim = mem::make_pool_limits(mem::PoolLimitsInput{
        .max_slots = 8,
        .recommended_max_slots = 8,
        .checkpoint_slots = 2,
        .max_spec_verify_rows = 128,
        .requested_max_batch_slots = 0,
        .cache_isolation_enabled = true,
        .use_multi_slot_spec = true,
        .max_neural_slots = 4,
        .max_suffix_slots = 8,
        .auto_expand_slots = true,
        .use_drafter_placement_neural_cap = true,
    });

    {
        mem::DeviceSnapshot dev_m6 = make_dev(0, 24, 24, false, false, true);
        dev_m6.vmm_granularity_bytes = 2 * k_mib;
        dev_m6.facts.can_map_host_memory = true;
        const std::array<mem::DeviceSnapshot, 1> devs_m6{dev_m6};

        mem::PlanRequest m6_req{};
        m6_req.ctx = mem::CtxLimit{mem::CtxMode::auto_fit, 1048576};
        m6_req.kv_format = kv::Format::seal2;
        m6_req.is_kv_format_explicit = true;
        m6_req.kv_grow = true;
        m6_req.has_drafter = true;
        m6_req.use_cuda_graphs = true;
        m6_req.max_decode_m = 8;
        m6_req.preferred_prefill_tokens = 4096;
        m6_req.vision_preference = gpu::VisionPreference::auto_pick;
        m6_req.kv_host_mode = tier::HostMode::auto_size;
        m6_req.kv_resident_mode = gpu::KvResidentMode::auto_pick;
        m6_req.pool_limits = auto_lim;

        mem::PlanRequest probe_gpu_embed = m6_req;
        probe_gpu_embed.is_embed_host = false;
        probe_gpu_embed.vision_preference = gpu::VisionPreference::resident;
        probe_gpu_embed.is_max_batch_explicit = true;
        probe_gpu_embed.max_batch_slots = 2;
        probe_gpu_embed.pool_limits = mem::make_pool_limits(mem::PoolLimitsInput{
            .max_slots = 2,
            .recommended_max_slots = 2,
            .checkpoint_slots = 1,
            .max_spec_verify_rows = 48,
            .requested_max_batch_slots = 2,
            .requested_checkpoint_slots = 1,
            .cache_isolation_enabled = true,
            .use_multi_slot_spec = true,
            .max_neural_slots = 2,
            .max_suffix_slots = 2,
            .auto_expand_slots = false,
            .use_drafter_placement_neural_cap = true,
        });
        const mem::MemoryPlan roomy_gpu_embed = mem::plan(devs_m6, host, fp, probe_gpu_embed);
        SEPPIA_TEST_CHECK(roomy_gpu_embed.is_feasible);
        SEPPIA_TEST_CHECK(roomy_gpu_embed.allow_dual_dispatch);
        const std::size_t dual_gpu_embed_bytes =
            roomy_gpu_embed.cards[0].static_weights_bytes +
            roomy_gpu_embed.cards[0].expert_vram_bytes +
            roomy_gpu_embed.cards[0].kv_initial_mapped_bytes +
            roomy_gpu_embed.cards[0].scratch_and_graph_bytes;

        const std::size_t squeeze_budget = dual_gpu_embed_bytes - 128 * k_mib;
        mem::PlanRequest m6_squeezed = m6_req;
        m6_squeezed.vram_budget_bytes = squeeze_budget;
        const mem::MemoryPlan m6_plan = mem::plan(devs_m6, host, fp, m6_squeezed);
        SEPPIA_TEST_CHECK(m6_plan.is_feasible);
        SEPPIA_TEST_EQ(m6_plan.pool.kv.ctx_tokens, 1048576);
        SEPPIA_TEST_CHECK(!m6_plan.has_spilled_experts);
        SEPPIA_TEST_CHECK(m6_plan.allow_dual_dispatch);
        SEPPIA_TEST_CHECK(m6_plan.selected.preference.allows_direct_dispatch);
        SEPPIA_TEST_CHECK(m6_plan.is_embed_host);
        SEPPIA_TEST_CHECK(m6_plan.pool.max_slots >= 2);

        mem::PlanRequest m6_gpu_embed = m6_squeezed;
        m6_gpu_embed.is_embed_host = false;
        m6_gpu_embed.vision_preference = gpu::VisionPreference::resident;
        const mem::MemoryPlan forced_gpu_embed = mem::plan(devs_m6, host, fp, m6_gpu_embed);
        SEPPIA_TEST_CHECK(forced_gpu_embed.is_feasible);
        SEPPIA_TEST_CHECK(!forced_gpu_embed.allow_dual_dispatch);
        SEPPIA_TEST_CHECK(!forced_gpu_embed.selected.preference.allows_direct_dispatch);
        SEPPIA_TEST_CHECK(forced_gpu_embed.pool.max_slots <= 2);
    }

    {
        int prev_slots = 0;
        for (const std::size_t budget_mib :
             {std::size_t{22 * 1024}, std::size_t{22 * 1024 + 512}, std::size_t{23 * 1024},
              std::size_t{23 * 1024 + 512}, std::size_t{24 * 1024}}) {
            mem::PlanRequest m5_req{};
            m5_req.ctx = mem::CtxLimit{mem::CtxMode::auto_fit, 1048576};
            m5_req.kv_format = kv::Format::fp8;
            m5_req.is_kv_format_explicit = false;
            m5_req.kv_grow = true;
            m5_req.has_drafter = true;
            m5_req.use_cuda_graphs = true;
            m5_req.max_decode_m = 8;
            m5_req.preferred_prefill_tokens = 4096;
            m5_req.vision_preference = gpu::VisionPreference::auto_pick;
            m5_req.kv_host_mode = tier::HostMode::auto_size;
            m5_req.kv_resident_mode = gpu::KvResidentMode::auto_pick;
            m5_req.vram_budget_bytes = budget_mib * k_mib;
            m5_req.pool_limits = auto_lim;

            const mem::MemoryPlan p = mem::plan(devs24, host, fp, m5_req);
            SEPPIA_TEST_CHECK(p.is_feasible);
            SEPPIA_TEST_EQ(p.pool.kv.ctx_tokens, 1048576);
            SEPPIA_TEST_CHECK(!p.uses_kv_resident());
            SEPPIA_TEST_CHECK(p.pool.max_slots >= prev_slots);
            prev_slots = p.pool.max_slots;
            if (budget_mib >= 23 * 1024 + 512) {
                SEPPIA_TEST_CHECK(!p.has_spilled_experts);
                SEPPIA_TEST_CHECK(p.allow_dual_dispatch);
                SEPPIA_TEST_CHECK(p.selected.preference.allows_direct_dispatch);
            }
        }
    }

    {
        mem::PlanRequest m7_req{};
        m7_req.ctx = mem::CtxLimit{mem::CtxMode::auto_fit, 1048576};
        m7_req.kv_format = kv::Format::fp8;
        m7_req.is_kv_format_explicit = true;
        m7_req.kv_grow = true;
        m7_req.has_drafter = true;
        m7_req.use_cuda_graphs = true;
        m7_req.max_decode_m = 8;
        m7_req.preferred_prefill_tokens = 4096;
        m7_req.is_max_batch_explicit = true;
        m7_req.max_batch_slots = 4;
        m7_req.vision_preference = gpu::VisionPreference::auto_pick;
        m7_req.kv_host_mode = tier::HostMode::auto_size;
        m7_req.kv_resident_mode = gpu::KvResidentMode::auto_pick;
        m7_req.pool_limits = mem::make_pool_limits(mem::PoolLimitsInput{
            .max_slots = 4,
            .recommended_max_slots = 4,
            .checkpoint_slots = 4,
            .max_spec_verify_rows = 128,
            .requested_max_batch_slots = 4,
            .requested_checkpoint_slots = 1,
            .cache_isolation_enabled = true,
            .use_multi_slot_spec = true,
            .max_neural_slots = 4,
            .max_suffix_slots = 4,
            .auto_expand_slots = false,
            .use_drafter_placement_neural_cap = true,
        });

        for (const std::size_t budget_gib : {std::size_t{23}, std::size_t{24}}) {
            mem::PlanRequest r = m7_req;
            r.vram_budget_bytes = budget_gib * k_gib;
            const mem::MemoryPlan p = mem::plan(devs24, host, fp, r);
            SEPPIA_TEST_CHECK(p.is_feasible);
            SEPPIA_TEST_CHECK(!p.uses_kv_resident());
            SEPPIA_TEST_EQ(p.pool.kv.ctx_tokens, 1048576);
            SEPPIA_TEST_EQ(p.pool.max_slots, 4);
            SEPPIA_TEST_EQ(p.pool.max_spec_verify_rows, mem::cap_verify_rows(4, 8, 128));
        }
    }
}

void test_choice_rank_auto_expand_verify_priority_and_m5_18g_20g_monotonicity() {
    {
        std::vector<mem::ChoiceRank> ranks;
        for (int spec_active : {0, 1}) {
            for (int has_ckpt : {0, 1}) {
                for (bool uses_kv_res : {false, true}) {
                    for (int slots : {1, 2}) {
                        for (int verify_rows : {0, 8, 16}) {
                            mem::ChoiceRank r{};
                            r.ctx_tokens = 65536;
                            r.profile_order = 0;
                            r.protected_work[0] = 2048;
                            r.protected_work[1] = spec_active;
                            r.protected_work[2] = has_ckpt;
                            r.protected_work[3] = slots;
                            r.protected_work[4] = verify_rows;
                            r.protected_work[5] = slots;
                            r.protected_work[6] = 128;
                            r.uses_kv_resident = uses_kv_res;
                            r.is_fully_resident = true;
                            r.allows_direct_dispatch = true;
                            ranks.push_back(r);
                        }
                    }
                }
            }
        }
        const std::size_t n = ranks.size();
        for (std::size_t i = 0; i < n; ++i) {
            SEPPIA_TEST_EQ(mem::compare_choice_rank(ranks[i], ranks[i]), 0);
            for (std::size_t j = 0; j < n; ++j) {
                const int cmp_ij = mem::compare_choice_rank(ranks[i], ranks[j]);
                const int cmp_ji = mem::compare_choice_rank(ranks[j], ranks[i]);
                SEPPIA_TEST_EQ(cmp_ij, -cmp_ji);
                if (cmp_ij > 0) {
                    for (std::size_t k = 0; k < n; ++k) {
                        if (mem::compare_choice_rank(ranks[j], ranks[k]) >= 0) {
                            SEPPIA_TEST_EQ(mem::compare_choice_rank(ranks[i], ranks[k]), 1);
                        }
                    }
                }
                mem::ChoiceUpperBound ub{};
                ub.max_ctx_tokens = ranks[i].ctx_tokens;
                ub.min_profile_order = ranks[i].profile_order;
                ub.can_beat_protected_work = false;
                ub.must_use_kv_resident = ranks[i].uses_kv_resident;
                ub.can_be_fully_resident = ranks[i].is_fully_resident;
                ub.can_allow_direct_dispatch = ranks[i].allows_direct_dispatch;
                const bool same_pw = std::equal(
                    std::begin(ranks[i].protected_work), std::end(ranks[i].protected_work),
                    std::begin(ranks[j].protected_work));
                if (same_pw && cmp_ij > 0) {
                    SEPPIA_TEST_CHECK(mem::can_outrank(ub, ranks[j]));
                }
            }
        }

        mem::ChoiceRank non_res_v8{};
        non_res_v8.ctx_tokens = 65536;
        non_res_v8.protected_work[0] = 2048;
        non_res_v8.protected_work[1] = 1;
        non_res_v8.protected_work[2] = 0;
        non_res_v8.protected_work[3] = 1;
        non_res_v8.protected_work[4] = 8;
        non_res_v8.uses_kv_resident = false;

        mem::ChoiceRank res_v16 = non_res_v8;
        res_v16.protected_work[4] = 16;
        res_v16.uses_kv_resident = true;
        SEPPIA_TEST_EQ(mem::compare_choice_rank(non_res_v8, res_v16), 1);
        SEPPIA_TEST_EQ(mem::compare_choice_rank(res_v16, non_res_v8), -1);
    }

    auto make_qwen4_iq4xs_fp = []() {
        mem::ModelFootprint fp = make_sparse_moe_footprint(
            40, 10, 256, 8, 1664 * k_kib, 4, 512, 8 * k_kib, 8 * k_kib, 1 * k_kib, 512,
            1500 * k_mib);
        fp.embed_bytes = 960 * k_mib;
        fp.lm_head_bytes = 512 * k_mib;
        fp.vision_bytes = 440 * k_mib;
        fp.vision_dynamic_peak_bytes = 440 * k_mib;
        fp.aux_mmap_bytes = 10988 * k_mib;
        fp.supports_embed_host = true;
        fp.supports_ple_ram = true;
        fp.supports_tier_parking = true;
        fp.supports_cpu_miss_compute = true;
        fp.has_slot_checkpoints = true;
        fp.decode_scratch_bytes = 320 * k_mib;
        fp.prefill = mem::WorkingSet{256 * k_mib, 450 * k_mib};
        fp.aliases_prefill_decode_scratch = true;
        fp.bytes_per_slot_state = 256 * k_mib;
        fp.bytes_per_checkpoint = 256 * k_mib;
        fp.bytes_per_verify_row = 12 * k_mib;
        fp.default_kv_format = kv::Format::int8;
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::int8)] =
            mem::KvFormatFootprint::layered(16, 10, 8 * k_kib, 8 * k_kib, 1 * k_kib, 512);
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] =
            mem::KvFormatFootprint::layered(16, 10, 8 * k_kib, 8 * k_kib, 1 * k_kib, 512);
        fp.kv_resident.supported = true;
        fp.kv_resident.min_resident_pages = 64;
        fp.kv_resident.max_selected_blocks_per_row = 64;
        fp.kv_resident.sparse_block_tokens = 16;
        fp.warm_graphs = models::qwen4::warm_graph_profile({
            .has_drafter = true,
            .record_taps = true,
            .use_trees = true,
            .has_sparse_attn = true,
        });
        fp.drafter.max_neural_slots = 4;
        fp.drafter.neural_slot_bytes = 32 * k_mib;
        fp.drafter.storage = mem::WorkingSet{420 * k_mib, 540 * k_mib};
        fp.drafter.choices = {
            spec::Placement{
                .format = weights::QuantFormat::int8,
                .compact_tier = 1,
                .device_bytes = 540 * k_mib,
                .load_peak_bytes = 540 * k_mib,
                .pinned_host_bytes = 128 * k_mib,
                .neural_slot_bytes = 32 * k_mib,
                .max_neural_slots = 4,
            },
        };
        return fp;
    };

    const mem::ModelFootprint qwen4_fp = make_qwen4_iq4xs_fp();
    mem::HostSnapshot host = make_host(128, 96, false);
    host.supports_avx2 = true;
    host.usable_physical_cores = 16;

    mem::DeviceSnapshot dev24 = make_dev(0, 24, 24, false, false, true);
    dev24.vmm_granularity_bytes = 2 * k_mib;
    dev24.facts.can_map_host_memory = true;
    const std::array<mem::DeviceSnapshot, 1> devs24{dev24};

    const mem::PoolLimits auto_spec_lim = mem::make_pool_limits(mem::PoolLimitsInput{
        .max_slots = 8,
        .recommended_max_slots = 8,
        .checkpoint_slots = 2,
        .max_spec_verify_rows = 128,
        .requested_max_batch_slots = 0,
        .cache_isolation_enabled = true,
        .use_multi_slot_spec = true,
        .max_neural_slots = 4,
        .max_suffix_slots = 8,
        .auto_expand_slots = true,
        .use_drafter_placement_neural_cap = true,
    });

    int prev_verify_rows = 0;
    int prev_ckpt = 0;
    int prev_slots = 0;
    bool have_prev = false;
    bool prev_spilled = true;
    bool prev_kv_res = true;
    int verify_at_18g = 0;
    int verify_at_20g = 0;
    for (std::size_t budget_gib = 16; budget_gib <= 24; ++budget_gib) {
        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::auto_fit, 1048576};
        req.kv_format = kv::Format::int8;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.has_drafter = true;
        req.use_cuda_graphs = true;
        req.max_decode_m = 16;
        req.preferred_prefill_tokens = 2048;
        req.kv_host_mode = tier::HostMode::auto_size;
        req.kv_resident_mode = gpu::KvResidentMode::auto_pick;
        req.vram_budget_bytes = budget_gib * k_gib;
        req.pool_limits = auto_spec_lim;

        const mem::MemoryPlan p = mem::plan(devs24, host, qwen4_fp, req);
        if (!p.is_feasible) continue;
        SEPPIA_TEST_CHECK(p.pool.max_spec_verify_rows != 1);
        if (budget_gib >= 18) {
            SEPPIA_TEST_CHECK(p.pool.max_spec_verify_rows >= 2);
            if (p.pool.max_slots >= 2) SEPPIA_TEST_CHECK(p.pool.checkpoint_slots >= 1);
            if (have_prev) {
                if (!prev_kv_res) SEPPIA_TEST_CHECK(!p.uses_kv_resident());
                if (!prev_spilled) SEPPIA_TEST_CHECK(!p.has_spilled_experts);
                const bool upgraded_tier =
                    (prev_kv_res && !p.uses_kv_resident()) ||
                    (prev_spilled && !p.has_spilled_experts) ||
                    p.pool.checkpoint_slots > prev_ckpt ||
                    p.pool.max_slots > prev_slots;
                if (!upgraded_tier) {
                    SEPPIA_TEST_CHECK(p.pool.max_spec_verify_rows >= prev_verify_rows);
                }
            }
            have_prev = true;
            prev_spilled = p.has_spilled_experts;
            prev_kv_res = p.uses_kv_resident();
            prev_verify_rows = p.pool.max_spec_verify_rows;
            prev_ckpt = p.pool.checkpoint_slots;
            prev_slots = p.pool.max_slots;
        }
        if (budget_gib == 18) verify_at_18g = p.pool.max_spec_verify_rows;
        if (budget_gib == 20) verify_at_20g = p.pool.max_spec_verify_rows;
        if (budget_gib >= 20) SEPPIA_TEST_CHECK(!p.uses_kv_resident());
    }
    SEPPIA_TEST_CHECK(verify_at_18g >= 2);
    SEPPIA_TEST_CHECK(verify_at_20g >= 16);

    {
        mem::PlanRequest q4_fixed_ctx{};
        q4_fixed_ctx.ctx = mem::CtxLimit{mem::CtxMode::fixed, 65536};
        q4_fixed_ctx.kv_format = kv::Format::int8;
        q4_fixed_ctx.is_kv_format_explicit = true;
        q4_fixed_ctx.kv_grow = true;
        q4_fixed_ctx.has_drafter = true;
        q4_fixed_ctx.use_cuda_graphs = true;
        q4_fixed_ctx.max_decode_m = 16;
        q4_fixed_ctx.preferred_prefill_tokens = 2048;
        q4_fixed_ctx.kv_host_mode = tier::HostMode::disabled;
        q4_fixed_ctx.kv_resident_mode = gpu::KvResidentMode::auto_pick;
        q4_fixed_ctx.vram_budget_bytes = 20 * k_gib;
        q4_fixed_ctx.pool_limits = auto_spec_lim;
        const mem::MemoryPlan q4_fixed = mem::plan(devs24, host, qwen4_fp, q4_fixed_ctx);
        SEPPIA_TEST_CHECK(q4_fixed.is_feasible);
        SEPPIA_TEST_CHECK(!q4_fixed.uses_kv_resident());
        SEPPIA_TEST_CHECK(q4_fixed.pool.max_spec_verify_rows >= 16);
    }

    {
        mem::ModelFootprint tight_dense{};
        tight_dense.num_layers = 32;
        tight_dense.static_dense_bytes = 6 * k_gib;
        tight_dense.embed_bytes = 256 * k_mib;
        tight_dense.lm_head_bytes = 256 * k_mib;
        tight_dense.decode_scratch_bytes = 128 * k_mib;
        tight_dense.prefill = mem::WorkingSet{128 * k_mib, 128 * k_mib};
        tight_dense.aliases_prefill_decode_scratch = true;
        tight_dense.has_slot_checkpoints = true;
        tight_dense.supports_tier_parking = true;
        tight_dense.bytes_per_slot_state = 256 * k_mib;
        tight_dense.bytes_per_checkpoint = 256 * k_mib;
        tight_dense.bytes_per_verify_row = 12 * k_mib;
        tight_dense.default_kv_format = kv::Format::fp8;
        tight_dense.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] =
            mem::KvFormatFootprint::layered(16, 32, 4 * k_kib, 4 * k_kib, 512, 256);
        tight_dense.kv_resident.supported = true;
        tight_dense.kv_resident.min_resident_pages = 64;
        tight_dense.kv_resident.max_selected_blocks_per_row = 64;
        tight_dense.kv_resident.sparse_block_tokens = 16;
        tight_dense.warm_graphs = mem::default_warm_graph_profile(true);
        tight_dense.drafter.max_neural_slots = 4;
        tight_dense.drafter.neural_slot_bytes = 16 * k_mib;
        tight_dense.drafter.storage = mem::WorkingSet{128 * k_mib, 128 * k_mib};
        tight_dense.drafter.choices = {
            spec::Placement{
                .format = weights::QuantFormat::fp8,
                .compact_tier = 1,
                .device_bytes = 128 * k_mib,
                .load_peak_bytes = 128 * k_mib,
                .pinned_host_bytes = 32 * k_mib,
                .neural_slot_bytes = 16 * k_mib,
                .max_neural_slots = 4,
            },
        };

        mem::DeviceSnapshot dev10 = make_dev(0, 10, 10, false, false, true);
        dev10.vmm_granularity_bytes = 2 * k_mib;
        const std::array<mem::DeviceSnapshot, 1> devs10{dev10};

        mem::PlanRequest base_req{};
        base_req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 8192};
        base_req.kv_format = kv::Format::fp8;
        base_req.is_kv_format_explicit = true;
        base_req.kv_grow = false;
        base_req.use_cuda_graphs = false;
        base_req.max_decode_m = 16;
        base_req.preferred_prefill_tokens = 1024;
        base_req.kv_host_mode = tier::HostMode::disabled;
        base_req.kv_resident_mode = gpu::KvResidentMode::auto_pick;

        const mem::PoolLimits lim_auto_spec = mem::make_pool_limits(mem::PoolLimitsInput{
            .max_slots = 4,
            .recommended_max_slots = 4,
            .checkpoint_slots = 1,
            .max_spec_verify_rows = 32,
            .requested_max_batch_slots = 0,
            .cache_isolation_enabled = true,
            .use_multi_slot_spec = true,
            .max_neural_slots = 4,
            .max_suffix_slots = 4,
            .auto_expand_slots = true,
        });

        mem::PlanRequest req_auto_spec = base_req;
        req_auto_spec.has_drafter = true;
        req_auto_spec.pool_limits = lim_auto_spec;
        req_auto_spec.vram_budget_bytes = 8 * k_gib;
        const mem::MemoryPlan p_auto_spec = mem::plan(devs10, host, tight_dense, req_auto_spec);
        SEPPIA_TEST_CHECK(p_auto_spec.is_feasible);
        SEPPIA_TEST_CHECK(!p_auto_spec.uses_kv_resident());
        SEPPIA_TEST_CHECK(p_auto_spec.pool.max_spec_verify_rows >= 16);
        SEPPIA_TEST_EQ(p_auto_spec.selected.preference.protected_work[1], 1);

        mem::PlanRequest req_ckpt_explicit = req_auto_spec;
        mem::PoolLimits lim_ckpt_explicit = lim_auto_spec;
        lim_ckpt_explicit.checkpoint_slots_explicit = true;
        lim_ckpt_explicit.target_checkpoint_slots = 1;
        req_ckpt_explicit.pool_limits = lim_ckpt_explicit;
        const mem::MemoryPlan p_ckpt_explicit =
            mem::plan(devs10, host, tight_dense, req_ckpt_explicit);
        SEPPIA_TEST_CHECK(p_ckpt_explicit.is_feasible);
        SEPPIA_TEST_EQ(p_ckpt_explicit.pool.checkpoint_slots, 1);
        SEPPIA_TEST_EQ(p_ckpt_explicit.selected.preference.protected_work[1], 1);
        SEPPIA_TEST_EQ(p_ckpt_explicit.selected.preference.protected_work[2], 1);

        mem::PlanRequest req_no_drafter = base_req;
        req_no_drafter.has_drafter = false;
        mem::PoolLimits lim_no_drafter = lim_auto_spec;
        lim_no_drafter.max_spec_verify_rows = 0;
        lim_no_drafter.max_neural_slots = 0;
        lim_no_drafter.max_suffix_slots = 8;
        req_no_drafter.pool_limits = lim_no_drafter;
        req_no_drafter.vram_budget_bytes = 8 * k_gib;
        const mem::MemoryPlan p_no_drafter = mem::plan(devs10, host, tight_dense, req_no_drafter);
        SEPPIA_TEST_CHECK(p_no_drafter.is_feasible);
        SEPPIA_TEST_EQ(p_no_drafter.pool.max_spec_verify_rows, 0);
        SEPPIA_TEST_EQ(p_no_drafter.selected.preference.protected_work[2],
                       std::min(2, p_no_drafter.pool.max_slots));

        mem::PlanRequest req_explicit_batch = req_auto_spec;
        req_explicit_batch.is_max_batch_explicit = true;
        req_explicit_batch.max_batch_slots = 2;
        mem::PoolLimits lim_explicit_batch = lim_auto_spec;
        lim_explicit_batch.auto_expand_slots = false;
        lim_explicit_batch.target_active_slots = 2;
        req_explicit_batch.pool_limits = lim_explicit_batch;
        const mem::MemoryPlan p_explicit_batch =
            mem::plan(devs10, host, tight_dense, req_explicit_batch);
        SEPPIA_TEST_CHECK(p_explicit_batch.is_feasible);
        SEPPIA_TEST_EQ(p_explicit_batch.pool.max_slots, 2);
        SEPPIA_TEST_EQ(p_explicit_batch.selected.preference.protected_work[1], 2);
    }

    {
        mem::DeviceSnapshot dev96 = make_dev(0, 96, 96, false, false, true);
        dev96.vmm_granularity_bytes = 2 * k_mib;
        dev96.facts.can_map_host_memory = true;
        const std::array<mem::DeviceSnapshot, 1> devs96{dev96};

        mem::PlanRequest req96{};
        req96.ctx = mem::CtxLimit{mem::CtxMode::auto_fit, 1048576};
        req96.kv_format = kv::Format::fp8;
        req96.is_kv_format_explicit = false;
        req96.kv_grow = true;
        req96.has_drafter = true;
        req96.use_cuda_graphs = true;
        req96.max_decode_m = 16;
        req96.preferred_prefill_tokens = 4096;
        req96.kv_host_mode = tier::HostMode::auto_size;
        req96.kv_resident_mode = gpu::KvResidentMode::auto_pick;
        req96.pool_limits = auto_spec_lim;

        const mem::MemoryPlan p96 = mem::plan(devs96, host, qwen4_fp, req96);
        SEPPIA_TEST_CHECK(p96.is_feasible);
        SEPPIA_TEST_EQ(p96.pool.kv.ctx_tokens, 1048576);
        SEPPIA_TEST_CHECK(!p96.uses_kv_resident());
        SEPPIA_TEST_CHECK(!p96.has_spilled_experts);
        SEPPIA_TEST_EQ(p96.pool.max_slots, 8);
        SEPPIA_TEST_EQ(p96.pool.max_spec_verify_rows, mem::cap_verify_rows(8, 8, 128));
        SEPPIA_TEST_EQ(p96.pool.checkpoint_slots, 1);
    }
}

void test_issue740_residency_denominator_ssot() {
    auto assert_entrypoints_match = [](const std::filesystem::path& model_path,
                                       const engine::PlanHardware& hw,
                                       const std::vector<std::string>& extra_args,
                                       int expected_total_layers, bool expect_spilled,
                                       int expected_resident_layers_if_fixed) {
        const models::DetectedModel detected = models::detect_model(model_path);

        Options opts{};
        opts.model_path = model_path;
        opts.use_cuda_graphs = false;
        opts.overrides.ctx = mem::CtxLimit{mem::CtxMode::fixed, 2048};
        opts.overrides.drafter = spec::Kind::none;
        const auto planned = engine::plan_model_memory(opts, detected, hw, false);
        SEPPIA_TEST_CHECK(planned.plan.is_feasible);
        SEPPIA_TEST_EQ(planned.plan.total_layers, expected_total_layers);
        SEPPIA_TEST_EQ(planned.plan.has_spilled_experts, expect_spilled);
        if (expect_spilled) {
            SEPPIA_TEST_CHECK(planned.plan.resident_layers >= 0 &&
                              planned.plan.resident_layers < expected_total_layers);
            SEPPIA_TEST_CHECK(planned.plan.resident_ratio > 0.0 &&
                              planned.plan.resident_ratio < 1.0);
        } else {
            SEPPIA_TEST_EQ(planned.plan.resident_layers, expected_total_layers);
            SEPPIA_TEST_CHECK(std::abs(planned.plan.resident_ratio - 1.0) < 1e-12);
        }
        if (expected_resident_layers_if_fixed >= 0) {
            SEPPIA_TEST_EQ(planned.plan.resident_layers, expected_resident_layers_if_fixed);
        }

        auto direct_req = engine::make_plan_request(planned.resolved, false);
        direct_req.vram_budget_bytes = mem::effective_vram_budget(hw.devices.front(), direct_req);
        direct_req.kv_grow = direct_req.kv_grow && hw.vmm_supported;
        direct_req.pressures = hw.pressures;
        direct_req.preferred_prefill_tokens = planned.resolved.profile.prefill_chunk_tokens;
        const auto* fam = models::find_family(detected.family);
        SEPPIA_TEST_CHECK(fam != nullptr);
        const auto& batch = fam->caps.batch;
        direct_req.pool_limits = mem::make_pool_limits(mem::PoolLimitsInput{
            .max_slots = batch.max_slots,
            .recommended_max_slots = batch.recommended_max_slots,
            .checkpoint_slots = batch.checkpoint_slots,
            .max_spec_verify_rows =
                std::min(batch.max_spec_verify_rows, spec::k_batch_max_verify_rows),
            .requested_max_batch_slots = planned.resolved.options.max_batch_slots,
            .requested_checkpoint_slots = planned.resolved.options.checkpoint_slots,
            .cache_isolation_enabled =
                planned.resolved.options.cache_isolation != tier::CacheIsolation::off,
            .use_multi_slot_spec = planned.resolved.options.use_multi_slot_spec,
            .hybrid_max_decode_rows = moe::k_spill_max_decode_rows,
            .auto_expand_slots = planned.resolved.options.max_batch_slots == 0,
        });
        const mem::MemoryPlan direct_plan =
            mem::plan(hw.devices, hw.host, planned.footprint, direct_req);
        SEPPIA_TEST_CHECK(direct_plan.is_feasible);
        SEPPIA_TEST_EQ(direct_plan.total_layers, planned.plan.total_layers);
        SEPPIA_TEST_EQ(direct_plan.resident_layers, planned.plan.resident_layers);
        SEPPIA_TEST_EQ(direct_plan.has_spilled_experts, planned.plan.has_spilled_experts);
        SEPPIA_TEST_CHECK(std::abs(direct_plan.resident_ratio - planned.plan.resident_ratio) <
                          1e-12);

        const std::string fmt_text = mem::format_plan(planned.plan, false);
        const std::string expect_frac = std::to_string(planned.plan.resident_layers) + "/" +
                                        std::to_string(expected_total_layers);
        SEPPIA_TEST_CHECK(fmt_text.find(expect_frac) != std::string::npos);

        const auto fmt_json = nlohmann::json::parse(mem::format_plan(planned.plan, true));
        SEPPIA_TEST_EQ(fmt_json.at("total_layers").get<int>(), planned.plan.total_layers);
        SEPPIA_TEST_EQ(fmt_json.at("resident_layers").get<int>(), planned.plan.resident_layers);
        SEPPIA_TEST_EQ(fmt_json.at("has_spilled_experts").get<bool>(),
                       planned.plan.has_spilled_experts);
        SEPPIA_TEST_CHECK(
            std::abs(fmt_json.at("resident_ratio").get<double>() - planned.plan.resident_ratio) <
            1e-9);

        std::vector<std::string> storage{
            "seppia", model_path.string(), "--json", "--ctx", "2048", "--no-cuda-graphs",
            "--drafter", "none"};
        for (const auto& a : extra_args) storage.push_back(a);
        std::vector<char*> argv;
        argv.reserve(storage.size());
        for (auto& s : storage) argv.push_back(s.data());
        std::ostringstream out;
        std::ostringstream err;
        const int rc =
            cli::run_plan(static_cast<int>(argv.size()), argv.data(), hw, out, err);
        SEPPIA_TEST_EQ(rc, 0);
        const auto cli_json = nlohmann::json::parse(out.str());
        SEPPIA_TEST_CHECK(cli_json.at("is_feasible").get<bool>());
        SEPPIA_TEST_EQ(cli_json.at("total_layers").get<int>(), planned.plan.total_layers);
        SEPPIA_TEST_EQ(cli_json.at("resident_layers").get<int>(), planned.plan.resident_layers);
        SEPPIA_TEST_EQ(cli_json.at("has_spilled_experts").get<bool>(),
                       planned.plan.has_spilled_experts);
        SEPPIA_TEST_CHECK(
            std::abs(cli_json.at("resident_ratio").get<double>() - planned.plan.resident_ratio) <
            1e-9);
    };

    test::TempDir tmp("seppia_issue740_residency");

    {
        const auto nc_gguf = tmp.child("nemochonk_29moe_40total.gguf");
        const int total_layers = 40;
        const int moe_layers = 29;
        const int experts = 64;
        const std::string pattern =
            "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEMEM-";
        const auto sched = models::nemochonk::parse_hybrid_pattern(pattern);
        SEPPIA_TEST_EQ(sched.num_blocks(), total_layers);
        SEPPIA_TEST_EQ(sched.num_moe, moe_layers);

        test::GgufWriter w;
        const uint64_t n_tensors = static_cast<uint64_t>(3 + moe_layers * 2);
        w.header(n_tensors, 18);
        w.kv_str("general.architecture", "nemochonk");
        w.kv_str("nemochonk.hybrid_layer_pattern", pattern);
        w.kv_u32("nemochonk.embedding_length", 512);
        w.kv_u32("nemochonk.block_count", static_cast<uint32_t>(total_layers));
        w.kv_u32("nemochonk.attention.head_count", 8);
        w.kv_u32("nemochonk.attention.head_count_kv", 1);
        w.kv_u32("nemochonk.attention.key_length", 256);
        w.kv_u32("nemochonk.feed_forward_length", 1024);
        w.kv_u32("nemochonk.expert_feed_forward_length", 512);
        w.kv_u32("nemochonk.expert_shared_feed_forward_length", 256);
        w.kv_u32("nemochonk.expert_count", static_cast<uint32_t>(experts));
        w.kv_u32("nemochonk.expert_used_count", 4);
        w.kv_u32("nemochonk.vocab_size", 4096);
        w.kv_u32("nemochonk.rope.dimension_count", 64);
        w.kv_f32("nemochonk.rope.freq_base", 10000.0f);
        w.kv_f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
        w.kv_u32("nemochonk.moe_latent_size", 256);
        w.kv_u32("nemochonk.hyper_connection.count", 3);

        const uint64_t exp_bytes = 512ULL * 256ULL * static_cast<uint64_t>(experts) * 2ULL;
        auto add_t = [&](const std::string& name, std::initializer_list<uint64_t> dims) {
            w.str(name);
            w.pod<uint32_t>(static_cast<uint32_t>(dims.size()));
            for (uint64_t d : dims) w.pod<uint64_t>(d);
            w.pod<uint32_t>(30u);
            w.pod<uint64_t>(0ULL);
        };
        add_t("token_embd.weight", {512, 4096});
        add_t("output.weight", {512, 4096});
        add_t("blk.0.attn_q.weight", {512, 512});
        for (int b = 0; b < total_layers; ++b) {
            if (sched.blocks[static_cast<std::size_t>(b)].ffn != models::nemochonk::FfnKind::moe) {
                continue;
            }
            add_t("blk." + std::to_string(b) + ".ffn_up_exps.weight",
                  {256, 512, static_cast<uint64_t>(experts)});
            add_t("blk." + std::to_string(b) + ".ffn_down_exps.weight",
                  {512, 256, static_cast<uint64_t>(experts)});
        }
        w.pad_to(32);
        std::vector<std::byte> zeros(static_cast<std::size_t>(exp_bytes), std::byte{0});
        w.raw(zeros.data(), zeros.size());
        w.write_to(nc_gguf);

        mem::DeviceSnapshot tight_dev = make_dev(0, 2, 2);
        tight_dev.total_vram_bytes = 2 * k_gib;
        tight_dev.cuda_free_bytes = 950 * k_mib;
        const engine::PlanHardware hw_tight{{tight_dev}, make_host(32, 24)};
        assert_entrypoints_match(nc_gguf, hw_tight, {}, moe_layers, true, -1);

        const engine::PlanHardware hw_roomy{{make_dev(0, 24, 22)}, make_host(64, 48)};
        assert_entrypoints_match(nc_gguf, hw_roomy, {}, moe_layers, false, moe_layers);
    }

    {
        const auto q4_gguf = tmp.child("qwen4_40moe_40total.gguf");
        const int layers = 40;
        const int experts = 64;
        test::GgufWriter w;
        const uint64_t n_tensors = static_cast<uint64_t>(3 + layers * 2);
        w.header(n_tensors, 27);
        w.kv_str("general.architecture", "qwen4exp");
        w.kv_u32("qwen4exp.embedding_length", 512);
        w.kv_u32("qwen4exp.block_count", static_cast<uint32_t>(layers));
        w.kv_u32("qwen4exp.attention.head_count", 8);
        w.kv_u32("qwen4exp.attention.head_count_kv", 2);
        w.kv_u32("qwen4exp.attention.key_length", 64);
        w.kv_u32("qwen4exp.expert_feed_forward_length", 512);
        w.kv_u32("qwen4exp.expert_shared_feed_forward_length", 256);
        w.kv_u32("qwen4exp.expert_count", static_cast<uint32_t>(experts));
        w.kv_u32("qwen4exp.expert_used_count", 4);
        w.kv_u32("qwen4exp.vocab_size", 4096);
        w.kv_u32("qwen4exp.rope.dimension_count", 64);
        w.kv_f32("qwen4exp.rope.freq_base", 10000000.0f);
        w.kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
        w.kv_u32("qwen4exp.full_attention_interval", 4);
        w.kv_u32("qwen4exp.hyper_connection.count", 4);
        w.kv_u32("qwen4exp.hyper_connection.low_rank", 64);
        w.kv_u32("qwen4exp.ssm.group_count", 8);
        w.kv_u32("qwen4exp.ssm.time_step_rank", 16);
        w.kv_u32("qwen4exp.ssm.state_size", 64);
        w.kv_u32("qwen4exp.ssm.conv_kernel", 4);
        w.kv_u32("qwen4exp.attention.indexer.head_count", 4);
        w.kv_u32("qwen4exp.attention.indexer.key_length", 64);
        w.kv_u32("qwen4exp.attention.indexer.top_k", 1024);
        const std::array<uint32_t, 4> cr{0, 0, 0, 4};
        w.kv_u32_array("qwen4exp.attention.compress_ratios", cr);
        const std::array<uint32_t, 1> ple_l{1};
        w.kv_u32_array("qwen4exp.ple.layers", ple_l);
        w.kv_u32("qwen4exp.embedding_length_per_layer_input", 64);

        const uint64_t exp_bytes = 512ULL * 256ULL * static_cast<uint64_t>(experts) * 2ULL;
        auto add_t = [&](const std::string& name, std::initializer_list<uint64_t> dims) {
            w.str(name);
            w.pod<uint32_t>(static_cast<uint32_t>(dims.size()));
            for (uint64_t d : dims) w.pod<uint64_t>(d);
            w.pod<uint32_t>(30u);
            w.pod<uint64_t>(0ULL);
        };
        add_t("token_embd.weight", {512, 4096});
        add_t("output.weight", {512, 4096});
        add_t("blk.0.attn_q.weight", {512, 512});
        for (int b = 0; b < layers; ++b) {
            add_t("blk." + std::to_string(b) + ".ffn_gate_exps.weight",
                  {256, 512, static_cast<uint64_t>(experts)});
            add_t("blk." + std::to_string(b) + ".ffn_down_exps.weight",
                  {512, 256, static_cast<uint64_t>(experts)});
        }
        w.pad_to(32);
        std::vector<std::byte> zeros(static_cast<std::size_t>(exp_bytes), std::byte{0});
        w.raw(zeros.data(), zeros.size());
        w.write_to(q4_gguf);

        mem::DeviceSnapshot tight_dev = make_dev(0, 2, 2);
        tight_dev.total_vram_bytes = 2 * k_gib;
        tight_dev.cuda_free_bytes = 1400 * k_mib;
        const engine::PlanHardware hw_tight{{tight_dev}, make_host(32, 24)};
        assert_entrypoints_match(q4_gguf, hw_tight, {}, layers, true, -1);

        const engine::PlanHardware hw_roomy{{make_dev(0, 24, 22)}, make_host(64, 48)};
        assert_entrypoints_match(q4_gguf, hw_roomy, {}, layers, false, layers);
    }

    {
        const auto dense_dir = tmp.child("muse_glimmer_52_dense");
        test::write_text_file(
            dense_dir / "config.json",
            R"({"model_type":"muse_glimmer","hidden_size":1536,"num_hidden_layers":52,"num_attention_heads":12,
                "num_key_value_heads":2,"head_dim":128,"intermediate_size":6144,"vocab_size":262144})");
        const std::vector<std::byte> dummy_embed(16 * 16 * 2, std::byte{0});
        const weights::safetensors::WriteTensor wt{"model.embed_tokens.weight",
                                                   weights::Storage::bf16, {16, 16}, dummy_embed};
        weights::safetensors::write_file(dense_dir / "model.safetensors", std::span(&wt, 1));

        const engine::PlanHardware hw_24g{{make_dev(0, 24, 22)}, make_host(64, 48)};
        assert_entrypoints_match(dense_dir, hw_24g, {}, 52, false, 52);
    }

    {
        mem::ModelFootprint hybrid_fp{};
        hybrid_fp.num_layers = 40;
        for (int i = 0; i < 29; ++i) {
            hybrid_fp.moe_layers.push_back(
                mem::LayerExpertFootprint{.layer = i + 3, .experts = 512, .top_k = 10});
        }
        mem::MemoryPlan spilled{};
        spilled.is_feasible = true;
        spilled.has_spilled_experts = true;
        for (int i = 0; i < 29; ++i) {
            spilled.expert_layers.push_back(mem::LayerExpertPlan{
                .layer = i + 3,
                .primary_vram_slots = 88,
                .ram_slots = 512,
            });
        }
        mem::apply_residency(spilled, hybrid_fp);
        SEPPIA_TEST_EQ(spilled.total_layers, 29);
        SEPPIA_TEST_EQ(spilled.resident_layers, 5);
        SEPPIA_TEST_CHECK(spilled.has_spilled_experts);
        SEPPIA_TEST_CHECK(std::abs(spilled.resident_ratio - (88.0 / 512.0)) < 1e-12);

        for (auto& lp : spilled.expert_layers) lp.primary_vram_slots = 512;
        mem::apply_residency(spilled, hybrid_fp);
        SEPPIA_TEST_EQ(spilled.total_layers, 29);
        SEPPIA_TEST_EQ(spilled.resident_layers, 29);
        SEPPIA_TEST_CHECK(!spilled.has_spilled_experts);
        SEPPIA_TEST_CHECK(std::abs(spilled.resident_ratio - 1.0) < 1e-12);
    }

    {
        mem::ModelFootprint hetero_fp{};
        hetero_fp.num_layers = 10;
        hetero_fp.moe_layers.push_back(mem::LayerExpertFootprint{.layer = 1, .experts = 64});
        hetero_fp.moe_layers.push_back(mem::LayerExpertFootprint{.layer = 4, .experts = 128});

        mem::MemoryPlan plan{};
        plan.has_spilled_experts = true;
        plan.expert_layers.push_back(
            mem::LayerExpertPlan{.layer = 1, .primary_vram_slots = 32, .ram_slots = 64});
        plan.expert_layers.push_back(
            mem::LayerExpertPlan{.layer = 4, .primary_vram_slots = 128, .ram_slots = 128});
        mem::apply_residency(plan, hetero_fp);
        SEPPIA_TEST_EQ(plan.total_layers, 2);
        SEPPIA_TEST_EQ(plan.resident_layers, 1);
        SEPPIA_TEST_CHECK(plan.has_spilled_experts);
        SEPPIA_TEST_CHECK(std::abs(plan.resident_ratio - (160.0 / 192.0)) < 1e-12);

        mem::ModelFootprint zero_exp_fp{};
        zero_exp_fp.num_layers = 10;
        mem::MemoryPlan fallback_plan{};
        fallback_plan.has_spilled_experts = true;
        fallback_plan.expert_layers.push_back(
            mem::LayerExpertPlan{.layer = 1, .primary_vram_slots = 128, .ram_slots = 128});
        fallback_plan.expert_layers.push_back(
            mem::LayerExpertPlan{.layer = 4, .primary_vram_slots = 128, .ram_slots = 128});
        mem::apply_residency(fallback_plan, zero_exp_fp);
        SEPPIA_TEST_EQ(fallback_plan.total_layers, 2);
        SEPPIA_TEST_EQ(fallback_plan.resident_layers, 2);
        SEPPIA_TEST_CHECK(!fallback_plan.has_spilled_experts);
        SEPPIA_TEST_CHECK(std::abs(fallback_plan.resident_ratio - 1.0) < 1e-12);
    }
}

void test_s2_real_probe_residency_priority_m5_and_choice_rank_soundness() {
    auto set_pw = [](mem::ChoiceRank& r, int chunk, int a, int b, int c, int verify, int d,
                     int e) {
        r.protected_work[0] = chunk;
        r.protected_work[1] = a;
        r.protected_work[2] = b;
        r.protected_work[3] = c;
        r.protected_work[4] = verify;
        r.protected_work[5] = d;
        r.protected_work[6] = e;
    };
    {
        std::vector<mem::ChoiceRank> ranks;
        for (const int ctx : {65536, 131072}) {
            for (const std::size_t prof : {std::size_t{0}, std::size_t{1}}) {
                for (const bool kv_res : {false, true}) {
                    for (const bool full_res : {false, true}) {
                        for (const int verify : {16, 48}) {
                            for (const int chunk : {2048, 8192}) {
                                mem::ChoiceRank r{};
                                r.ctx_tokens = ctx;
                                r.profile_order = prof;
                                r.uses_kv_resident = kv_res;
                                r.is_fully_resident = full_res;
                                set_pw(r, chunk, 1, 1, 2, verify, 2, 512);
                                r.tier_order = full_res ? 0u : 2u;
                                r.has_pinned_host_table = true;
                                r.allows_direct_dispatch = true;
                                ranks.push_back(r);
                            }
                        }
                    }
                }
            }
        }
        for (std::size_t i = 0; i < ranks.size(); ++i) {
            SEPPIA_TEST_EQ(mem::compare_choice_rank(ranks[i], ranks[i]), 0);
            for (std::size_t j = 0; j < ranks.size(); ++j) {
                const int cmp_ij = mem::compare_choice_rank(ranks[i], ranks[j]);
                const int cmp_ji = mem::compare_choice_rank(ranks[j], ranks[i]);
                SEPPIA_TEST_EQ(cmp_ij, -cmp_ji);
                if (cmp_ij > 0) {
                    for (std::size_t k = 0; k < ranks.size(); ++k) {
                        if (mem::compare_choice_rank(ranks[j], ranks[k]) >= 0) {
                            SEPPIA_TEST_EQ(mem::compare_choice_rank(ranks[i], ranks[k]), 1);
                        }
                    }
                }
                for (const bool can_beat_pw : {false, true}) {
                    const bool valid_pw_ub =
                        can_beat_pw ||
                        !std::lexicographical_compare(
                            std::begin(ranks[j].protected_work),
                            std::end(ranks[j].protected_work),
                            std::begin(ranks[i].protected_work),
                            std::end(ranks[i].protected_work));
                    if (!valid_pw_ub) continue;
                    mem::ChoiceUpperBound ub{};
                    ub.max_ctx_tokens = ranks[i].ctx_tokens;
                    ub.min_profile_order = ranks[i].profile_order;
                    ub.must_use_kv_resident = ranks[i].uses_kv_resident;
                    ub.can_be_fully_resident = ranks[i].is_fully_resident;
                    ub.can_beat_protected_work = can_beat_pw;
                    ub.min_tier_order = ranks[i].tier_order;
                    ub.can_have_pinned_host_table = ranks[i].has_pinned_host_table;
                    ub.can_allow_direct_dispatch = ranks[i].allows_direct_dispatch;
                    ub.min_working_set_order = ranks[i].working_set_order;
                    ub.max_resident_experts = ranks[i].resident_experts;
                    ub.max_min_cached_slots = ranks[i].min_cached_slots;
                    ub.min_vision_order = ranks[i].vision_order;
                    ub.max_active_slots = ranks[i].active_slots;
                    ub.min_upgrade_order = ranks[i].upgrade_order;
                    ub.max_checkpoint_slots = ranks[i].checkpoint_slots;
                    if (cmp_ij >= 0) {
                        SEPPIA_TEST_CHECK(mem::can_outrank(ub, ranks[j]));
                    }
                }
            }
        }

        mem::ChoiceRank full_res_min_chunk{};
        full_res_min_chunk.ctx_tokens = 65536;
        full_res_min_chunk.profile_order = 0;
        full_res_min_chunk.uses_kv_resident = false;
        full_res_min_chunk.is_fully_resident = true;
        set_pw(full_res_min_chunk, 2048, 1, 1, 1, 16, 1, 512);
        full_res_min_chunk.tier_order = 0;

        mem::ChoiceRank spilled_big_verify = full_res_min_chunk;
        spilled_big_verify.is_fully_resident = false;
        set_pw(spilled_big_verify, 8192, 1, 1, 2, 48, 2, 512);
        spilled_big_verify.tier_order = 2;

        SEPPIA_TEST_EQ(mem::compare_choice_rank(full_res_min_chunk, spilled_big_verify), 1);
        SEPPIA_TEST_EQ(mem::compare_choice_rank(spilled_big_verify, full_res_min_chunk), -1);

        mem::ChoiceUpperBound spilled_ub{};
        spilled_ub.max_ctx_tokens = 65536;
        spilled_ub.min_profile_order = 0;
        spilled_ub.must_use_kv_resident = false;
        spilled_ub.can_be_fully_resident = false;
        spilled_ub.can_beat_protected_work = true;
        spilled_ub.min_tier_order = 2;
        SEPPIA_TEST_CHECK(!mem::can_outrank(spilled_ub, full_res_min_chunk));
    }

    {
        const ModelConfig cfg = ModelConfig::qwen4_35b_a3b();
        const models::Family* q4 = models::find_family(models::ArchFamily::qwen4);
        SEPPIA_TEST_CHECK(q4 != nullptr && q4->probe_footprint != nullptr);

        mem::DeviceSnapshot dev24 = make_dev(0, 24, 23, false, false, true);
        dev24.vmm_granularity_bytes = 2 * k_mib;
        dev24.facts.can_map_host_memory = true;

        models::FootprintProbeInput pin{};
        pin.config = cfg;
        pin.facts = dev24.facts;
        pin.profile.prefill_chunk_tokens = 8192;
        pin.profile.precision.kv = kv::Format::fp8;
        pin.has_drafter = true;

        mem::ModelFootprint fp = q4->probe_footprint(pin);
        SEPPIA_TEST_CHECK(fp.min_prefill_chunk_tokens > 0);
        SEPPIA_TEST_CHECK(fp.prefill.minimum_bytes < fp.prefill.preferred_bytes);
        SEPPIA_TEST_CHECK(fp.bytes_per_verify_row > 0);

        fp.static_dense_bytes = 2100u * k_mib;
        fp.lm_head_bytes = 600u * k_mib;
        fp.embed_bytes = 600u * k_mib;
        fp.moe_layers.clear();
        fp.moe_layers.reserve(40);
        for (int l = 0; l < 40; ++l) {
            fp.moe_layers.push_back(mem::LayerExpertFootprint{
                .layer = l,
                .experts = 256,
                .top_k = 8,
                .expert_slab_bytes = 1480u * k_kib,
                .size_class_id = 0,
            });
        }
        fp.supports_cpu_miss_compute = true;

        const mem::HostSnapshot host = make_host(128, 96);
        const mem::PoolLimits lim = mem::make_pool_limits(mem::PoolLimitsInput{
            .max_slots = 64,
            .recommended_max_slots = 32,
            .checkpoint_slots = 8,
            .max_spec_verify_rows = 128,
            .requested_max_batch_slots = 0,
            .requested_checkpoint_slots = std::nullopt,
            .cache_isolation_enabled = true,
            .use_multi_slot_spec = true,
            .max_neural_slots = 8,
            .max_suffix_slots = 0,
            .hybrid_max_decode_rows = 32,
            .auto_expand_slots = true,
        });

        const std::array<mem::DeviceSnapshot, 1> devs24{dev24};

        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 32768};
        req.kv_format = kv::Format::fp8;
        req.is_kv_format_explicit = true;
        req.kv_grow = true;
        req.has_drafter = true;
        req.solo_wide = mem::SoloWideMode::none;
        req.use_cuda_graphs = true;
        req.max_decode_m = 8;
        req.preferred_prefill_tokens = 8192;
        req.kv_host_mode = tier::HostMode::auto_size;
        req.pool_limits = lim;

        const mem::MemoryPlan plan24 = mem::plan(devs24, host, fp, req);
        SEPPIA_TEST_CHECK(plan24.is_feasible);
        SEPPIA_TEST_CHECK(!plan24.has_spilled_experts);
        SEPPIA_TEST_EQ(plan24.expert_backing, mem::ExpertBacking::none);
        SEPPIA_TEST_CHECK(plan24.pool.max_spec_verify_rows >= 48);

        mem::DeviceSnapshot dev96 = make_dev(0, 96, 95, false, false, true);
        dev96.vmm_granularity_bytes = 2 * k_mib;
        dev96.facts.can_map_host_memory = true;
        const std::array<mem::DeviceSnapshot, 1> devs96{dev96};
        const mem::MemoryPlan plan96 = mem::plan(devs96, host, fp, req);
        SEPPIA_TEST_CHECK(plan96.is_feasible);
        SEPPIA_TEST_CHECK(!plan96.has_spilled_experts);
        SEPPIA_TEST_EQ(plan96.expert_backing, mem::ExpertBacking::none);
        SEPPIA_TEST_EQ(plan96.pool.max_slots, 32);
        SEPPIA_TEST_EQ(plan96.pool.max_spec_verify_rows, 128);
        SEPPIA_TEST_EQ(plan96.pool.prefill_chunk_tokens, 8192);

        mem::ModelFootprint fp_tight_chunk = fp;
        fp_tight_chunk.prefill = mem::WorkingSet{256u * k_mib, 2600u * k_mib};
        mem::PlanRequest req_tight = req;
        req_tight.vram_budget_bytes = 20u * k_gib;
        const mem::MemoryPlan plan_tight = mem::plan(devs24, host, fp_tight_chunk, req_tight);
        SEPPIA_TEST_CHECK(plan_tight.is_feasible);
        SEPPIA_TEST_CHECK(!plan_tight.has_spilled_experts);
        SEPPIA_TEST_EQ(plan_tight.expert_backing, mem::ExpertBacking::none);
        SEPPIA_TEST_EQ(plan_tight.pool.prefill_chunk_tokens, fp_tight_chunk.min_prefill_chunk_tokens);
    }
}

void test_can_beat_protected_work_no_pool_limits_min_prefill_vs_full_prefill() {
    mem::ModelFootprint fp{};
    fp.num_layers = 16;
    fp.static_dense_bytes = 8000u * k_mib;
    fp.lm_head_bytes = 512u * k_mib;
    fp.decode_scratch_bytes = 256u * k_mib;
    fp.min_prefill_chunk_tokens = 2048;
    fp.max_prefill_chunk_tokens = 8192;
    fp.prefill = mem::WorkingSet{256u * k_mib, 2048u * k_mib};
    fp.default_kv_format = kv::Format::fp8;
    fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = {16, 64u * k_kib, 0};
    fp.drafter.max_neural_slots = 4;

    const spec::Placement ws0{
        .format = weights::QuantFormat::int8,
        .compact_tier = 1,
        .device_bytes = 2000u * k_mib,
        .load_peak_bytes = 2000u * k_mib,
        .neural_slot_bytes = 64u * k_mib,
        .max_neural_slots = 4,
    };
    const spec::Placement ws1{
        .format = weights::QuantFormat::int8,
        .compact_tier = 0,
        .device_bytes = 200u * k_mib,
        .load_peak_bytes = 200u * k_mib,
        .neural_slot_bytes = 64u * k_mib,
        .max_neural_slots = 4,
    };

    const std::array dev16{make_dev(0, 16, 15, false, false, true)};
    const mem::HostSnapshot host = make_host(64, 48);

    mem::PlanRequest req{};
    req.ctx = {mem::CtxMode::fixed, 8192};
    req.kv_format = kv::Format::fp8;
    req.is_kv_format_explicit = true;
    req.kv_grow = true;
    req.has_drafter = true;
    req.use_cuda_graphs = false;
    req.preferred_prefill_tokens = 8192;
    req.kv_host_mode = tier::HostMode::disabled;
    req.vram_reserve_bytes = 0;
    req.vram_budget_bytes = 12200u * k_mib;
    req.pool_limits = std::nullopt;

    mem::ModelFootprint fp_ws0 = fp;
    fp_ws0.drafter.choices = {ws0};
    const mem::MemoryPlan plan_ws0 = mem::plan(dev16, host, fp_ws0, req);
    SEPPIA_TEST_CHECK(plan_ws0.is_feasible);
    SEPPIA_TEST_CHECK(plan_ws0.selected.capacity.is_fully_resident);
    SEPPIA_TEST_CHECK(plan_ws0.drafter_placement.has_value());
    SEPPIA_TEST_EQ(plan_ws0.drafter_placement->compact_tier, 1);
    SEPPIA_TEST_EQ(plan_ws0.pool.prefill_chunk_tokens, fp.min_prefill_chunk_tokens);

    mem::ModelFootprint fp_both = fp;
    fp_both.drafter.choices = {ws0, ws1};
    const mem::MemoryPlan plan_both = mem::plan(dev16, host, fp_both, req);
    SEPPIA_TEST_CHECK(plan_both.is_feasible);
    SEPPIA_TEST_CHECK(plan_both.selected.capacity.is_fully_resident);
    SEPPIA_TEST_CHECK(plan_both.drafter_placement.has_value());
    SEPPIA_TEST_EQ(plan_both.drafter_placement->compact_tier, 0);
    SEPPIA_TEST_EQ(plan_both.pool.prefill_chunk_tokens, req.preferred_prefill_tokens);
}

void test_snap_step_row_bucket_boundaries() {
    mem::WarmGraphProfile empty_profile{};
    for (int rows : {std::numeric_limits<int>::min(), -1, 0, 1, 9, 17, 33, 128, 160, 255, 256,
                     std::numeric_limits<int>::max()}) {
        SEPPIA_TEST_EQ(mem::snap_step_row_bucket(rows, empty_profile), rows);
    }

    mem::WarmGraphProfile bucketed{};
    mem::set_step_row_buckets(bucketed, models::muse_glimmer::k_step_row_buckets);
    SEPPIA_TEST_EQ(mem::snap_step_row_bucket(std::numeric_limits<int>::min(), bucketed),
                   std::numeric_limits<int>::min());
    SEPPIA_TEST_EQ(mem::snap_step_row_bucket(-1, bucketed), -1);
    SEPPIA_TEST_EQ(mem::snap_step_row_bucket(0, bucketed), 0);
    SEPPIA_TEST_EQ(mem::snap_step_row_bucket(1, bucketed), 1);
    SEPPIA_TEST_EQ(mem::snap_step_row_bucket(9, bucketed), 12);
    SEPPIA_TEST_EQ(mem::snap_step_row_bucket(17, bucketed), 24);
    SEPPIA_TEST_EQ(mem::snap_step_row_bucket(33, bucketed), 48);
    SEPPIA_TEST_EQ(mem::snap_step_row_bucket(128, bucketed), 128);
    SEPPIA_TEST_EQ(mem::snap_step_row_bucket(160, bucketed), 160);
    SEPPIA_TEST_EQ(mem::snap_step_row_bucket(255, bucketed), 255);
    SEPPIA_TEST_EQ(mem::snap_step_row_bucket(256, bucketed), 256);
    SEPPIA_TEST_EQ(mem::snap_step_row_bucket(std::numeric_limits<int>::max(), bucketed),
                   std::numeric_limits<int>::max());

    mem::WarmGraphProfile corrupt = bucketed;
    corrupt.step_row_bucket_count = 255;
    for (std::size_t i = models::muse_glimmer::k_step_row_buckets.size();
         i < corrupt.step_row_buckets.size(); ++i) {
        corrupt.step_row_buckets[i] = 200;
    }
    SEPPIA_TEST_EQ(mem::snap_step_row_bucket(17, corrupt), 24);
    SEPPIA_TEST_EQ(mem::snap_step_row_bucket(160, corrupt), 200);
    SEPPIA_TEST_EQ(mem::snap_step_row_bucket(256, corrupt), 256);

    const mem::WarmBatch b128{.slots = 4, .rows = 128, .head = mem::WarmHead::dense};
    const mem::WarmBatch b160{.slots = 4, .rows = 160, .head = mem::WarmHead::dense};
    const mem::WarmBatch b256{.slots = 4, .rows = 256, .head = mem::WarmHead::dense};
    const uint64_t k128 = mem::warm_batch_graph_key(b128, bucketed);
    SEPPIA_TEST_EQ(mem::warm_batch_graph_key(b160, bucketed), k128);
    SEPPIA_TEST_EQ(mem::warm_batch_graph_key(b256, bucketed), k128);
}

void test_plan_bucketed_verify_rows_and_high_vram_parity() {
    std::array<mem::DeviceSnapshot, 1> dev24{make_dev(0, 24, 23, false, false, true)};
    dev24[0].facts.can_map_host_memory = true;
    const std::array<mem::DeviceSnapshot, 1> dev96{make_dev(0, 96, 94, false, false, true)};
    const mem::HostSnapshot host = make_host(128, 96, false);

    auto make_fp = [](bool bucketed, bool with_kv_resident) {
        mem::ModelFootprint fp{};
        fp.num_layers = 32;
        fp.static_dense_bytes = 6 * k_gib;
        fp.embed_bytes = 256 * k_mib;
        fp.lm_head_bytes = 256 * k_mib;
        fp.decode_scratch_bytes = 64 * k_mib;
        fp.prefill = mem::WorkingSet{128 * k_mib};
        fp.bytes_per_slot_state = 16 * k_mib;
        fp.bytes_per_verify_row = 2 * k_mib;
        fp.default_kv_format = kv::Format::fp8;
        mem::KvFormatFootprint kv_fp =
            with_kv_resident
                ? mem::KvFormatFootprint::layered(16, 4, 8 * k_kib, 8 * k_kib, 1 * k_kib, 512)
                : mem::KvFormatFootprint{16, 512 * k_kib};
        kv_fp.bytes_per_verify_row = 2 * k_mib;
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] = kv_fp;
        if (bucketed) {
            mem::set_step_row_buckets(fp.warm_graphs, models::muse_glimmer::k_step_row_buckets);
        }
        if (with_kv_resident) {
            fp.kv_resident = mem::KvResidentCapability{
                .supported = true,
                .sparse_block_tokens = 32,
                .max_selected_blocks_per_row = 64,
                .min_resident_pages = 256,
            };
        }
        return fp;
    };

    auto make_req = [](int verify_rows, bool use_kv_res) {
        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 4096};
        req.kv_format = kv::Format::fp8;
        req.is_kv_format_explicit = true;
        req.use_cuda_graphs = false;
        req.has_drafter = true;
        req.max_decode_m = 8;
        req.kv_grow = false;
        req.kv_host_mode = tier::HostMode::disabled;
        if (use_kv_res) req.kv_resident_mode = gpu::KvResidentMode::fixed;
        req.pool_limits = mem::PoolLimits{
            .max_slots = 4,
            .recommended_max_slots = 4,
            .target_active_slots = 4,
            .max_spec_verify_rows = verify_rows,
            .max_neural_slots = 4,
            .use_multi_slot_spec = true,
            .max_decode_m = 8,
        };
        return req;
    };

    const mem::ModelFootprint fp_bucketed = make_fp(true, false);
    const mem::ModelFootprint fp_unbucketed = make_fp(false, false);
    const mem::MemoryPlan p_b20 = mem::plan(dev24, host, fp_bucketed, make_req(20, false));
    const mem::MemoryPlan p_b24 = mem::plan(dev24, host, fp_bucketed, make_req(24, false));
    const mem::MemoryPlan p_u20 = mem::plan(dev24, host, fp_unbucketed, make_req(20, false));
    SEPPIA_TEST_CHECK(p_b20.is_feasible && p_b24.is_feasible && p_u20.is_feasible);
    SEPPIA_TEST_EQ(p_b20.pool.max_spec_verify_rows, 20);
    SEPPIA_TEST_EQ(p_b24.pool.max_spec_verify_rows, 24);
    SEPPIA_TEST_EQ(p_u20.pool.max_spec_verify_rows, 20);
    SEPPIA_TEST_EQ(p_b20.cards[0].scratch_and_graph_bytes, p_b24.cards[0].scratch_and_graph_bytes);
    SEPPIA_TEST_EQ(p_b20.cards[0].scratch_and_graph_bytes - p_u20.cards[0].scratch_and_graph_bytes,
                   std::size_t{4} * 2 * k_mib);

    mem::ModelFootprint fp_b17 = fp_bucketed;
    mem::ModelFootprint fp_u17 = fp_unbucketed;
    fp_b17.min_verify_rows = 17;
    fp_u17.min_verify_rows = 17;
    const mem::MemoryPlan p_b17 = mem::plan(dev24, host, fp_b17, make_req(16, false));
    const mem::MemoryPlan p_u17 = mem::plan(dev24, host, fp_u17, make_req(16, false));
    SEPPIA_TEST_CHECK(p_b17.is_feasible && p_u17.is_feasible);
    SEPPIA_TEST_EQ(p_b17.cards[0].scratch_and_graph_bytes, p_b24.cards[0].scratch_and_graph_bytes);
    SEPPIA_TEST_EQ(p_b17.cards[0].scratch_and_graph_bytes - p_u17.cards[0].scratch_and_graph_bytes,
                   std::size_t{7} * 2 * k_mib);

    const mem::ModelFootprint fp_res_b = make_fp(true, true);
    const mem::ModelFootprint fp_res_u = make_fp(false, true);
    auto req_res = make_req(20, true);
    req_res.ctx = mem::CtxLimit{mem::CtxMode::fixed, 1048576};
    req_res.kv_grow = true;
    req_res.kv_resident_tokens = 16384;
    const mem::MemoryPlan p_res_b = mem::plan(dev24, host, fp_res_b, req_res);
    const mem::MemoryPlan p_res_u = mem::plan(dev24, host, fp_res_u, req_res);
    SEPPIA_TEST_CHECK(p_res_b.is_feasible && p_res_u.is_feasible);
    SEPPIA_TEST_CHECK(p_res_b.uses_kv_resident() && p_res_u.uses_kv_resident());
    SEPPIA_TEST_EQ(p_res_b.resident_pages, p_res_u.resident_pages);
    SEPPIA_TEST_EQ(p_res_b.cards[0].kv_reserved_bytes, p_res_u.cards[0].kv_reserved_bytes);
    const std::size_t expected_grow = mem::kv_resident_grow_vram_bytes(
        p_res_b, dev24[0].vmm_granularity_bytes, fp_res_b.kv_resident, 8, host.page_bytes);
    SEPPIA_TEST_CHECK(expected_grow > 0);
    SEPPIA_TEST_EQ(p_res_b.cards[0].kv_reserved_bytes - p_res_b.cards[0].kv_initial_mapped_bytes,
                   expected_grow);

    auto req_hi = make_req(24, false);
    req_hi.ctx = mem::CtxLimit{mem::CtxMode::fixed, 65536};
    req_hi.pool_limits->max_slots = 16;
    req_hi.pool_limits->recommended_max_slots = 16;
    req_hi.pool_limits->target_active_slots = 16;
    const mem::MemoryPlan p_hi_b = mem::plan(dev96, host, fp_bucketed, req_hi);
    const mem::MemoryPlan p_hi_u = mem::plan(dev96, host, fp_unbucketed, req_hi);
    SEPPIA_TEST_CHECK(p_hi_b.is_feasible && p_hi_u.is_feasible);
    SEPPIA_TEST_EQ(p_hi_b.pool.kv.ctx_tokens, 65536);
    SEPPIA_TEST_EQ(p_hi_b.pool.max_slots, 16);
    SEPPIA_TEST_EQ(p_hi_b.pool.kv.ctx_tokens, p_hi_u.pool.kv.ctx_tokens);
    SEPPIA_TEST_EQ(p_hi_b.pool.max_slots, p_hi_u.pool.max_slots);
}

void test_plan_drafter_embed_on_host_pairing_and_pin_cap() {
    auto make_draft = [](bool host_cb, bool embed_host, int tier, std::size_t dev_mib,
                         std::size_t pin_mib) {
        return spec::Placement{
            .format = weights::QuantFormat::bf16,
            .codebook_format = weights::QuantFormat::bf16,
            .host_codebooks = host_cb,
            .embed_on_host = embed_host,
            .compact_tier = tier,
            .full_ring_cap = 4096,
            .device_bytes = dev_mib * k_mib,
            .load_peak_bytes = (dev_mib + 16u) * k_mib,
            .pinned_host_bytes = pin_mib * k_mib,
            .neural_slot_bytes = 4 * k_mib,
            .max_neural_slots = 4,
            .source_id = 0x7261u,
        };
    };

    const std::vector<spec::Placement> mixed_choices{
        make_draft(false, false, 1, 600, 16),
        make_draft(false, false, 0, 500, 16),
        make_draft(true, false, 1, 450, 200),
        make_draft(false, true, 1, 620, 64),
        make_draft(false, true, 0, 520, 64),
        make_draft(true, true, 1, 470, 260),
    };

    {
        const std::array<mem::DeviceSnapshot, 1> dev96{make_dev(0, 96, 94, false, false, true)};
        const mem::HostSnapshot host = make_host(128, 96, false);
        mem::ModelFootprint fp{};
        fp.num_layers = 32;
        fp.static_dense_bytes = 12 * k_gib;
        fp.embed_bytes = 2 * k_gib;
        fp.lm_head_bytes = 2 * k_gib;
        fp.decode_scratch_bytes = 64 * k_mib;
        fp.prefill = mem::WorkingSet{128 * k_mib};
        fp.default_kv_format = kv::Format::fp8;
        fp.kv_by_format[static_cast<std::size_t>(kv::Format::fp8)] =
            mem::KvFormatFootprint{16, 512 * k_kib};
        fp.drafter.choices = mixed_choices;

        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 4096};
        req.kv_format = kv::Format::fp8;
        req.is_kv_format_explicit = true;
        req.has_drafter = true;
        req.use_cuda_graphs = false;
        req.kv_host_mode = tier::HostMode::disabled;

        const mem::MemoryPlan dense_hi = mem::plan(dev96, host, fp, req);
        SEPPIA_TEST_CHECK(dense_hi.is_feasible && dense_hi.drafter_placement.has_value());
        SEPPIA_TEST_CHECK(!dense_hi.is_embed_host);
        SEPPIA_TEST_EQ(dense_hi.drafter_placement->embed_on_host, dense_hi.is_embed_host);
        SEPPIA_TEST_EQ(dense_hi.drafter_placement->compact_tier, 1);
        const auto j_gpu = nlohmann::json::parse(mem::format_plan(dense_hi, true));
        SEPPIA_TEST_CHECK(j_gpu["drafter_placement"].contains("embed_on_host"));
        SEPPIA_TEST_EQ(j_gpu["drafter_placement"]["embed_on_host"].get<bool>(), false);

        req.is_embed_host = true;
        const mem::MemoryPlan dense_host = mem::plan(dev96, host, fp, req);
        SEPPIA_TEST_CHECK(dense_host.is_feasible && dense_host.drafter_placement.has_value());
        SEPPIA_TEST_CHECK(dense_host.is_embed_host);
        SEPPIA_TEST_EQ(dense_host.drafter_placement->embed_on_host, dense_host.is_embed_host);
        SEPPIA_TEST_EQ(dense_host.drafter_placement->compact_tier, 1);
        const auto j_host = nlohmann::json::parse(mem::format_plan(dense_host, true));
        SEPPIA_TEST_EQ(j_host["drafter_placement"]["embed_on_host"].get<bool>(), true);

        mem::ModelFootprint fp_legacy = fp;
        fp_legacy.drafter.choices = {mixed_choices[0], mixed_choices[1]};
        const mem::MemoryPlan legacy_host = mem::plan(dev96, host, fp_legacy, req);
        SEPPIA_TEST_CHECK(legacy_host.is_feasible && legacy_host.drafter_placement.has_value());
        SEPPIA_TEST_CHECK(legacy_host.is_embed_host);
        SEPPIA_TEST_CHECK(!legacy_host.drafter_placement->embed_on_host);
    }

    {
        const std::array<mem::DeviceSnapshot, 1> dev24{make_dev(0, 24, 23, false, false, true)};
        mem::HostSnapshot host = make_host(64, 48, false);
        mem::ModelFootprint fp =
            make_moe_footprint(32, 128, 8, 6 * k_mib, 2 * k_gib, 2 * k_gib);
        fp.drafter.storage = {};
        fp.drafter.choices = mixed_choices;

        mem::PlanRequest req{};
        req.ctx = mem::CtxLimit{mem::CtxMode::fixed, 4096};
        req.kv_format = kv::Format::fp8;
        req.is_kv_format_explicit = true;
        req.has_drafter = true;
        req.use_cuda_graphs = false;
        req.kv_host_mode = tier::HostMode::disabled;

        const mem::MemoryPlan spilled = mem::plan(dev24, host, fp, req);
        SEPPIA_TEST_CHECK(spilled.is_feasible && spilled.drafter_placement.has_value());
        SEPPIA_TEST_CHECK(spilled.has_spilled_experts);
        SEPPIA_TEST_CHECK(spilled.is_embed_host);
        SEPPIA_TEST_EQ(spilled.drafter_placement->embed_on_host, true);
        SEPPIA_TEST_EQ(spilled.drafter_placement->compact_tier, 1);

        mem::HostSnapshot tight_host = host;
        tight_host.has_pin_limit_override = true;
        tight_host.pin_limit_bytes = 12 * k_gib;
        mem::ModelFootprint fp_pin = fp;
        fp_pin.drafter.choices = {
            make_draft(false, false, 1, 600, 16),
            make_draft(false, true, 1, 620, 512),
        };
        const mem::MemoryPlan tight_plan = mem::plan(dev24, tight_host, fp_pin, req);
        SEPPIA_TEST_CHECK(tight_plan.is_feasible && tight_plan.drafter_placement.has_value());
        SEPPIA_TEST_CHECK(tight_plan.is_embed_host);
        SEPPIA_TEST_EQ(tight_plan.drafter_placement->embed_on_host, true);
        SEPPIA_TEST_CHECK(tight_plan.drafter_placement->pinned_host_bytes == 512u * k_mib);
        const std::size_t total_pinned = tight_plan.expert_ram_bytes +
                                         fp_pin.embed_host_bytes(tight_host.page_bytes) +
                                         tight_plan.drafter_placement->pinned_host_bytes;
        SEPPIA_TEST_CHECK(total_pinned <= tight_host.pin_limit_bytes);
    }
}

void test_word_table_embed_lora_and_host_payload() {
    test::TempDir tmp("seppia_726_word_table_host_embed");
    constexpr int k_vocab = 256;
    constexpr int k_hidden = 128;
    constexpr int k_rank = 4;

    auto make_cfg = [&] {
        ModelConfig cfg{};
        cfg.num_layers = 1;
        cfg.hidden = k_hidden;
        cfg.q_heads = 2;
        cfg.kv_heads = 2;
        cfg.head_dim = 64;
        cfg.inter_size = 256;
        cfg.vocab_size = k_vocab;
        return cfg;
    };

    const std::vector<std::byte> bf16_emb(
        static_cast<std::size_t>(k_vocab) * k_hidden * sizeof(uint16_t), std::byte{0});
    const std::vector<std::byte> f32_emb(
        static_cast<std::size_t>(k_vocab) * k_hidden * sizeof(float), std::byte{0});
    const std::vector<std::byte> bf16_proj(
        static_cast<std::size_t>(k_hidden) * k_hidden * sizeof(uint16_t), std::byte{0});
    const auto make_bf16_ones = [](std::size_t elems) {
        std::vector<std::byte> out(elems * sizeof(uint16_t));
        const uint16_t one = 0x3F80u;
        for (std::size_t i = 0; i < elems; ++i) {
            std::memcpy(out.data() + i * sizeof(uint16_t), &one, sizeof(uint16_t));
        }
        return out;
    };
    const std::vector<std::byte> lora_a =
        make_bf16_ones(static_cast<std::size_t>(k_rank) * k_hidden);
    const std::vector<std::byte> lora_b_emb =
        make_bf16_ones(static_cast<std::size_t>(k_vocab) * k_rank);
    const std::vector<std::byte> lora_b_q =
        make_bf16_ones(static_cast<std::size_t>(k_hidden) * k_rank);

    const auto lora_embed_path = tmp.child("lora_embed.safetensors");
    weights::safetensors::write_file(
        lora_embed_path,
        std::array<weights::safetensors::WriteTensor, 2>{{
            {"model.embed_tokens.lora_A.weight", weights::Storage::bf16, {k_rank, k_hidden}, lora_a},
            {"model.embed_tokens.lora_B.weight", weights::Storage::bf16, {k_vocab, k_rank}, lora_b_emb},
        }});

    const auto lora_q_path = tmp.child("lora_q.safetensors");
    weights::safetensors::write_file(
        lora_q_path,
        std::array<weights::safetensors::WriteTensor, 2>{{
            {"model.layers.0.self_attn.q_proj.lora_A.weight",
             weights::Storage::bf16,
             {k_rank, k_hidden},
             lora_a},
            {"model.layers.0.self_attn.q_proj.lora_B.weight",
             weights::Storage::bf16,
             {k_hidden, k_rank},
             lora_b_q},
        }});

    const auto make_probe_input = [&](const std::filesystem::path& model_path,
                                      const std::filesystem::path* lora_path = nullptr) {
        models::FootprintProbeInput in{};
        in.model_path = model_path;
        in.config = make_cfg();
        in.facts.cc_major = 8;
        in.facts.cc_minor = 9;
        in.facts.has_fp8 = true;
        in.profile.precision.kv = kv::Format::fp8;
        in.profile.prefill_chunk_tokens = 64;
        if (lora_path != nullptr) in.loras.push_back({*lora_path, 1.0f});
        return in;
    };

    const auto open_test_adapters = [&](const models::FootprintProbeInput& in) {
        return [&in](const weights::checkpoint::Bundle&) {
            const std::array<lora::Linear, 2> linears{{
                {"model.embed_tokens.weight", k_vocab, k_hidden},
                {"model.layers.0.self_attn.q_proj.weight", k_hidden, k_hidden},
            }};
            lora::AliasTable aliases{};
            aliases.globals = {
                {"embed_tokens", "model.embed_tokens.weight", 0, false},
            };
            aliases.exact_aliases["layers.0.self_attn.q_proj"] =
                lora::Alias{"model.layers.0.self_attn.q_proj.weight", 0, false};
            return lora::open(in.loras, linears, &aliases);
        };
    };

    for (const bool use_packed : {false, true}) {
        const auto dir = tmp.child(use_packed ? "st_packed" : "st_weight");
        std::filesystem::create_directories(dir);
        if (!use_packed) {
            weights::safetensors::write_file(
                dir / "model.safetensors",
                std::array<weights::safetensors::WriteTensor, 3>{{
                    {"model.embed_tokens.weight", weights::Storage::bf16, {k_vocab, k_hidden},
                     bf16_emb},
                    {"lm_head.weight", weights::Storage::bf16, {k_vocab, k_hidden}, bf16_emb},
                    {"model.layers.0.self_attn.q_proj.weight",
                     weights::Storage::bf16,
                     {k_hidden, k_hidden},
                     bf16_proj},
                }});
        } else {
            const std::vector<std::byte> packed_emb(
                static_cast<std::size_t>(k_vocab) * (k_hidden / 2), std::byte{0});
            const std::vector<std::byte> scale_emb(
                static_cast<std::size_t>(k_vocab) * (k_hidden / 16), std::byte{0x38});
            const float gscale = 1.0f;
            std::vector<std::byte> gscale_bytes(sizeof(float));
            std::memcpy(gscale_bytes.data(), &gscale, sizeof(float));
            weights::safetensors::write_file(
                dir / "model.safetensors",
                std::array<weights::safetensors::WriteTensor, 5>{{
                    {"model.embed_tokens.weight_packed", weights::Storage::u8,
                     {k_vocab, k_hidden / 2}, packed_emb},
                    {"model.embed_tokens.weight_scale", weights::Storage::fp8_e4m3,
                     {k_vocab, k_hidden / 16}, scale_emb},
                    {"model.embed_tokens.weight_global_scale", weights::Storage::f32, {1},
                     gscale_bytes},
                    {"lm_head.weight", weights::Storage::bf16, {k_vocab, k_hidden}, bf16_emb},
                    {"model.layers.0.self_attn.q_proj.weight",
                     weights::Storage::bf16,
                     {k_hidden, k_hidden},
                     bf16_proj},
                }});
        }

        const auto in_embed_lora = make_probe_input(dir, &lora_embed_path);
        const mem::ModelFootprint fp_disallowed = models::probe_standard_footprint(
            in_embed_lora, models::standard_tensor_schema(), nullptr, models::StackedLayout{},
            models::WordTableConfig{
                .supports_lora_host_embed = false,
                .host_embed = models::HostEmbedMode::native_or_bf16,
            },
            open_test_adapters(in_embed_lora));
        SEPPIA_TEST_CHECK(!fp_disallowed.supports_embed_host);
        SEPPIA_TEST_EQ(fp_disallowed.embed_host_payload_bytes, std::size_t{0});

        const std::array<mem::DeviceSnapshot, 1> dev24{make_dev(0, 24, 23, false, false, true)};
        const mem::HostSnapshot host = make_host(64, 48, false);
        mem::PlanRequest req_host{};
        req_host.ctx = mem::CtxLimit{mem::CtxMode::fixed, 256};
        req_host.kv_format = kv::Format::fp8;
        req_host.is_kv_format_explicit = true;
        req_host.is_embed_host = true;
        const mem::MemoryPlan rej = mem::plan(dev24, host, fp_disallowed, req_host);
        SEPPIA_TEST_CHECK(!rej.is_feasible);
        SEPPIA_TEST_CHECK(rej.reject_reason.find("host embeddings") != std::string::npos);

        mem::PlanRequest req_auto = req_host;
        req_auto.is_embed_host.reset();
        req_auto.vram_budget_bytes = 2 * k_gib;
        const mem::MemoryPlan auto_plan = mem::plan(dev24, host, fp_disallowed, req_auto);
        SEPPIA_TEST_CHECK(!auto_plan.is_embed_host);

        const mem::ModelFootprint fp_allowed = models::probe_standard_footprint(
            in_embed_lora, models::standard_tensor_schema(), nullptr, models::StackedLayout{},
            models::WordTableConfig{
                .supports_lora_host_embed = true,
                .host_embed = models::HostEmbedMode::native_or_bf16,
            },
            open_test_adapters(in_embed_lora));
        SEPPIA_TEST_CHECK(fp_allowed.supports_embed_host);
        SEPPIA_TEST_EQ(fp_allowed.embed_host_payload_bytes,
                       static_cast<std::size_t>(k_vocab) * k_hidden * sizeof(uint16_t));

        const auto in_q_lora = make_probe_input(dir, &lora_q_path);
        const mem::ModelFootprint fp_q_lora = models::probe_standard_footprint(
            in_q_lora, models::standard_tensor_schema(), nullptr, models::StackedLayout{},
            models::WordTableConfig{
                .supports_lora_host_embed = false,
                .host_embed = models::HostEmbedMode::native_or_bf16,
            },
            open_test_adapters(in_q_lora));
        SEPPIA_TEST_CHECK(fp_q_lora.supports_embed_host);
    }

    const std::size_t bf16_bytes =
        static_cast<std::size_t>(k_vocab) * k_hidden * sizeof(uint16_t);
    {
        const auto dir_f32 = tmp.child("st_f32");
        std::filesystem::create_directories(dir_f32);
        weights::safetensors::write_file(
            dir_f32 / "model.safetensors",
            std::array<weights::safetensors::WriteTensor, 2>{{
                {"model.embed_tokens.weight", weights::Storage::f32, {k_vocab, k_hidden}, f32_emb},
                {"lm_head.weight", weights::Storage::bf16, {k_vocab, k_hidden}, bf16_emb},
            }});
        const auto in = make_probe_input(dir_f32);
        const auto fp_none = models::probe_standard_footprint(
            in, models::standard_tensor_schema(), nullptr, models::StackedLayout{},
            {.host_embed = models::HostEmbedMode::none});
        SEPPIA_TEST_CHECK(!fp_none.supports_embed_host);
        SEPPIA_TEST_EQ(fp_none.embed_host_payload_bytes, std::size_t{0});

        const auto fp_native = models::probe_standard_footprint(
            in, models::standard_tensor_schema(), nullptr, models::StackedLayout{},
            {.host_embed = models::HostEmbedMode::native_only});
        SEPPIA_TEST_CHECK(fp_native.supports_embed_host);
        SEPPIA_TEST_EQ(fp_native.embed_host_payload_bytes, bf16_bytes);

        const auto fp_or_bf16 = models::probe_standard_footprint(
            in, models::standard_tensor_schema(), nullptr, models::StackedLayout{},
            {.host_embed = models::HostEmbedMode::native_or_bf16});
        SEPPIA_TEST_CHECK(fp_or_bf16.supports_embed_host);
        SEPPIA_TEST_EQ(fp_or_bf16.embed_host_payload_bytes, bf16_bytes);

        const auto fp_always = models::probe_standard_footprint(
            in, models::standard_tensor_schema(), nullptr, models::StackedLayout{},
            {.host_embed = models::HostEmbedMode::always_bf16});
        SEPPIA_TEST_CHECK(fp_always.supports_embed_host);
        SEPPIA_TEST_EQ(fp_always.embed_host_payload_bytes, bf16_bytes);
    }

    {
        const auto dir_nvfp4 = tmp.child("st_nvfp4");
        std::filesystem::create_directories(dir_nvfp4);
        const std::vector<std::byte> packed(
            static_cast<std::size_t>(k_vocab) * (k_hidden / 2), std::byte{0});
        const std::vector<std::byte> scales(
            static_cast<std::size_t>(k_vocab) * (k_hidden / 16), std::byte{0x38});
        const float one = 1.0f;
        std::vector<std::byte> scale2(sizeof(float));
        std::memcpy(scale2.data(), &one, sizeof(float));
        weights::safetensors::write_file(
            dir_nvfp4 / "model.safetensors",
            std::array<weights::safetensors::WriteTensor, 4>{{
                {"model.embed_tokens.weight", weights::Storage::u8, {k_vocab, k_hidden / 2}, packed},
                {"model.embed_tokens.weight_scale",
                 weights::Storage::fp8_e4m3,
                 {k_vocab, k_hidden / 16},
                 scales},
                {"model.embed_tokens.weight_scale_2", weights::Storage::f32, {}, scale2},
                {"lm_head.weight", weights::Storage::bf16, {k_vocab, k_hidden}, bf16_emb},
            }});
        const auto in = make_probe_input(dir_nvfp4);
        const auto fp_native = models::probe_standard_footprint(
            in, models::standard_tensor_schema(), nullptr, models::StackedLayout{},
            {.host_embed = models::HostEmbedMode::native_only});
        SEPPIA_TEST_CHECK(!fp_native.supports_embed_host);

        const auto fp_or_bf16 = models::probe_standard_footprint(
            in, models::standard_tensor_schema(), nullptr, models::StackedLayout{},
            {.host_embed = models::HostEmbedMode::native_or_bf16});
        SEPPIA_TEST_CHECK(fp_or_bf16.supports_embed_host);
        SEPPIA_TEST_EQ(fp_or_bf16.embed_host_payload_bytes, fp_or_bf16.embed_bytes);
        SEPPIA_TEST_CHECK(fp_or_bf16.embed_host_payload_bytes < bf16_bytes);

        const auto fp_always = models::probe_standard_footprint(
            in, models::standard_tensor_schema(), nullptr, models::StackedLayout{},
            {.host_embed = models::HostEmbedMode::always_bf16});
        SEPPIA_TEST_CHECK(fp_always.supports_embed_host);
        SEPPIA_TEST_EQ(fp_always.embed_host_payload_bytes, bf16_bytes);
    }

    {
        constexpr int k_q4k_hidden = 256;
        constexpr uint32_t k_ggml_q4_k = 12u;
        const auto gguf_path = tmp.child("embed_q4k.gguf");
        test::GgufWriter w;
        w.header(2, 1);
        w.kv_str("general.architecture", "qwen35");
        const std::size_t q4k_bytes =
            static_cast<std::size_t>(k_vocab) * (k_q4k_hidden / 256u) * 144u;
        const std::size_t q4k_bf16_bytes =
            static_cast<std::size_t>(k_vocab) * k_q4k_hidden * sizeof(uint16_t);
        const std::vector<std::byte> q4k_data(q4k_bytes, std::byte{0});
        const std::vector<std::byte> head_data(q4k_bf16_bytes, std::byte{0});
        const std::array<uint64_t, 2> dims{static_cast<uint64_t>(k_q4k_hidden),
                                           static_cast<uint64_t>(k_vocab)};
        w.add_tensor("token_embd.weight", dims, k_ggml_q4_k, q4k_data);
        w.add_tensor("output.weight", dims, test::GgufWriter::k_ggml_bf16, head_data);
        w.emit_tensors();
        w.write_to(gguf_path);

        auto in = make_probe_input(gguf_path);
        in.config.hidden = k_q4k_hidden;
        const auto fp_native = models::probe_standard_footprint(
            in, models::standard_tensor_schema(), nullptr, models::StackedLayout{},
            {.host_embed = models::HostEmbedMode::native_only});
        SEPPIA_TEST_CHECK(fp_native.supports_embed_host);
        SEPPIA_TEST_EQ(fp_native.embed_host_payload_bytes, q4k_bytes);

        const auto fp_or_bf16 = models::probe_standard_footprint(
            in, models::standard_tensor_schema(), nullptr, models::StackedLayout{},
            {.host_embed = models::HostEmbedMode::native_or_bf16});
        SEPPIA_TEST_CHECK(fp_or_bf16.supports_embed_host);
        SEPPIA_TEST_EQ(fp_or_bf16.embed_host_payload_bytes, q4k_bytes);

        const auto fp_always = models::probe_standard_footprint(
            in, models::standard_tensor_schema(), nullptr, models::StackedLayout{},
            {.host_embed = models::HostEmbedMode::always_bf16});
        SEPPIA_TEST_CHECK(fp_always.supports_embed_host);
        SEPPIA_TEST_EQ(fp_always.embed_host_payload_bytes, q4k_bf16_bytes);

        const auto lora_q4k_embed_path = tmp.child("lora_q4k_embed.safetensors");
        const std::vector<std::byte> lora_q4k_a =
            make_bf16_ones(static_cast<std::size_t>(k_rank) * k_q4k_hidden);
        const std::vector<std::byte> lora_q4k_b =
            make_bf16_ones(static_cast<std::size_t>(k_vocab) * k_rank);
        weights::safetensors::write_file(
            lora_q4k_embed_path,
            std::array<weights::safetensors::WriteTensor, 2>{{
                {"model.embed_tokens.lora_A.weight",
                 weights::Storage::bf16,
                 {k_rank, k_q4k_hidden},
                 lora_q4k_a},
                {"model.embed_tokens.lora_B.weight",
                 weights::Storage::bf16,
                 {k_vocab, k_rank},
                 lora_q4k_b},
            }});
        auto in_q4k_lora = make_probe_input(gguf_path, &lora_q4k_embed_path);
        in_q4k_lora.config.hidden = k_q4k_hidden;
        const auto open_q4k_adapters = [&in_q4k_lora](const weights::checkpoint::Bundle&) {
            const std::array<lora::Linear, 1> linears{{
                {"token_embd.weight", k_vocab, k_q4k_hidden},
            }};
            lora::AliasTable aliases{};
            aliases.globals = {
                {"embed_tokens", "token_embd.weight", 0, false},
            };
            return lora::open(in_q4k_lora.loras, linears, &aliases);
        };
        const auto fp_q4k_lora = models::probe_standard_footprint(
            in_q4k_lora, models::standard_tensor_schema(), nullptr, models::StackedLayout{},
            {.supports_lora_host_embed = true, .host_embed = models::HostEmbedMode::native_or_bf16},
            open_q4k_adapters);
        SEPPIA_TEST_CHECK(fp_q4k_lora.supports_embed_host);
        SEPPIA_TEST_EQ(fp_q4k_lora.embed_host_payload_bytes, q4k_bf16_bytes);
        SEPPIA_TEST_CHECK(fp_q4k_lora.embed_host_payload_bytes > q4k_bytes);
    }
}

int main() {
    return seppia::test::run("gpu_memory_plan", [] {
        test_context_limits();
        test_layer1_vram_and_host_budget();
        test_hardware_and_multi_gpu_matrix();
        test_mutation_proof_and_conservation_invariants();
        test_recommended_max_slots_oracle();
        test_probe_footprint_and_cli_plan();
        test_dense_fp8_repack_planning();
        test_vram_budget_floor_and_hardware_tier_sweep();
        test_zero_silent_kv_downgrade_contract();
        test_moe_host_budget_matrix();
        test_low_host_ram_fail_closed();
        test_extreme_low_vram_decode_m();
        test_ple_io_modes_planning();
        test_drafter_layout_admission();
        test_external_drafter_path_probing();
        test_vram_budget_below_static();
        test_hybrid_spill_mode_and_weighted_slots();
        test_embedded_mtp_vmm_overhead_and_qwen4_probe_taxes();
        test_host_budget_layer_packing_20g_win_32g_ram();
        test_elastic_full_24g_1m_and_resident_vs_spill_cliff();
        test_linux_24g_qwen4_vram_budget_non_double_sub();
        test_probe_vs_finalize_reserve_vs_pool_ssot();
        test_concurrent_planner_and_probe_tsan();
        test_qwen35_finalize_reserve_vmm_graph_and_resident_pool_parity();
        test_combined_host_pin_and_kv_ctx_drafter_matrix();
        test_v083_auto_vision_dynamic_explicit_batch_and_hybrid_floor();
        test_v083_1m_reject_hints_and_ckpt2_non_elastic_gate();
        test_v083_b1_tight_20g_elastic_reclaim_sweep();
        test_wave_r2_pin_budget_conservation_uma_and_seal2_probe();
        test_qwen4_40x256_ple_10_7g_pin_cap_22g();
        test_prepare_graph_per_slot_bucket_scaling();
        test_kv_resident_planner_matrix();
        test_auto_fit_uncapped_1m_and_vram_bound();
        test_prepare_only_auto_expand_caps_verify_rows_for_moe_residency();
        test_issue589_vision_dynamic_preserves_checkpoint_slot();
        test_m2_per_format_kv_footprint_and_pruned_graphs();
        test_issue557_24g_qwen4_minimal_elastic_and_ple_ram();
        test_kv_pool_tokens_and_floor_override();
        test_auto_expand_pairs_neural_slots_with_max_slots();
        test_vram_budget_ladder_monotonic_moe_and_batch_slots();
        test_warm_graph_measure_equals_execute_ssot();
        test_format_plan_json_emits_wddm_parking_and_pin_limit();
        test_issue638_direct_elastic_gpu_and_zero_park_bounce_when_host_off();
        test_m3_deepseek_nvme_tier_static_prefix_retry_and_fit();
        test_issue640_infeasible_plan_diagnostic_format_and_cards();
        test_dual_dispatch_graph_bytes_for_full_resident_elastic_only();
        test_issue663a_static_resident_moe_no_dual_dispatch_graphs();
        test_issue663b_prepare_graph_bytes_no_verify_double_count();
        test_issue663d_vision_preference_and_moe_residency_ranking();
        test_issue661b_hybrid_spill_clamps_prefill_chunk_ssot();
        test_issue648a_dflash2_compact_tier_after_protected_work_and_residency();
        test_issue_690_sealkv_checkpoint_tail_pages();
        test_issue_695_wddm_1m_int8_qwen4_dflash2_and_solo_spec();
        test_butcher_sealkv_ckpt0_post_capture_clamp_and_bounds();
        test_systemic_class_law3_four_tier_utilization_floors();
        test_m5_dual_dispatch_graphs_monotonic_and_high_vram_parity();
        test_dynamic_vision_pin_dual_dispatch_and_tight_12g_ple_regimes();
        test_candidate_warm_graph_pricing_dual_dispatch_and_qwen35_mtp();
        test_m7_kv_resident_ranking_dual_dispatch_squeeze_and_fill_headroom();
        test_m5_verify_rows_never_one_and_auto_expand_order();
        test_direct_dispatch_ranking_and_no_squeeze_auto_expand();
        test_choice_rank_auto_expand_verify_priority_and_m5_18g_20g_monotonicity();
        test_issue740_residency_denominator_ssot();
        test_s2_real_probe_residency_priority_m5_and_choice_rank_soundness();
        test_can_beat_protected_work_no_pool_limits_min_prefill_vs_full_prefill();
        test_snap_step_row_bucket_boundaries();
        test_plan_bucketed_verify_rows_and_high_vram_parity();
        test_plan_drafter_embed_on_host_pairing_and_pin_cap();
        test_word_table_embed_lora_and_host_payload();
        test_dflash2_compact_and_vram_codebooks_rank_above_partial_moe_slots();
    });
}
